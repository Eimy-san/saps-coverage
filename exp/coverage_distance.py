"""Coverage distance vs performance loss across evaluation conditions.

D_cov(target | pool) = min over pool domains d of MMD^2(target_ev, d_train)
computed on the top-64 att-weighted style dims (raw features, standardized
per pool-domain stats). Conditions: all in-coverage directions (pool = 3
training domains), LODO zero-shot folds, and k=2 pairs. Correlates D_cov
with bag/cell AUROC (zero-shot or in-coverage) and with the anchoring gain.
"""

import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr


def mmd2_rbf(x, y, subsample=512, seed=0):
    rng = np.random.default_rng(seed)
    if len(x) > subsample:
        x = x[rng.choice(len(x), subsample, replace=False)]
    if len(y) > subsample:
        y = y[rng.choice(len(y), subsample, replace=False)]
    xy = np.vstack([x, y])
    d2 = np.sum(xy**2, 1, keepdims=True) + np.sum(xy**2, 1) - 2 * xy @ xy.T
    d2 = np.clip(d2, 0, None)
    med = np.median(d2[~np.eye(len(xy), dtype=bool)])
    bw = np.sqrt(med / 2.0)
    k = np.exp(-d2 / (2 * bw**2 + 1e-12))
    n, m = len(x), len(y)
    kxx = k[:n, :n].sum() / (n * (n - 1) + 1e-9)
    kyy = k[n:, n:].sum() / (m * (m - 1) + 1e-9)
    kxy = k[:n, n:].mean()
    return float(kxx + kyy - 2 * kxy)


def wasserstein1(x, y, subsample=512, seed=0):
    """Mean 1-Wasserstein distance across style dims (empirical CDFs)."""
    rng = np.random.default_rng(seed)
    if len(x) > subsample:
        x = x[rng.choice(len(x), subsample, replace=False)]
    if len(y) > subsample:
        y = y[rng.choice(len(y), subsample, replace=False)]
    from scipy.stats import wasserstein_distance

    return float(np.mean([
        wasserstein_distance(x[:, j], y[:, j]) for j in range(x.shape[1])
    ]))


def coral_dist(x, y):
    """Frobenius norm between covariance matrices (CORAL)."""
    cx = np.cov(x, rowvar=False) + 1e-6 * np.eye(x.shape[1])
    cy = np.cov(y, rowvar=False) + 1e-6 * np.eye(y.shape[1])
    return float(np.linalg.norm(cx - cy, ord="fro"))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dumps",
        nargs="+",
        required=True,
        help="dump_z npz files with optional prefix= conditions",
    )
    ap.add_argument(
        "--evals",
        nargs="+",
        default=[],
        help="proto_eval.json files matching the dumps (perf)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    conds = []
    for spec in args.dumps:
        path = spec
        tag = os.path.basename(spec).replace(".npz", "")
        if "=" in spec:
            tag, path = spec.split("=", 1)
        d = np.load(path, allow_pickle=True)
        ztr, dtr = d["ztr"], d["dtr"]
        zev, dev = d["zev"], d["dev"]
        att = d["att"]
        top = np.argsort(att)[::-1][:64]
        doms = sorted(set(dtr.tolist()))
        mu = {dm: ztr[dtr == dm].mean(0) for dm in doms}
        sg = {dm: ztr[dtr == dm].std(0) + 1e-5 for dm in doms}
        # locked external targets have no train rows: standardise by their
        # own eval-batch statistics (deployment semantics)
        for dm in sorted(set(dev.tolist())):
            if dm not in mu:
                mdev = zev[dev == dm]
                mu[dm] = mdev.mean(0)
                sg[dm] = mdev.std(0) + 1e-5
        # z-score each domain by its own stats, keep style dims
        zt = (zev - np.array([mu[x] for x in dev]))[:, top]
        zt = zt / np.array([sg[x] for x in dev])[:, top]

        def dcov(t, pool):
            mt = dev == t
            best, bestd = None, None
            for dm in pool:
                zref = (ztr[dtr == dm][:, top] - mu[dm][top]) / sg[dm][top]
                dd = mmd2_rbf(zt[mt], zref)
                if best is None or dd < best:
                    best, bestd = dd, dm
            return best, bestd

        # condition semantics by dump kind:
        #   evalz_lodo_our_<fold>_z : zero-shot; only target = held-out fold,
        #     pool = the 3 training domains (held-out excluded everywhere)
        #   evalz_pairb_s<i>_z      : in-coverage k=2; targets = trained domains
        #   eval_all4b_s<i>_z       : in-coverage k=4
        #   eval_bmt_s<i>_z         : locked external zero-shot; target = bmt
        if tag.startswith("evalz_lodo_our_"):
            fold = tag.replace("evalz_lodo_our_", "").replace("_z", "")
            train_doms = [dm for dm in doms if dm != fold]
            # zero-shot condition: held-out target vs the 3-source pool
            pairs = [(fold, train_doms)]
            # plus in-coverage conditions under the same checkpoint
            pairs += [
                (t, [dm for dm in train_doms if dm != t]) for t in train_doms
            ]
        elif tag.startswith("eval_bmt"):
            pairs = [("bmt", list(doms))]
        elif tag.startswith("evalz_pairb"):
            pairs = [(t, [dm for dm in doms if dm != t]) for t in doms]
        else:
            pairs = [(t, [dm for dm in doms if dm != t]) for t in doms]
        for t, pool in pairs:
            best, bestd = dcov(t, pool)
            # complementary distances on the same style subspace
            mt = dev == t
            w2 = min(
                wasserstein1(zt[mt], (ztr[dtr == dm][:, top] - mu[dm][top]) / sg[dm][top])
                for dm in pool
            )
            coral = min(
                coral_dist(zt[mt], (ztr[dtr == dm][:, top] - mu[dm][top]) / sg[dm][top])
                for dm in pool
            )
            conds.append(
                {
                    "cond": f"{tag}:{t}",
                    "kind": tag,
                    "target": t,
                    "pool_size": len(pool),
                    "dcov_mmd": best,
                    "dcov_w2": float(w2),
                    "dcov_coral": float(coral),
                    "nearest_domain": bestd,
                }
            )
            print(conds[-1], flush=True)

    # join performance: --evals entries are "TAG=path1,path2,..." aligned by
    # dump tag; each group contributes bag AUROC (lam 0.5) for the condition
    # target from bag_level, averaged over the group (seeds).
    perf = {}
    for group in args.evals:
        if "=" not in group:
            continue
        tag, rest = group.split("=", 1)
        for ef in rest.split(","):
            ef = ef.strip()
            r = json.load(open(ef))
            for tgt, row in r.get("bag_level", {}).items():
                mv = row.get("0.5", {})
                if isinstance(mv, dict) and "auc" in mv:
                    perf.setdefault((tag, tgt), []).append(mv["auc"])
    for c in conds:
        aucs = perf.get((c["kind"], c["target"]))
        if aucs:
            c["bag_auroc_mean"] = float(np.mean(aucs))
    ok = [c for c in conds if "bag_auroc_mean" in c]
    if len(ok) >= 3:
        xs = np.array([c["dcov_mmd"] for c in ok])
        ys = np.array([c["bag_auroc_mean"] for c in ok])
        stats = {
            "n_conditions": len(ok),
            "pearson_r": float(pearsonr(xs, ys)[0]),
            "pearson_p": float(pearsonr(xs, ys)[1]),
            "spearman_rho": float(spearmanr(xs, ys)[0]),
            "spearman_p": float(spearmanr(xs, ys)[1]),
            "conditions": ok,
        }
        print(
            json.dumps({k: v for k, v in stats.items() if k != "conditions"}, indent=2)
        )
    else:
        stats = {"n_conditions": len(ok), "conditions": ok}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(stats, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
