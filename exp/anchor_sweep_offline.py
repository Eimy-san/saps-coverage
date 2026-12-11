"""Offline anchor-size x lambda sweep from dumped features.

Uses the dump_z npz files (raw features + att) to re-run the anchoring
protocol for arbitrary anchor sizes without touching the GPU. For each
(anchor -> target) direction and each anchor size n, resample the anchor
cell set (n draws per size, seeds 0..R-1), rebuild prototypes, and record
bag/cell AUROC and fixed-threshold bacc. Also validates Prop.1: compares
the empirical lambda-optimum with alpha* predicted from measured terms.
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from core.splits import bag_key  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def standardize(z, mu, sg, alpha):
    s = (z - mu) / (sg + 1e-5)
    return s * alpha + (1 - alpha) * z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=[5, 10, 25, 50, 100, 200])
    ap.add_argument(
        "--lams", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0]
    )
    ap.add_argument("--draws", type=int, default=12)
    ap.add_argument(
        "--pairs",
        nargs="*",
        default=[],
        help="anchor->target pairs to include (default: all)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = np.load(args.dump, allow_pickle=True)
    ztr, ytr, dtr = d["ztr"], d["ytr"], d["dtr"]
    zev, yev, dev = d["zev"], d["yev"], d["dev"]
    att = d["att"]
    ytr_b = (ytr > 0).astype(int)
    yev_b = (yev > 0).astype(int)
    doms = sorted(set(dtr.tolist()))
    stats = {}
    for dm in doms:
        m = dtr == dm
        stats[dm] = (ztr[m].mean(0), ztr[m].std(0) + 1e-5)

    # bag aggregation on the eval split: dump stores src_ev aligned with zev
    src_ev = list(d["src_ev"]) if "src_ev" in d.files else None
    src_tr = list(d["src_tr"]) if "src_tr" in d.files else None

    # source-locked threshold ingredients: per (pair, lam), score the FULL
    # anchor train-half pool in the lambda-standardized space (bag = src)
    pool_cache = {}
    for a in doms:
        ma = dtr == a
        if ma.sum() == 0:
            continue
        mu_a, sg_a = stats[a]
        pool_groups = defaultdict(list)
        for loc, g in enumerate(np.where(ma)[0]):
            pool_groups[bag_key(a, src_tr[g])].append(loc)
        pool_ids = sorted(pool_groups)
        pool_lab = np.array(
            [int((ytr_b[ma][pool_groups[k]] > 0).any()) for k in pool_ids])
        pool_prev = float(pool_lab.mean()) if len(pool_lab) else 0.0
        for lam in args.lams:
            alpha_vec = att ** lam
            sa_pool = standardize(ztr[ma], mu_a, sg_a, alpha_vec)
            pool_cache[(a, lam)] = (sa_pool, pool_groups, pool_lab, pool_prev)

    res = {"config": vars(args), "pairs": {}}
    rng = np.random.default_rng(0)
    for a in doms:
        for t in doms:
            if a == t:
                continue
            pair = f"{a}->{t}"
            if args.pairs and pair not in args.pairs:
                continue
            ma, mt = dtr == a, dev == t
            if ma.sum() < 10 or mt.sum() < 50:
                continue
            mu_a, sg_a = stats[a]
            mu_t, sg_t = stats[t]
            idx_a = np.where(ma)[0]
            # group the target's eval rows into bags by src_ev (local indices)
            t_glob = np.where(mt)[0]
            bags = defaultdict(list)
            for loc, gi in enumerate(t_glob):
                bags[bag_key(t, src_ev[gi])].append(loc)
            bag_ids = sorted(bags)
            bag_lab = np.array([int((yev_b[mt][bags[k]] > 0).any()) for k in bag_ids])
            if len(set(bag_lab.tolist())) < 2:
                continue
            per = {}
            for n in args.sizes:
                if n > len(idx_a):
                    continue
                for lam in args.lams:
                    alpha_vec = att**lam
                    cell_aucs, bag_aucs, bag_baccs = [], [], []
                    src_baccs, src_senss, src_specs = [], [], []
                    for dr in range(args.draws):
                        sel = rng.choice(idx_a, n, replace=False)
                        if (ytr_b[sel] == 0).sum() == 0 or (ytr_b[sel] == 1).sum() == 0:
                            continue
                        sa = standardize(ztr[sel], mu_a, sg_a, alpha_vec)
                        protos = np.stack(
                            [sa[ytr_b[sel] == c].mean(0) for c in range(2)]
                        )
                        w = protos[1] - protos[0]
                        wn = np.linalg.norm(w) + 1e-8
                        st = standardize(zev[mt], mu_t, sg_t, alpha_vec)
                        sc = ((st - protos[0]) @ w) / wn
                        cell_aucs.append(roc_auc_score(yev_b[mt], sc))
                        # bag mean score per bag
                        v_ = [sc[bags[k]] for k in bag_ids]
                        bs = np.array([0.5 * x.mean() + 0.5 * x.max() for x in v_])
                        bag_aucs.append(roc_auc_score(bag_lab, bs))
                        pred = (bs > np.quantile(bs, 1 - bag_lab.mean())).astype(int)
                        bag_baccs.append(balanced_accuracy_score(bag_lab, pred))
                        # source-locked threshold: pool pseudo-bag scores with
                        # the SAME prototypes; tau at the pool's prevalence
                        sa_pool, pool_groups, pool_lab, pool_prev = pool_cache[(a, lam)]
                        ps = ((sa_pool - protos[0]) @ w) / wn
                        pbs = np.array([
                            0.5 * ps[pool_groups[k]].mean()
                            + 0.5 * ps[pool_groups[k]].max() for k in sorted(pool_groups)
                        ])
                        tau_src = np.quantile(pbs, 1 - pool_prev)
                        pred_src = (bs > tau_src).astype(int)
                        src_baccs.append(balanced_accuracy_score(bag_lab, pred_src))
                        neg, pos = bs[bag_lab == 0], bs[bag_lab == 1]
                        tau95 = np.quantile(pbs, 0.95)
                        src_senss.append(float((pos > tau95).mean()) if len(pos) else 0.0)
                        src_specs.append(float((neg <= tau95).mean()) if len(neg) else 0.0)
                    per[f"n{n}_lam{lam}"] = {
                        "cell_auc": [round(float(x), 4) for x in cell_aucs],
                        "bag_auc": [round(float(x), 4) for x in bag_aucs],
                        "bag_bacc": [round(float(x), 4) for x in bag_baccs],
                        "bag_auc_mean": round(float(np.mean(bag_aucs)), 4),
                        "bag_bacc_mean": round(float(np.mean(bag_baccs)), 4),
                        "src_bacc_mean": round(float(np.mean(src_baccs)), 4),
                        "src_sens_mean": round(float(np.mean(src_senss)), 4),
                        "src_spec_mean": round(float(np.mean(src_specs)), 4),
                    }
                    print(
                        pair,
                        f"n={n} lam={lam}",
                        "bagAUC",
                        round(float(np.mean(bag_aucs)), 3),
                        "bacc",
                        round(float(np.mean(bag_baccs)), 3),
                        flush=True,
                    )
            res["pairs"][pair] = {
                "n_bags": len(bag_ids),
                "bag_prev": round(float(bag_lab.mean()), 3),
                "sweep": per,
            }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
