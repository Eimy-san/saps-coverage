"""Measure Prop.1 error terms from dump_z features and validate alpha*.

For each (anchor -> target) direction, in the anchor-standardized score space:
  r  = |w . (mu_t - mu_a) / sigma_a|              site offset (score units)
  g  = sqrt(sum_d w_d^2 (sigma_t,d / sigma_a,d - 1)^2)  whitening gain mismatch
  v  = Var(w . s_t)                               residual cell noise (n=1 units)
  n  = median bag size of the target eval split
Then sweep alpha (scalar, matching att^lambda averaged over w-supported dims)
and compare predicted alpha* = r^2 / (r^2 + v/n + g^2) with the empirical
optimum of bacc@fixed-threshold and the (invariant) AUROC.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

import sys, os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))

from core.splits import split_holdout_bags


def load_rows(manifest_dir=None):
    import glob as g
    manifest_dir = manifest_dir or os.environ.get("GYNCANON", "/root/gyn/manifests")
    rows = []
    for m in g.glob(os.path.join(manifest_dir, "*_canon.jsonl")):
        with open(m) as f:
            for line in f:
                r = json.loads(line)
                rows.append(r)
    return rows


def standardize(z, mu, sg, alpha):
    s = (z - mu) / (sg + 1e-5)
    return s * alpha + (1 - alpha) * z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument(
        "--lams", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0]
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

    # bag sizes on the eval split
    rows = load_rows()
    src_of = {}
    for r in rows:
        src_of[r["src"]] = r["dataset"]
    from core.splits import bag_key as _bag_key

    bag_sizes = defaultdict(int)
    for s_ in d["src_ev"]:
        bag_sizes[_bag_key(src_of.get(s_, "cccid"), s_)] += 1
    n_bag = float(np.median(list(bag_sizes.values())))

    report = {"n_bag_median": n_bag, "pairs": {}}
    for a in doms:
        for t in doms:
            if a == t:
                continue
            ma, mt = dtr == a, dev == t
            if ma.sum() < 50 or mt.sum() < 50:
                continue
            mu_a, sg_a = stats[a]
            mu_t, sg_t = stats[t]
            sa = (ztr[ma] - mu_a) / sg_a
            protos = np.stack([sa[ytr_b[ma] == c].mean(0) for c in range(2)])
            w = protos[1] - protos[0]
            w = w / (np.linalg.norm(w) + 1e-8)
            # site offset and gain mismatch, both projected on w
            r1 = float(np.abs(np.dot(w, (mu_t - mu_a) / sg_a)))
            g = float(np.sqrt(np.sum(w**2 * (sg_t / sg_a - 1.0) ** 2)))
            st = (zev[mt] - mu_t) / sg_t
            v = float(np.var(st @ w))
            # alpha <-> lambda: scalar alpha used for validation sweep is the
            # mean of att^lam over dims with |w_d| above median weight
            wm = np.abs(w) > np.median(np.abs(w))
            pred = {}
            for lam in args.lams:
                alpha_vec = att**lam
                alpha_s = float(alpha_vec[wm].mean())
                if lam == 0.0:
                    alpha_s = 1.0
                x = standardize(zev[mt], mu_t, sg_t, alpha_vec)  # target-std mix
                xa = (x - mu_a) / sg_a  # anchor units
                sc = xa @ w
                pred[str(lam)] = {
                    "alpha_scalar": alpha_s,
                    "score_mean": float(sc.mean()),
                    "score_std": float(sc.std()),
                }
                # fixed-threshold bacc at the lambda=1 anchor-std threshold:
                # threshold from anchor train cells at target prevalence
                if lam == 1.0:
                    ref = sa @ w
                    prev = yev_b[mt].mean()
                    thr = np.quantile(ref, 1 - prev)
                    pred[str(lam)]["ref_bacc"] = float(
                        ((sc >= thr) == yev_b[mt].astype(bool)).mean()
                    )
                # bacc at target-prevalence-matched threshold
                prev = yev_b[mt].mean()
                thr = np.quantile(sc, 1 - prev)
                pred[str(lam)]["bacc"] = float(
                    ((sc >= thr) == yev_b[mt].astype(bool)).mean()
                )
            # predicted optimum
            r2, g2, v2 = r1**2, g**2, v
            for n_use, key in ((1.0, "n1"), (n_bag, "nbag")):
                pred[f"alpha_star_{key}"] = (
                    float(r2 / (r2 + v2 / n_use + g2)) if (r2 + v2 + g2) > 0 else 0.0
                )
            report["pairs"][f"{a}->{t}"] = {
                "r": r1,
                "g": g,
                "v": v,
                "sweep": pred,
            }
            print(
                f"{a}->{t} r={r1:.3f} g={g:.3f} v={v:.3f} "
                f"a*(n1)={report['pairs'][f'{a}->{t}']['sweep']['alpha_star_n1']:.2f}",
                flush=True,
            )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
