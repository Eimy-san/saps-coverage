"""Fingerprint safety upgrades: mixed-domain batch detection, risk-coverage
(AURC) with and without the fingerprint gate, and bootstrap CIs.

Inputs: scores_fp_b_<fold>/ood_scores.npz (train_conf, <dom>_conf per
held-out domain) and bagfix/<target>/bagscores.json for AURC.
"""

import argparse
import glob
import json
import os

import numpy as np


def bootstrap_auc(pos, neg, iters=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    aucs = []
    for _ in range(iters):
        p = pos[rng.integers(0, len(pos), len(pos))]
        n = neg[rng.integers(0, len(neg), len(neg))]
        allv = np.concatenate([p, n])
        lab = np.concatenate([np.ones(len(p)), np.zeros(len(n))])
        order = np.argsort(allv)
        ranks = np.empty(len(allv))
        ranks[order] = np.arange(1, len(allv) + 1)
        aucs.append(
            (ranks[lab == 1].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
        )
    return (
        float(np.mean(aucs)),
        float(np.percentile(aucs, 2.5)),
        float(np.percentile(aucs, 97.5)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--fpdirs", nargs="+", required=True, help="runs/scores_fp_b_<fold> dirs"
    )
    ap.add_argument(
        "--bagscores", nargs="*", default=[], help="eval dirs containing bagscores.json"
    )
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.05, 0.10, 0.25, 0.50])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rep = {"mixed_batch": {}, "bootstrap": {}, "aurc": {}}
    nrep = 200
    for fd in args.fpdirs:
        fold = os.path.basename(fd).replace("scores_fp_b_", "")
        z = np.load(os.path.join(fd, "ood_scores.npz"))
        tr = z["train_conf"]
        for d in z.files:
            if not d.endswith("_conf") or d == "train_conf":
                continue
            tgt = d.replace("_conf", "")
            un = z[d]
            auc, lo, hi = bootstrap_auc(tr, un, seed=0)
            rep["bootstrap"][f"{fold}:{tgt}"] = {"auc": auc, "ci95": [lo, hi]}
            # mixed-domain batch detection at 5% FPR from the train dist
            thr = np.quantile(tr, 0.05)
            rows = []
            for q in args.fracs:
                k_un = max(1, int(round(q * nrep)))
                det = 0.0
                for it in range(200):
                    idx = np.random.default_rng(it * 31 + len(tgt))
                    part = idx.choice(len(un), k_un, replace=False)
                    rest = idx.choice(len(tr), nrep - k_un, replace=False)
                    batch = np.concatenate([un[part], tr[rest]])
                    flagged = (batch < thr).mean() > 0.05
                    det += float(flagged)
                rows.append({"frac_unseen": q, "detection_prob": det / 200})
            rep["mixed_batch"][f"{fold}:{tgt}"] = rows
            print(
                fold,
                tgt,
                "auc",
                round(auc, 3),
                "ci",
                [round(lo, 3), round(hi, 3)],
                "det",
                [r["detection_prob"] for r in rows],
                flush=True,
            )

    # AURC: screen with prototype bag scores; optionally gate with the
    # fingerprint at its 5% FPR threshold on the matching fold.
    for ef in args.bagscores:
        zf = os.path.join(ef, "scores.npz")
        if not os.path.exists(zf):
            continue
        name = os.path.basename(ef)
        z = np.load(zf, allow_pickle=True)
        targets = sorted({k.split("__")[0] for k in z.files})
        for tgt in targets:
            for key in z.files:
                if not key.startswith(f"{tgt}__") or not key.endswith("__bags"):
                    continue
                variant = key.split("__")[1].replace("@n", "n")
                s = np.asarray(z[key], float)
                labk = key.replace("__bags", "__baglab")
                y = np.asarray(z[labk], float)
                if len(s) < 20 or len(set(y.tolist())) < 2:
                    continue
                aurcs = {}
                # optional fingerprint gate on the matching fold
                gate_mask = np.ones(len(s), bool)
                fold = None
                for fd in args.fpdirs:
                    fold = os.path.basename(fd).replace("scores_fp_b_", "")
                    if fold == tgt:
                        fz = np.load(os.path.join(fd, "ood_scores.npz"))
                        thr = np.quantile(fz["train_conf"], 0.05)
                        conf = np.asarray(fz[f"{tgt}_conf"], float)
                        if len(conf) == len(s):
                            gate_mask = conf >= thr
                        break
                for label, mask in (
                    ("all", np.ones(len(s), bool)),
                    ("fp_gated", gate_mask),
                ):
                    ss, yy = s[mask], y[mask]
                    if len(ss) < 20 or len(set(yy.tolist())) < 2:
                        continue
                    order = np.argsort(-ss)
                    ys = yy[order]
                    risks = np.cumsum(1 - ys) / np.arange(1, len(ys) + 1)
                    cov = np.arange(1, len(ys) + 1) / len(ys)
                    aurcs[label] = float(np.trapezoid(risks, cov) / max(cov[-1], 1e-9))
                if aurcs:
                    rep["aurc"][f"{name}:{tgt}:{variant}"] = aurcs
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
