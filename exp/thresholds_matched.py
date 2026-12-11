"""Fingerprint-matched threshold protocol (third protocol of the paper).

For each evaluation target t: match t's diagnostic style vector (diagonal
statistics of z on its unlabelled eval batch) to the nearest source domain
by standardised Euclidean distance; set the screening threshold at the
(1 - pi_a)-quantile of the matched source's evaluation bag scores, where
pi_a is that source's bag prevalence. Reports sens/spec/PPV/NPV/bacc per
target, plus the style-distance table. Degenerate matched prevalences
(pi >= 0.95) are reported as unroutable rather than silently applied.
"""

import argparse
import collections
import json
import os
import sys

import numpy as np
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.splits import bag_key  # noqa: E402

DOMS = ["herlev", "cccid", "mend_lbc", "sipakmed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--lam", default="0.5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    z = np.load(args.scores, allow_pickle=True)
    d = np.load(args.dump, allow_pickle=True)
    ztr, dtr = d["ztr"], d["dtr"]
    lam = args.lam

    style = {}
    for dm in DOMS:
        m = dtr == dm
        if m.sum():
            style[dm] = (ztr[m].mean(0), ztr[m].std(0))

    def sd_pair(a, b):
        ma, sa = style[a]
        mb, sb = style[b]
        return float(np.linalg.norm((ma - mb) / (0.5 * (sa + sb) + 1e-6)))

    # target bag score/label arrays (ensemble over anchors)
    bags = {
        t: (z[f"{t}__{lam}__bags"], z[f"{t}__{lam}__baglab"])
        for t in DOMS
        if f"{t}__{lam}__bags" in z.files
    }
    # fallback: build any missing source's bag scores from the dump cells is
    # not possible (dump stores features, not per-anchor scores); cccid's bag
    # prevalence is taken from its eval bag labels instead
    m = d["dev"] == "cccid"
    groups = collections.defaultdict(list)
    for i, s in enumerate(d["src_ev"][m]):
        groups[bag_key("cccid", s)].append(i)
    pi_cccid = float(
        np.array([int((d["yev"][m][ix] > 0).any()) for ix in groups.values()]).mean()
    )

    res = {"targets": {}, "style_distances": {}, "notes": []}
    for t in DOMS:
        res["style_distances"][t] = {a: round(sd_pair(t, a), 2) for a in DOMS if a != t}
    for t in DOMS:
        if t not in bags:
            res["targets"][t] = None
            res["notes"].append(f"{t}: bag metrics undefined (degenerate bags)")
            continue
        sb, lb = bags[t]
        if len(np.unique(lb)) < 2:
            res["targets"][t] = None
            res["notes"].append(f"{t}: single-class bags")
            continue
        dists = sorted((sd_pair(t, a), a) for a in DOMS if a != t)
        match = dists[0][1]
        if match in bags:
            pi_match = float(bags[match][1].mean())
            pool = bags[match][0]
        else:
            pi_match = pi_cccid
            pool = None
        entry = {
            "matched": match,
            "style_dist": round(dists[0][0], 2),
            "matched_prevalence": round(pi_match, 3),
        }
        if pool is None or pi_match >= 0.95 or pi_match <= 0.05:
            entry["routable"] = False
            res["notes"].append(
                f"{t}: matched to {match} with degenerate prevalence "
                f"{pi_match:.3f}; protocol routes to manual threshold review"
            )
        else:
            tau = np.quantile(pool, 1 - pi_match)
            pred = (sb > tau).astype(int)
            entry.update(
                {
                    "routable": True,
                    "sens": round(float((sb[lb == 1] > tau).mean()), 3),
                    "spec": round(float((sb[lb == 0] <= tau).mean()), 3),
                    "ppv": round(float(pred[lb == 1].mean()), 3),
                    "npv": round(float(1 - pred[lb == 0].mean()), 3),
                    "referral": round(float(pred.mean()), 3),
                    "bacc": round(float(balanced_accuracy_score(lb, pred)), 3),
                }
            )
        res["targets"][t] = entry

    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print("saved", args.out)
    print(json.dumps(res["targets"], indent=1))


if __name__ == "__main__":
    main()
