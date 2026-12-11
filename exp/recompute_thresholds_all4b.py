"""Recompute thresholds_all4b.json under the corrected (v2) CCCID manifest.

Protocols per target t (field-level scores from eval_all4b_*_s{seed}/scores.npz):
  oracle           : (1 - pi_t) quantile of the target's own eval field scores
  source_locked    : pooled field scores of the other three targets at the
                     pooled source prevalence
  fingerprint_matched: nearest source by standardised Euclidean distance on
                     diagonal eval-batch statistics; threshold from that
                     source's eval field scores at its own prevalence;
                     unroutable if matched prevalence outside [0.05, 0.95]
Also reports field AUROC per target (three-seed mean/sd) for the main table.
"""

import argparse
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

DOMS = ["herlev", "cccid", "mend_lbc", "sipakmed"]


def load_scores(runs, meth, seed):
    f = os.path.join(runs, f"eval_all4b_{meth}_s{seed}", "scores.npz")
    z = np.load(f, allow_pickle=True)
    out = {}
    for t in DOMS:
        k = f"{t}__0.5__bags"
        kl = f"{t}__0.5__baglab"
        if k in z.files:
            out[t] = (z[k].astype(float), z[kl].astype(int))
    return out


def metrics(scores, labels, tau):
    pred = (scores >= tau).astype(int)
    pos = labels == 1
    neg = ~pos
    sens = float(pred[pos].mean()) if pos.any() else float("nan")
    spec = float(1 - pred[neg].mean()) if neg.any() else float("nan")
    ppv = float(pred[labels == 1].mean()) if pred.sum() else float("nan")
    npv = float((1 - pred)[labels == 0].mean()) if (labels == 0).sum() else float("nan")
    ref = float(pred.mean())
    bacc = 0.5 * (sens + spec)
    return dict(
        sens=round(sens, 3),
        spec=round(spec, 3),
        ppv=round(ppv, 3),
        npv=round(npv, 3),
        referral=round(ref, 3),
        bacc=round(bacc, 3),
        n_fields=int(len(labels)),
        n_pos=int(labels.sum()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="../results_runs")
    ap.add_argument("--out", default="../results_runs/thresholds_all4b.json")
    ap.add_argument("--meth", default="our")
    args = ap.parse_args()

    per_seed = []
    for seed in (0, 1, 2):
        sc = load_scores(args.runs, args.meth, seed)
        if len(sc) < 4:
            print(f"seed {seed}: only {list(sc)} present, skipping")
            continue
        per_seed.append(sc)

    protocols = {"oracle": {}, "source_locked": {}, "fingerprint_matched": {}}
    aurocs = {}
    style_dist = {}
    for t in DOMS:
        # AUROC per seed
        vals = []
        for sc in per_seed:
            if t in sc:
                s, l = sc[t]
                if len(set(l.tolist())) > 1:
                    vals.append(roc_auc_score(l, s))
        if vals:
            aurocs[t] = dict(
                mean=round(float(np.mean(vals)), 4),
                sd=round(float(np.std(vals)), 4),
                n_seeds=len(vals),
            )

        # oracle + source-locked from seed-0 (protocol detail of the paper)
        sc = per_seed[0]
        s_t, l_t = sc[t]
        pi_t = float(l_t.mean())
        tau_or = float(np.quantile(s_t, 1 - pi_t))
        protocols["oracle"][t] = metrics(s_t, l_t, tau_or)

        others = [d for d in DOMS if d != t and d in sc]
        s_pool = np.concatenate([sc[d][0] for d in others])
        l_pool = np.concatenate([sc[d][1] for d in others])
        pi_pool = float(l_pool.mean())
        tau_sl = float(np.quantile(s_pool, 1 - pi_pool))
        protocols["source_locked"][t] = metrics(s_t, l_t, tau_sl)
        protocols["source_locked"][t]["pool_prev"] = round(pi_pool, 3)

        # fingerprint-matched: standardised Euclidean on diagonal eval stats
        mu = {d: float(np.mean(sc[d][0])) for d in sc}
        sd = {d: float(np.std(sc[d][0])) for d in sc}
        # nearest source among the other three by |z-scored mean difference|
        cand = []
        for d in others:
            dist = abs(mu[t] - mu[d]) / (sd[d] + 1e-8)
            cand.append((dist, d))
        cand.sort()
        dist, match = cand[0]
        pi_a = float(sc[match][1].mean())
        style_dist[f"{t}->{match}"] = round(dist, 3)
        if 0.05 <= pi_a <= 0.95:
            tau_fm = float(np.quantile(sc[match][0], 1 - pi_a))
            protocols["fingerprint_matched"][t] = metrics(s_t, l_t, tau_fm)
            protocols["fingerprint_matched"][t]["matched"] = match
            protocols["fingerprint_matched"][t]["matched_prev"] = round(pi_a, 3)
        else:
            protocols["fingerprint_matched"][t] = dict(
                routed=False, matched=match, matched_prev=round(pi_a, 3)
            )

    out = dict(
        n_files=4,
        protocols=protocols,
        field_auroc=aurocs,
        style_dist=style_dist,
        meth=args.meth,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1)[:2000])


if __name__ == "__main__":
    main()
