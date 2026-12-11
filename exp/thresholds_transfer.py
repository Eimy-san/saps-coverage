"""Label-free threshold-transfer methods under controlled prevalence shift.

Question: how should a screening decision threshold be transferred to a
new laboratory when no target labels are available?  All methods set tau
from SOURCE bag scores only; the target provides unlabeled bag scores.

Methods
-------
oracle        tau = Q_{1-pi_t}(target scores)          (upper bound; uses labels)
source-locked tau = Q_{1-pi_src}(source scores)        (no adaptation)
fixed-rate    refer a fixed fraction r of fields; tau = Q_{1-r}(source)
em-shift      Saerens EM label-shift estimate of pi_t from unlabeled target
              scores -> tau = Q_{1-pi_hat}(source scores)
bbse          Black-Box Shift Estimation of pi_t via source confusion
              behaviour on a held-out source split -> same mapping
mixture       two-component unsupervised mixture fit on target scores
              (positive component anchored at source positive scores)

Controlled experiment: for each target prevalence pi in a grid, resample
target eval bags to that prevalence (10 draws), apply each method, and
report sensitivity / specificity / PPV / NPV / referral rate, plus the
target-oracle sensitivity at 95% source-calibrated specificity for
reference.  Oracle rows use target labels by construction and are
reported separately from the label-free operating points.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TRAIN_ALL = ["herlev", "cccid", "mend_lbc", "sipakmed"]


def load_scores(paths):
    per_target = defaultdict(lambda: defaultdict(list))
    for p in paths:
        d = np.load(p, allow_pickle=True)
        for target in TRAIN_ALL:
            kb, kl = f"{target}__0.5__bags", f"{target}__0.5__baglab"
            if kb in d and kl in d:
                per_target[target]["s"].append(d[kb].astype(float))
                per_target[target]["l"].append(d[kl].astype(int))
    return {
        t: (np.concatenate(v["s"]), np.concatenate(v["l"]))
        for t, v in per_target.items()
    }


def operate(scores, labels, tau):
    pred = (scores > tau).astype(int)
    pos = labels == 1
    neg = ~pos
    tp = float((pred[pos] == 1).sum())
    fn = float((pred[pos] == 0).sum())
    tn = float((pred[neg] == 0).sum())
    fp = float((pred[neg] == 1).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return {
        "sens": sens,
        "spec": spec,
        "ppv": tp / max(tp + fp, 1e-9),
        "npv": tn / max(tn + fn, 1e-9),
        "referral": float(pred.mean()),
        "n": int(len(labels)),
        "pi": float(labels.mean()),
    }


def calibrate_source(src_s, src_l):
    """Platt-calibrate source bag scores into a posterior p(y=1|s)."""
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e6)
    lr.fit(src_s.reshape(-1, 1), src_l)
    return lr


def em_label_shift(post_t, cal, q_src, pi_src, iters=300):
    """Saerens-style EM on calibrated posteriors.

    Class-conditional posterior densities are estimated from the
    calibrated SOURCE scores (histogram over [0,1], 50 bins); the target
    mixture weight is re-estimated by EM.
    """
    pos_src = cal.predict_proba(q_src["pos"].reshape(-1, 1))[:, 1]
    neg_src = cal.predict_proba(q_src["neg"].reshape(-1, 1))[:, 1]
    edges = np.linspace(0, 1, 51)
    h = lambda s: np.histogram(np.clip(s, 0, 1), bins=edges)[0] / max(len(s), 1)
    p_pos = np.clip(h(pos_src), 1e-6, None)
    p_neg = np.clip(h(neg_src), 1e-6, None)
    post_t = np.clip(post_t, 1e-6, 1 - 1e-6)
    obs = np.clip(h(post_t), 1e-12, None)
    pi = pi_src
    for _ in range(iters):
        lik = np.clip(pi * p_pos + (1 - pi) * p_neg, 1e-12, None)
        resp = pi * p_pos / lik
        pi = float(np.sum(resp * obs))
        pi = min(max(pi, 1e-3), 0.999)
    return pi


def bbse_label_shift(post_t, cal, q_src, pi_src):
    """BBSE with the hard classifier w = [p(y=1|s) > 0.5].

    Source confusion behaviour (FPR/TPR) is measured on calibrated
    source scores; the target positive rate of w then identifies the
    target prevalence through the 1-D moment equation.
    """
    pos_src = cal.predict_proba(q_src["pos"].reshape(-1, 1))[:, 1]
    neg_src = cal.predict_proba(q_src["neg"].reshape(-1, 1))[:, 1]
    tpr = float((pos_src > 0.5).mean())
    fpr = float((neg_src > 0.5).mean())
    w_t = float((post_t > 0.5).mean())
    if abs(tpr - fpr) < 1e-6:
        return pi_src
    pi_t = (w_t - fpr) / (tpr - fpr)
    return float(np.clip(pi_t, 1e-3, 0.999))


def resample_to_prevalence(scores, labels, pi, rng):
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    n_pos = max(int(round(pi * min(len(pos_idx), 40))), 1)
    n_neg = max(int(round((1 - pi) * min(len(neg_idx), 40))), 1)
    p = rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False)
    n = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
    idx = np.r_[p, n]
    return scores[idx], labels[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--scores",
        nargs="+",
        required=True,
        help="scores.npz files (bags arrays) from eval_protos",
    )
    ap.add_argument(
        "--prev_grid", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    )
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = load_scores(args.scores)
    res = {"config": vars(args), "targets": {}}

    for tgt in TRAIN_ALL:
        if tgt not in data:
            continue
        s_t, l_t = data[tgt]
        if len(set(l_t.tolist())) < 2:
            continue
        # source pool = other three domains' bag scores
        src_s = np.concatenate(
            [data[d][0] for d in TRAIN_ALL if d != tgt and d in data]
        )
        src_l = np.concatenate(
            [data[d][1] for d in TRAIN_ALL if d != tgt and d in data]
        )
        pi_src = float(src_l.mean())
        q_src = {"pos": src_s[src_l == 1], "neg": src_s[src_l == 0]}

        cal = calibrate_source(src_s, src_l)
        post_t = cal.predict_proba(s_t.reshape(-1, 1))[:, 1]
        pi_hat_em = em_label_shift(post_t, cal, q_src, pi_src)
        pi_hat_bbse = bbse_label_shift(post_t, cal, q_src, pi_src)

        row = {
            "pi_true": float(l_t.mean()),
            "pi_src": pi_src,
            "pi_hat_em": pi_hat_em,
            "pi_hat_bbse": pi_hat_bbse,
            "methods": {},
        }

        # static label-free thresholds on the full target eval set
        taus = {
            "source_locked": np.quantile(src_s, 1 - pi_src),
            "fixed_rate_0.3": np.quantile(src_s, 0.70),
            "em_shift": np.quantile(src_s, 1 - pi_hat_em),
            "bbse": np.quantile(src_s, 1 - pi_hat_bbse),
            "mixture": float(np.quantile(post_t, 1 - max(pi_hat_em, 0.05))),
        }
        for nm, tau in taus.items():
            row["methods"][nm] = operate(s_t, l_t, float(tau))
        # oracle (upper bound; uses target labels)
        tau_or = np.quantile(s_t, 1 - l_t.mean())
        row["methods"]["target_oracle"] = operate(s_t, l_t, float(tau_or))
        # target-oracle sens at source-calibrated spec95
        tau95 = np.quantile(src_s[src_l == 0], 0.05)
        row["methods"]["oracle_sens_at_spec95"] = operate(s_t, l_t, float(tau95))

        # controlled prevalence resampling
        rng = np.random.default_rng(args.seed)
        sweep = {}
        for pi in args.prev_grid:
            per_method = defaultdict(list)
            for _ in range(args.draws):
                ss, ll = resample_to_prevalence(s_t, l_t, pi, rng)
                th = {
                    "source_locked": np.quantile(src_s, 1 - pi_src),
                    "fixed_rate_0.3": np.quantile(src_s, 0.70),
                    "em_shift": np.quantile(src_s, 1 - pi_hat_em),
                    "bbse": np.quantile(src_s, 1 - pi_hat_bbse),
                }
                for nm, tau in th.items():
                    per_method[nm].append(operate(ss, ll, float(tau)))
            sweep[str(pi)] = {
                nm: {
                    k: [round(o[k], 3) for o in v]
                    for k in ("sens", "spec", "ppv", "npv", "referral")
                }
                for nm, v in per_method.items()
            }
        row["prevalence_sweep"] = sweep
        res["targets"][tgt] = row
        print(
            tgt,
            "pi_true",
            round(row["pi_true"], 3),
            "em",
            round(pi_hat_em, 3),
            "bbse",
            round(pi_hat_bbse, 3),
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
