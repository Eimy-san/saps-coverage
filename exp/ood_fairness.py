"""Fair batch-level comparison of OOD detectors at matched operating points.

All detectors are scored on the SAME eval-half cells of every LODO fold.
For each detector we form an alarm score (higher = more OOD-like),
aggregate cells into batches of size n drawn from (i) the three training
domains (source) and (ii) the unseen target, set each detector's
threshold as the (1-alpha) quantile of its SOURCE batch-alarm statistic
at the same n (alpha = 0.05), and report the target batch-alarm
probability.  Every detector therefore shares the same batch size and
the same source false-alarm rate, and differences in target alarm
probability are attributable to the detectors, not the operating point.

Style/task complementarity: the fingerprint (style-based) alarm score is
combined with each task-based alarm score by averaging per-cell
source-standardised ranks; combination weights are chosen on the four
internal folds (grid over w_style in {0.25,0.5,0.75}) and applied
without modification to the locked BMT evaluation.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FOLDS = ["herlev", "cccid", "mend_lbc", "sipakmed"]
METHODS = {
    "msp": ("msp_in", "msp_un", -1.0),
    "energy": ("energy_in", "energy_un", -1.0),
    "mahalanobis": ("maha_in", "maha_un", +1.0),
    "knn10": ("knn_in", "knn_un", +1.0),
    "fingerprint": ("fp_in", "fp_un", -1.0),  # score = -confidence
}


def alarm_scores(npz):
    out = {}
    for nm, (kin, kun, sgn) in METHODS.items():
        if kin in npz and kun in npz:
            out[nm] = (
                sgn * npz[kin].astype(float),
                sgn * npz[kun].astype(float),
            )
    return out


def batch_alarm_prob(scores, n, tau, draws=400, rng=None):
    """P(batch of n cells alarms) = P(max score in batch > tau)."""
    if len(scores) < n or n == 0:
        return None
    rng = rng or np.random.default_rng(0)
    hits = 0
    for _ in range(draws):
        idx = rng.choice(len(scores), size=n, replace=False)
        hits += int(scores[idx].max() > tau)
    return hits / draws


def source_tau(src_scores, n, alpha, draws=400, rng=None):
    """Threshold = (1-alpha) quantile of the source batch-max statistic."""
    rng = rng or np.random.default_rng(0)
    stats = []
    for _ in range(draws):
        idx = rng.choice(len(src_scores), size=n, replace=False)
        stats.append(src_scores[idx].max())
    return float(np.quantile(stats, 1 - alpha))


def rank01(x):
    from scipy.stats import rankdata

    return rankdata(x) / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--internal",
        nargs="+",
        required=True,
        help="raw_scores.npz for the four LODO folds",
    )
    ap.add_argument(
        "--bmt", nargs="*", default=[], help="raw_scores.npz for locked BMT evaluations"
    )
    ap.add_argument("--batch_sizes", nargs="+", type=int, default=[5, 10, 25, 50])
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res = {"config": vars(args), "internal": {}, "bmt": {}, "combo": {}}
    rng = np.random.default_rng(0)

    # ---- internal folds ----
    fold_rows = {}
    for p in args.internal:
        fold = Path(p).parent.name.replace("fpbaseb_", "")
        npz = np.load(p, allow_pickle=True)
        sc = alarm_scores(npz)
        row = {}
        for nm, (s_in, s_un) in sc.items():
            row[nm] = {}
            for n in args.batch_sizes:
                tau = source_tau(s_in, n, args.alpha, rng=rng)
                row[nm][str(n)] = {
                    "target_alarm": batch_alarm_prob(s_un, n, tau, rng=rng),
                    "source_alarm": batch_alarm_prob(s_in, n, tau, rng=rng),
                    "tau": tau,
                }
        fold_rows[fold] = row
        print(
            "fold",
            fold,
            json.dumps(
                {
                    nm: {
                        n: round(v[n]["target_alarm"], 3)
                        if v[n]["target_alarm"] is not None
                        else None
                        for n in v
                    }
                    for nm, v in row.items()
                }
            ),
            flush=True,
        )
    res["internal"] = fold_rows

    # mean over folds (per detector)
    mean_internal = {}
    for nm in METHODS:
        mean_internal[nm] = {}
        for n in args.batch_sizes:
            vals = [
                fold_rows[f][nm][str(n)]["target_alarm"]
                for f in fold_rows
                if fold_rows[f][nm][str(n)]["target_alarm"] is not None
            ]
            mean_internal[nm][str(n)] = round(float(np.mean(vals)), 3) if vals else None
    res["internal_mean"] = mean_internal

    # ---- complementarity on internal folds: rank-combine fingerprint
    # with each task detector; pick the best w_style per fold pair ----
    combo_internal = defaultdict(dict)
    for p in args.internal:
        fold = Path(p).parent.name.replace("fpbaseb_", "")
        npz = np.load(p, allow_pickle=True)
        sc = alarm_scores(npz)
        if "fingerprint" not in sc:
            continue
        fp_in, fp_un = sc["fingerprint"]
        for task in ("msp", "energy", "mahalanobis", "knn10"):
            if task not in sc:
                continue
            tk_in, tk_un = sc[task]
            best = None
            for w_style in (0.25, 0.5, 0.75):
                c_in = w_style * rank01(fp_in) + (1 - w_style) * rank01(tk_in)
                c_un = w_style * rank01(fp_un) + (1 - w_style) * rank01(tk_un)
                vals = []
                for n in args.batch_sizes:
                    tau = source_tau(c_in, n, args.alpha, rng=rng)
                    a = batch_alarm_prob(c_un, n, tau, rng=rng)
                    if a is not None:
                        vals.append(a)
                score = float(np.mean(vals)) if vals else 0.0
                if best is None or score > best[0]:
                    best = (score, w_style)
            combo_internal[task][fold] = best[1]
    res["combo"] = {
        "best_w_style": {k: dict(v) for k, v in combo_internal.items()},
        "note": "chosen per fold on internal data; applied unchanged to BMT",
    }

    # ---- locked BMT evaluation ----
    for p in args.bmt:
        tag = Path(p).parent.name
        npz = np.load(p, allow_pickle=True)
        sc = alarm_scores(npz)
        row = {}
        for nm, (s_in, s_un) in sc.items():
            row[nm] = {}
            for n in args.batch_sizes:
                tau = source_tau(s_in, n, args.alpha, rng=rng)
                row[nm][str(n)] = {
                    "target_alarm": batch_alarm_prob(s_un, n, tau, rng=rng),
                    "source_alarm": batch_alarm_prob(s_in, n, tau, rng=rng),
                }
        # combos with the internally chosen weights (mean over folds)
        for task in ("msp", "energy", "mahalanobis", "knn10"):
            if task in sc and "fingerprint" in sc:
                ws = list(combo_internal.get(task, {}).values())
                w_style = float(np.mean(ws)) if ws else 0.5
                fp_in, fp_un = sc["fingerprint"]
                tk_in, tk_un = sc[task]
                c_in = w_style * rank01(fp_in) + (1 - w_style) * rank01(tk_in)
                c_un = w_style * rank01(fp_un) + (1 - w_style) * rank01(tk_un)
                row[f"fp+{task}"] = {}
                for n in args.batch_sizes:
                    tau = source_tau(c_in, n, args.alpha, rng=rng)
                    row[f"fp+{task}"][str(n)] = {
                        "target_alarm": batch_alarm_prob(c_un, n, tau, rng=rng),
                        "source_alarm": batch_alarm_prob(c_in, n, tau, rng=rng),
                        "w_style": w_style,
                    }
        res["bmt"][tag] = row
        print(
            "BMT",
            tag,
            json.dumps(
                {
                    nm: {
                        n: (
                            round(v[n]["target_alarm"], 3)
                            if v[n]["target_alarm"] is not None
                            else None
                        )
                        for n in v
                    }
                    for nm, v in row.items()
                }
            ),
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
