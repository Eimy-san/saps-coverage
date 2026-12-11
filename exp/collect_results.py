"""Collect all results into a single summary table."""

import glob
import json
import sys
from collections import defaultdict

import numpy as np

RUNS = sys.argv[1] if len(sys.argv) > 1 else "/root/gyn/runs"


def proto_summary(pattern, label):
    rows = []
    for f in sorted(glob.glob(f"{RUNS}/{pattern}/proto_eval.json")):
        r = json.load(open(f))
        seed = "0"
        for part in f.split("/"):
            if part.startswith("sd") and part[2:].isdigit():
                seed = part[2:]
        rows.append((seed, r))
    return rows


def main():
    print("== cell-level seen pairs (ensemble over anchors, best tag) ==")
    by_pair = defaultdict(list)
    for seed, r in proto_summary("sd*_our_*", "our"):
        bag = r.get("bag_level", {})
        for target, row in bag.items():
            cands = [(t, m) for t, m in row.items() if isinstance(m, dict)]
            if cands:
                best = max(cands, key=lambda kv: kv[1].get("auc", 0))
                by_pair[target].append(best[1]["auc"])
    for t, v in sorted(by_pair.items()):
        print(f"  target {t:10s} n={len(v)} auc {np.mean(v):.3f}\u00b1{np.std(v):.3f}")

    print("\n== learned head vs proto on held-out targets (cell level) ==")
    for pat, meth in [("lodo_our_*", "our"), ("lodo_erm_*", "erm")]:
        for f in sorted(glob.glob(f"{RUNS}/{pat}/results.json")):
            r = json.load(open(f))
            hold = f.split("_")[-1].split("/")[0]
            for dom, m in r["results"].items():
                print(
                    f"  {meth:4s} {hold:10s} bacc {m['bacc']:.3f} "
                    f"auc {m.get('macro_auroc', 0):.3f}"
                )


if __name__ == "__main__":
    main()
