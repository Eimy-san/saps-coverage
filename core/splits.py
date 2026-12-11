"""Canonical bag-level splitting shared by training and evaluation.

A "bag" is the natural field/case grouping of each domain (see bag_key).
Holding out bags -- not individual srcs -- guarantees that no field/case
contributes cells to both the training and the evaluation split.
"""

import random


def bag_key(domain, src):
    if domain == "cccid":
        # src = cccid_<category>_<case>_<width>: the CCCID case index
        # restarts inside every diagnostic category, so the group must
        # include the category directory number.
        return "_".join(src.split("_")[:3])
    if domain == "sipakmed":
        return src  # manifest src is the cluster/slide-level id
    if domain == "mend_lbc":
        return src.split(" (")[0]
    return src  # herlev: src is the original field id


def split_holdout_bags(rows, domains, seed=0, frac=0.3):
    """Hold out `frac` of bags per domain; return (train_rows, eval_rows)."""
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r["dataset"], []).append(r)
    held = set()
    for d in domains:
        bags = sorted(set(bag_key(d, r["src"]) for r in by_dom[d]))
        rng = random.Random(seed)
        k = max(1, int(round(frac * len(bags))))
        held |= {(d, b) for b in rng.sample(bags, k)}
    tr = [
        r for r in rows if (r["dataset"], bag_key(r["dataset"], r["src"])) not in held
    ]
    ev = [r for r in rows if (r["dataset"], bag_key(r["dataset"], r["src"])) in held]
    return tr, ev
