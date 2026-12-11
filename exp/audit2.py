import json
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "/root/gyn/code")

DOMS = [
    ("herlev", "/root/gyn/manifests/herlev_canon.jsonl"),
    ("sipakmed", "/root/gyn/manifests/sipakmed_canon.jsonl"),
    ("cccid", "/root/gyn/manifests/cccid_canon.jsonl"),
    ("mend_lbc", "/root/gyn/manifests/mend_canon.jsonl"),
]


def bag_key(domain, src):
    if domain == "cccid":
        return "_".join(src.split("_")[:2])
    if domain == "sipakmed":
        return src
    if domain == "mend_lbc":
        return src.split(" (")[0]
    return src


out = {}
for name, path in DOMS:
    rows = [json.loads(l) for l in open(path)]
    r = {}
    bags = [bag_key(name, row["src"]) for row in rows]
    bag2rows = defaultdict(list)
    for row, b in zip(rows, bags):
        bag2rows[b].append(row)
    any_ab = {b: any(row["cls4"] != "NILM" for row in rs) for b, rs in bag2rows.items()}
    r["n_bags"] = len(bag2rows)
    r["bag_abnormal_frac"] = round(sum(any_ab.values()) / len(any_ab), 4)
    r["cells_per_bag"] = round(len(rows) / len(bag2rows), 2)
    r["bag_size_hist"] = dict(Counter(len(rs) for rs in bag2rows.values()))
    if name == "sipakmed":
        # correct grouping: (class folder is lost in canon src) -> check collisions
        stems = Counter(row["src"] for row in rows)
        # how many srcs would collide if a second dataset row set existed?
        # ground truth from RAW manifest which has the full path incl. class folder
        raw = [json.loads(l) for l in open("/root/gyn/manifests/sipakmed.jsonl")]
        cls_of = {}
        for row in raw:
            import os

            parts = row["path"].split("/")
            c5 = [p for p in parts if p.startswith("im_")]
            cls_of[row["path"]] = c5[0] if c5 else "?"
        # canon path -> raw path mapping is positional; rebuild via order
        raw_sorted = raw
        canon_sorted = rows
        pair_cls = {}
        # map canon row i -> raw row i (both 4049, written in same order)
        cbag = defaultdict(set)
        for row, rrow in zip(canon_sorted, raw_sorted):
            c = cls_of.get(rrow["path"], "?")
            prefix = row["src"].split("_")[0]
            cbag[(c, prefix)].add(row["cls4"])
            pair_cls[row["src"]] = pair_cls.get(row["src"], set()) | {c}
        r["n_correct_bags_class_prefix"] = len(cbag)
        r["correct_mixed_frac"] = round(
            sum(1 for v in cbag.values() if len(v) > 1) / len(cbag), 4
        )
        cany = {b: any(x != "NILM" for x in v) for b, v in cbag.items()}
        r["correct_bag_abnormal_frac"] = round(sum(cany.values()) / len(cany), 4)
        multi = {k: v for k, v in pair_cls.items() if len(v) > 1}
        r["srcs_colliding_across_classes"] = len(multi)
        # bag-level split on correct grouping
        ub = sorted(cbag)
        rng = random.Random(0)
        held = set(rng.sample(ub, max(1, int(round(0.3 * len(ub))))))
        r["correct_bagsplit_eval_bags"] = len(held)
    if name == "herlev":
        # field-level split eval counts
        ub = sorted(bag2rows)
        rng = random.Random(0)
        held = set(rng.sample(ub, max(1, int(round(0.3 * len(ub))))))
        ev_cells = sum(len(bag2rows[b]) for b in held)
        r["bagsplit_eval_bags"] = len(held)
        r["bagsplit_eval_cells"] = ev_cells
    out[name] = r

json.dump(out, open("/root/gyn/runs/audit2.json", "w"), indent=1)
for name, r in out.items():
    print("=" * 8, name)
    print(json.dumps(r, indent=1))
print("saved audit2.json")
