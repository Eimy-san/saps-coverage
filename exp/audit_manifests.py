import json
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "/root/gyn/code")
from exp.eval_protos import bag_key, split_holdout  # exact logic used in the paper

DOMS = [
    ("herlev", "/root/gyn/manifests/herlev_canon.jsonl"),
    ("sipakmed", "/root/gyn/manifests/sipakmed_canon.jsonl"),
    ("cccid", "/root/gyn/manifests/cccid_canon_v2.jsonl"),
    ("mend_lbc", "/root/gyn/manifests/mend_canon.jsonl"),
]

out = {}
for name, path in DOMS:
    rows = [json.loads(l) for l in open(path)]
    r = {"n_cells": len(rows)}
    r["keys"] = sorted({k for row in rows[:50] for k in row})
    r["cls4_counts"] = dict(Counter(row.get("cls4") for row in rows))
    if name == "herlev":
        r["cls5_counts"] = dict(Counter(row.get("cls5") for row in rows))
    srcs = [row["src"] for row in rows]
    r["n_unique_src"] = len(set(srcs))
    r["src_examples"] = sorted(set(srcs))[:3]
    r["dup_src_rows"] = len(srcs) - len(set(srcs))
    r["dup_paths"] = len(rows) - len(set(row["path"] for row in rows))
    bags = [bag_key(name, s) for s in srcs]
    r["n_unique_bagkey"] = len(set(bags))
    r["bag_examples"] = sorted(set(bags))[:3]
    bag2cls = defaultdict(set)
    for row, b in zip(rows, bags):
        bag2cls[b].add(row.get("cls4"))
    r["n_bags"] = len(bag2cls)
    mixed = sum(1 for v in bag2cls.values() if len(v) > 1)
    r["mixed_bags"] = mixed
    r["mixed_frac"] = round(mixed / max(len(bag2cls), 1), 3)
    if name == "sipakmed":
        pref = [s.split("_")[0] for s in srcs]
        r["n_unique_cluster_prefix"] = len(set(pref))
        pb = defaultdict(set)
        for row, p in zip(rows, pref):
            pb[p].add(row.get("cls4"))
        r["cluster_prefix_mixed_frac"] = round(
            sum(1 for v in pb.values() if len(v) > 1) / len(pb), 3
        )
        r["cells_per_cluster_mean"] = round(len(rows) / max(len(set(pref)), 1), 2)
    if "ok" in r["keys"]:
        r["ok_counts"] = dict(Counter(row.get("ok") for row in rows))
    splits = {}
    for seed in (0, 1, 2):
        tr, ev = split_holdout(rows, [name], seed)
        ev_bags = set(bag_key(name, row["src"]) for row in ev)
        tr_bags = set(bag_key(name, row["src"]) for row in tr)
        ev_srcs = set(row["src"] for row in ev)
        tr_srcs = set(row["src"] for row in tr)
        ev_ab = sum(1 for row in ev if row.get("cls4") != "NILM")
        splits[f"seed{seed}"] = {
            "train_cells": len(tr),
            "eval_cells": len(ev),
            "eval_bags": len(ev_bags),
            "eval_abnormal_frac": round(ev_ab / max(len(ev), 1), 3),
            "leak_bags_shared_train_eval": len(ev_bags & tr_bags),
            "leak_src_shared": len(ev_srcs & tr_srcs),
        }
    r["splits_src_level"] = splits
    ub = sorted(set(bags))
    rng = random.Random(0)
    held_b = set(rng.sample(ub, max(1, int(round(0.3 * len(ub))))))
    tr2 = [row for row, b in zip(rows, bags) if b not in held_b]
    ev2 = [row for row, b in zip(rows, bags) if b in held_b]
    ev2_ab = sum(1 for row in ev2 if row.get("cls4") != "NILM")
    r["bagsplit_variant"] = {
        "n_bags_total": len(ub),
        "train_cells": len(tr2),
        "eval_cells": len(ev2),
        "eval_bags": len(held_b),
        "eval_abnormal_frac": round(ev2_ab / max(len(ev2), 1), 3),
    }
    ab = sum(1 for row in rows if row.get("cls4") != "NILM")
    r["abnormal_frac_cls4"] = round(ab / len(rows), 4)
    out[name] = r

json.dump(out, open("/root/gyn/runs/audit_manifests.json", "w"), indent=1)
for name, r in out.items():
    print("=" * 8, name)
    print(json.dumps(r, indent=1))
print("saved /root/gyn/runs/audit_manifests.json")
