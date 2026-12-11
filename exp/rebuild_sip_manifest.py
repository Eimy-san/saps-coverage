"""Rebuild sipakmed_canon.jsonl with slide-level src ids.

The old canon manifest used src = '<cluster>_<cell>' WITHOUT the class
folder, so identical stems from different SIPaKMeD class folders collided
(1,089 of 1,860 src ids span >=2 classes) and the 30% holdout grouped cells
from different cluster images into the same 'bag'. The corrected src id is
'sipakmed_<ClassFolder>_<clusterPrefix>', which restores the true 966
cluster-image grouping reported by the SIPaKMeD publication.
Row order (canon png <-> raw bmp) is preserved, so crops are unchanged.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

RAW = Path("/root/gyn/manifests/sipakmed.jsonl")
CANON = Path("/root/gyn/manifests/sipakmed_canon.jsonl")
BACKUP = Path("/root/gyn/manifests/sipakmed_canon_oldsrc.jsonl")

raw = [json.loads(l) for l in open(RAW)]
canon = [json.loads(l) for l in open(CANON)]
assert len(raw) == len(canon), (len(raw), len(canon))


def class_of(path):
    for part in path.split("/"):
        if part.startswith("im_"):
            return part[3:]
    return "?"


new_rows = []
for crow, rrow in zip(canon, raw):
    c5 = class_of(rrow["path"])
    prefix = crow["src"].split("_")[0]
    nr = dict(crow)
    nr["src"] = f"sipakmed_{c5}_{prefix}"
    nr["cls5"] = c5
    nr["prep"] = "pap"
    nr["lab"] = "ioannina"
    nr["gran"] = "cell"
    new_rows.append(nr)

BACKUP.write_text("".join(json.dumps(r) + "\n" for r in canon))
with open(CANON, "w") as f:
    for r in new_rows:
        f.write(json.dumps(r) + "\n")

bags = defaultdict(list)
for r in new_rows:
    bags[r["src"]].append(r["cls4"])
print("rows:", len(new_rows))
print("unique src (bags):", len(bags))
print("mixed bags:", sum(1 for v in bags.values() if len(set(v)) > 1))
print(
    "any-abnormal bags:",
    round(sum(1 for v in bags.values() if any(x != "NILM" for x in v)) / len(bags), 4),
)
print("cls5 counts:", dict(Counter(r["cls5"] for r in new_rows)))
