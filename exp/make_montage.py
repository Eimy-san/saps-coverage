"""Generate a domain-montage figure: canonical crops across 4 domains."""

import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np

DOMS = [
    ("herlev", "/root/gyn/manifests/herlev_canon.jsonl", "Herlev (CS)"),
    ("sipakmed", "/root/gyn/manifests/sipakmed_canon.jsonl", "SIPaKMeD (CS)"),
    ("cccid", "/root/gyn/manifests/cccid_canon.jsonl", "CCCID (LBC)"),
    ("mend_lbc", "/root/gyn/manifests/mend_canon.jsonl", "Mendeley (LBC)"),
]
rng = random.Random(7)
cells_per_dom = 6
grid = []
for name, path, label in DOMS:
    rows = [json.loads(l) for l in open(path)]
    ab = [r for r in rows if r["cls4"] != "NILM"]
    no = [r for r in rows if r["cls4"] == "NILM"]
    pick = []
    if no:
        pick += rng.sample(no, min(2, len(no)))
    pick += rng.sample(ab, min(cells_per_dom - len(pick), len(ab)))
    pick = pick[:cells_per_dom]
    imgs = [mpimg.imread(r["path"].replace("../data", "/root/gyn/data")) for r in pick]
    labs = [r["cls4"] for r in pick]
    grid.append((label, imgs, labs))

fig, axes = plt.subplots(4, cells_per_dom, figsize=(cells_per_dom * 1.45, 5.6))
for i, (label, imgs, labs) in enumerate(grid):
    for j in range(cells_per_dom):
        ax = axes[i, j]
        ax.imshow(imgs[j])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if j == 0:
            ax.set_ylabel(label, fontsize=13)
        if i == 0:
            ax.set_title(labs[j], fontsize=9.5, color="0.1")
plt.subplots_adjust(
    wspace=0.04, hspace=0.10, left=0.09, right=0.99, top=0.94, bottom=0.02
)
plt.savefig("/root/gyn/figs/fig_montage.png", dpi=300)
print("montage saved")
