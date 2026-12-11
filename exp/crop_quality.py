"""Crop quality audit for the canonical cell crops.

For every canonical crop we recompute the hematoxylin optical-density
segmentation used by the canonicalisation pipeline (prep.canon_cv) and
record: nucleus-mask area fraction, boundary truncation, foreground
contrast, background fraction, and a plausibility flag. Output: per-domain
and per-class summaries + per-crop records (gzipped JSON lines).
"""

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/gyn/code")
from prep.canon_cv import hematoxylin_od  # noqa: E402

import cv2  # noqa: E402

MANIFESTS = [
    ("herlev", "/root/gyn/manifests/herlev_canon.jsonl"),
    ("sipakmed", "/root/gyn/manifests/sipakmed_canon.jsonl"),
    ("cccid", "/root/gyn/manifests/cccid_canon.jsonl"),
    ("mend_lbc", "/root/gyn/manifests/mend_canon.jsonl"),
]


def quality(path):
    if not os.path.exists(path):
        alt = os.path.join("/root/gyn/code", path)
        if os.path.exists(alt):
            path = alt
    a = cv2.imread(path, cv2.IMREAD_COLOR)
    if a is None:
        return None
    a = cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
    h = hematoxylin_od(a)
    h8 = cv2.normalize(h, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, m = cv2.threshold(h8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nuc = m > 0  # OD high = nucleus
    m2 = cv2.morphologyEx(
        nuc.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(m2, 8)
    if n_lab < 2:
        return {"ok": False, "reason": "no_component"}
    areas = stats[1:, cv2.CC_STAT_AREA]
    main = 1 + int(np.argmax(areas))
    mask = lab == main
    frac = float(mask.mean())
    xs, ys, w, hh = (
        stats[main, cv2.CC_STAT_LEFT],
        stats[main, cv2.CC_STAT_TOP],
        stats[main, cv2.CC_STAT_WIDTH],
        stats[main, cv2.CC_STAT_HEIGHT],
    )
    H, W = mask.shape
    truncated = bool(xs == 0 or ys == 0 or xs + w >= W or ys + hh >= H)
    d_eq = float(2.0 * np.sqrt(mask.sum() / np.pi))
    fg = float(a[mask].mean()) if mask.any() else np.nan
    ring = ~cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=1)
    bg = float(a[ring].mean()) if ring.any() else np.nan
    contrast = float(fg - bg) if np.isfinite(fg) and np.isfinite(bg) else np.nan
    bgfrac = float((a.mean(axis=2) > 220).mean())
    ok = bool(5 <= d_eq <= 160 and frac >= 0.02)
    return {
        "ok": ok,
        "nuc_frac": round(frac, 4),
        "truncated": truncated,
        "contrast": round(contrast, 2) if np.isfinite(contrast) else None,
        "bg_frac": round(bgfrac, 4),
        "d_eq": round(d_eq, 1),
    }


def main():
    out_rows = open("/root/gyn/runs/crop_quality.jsonl", "w")
    agg = defaultdict(list)
    for dom, mpath in MANIFESTS:
        rows = [json.loads(l) for l in open(mpath)]
        for r in rows:
            q = quality(r["path"])
            rec = {"dom": dom, "cls": r.get("cls4"), "src": r["src"]}
            if q is None:
                rec.update({"ok": False, "reason": "unreadable"})
            else:
                rec.update(q)
            out_rows.write(json.dumps(rec) + "\n")
            agg[(dom, rec.get("cls"))].append(rec)
    out_rows.close()

    summary = {}
    for (dom, cls), rs in sorted(agg.items()):
        n = len(rs)
        oks = [r for r in rs if r.get("ok")]
        summary[f"{dom}/{cls}"] = {
            "n": n,
            "success_rate": round(len(oks) / n, 4),
            "nuc_frac_mean": round(float(np.mean([r["nuc_frac"] for r in oks])), 4)
            if oks
            else None,
            "truncated_rate": round(sum(1 for r in oks if r.get("truncated")) / n, 4),
            "contrast_mean": round(
                float(
                    np.mean(
                        [r["contrast"] for r in oks if r.get("contrast") is not None]
                    )
                ),
                2,
            )
            if oks
            else None,
            "bg_frac_mean": round(float(np.mean([r["bg_frac"] for r in oks])), 4)
            if oks
            else None,
        }
    json.dump(summary, open("/root/gyn/runs/crop_quality_summary.json", "w"), indent=1)
    for k, v in summary.items():
        print(k, json.dumps(v))
    print("saved crop_quality.jsonl + crop_quality_summary.json")


if __name__ == "__main__":
    main()
