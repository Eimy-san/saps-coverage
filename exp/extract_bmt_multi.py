"""Build multi-candidate BMT manifests (top-k / all valid nuclei per FOV).

Each BMT image is an expert-consensus multicellular FOV. The single-crop
pipeline keeps only the most isolated nucleus; here we collect every
detection candidate that passes the size/isolation quality gates, rank by
isolation score, and emit manifests for top-5, top-10 and all-valid
candidates per FOV. Bag label = the FOV's consensus label, so field-level
screening scores aggregate the k candidate cells of each FOV.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from prep.canon_cv import hematoxylin_od  # noqa: E402
import cv2  # noqa: E402


def candidates(a):
    hp = np.clip(hematoxylin_od(a), 0, None)
    scaled = (hp / max(hp.max(), 1e-6) * 255).astype(np.uint8)
    thr8, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (scaled > thr8).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, s, cents = cv2.connectedComponentsWithStats(mask)
    cands = []
    for i in range(1, n):
        area = s[i, 4]
        if area < 450 or area > 38000:
            continue
        d = 2.0 * np.sqrt(area / np.pi)
        if d < 24 or d > 220:
            continue
        cy, cx = cents[i]
        dists = []
        for j in range(1, n):
            if j == i or s[j, 4] < 120:
                continue
            dd = np.hypot(cents[j][1] - cx, cents[j][0] - cy)
            dj = 2.0 * np.sqrt(s[j, 4] / np.pi)
            dists.append(dd - (d + dj) / 2)
        iso = min(dists) if dists else d * 3.0
        if iso < d * 0.8:
            continue
        cands.append((iso / d, cx, cy, d))
    cands.sort(reverse=True)
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data_raw" / "bmt"))
    ap.add_argument("--dst", default=str(ROOT / "data_raw" / "canon_bmt_multi"))
    ap.add_argument("--out_prefix", default=str(ROOT / "data_raw" / "bmt_multi"))
    ap.add_argument("--cell_size", type=int, default=224)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.dst)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(args.src)

    rows = []
    for sub in sorted(src.iterdir()):
        if not sub.is_dir():
            continue
        cls4 = sub.name.upper()
        for f in sorted(sub.glob("*.JPG")) + sorted(sub.glob("*.jpg")):
            rows.append({"path": str(f), "cls4": cls4, "src": f"bmt_{f.stem}"})
    if args.limit:
        rows = rows[: args.limit]
    print("images:", len(rows), flush=True)

    manifests = {k: [] for k in ("top5", "top10", "all")}
    nok_stats = []
    for i, r in enumerate(rows):
        a = np.asarray(Image.open(r["path"]).convert("RGB"))
        h, w = a.shape[:2]
        cands = candidates(a)
        nok_stats.append(len(cands))
        for k in manifests:
            take = cands if k == "all" else cands[: int(k[3:])]
            for j, (score, cx, cy, d) in enumerate(take):
                side = int(min(max(d * args.margin, 24), min(h, w)))
                x0 = int(np.clip(cx - side / 2, 0, w - side))
                y0 = int(np.clip(cy - side / 2, 0, h - side))
                crop = a[y0 : y0 + side, x0 : x0 + side]
                name = f"bmtm_{i:06d}_{j:02d}.png"
                Image.fromarray(crop).resize(
                    (args.cell_size, args.cell_size), Image.Resampling.BILINEAR
                ).save(out_dir / name)
                manifests[k].append(
                    {
                        "path": str(out_dir / name),
                        "cls4": r["cls4"],
                        "dataset": "bmt",
                        "src": r["src"],
                        "nuc_d": float(d),
                        "cand": j,
                        "ok": True,
                    }
                )
        if (i + 1) % 100 == 0:
            print(
                i + 1,
                "mean cands",
                round(float(np.mean(nok_stats[-100:])), 2),
                flush=True,
            )

    for k, rs in manifests.items():
        p = f"{args.out_prefix}_{k}.jsonl"
        with open(p, "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
        fovs = len({r["src"] for r in rs})
        print(k, len(rs), "crops over", fovs, "FOVs ->", p)


if __name__ == "__main__":
    main()
