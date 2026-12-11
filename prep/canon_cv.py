import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def hematoxylin_od(a):
    """Ruifrok hematoxylin channel from optical density."""
    rgb = a.astype(np.float32) / 255.0 + 1e-6
    od = -np.log(rgb)
    H = np.array([0.65, 0.70, 0.29], np.float32)
    E = np.array([0.07, 0.99, 0.11], np.float32)
    M = np.stack([H, E])  # 2x3
    Minv = np.linalg.pinv(M)  # 3x2
    stains = od.reshape(-1, 3) @ Minv
    return stains[:, 0].reshape(a.shape[:2])


def find_nucleus(a):
    h = hematoxylin_od(a)
    thr = np.quantile(h, 0.7) * 0.9
    mask = (h > max(thr, 0.3)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, s, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    best = 1 + int(np.argmax(s[1:, 4]))
    area = s[best, 4]
    if area < 20:
        return None
    ys, xs = np.where(labels == best)
    cy, cx = ys.mean(), xs.mean()
    d = 2.0 * np.sqrt(area / np.pi)
    return cx, cy, d


def canonicalize(manifest, out_dir, cell_size=224, margin=2.0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(manifest)]
    out_rows = []
    info = []
    for i, r in enumerate(rows):
        a = np.asarray(Image.open(r["path"]).convert("RGB"))
        nuc = find_nucleus(a)
        h, w = a.shape[:2]
        if nuc is None:
            cx, cy, d = w / 2, h / 2, min(h, w) * 0.35
            ok = False
        else:
            cx, cy, d = nuc
            ok = True
        side = int(min(max(d * margin, 24), min(h, w)))
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        crop = a[y0 : y0 + side, x0 : x0 + side]
        crop = np.asarray(Image.fromarray(crop).resize((cell_size, cell_size)))
        rel = out_dir / f"{r['dataset']}_{i:06d}.png"
        Image.fromarray(crop).save(rel)
        nr = dict(r)
        nr["path"] = str(rel)
        out_rows.append(nr)
        info.append((r["dataset"], d, min(h, w), ok))
        if i % 500 == 0:
            print(i, len(rows), flush=True)
    with open(manifest.replace(".jsonl", "_canon.jsonl"), "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    import collections

    agg = collections.defaultdict(list)
    for ds, d, fr, ok in info:
        agg[ds].append((d, fr, ok))
    for ds, vals in agg.items():
        arr = np.array([(v[0], v[1], v[2]) for v in vals])
        print(
            ds,
            "n:",
            len(vals),
            "nuc_d med:",
            round(float(np.median(arr[:, 0])), 1),
            "frame med:",
            np.median(arr[:, 1]),
            "det rate:",
            round(float(arr[:, 2].mean()), 3),
        )
    print("wrote", len(out_rows))


if __name__ == "__main__":
    canonicalize(sys.argv[1], sys.argv[2])
