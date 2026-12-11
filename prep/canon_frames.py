import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def find_isolated_nucleus_cellpose(a, model, diameter=None):
    try:
        masks, _, _ = model.eval(a, diameter=diameter, flow_threshold=0.6)
    except TypeError:
        masks, _, _ = model.eval(a)
    ids = np.unique(masks)
    ids = ids[ids != 0]
    if len(ids) == 0:
        return None
    best = None
    best_score = -1.0
    for i in ids[:400]:
        ys, xs = np.where(masks == i)
        if len(ys) < 40:
            continue
        cy, cx = ys.mean(), xs.mean()
        d = 2.0 * np.sqrt(len(ys) / np.pi)
        if d < 12 or d > 220:
            continue
        # isolation: distance to nearest other component centroid
        dists = []
        for j in ids[:400]:
            if j == i:
                continue
            ys2, xs2 = np.where(masks == j)
            if len(ys2) < 40:
                continue
            dd = np.hypot(ys2.mean() - cy, xs2.mean() - cx)
            dists.append(dd - (d + 2.0 * np.sqrt(len(ys2) / np.pi)) / 2)
        iso = min(dists) if dists else d * 3
        score = iso / d
        if score > best_score:
            best_score = score
            best = (cx, cy, d, iso)
    if best is None or best[3] < best[2] * 0.8:
        return best if best is not None else None
    return best[:3]


def find_isolated_nucleus_cv(a):
    from prep.canon_cv import hematoxylin_od

    h = hematoxylin_od(a)
    hp = np.clip(h, 0, None)
    thr8, _ = cv2.threshold(
        (hp / max(hp.max(), 1e-6) * 255).astype(np.uint8), 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (hp / max(hp.max(), 1e-6) * 255 > thr8).astype(np.uint8)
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
        iso = min(dists) if dists else d * 3
        cands.append((iso / d, cx, cy, d, iso))
    if not cands:
        return None
    cands.sort(reverse=True)
    _, cx, cy, d, iso = cands[0]
    if iso < d * 0.8:
        return None
    return cx, cy, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--cell_size", type=int, default=224)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--engine", default="cv2", choices=["cv2", "cellpose"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src)
    out_dir = Path(args.dst)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = None
    if args.engine == "cellpose":
        from cellpose import models

        try:
            model = models.CellposeModel(gpu=True)
        except Exception as e:
            print("cellpose init failed:", e)
            model = None

    cls_map = {
        "negative": "NILM",
        "low": "LSIL",
        "high": "HSIL",
        "squamous cell": "SCC",
    }
    rows = []
    for sub in sorted(src.iterdir()):
        if not sub.is_dir():
            continue
        low = sub.name.lower()
        cls4 = None
        for k, v in cls_map.items():
            if k in low:
                cls4 = v
                break
        if cls4 is None:
            continue
        for f in sorted(sub.glob("*.jpg")):
            rows.append({"path": str(f), "cls4": cls4, "src": f"{sub.name}/{f.stem}"})
    if args.limit:
        rows = rows[: args.limit]
    print("frames:", len(rows))

    out_rows = []
    info = []
    for i, r in enumerate(rows):
        a = np.asarray(Image.open(r["path"]).convert("RGB"))
        h, w = a.shape[:2]
        nuc = None
        if model is not None:
            nuc = find_isolated_nucleus_cellpose(a, model)
        if nuc is None:
            nuc = find_isolated_nucleus_cv(a)
        if nuc is None:
            cx, cy, d, ok = w / 2, h / 2, min(h, w) * 0.12, False
        else:
            cx, cy, d, ok = nuc[0], nuc[1], nuc[2], True
        side = int(min(max(d * args.margin, 24), min(h, w)))
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        crop = a[y0 : y0 + side, x0 : x0 + side]
        name = f"{args.dataset}_{i:06d}.png"
        Image.fromarray(crop).resize(
            (args.cell_size, args.cell_size), Image.BILINEAR
        ).save(out_dir / name)
        out_rows.append(
            {
                "path": str(out_dir / name),
                "cls4": r["cls4"],
                "dataset": args.dataset,
                "src": r["src"],
                "nuc_d": float(d),
                "ok": bool(ok),
            }
        )
        info.append({"src": r["src"], "nuc_d": float(d), "ok": bool(ok)})
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)

    with open(args.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    okr = [x for x in info if x["ok"]]
    ds = [x["nuc_d"] for x in okr]
    print(
        "done",
        len(out_rows),
        "det",
        len(okr),
        "nuc_d median",
        float(np.median(ds)) if ds else None,
    )


if __name__ == "__main__":
    main()
