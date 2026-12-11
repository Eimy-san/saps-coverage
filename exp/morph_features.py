import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def hematoxylin_od(a):
    rgb = a.astype(np.float32) / 255.0 + 1e-6
    od = -np.log(rgb)
    H = np.array([0.65, 0.70, 0.29], np.float32)
    E = np.array([0.07, 0.99, 0.11], np.float32)
    M = np.stack([H, E])
    Minv = np.linalg.pinv(M)
    st = od.reshape(-1, 3) @ Minv
    return st[:, 0].reshape(a.shape[:2]), st[:, 1].reshape(a.shape[:2])


def cell_features(a):
    """Style-robust morphometric features from a canonical cell crop."""
    f = {}
    h_, w_ = a.shape[:2]
    hch, ech = hematoxylin_od(a)
    # nucleus mask via Otsu on hematoxylin channel
    hn = np.clip(hch, 0, None)
    thr, _ = cv2.threshold(
        (hn / max(hn.max(), 1e-6) * 255).astype(np.uint8),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    mask = (hn / max(hn.max(), 1e-6) * 255 > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        best = 1 + int(np.argmax(stats[1:, 4]))
        mask = (lab == best).astype(np.uint8)
        area = stats[best, 4]
        cx, cy = cents[best]
    else:
        area = int(mask.sum())
        cx, cy = w_ / 2, h_ / 2
    area = max(area, 1)
    ys, xs = np.where(mask > 0)
    d_equiv = 2.0 * np.sqrt(area / np.pi)

    # size & shape
    f["nuc_area_frac"] = area / (h_ * w_)
    f["nuc_equiv_d_frac"] = d_equiv / max(h_, w_)
    f["nuc_perim_frac"] = (
        stats[best, 4]
        and float(
            cv2.arcLength(np.column_stack([xs, xs * 0 + ys]).astype(np.int32), True)
            / max(h_, w_)
        )
        if n > 1
        else 0.0
    )
    if len(ys) > 10:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            peri = cv2.arcLength(cnt, True)
            f["solidity"] = float(area / max(cv2.contourArea(cnt), 1))
            f["compactness"] = float(4 * np.pi * area / max(peri * peri, 1))
            hull_area = cv2.contourArea(cv2.convexHull(cnt))
            f["extent"] = float(area / max(hull_area, 1))
        if len(ys) >= 5:
            (_, _), (ma, MA), _ang = cv2.fitEllipse(
                np.column_stack([xs, ys]).astype(np.int32)
            )
            f["elongation"] = float(max(ma, MA) / max(min(ma, MA), 1))
        else:
            f["elongation"] = 1.0
    else:
        f["solidity"] = f["compactness"] = f["extent"] = f["elongation"] = 0.0
    f["centroid_offset"] = float(np.hypot(cx - w_ / 2, cy - h_ / 2) / (max(h_, w_) / 2))

    # chromatin texture (within nucleus), intensity-normalized
    od_n = hn[mask > 0]
    if od_n.size > 10:
        odz = (od_n - od_n.mean()) / (od_n.std() + 1e-6)
        f["chrom_mean_sd"] = float(od_n.std())
        hist, _ = np.histogram(odz, bins=16, range=(-3, 3), density=True)
        f["chrom_entropy"] = float(
            -(hist[hist > 0] * np.log(hist[hist > 0] + 1e-9)).sum()
        )
        f["chrom_skew"] = float(((odz**3).mean()))
        f["chrom_p90_p10"] = float(np.percentile(od_n, 90) - np.percentile(od_n, 10))
    else:
        f["chrom_mean_sd"] = f["chrom_entropy"] = f["chrom_skew"] = 0.0
        f["chrom_p90_p10"] = 0.0

    # cytoplasm / background contrast (eosin vs nucleus)
    outer = 1 - mask
    if outer.sum() > 10 and od_n.size > 10:
        od_o = hn[outer > 0]
        f["nc_contrast"] = float(od_n.mean() - np.percentile(od_o, 50))
        f["bg_frac_dark"] = float((hn[outer > 0] > 0.5).mean())
    else:
        f["nc_contrast"] = f["bg_frac_dark"] = 0.0

    # eosin texture
    eo = np.clip(ech, 0, None)[mask > 0]
    f["eo_mean"] = float(eo.mean()) if eo.size > 10 else 0.0
    f["eo_sd"] = float(eo.std()) if eo.size > 10 else 0.0
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for m in args.manifests:
        rows += [json.loads(l) for l in open(m)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feats, labels, doms, srcs = [], [], [], []
    for i, r in enumerate(rows):
        a = np.asarray(Image.open(r["path"]).convert("RGB"))
        feats.append(cell_features(a))
        labels.append(r["cls4"])
        doms.append(r["dataset"])
        srcs.append(r["src"])
        if (i + 1) % 1000 == 0:
            print(i + 1, flush=True)
    keys = sorted(feats[0].keys())
    X = np.array([[f_[k] for k in keys] for f_ in feats], dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    np.savez(
        out / "morph.npz",
        X=X,
        keys=np.array(keys),
        labels=np.array(labels),
        doms=np.array(doms),
        srcs=np.array(srcs, dtype=object),
        allow_pickle=True,
    )
    print("saved", X.shape)


if __name__ == "__main__":
    main()
