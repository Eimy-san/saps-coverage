"""Canonicalise the BMT (Brown Multicellular ThinPrep) dataset locally.

Runs on the local machine (Synapse is geo-blocked from the server network).
Each BMT image is an expert-consensus FOV; src = the image stem, so every
canonical crop inherits its bag label from a 3-expert-consensus image.
Output: canon_bmt/*.png + bmt_canon.jsonl manifest rows.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from prep.canon_frames import find_isolated_nucleus_cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data_raw" / "bmt"))
    ap.add_argument("--dst", default=str(ROOT / "data_raw" / "canon_bmt"))
    ap.add_argument("--out", default=str(ROOT / "data_raw" / "bmt_canon.jsonl"))
    ap.add_argument("--cell_size", type=int, default=224)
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
        if cls4 == "NILM":
            cls4 = "NILM"
        for f in sorted(sub.glob("*.JPG")) + sorted(sub.glob("*.jpg")):
            rows.append({"path": str(f), "cls4": cls4, "src": f"bmt_{f.stem}"})
    if args.limit:
        rows = rows[: args.limit]
    print("images:", len(rows))

    out_rows = []
    nok = 0
    for i, r in enumerate(rows):
        a = np.asarray(Image.open(r["path"]).convert("RGB"))
        h, w = a.shape[:2]
        nuc = find_isolated_nucleus_cv(a)
        if nuc is None:
            cx, cy, d, ok = w / 2, h / 2, min(h, w) * 0.12, False
        else:
            cx, cy, d, ok = nuc[0], nuc[1], nuc[2], True
            nok += 1
        side = int(min(max(d * 2.0, 24), min(h, w)))
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        crop = a[y0 : y0 + side, x0 : x0 + side]
        name = f"bmt_{i:06d}.png"
        Image.fromarray(crop).resize(
            (args.cell_size, args.cell_size), Image.BILINEAR
        ).save(out_dir / name)
        out_rows.append(
            {
                "path": str(out_dir / name),
                "cls4": r["cls4"],
                "dataset": "bmt",
                "src": r["src"],
                "nuc_d": float(d),
                "ok": bool(ok),
            }
        )
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)

    with open(args.out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(
        f"done: {len(out_rows)} crops, {nok} with detected nucleus "
        f"({nok / max(len(out_rows), 1):.1%})"
    )


if __name__ == "__main__":
    main()
