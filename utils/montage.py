import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def montage(
    manifest, out_path, per_class=6, size=128, classes=("NILM", "LSIL", "HSIL", "SCC")
):
    rows = [json.loads(l) for l in open(manifest)]
    by_cls = {c: [r for r in rows if r["cls4"] == c] for c in classes}
    n_cls = len(classes)
    canvas = Image.new("RGB", (per_class * size, n_cls * size), "white")
    draw = ImageDraw.Draw(canvas)
    for ri, c in enumerate(classes):
        rs = by_cls[c]
        if not rs:
            continue
        idx = np.linspace(0, len(rs) - 1, per_class).astype(int)
        for ci, k in enumerate(idx):
            img = Image.open(rs[k]["path"]).convert("RGB")
            img = img.resize((size, size))
            canvas.paste(img, (ci * size, ri * size))
        draw.text((4, ri * size + 4), c, fill="red")
    canvas.save(out_path)
    print("saved", out_path)


if __name__ == "__main__":
    montage(
        sys.argv[1], sys.argv[2], per_class=int(sys.argv[3]) if len(sys.argv) > 3 else 6
    )
