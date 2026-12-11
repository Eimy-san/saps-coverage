import json
import re
import sys
from pathlib import Path

import numpy as np


HERLEV7 = {
    "superficial epithelial": "NILM",
    "intermediate epithelial": "NILM",
    "columnar epithelial": "NILM",
    "mild dysplasia": "LSIL",
    "moderate dysplasia": "HSIL",
    "severe dysplasia": "HSIL",
    "carcinoma in situ": "HSIL",
}
HERLEV_DIRS = {
    "normal_superficiel": "superficial epithelial",
    "normal_superficial": "superficial epithelial",
    "normal_intermediate": "intermediate epithelial",
    "normal_columnar": "columnar epithelial",
    "light_dysplastic": "mild dysplasia",
    "abnormal_light": "mild dysplasia",
    "moderate_dysplastic": "moderate dysplasia",
    "abnormal_moderate": "moderate dysplasia",
    "severe_dysplastic": "severe dysplasia",
    "abnormal_severe": "severe dysplasia",
    "carcinoma_in_situ": "carcinoma in situ",
}


def extract_herlev(raw_dir: Path, out_manifest: Path):
    """Herlev smear2005.zip: smear2005/New database pictures/<class>/<cell>.bmp"""
    rows = []
    root = raw_dir / "herlev" / "smear2005" / "real"
    if not root.exists():
        root = raw_dir / "herlev" / "smear2005" / "New database pictures"
    if not root.exists():
        root = raw_dir / "herlev"
    for d, cls7 in HERLEV_DIRS.items():
        cdir = root / d
        if not cdir.exists():
            cdir = None
            for p in root.iterdir():
                if p.is_dir() and p.name.lower() == d.lower():
                    cdir = p
                    break
        if cdir is None:
            print(f"WARN: herlev dir {d} not found")
            continue
        imgs = sorted(cdir.glob("*.BMP"))
        if not imgs:
            for e in ("*.bmp", "*.png", "*.jpg"):
                imgs += [p for p in sorted(cdir.glob(e)) if not p.stem.endswith("-d")]
        for img in imgs:
            parts = img.stem.split("-")
            sid = "-".join(parts[:2]) if len(parts) >= 2 else img.stem
            rows.append(
                {
                    "dataset": "herlev",
                    "prep": "pap",
                    "lab": "herlev",
                    "src": f"herlev_{sid}",
                    "path": str(img),
                    "cls5": cls7,
                    "cls4": HERLEV7[cls7],
                    "gran": "cell",
                }
            )
    with open(out_manifest, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    out = Path(sys.argv[2])
    rows = extract_herlev(raw, out)
    print(f"wrote {len(rows)} rows -> {out}")
