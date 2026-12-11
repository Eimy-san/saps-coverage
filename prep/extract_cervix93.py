import csv
import json
import sys
from pathlib import Path

CERVIX93_CLASSES = {
    "superficial intermediate": "NILM",
    "LSIL": "LSIL",
    "HSIL": "HSIL",
}


def extract_cervix93(raw_dir: Path, out_manifest: Path):
    """Cervix93: EDF frames per class dir + labels.csv; nucleus annotations in .dat?"""
    rows = []
    root = raw_dir / "cervix93"
    # case dirs are typically: im_superficial-intermediate / im_LSIL / im_HSIL
    for cdir in (
        sorted((root / "dataset").glob("*"))
        if (root / "dataset").exists()
        else sorted(root.glob("*"))
    ):
        if not cdir.is_dir() or cdir.name in ("codes",):
            continue
        cname = cdir.name.lower()
        if "lsil" in cname:
            cls4 = "LSIL"
        elif "hsil" in cname:
            cls4 = "HSIL"
        elif "superficial" in cname or "intermediate" in cname:
            cls4 = "NILM"
        else:
            continue
        edf_dir = cdir / "EDF"
        if not edf_dir.exists():
            edf_dir = cdir
        for img in sorted(edf_dir.glob("*.bmp")) + sorted(edf_dir.glob("*.png")):
            sid = img.stem
            rows.append(
                {
                    "dataset": "cervix93",
                    "prep": "lbc_thinprep",
                    "lab": "cervix93",
                    "src": f"cervix93_{sid}",
                    "path": str(img),
                    "cls4": cls4,
                    "gran": "frame",
                }
            )
    with open(out_manifest, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


if __name__ == "__main__":
    raw = Path(sys.argv[1])
    out = Path(sys.argv[2])
    rows = extract_cervix93(raw, out)
    print(f"wrote {len(rows)} rows -> {out}")
