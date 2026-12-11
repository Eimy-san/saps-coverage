import json
import subprocess
from pathlib import Path


def extract_sipakmed(raw_dir: Path, out_manifest: Path, use_clusters=False):
    """SIPaKMeD structure: SIPAKMED/im_<Class>/<ClassFolder>/{*.bmp, *.dat}"""
    root = raw_dir / "SIPAKMED"
    cls5 = {
        "Superficial-Intermediate": "NILM",
        "Parabasal": "NILM",
        "Metaplastic": "NILM",
        "Koilocytotic": "LSIL",
        "Dyskeratotic": "HSIL",
    }
    rows = []
    for d5, cls4 in cls5.items():
        cdir = root / f"im_{d5}"
        if not cdir.exists():
            continue
        sub = next((p for p in cdir.iterdir() if p.is_dir()), cdir)
        slides = {}
        for img in sorted(sub.glob("*.bmp")):
            # file ids: <patient/slide id>_<idx>.bmp -> use stem prefix before _ for source grouping
            sid = img.stem.split("_")[0]
            rows.append(
                {
                    "dataset": "sipakmed",
                    "prep": "pap",
                    "lab": "ioannina",
                    "src": f"sipakmed_{sid}",
                    "path": str(img),
                    "cls5": d5,
                    "cls4": cls4,
                    "gran": "cell",
                }
            )
        if use_clusters:
            for img in sorted(sub.glob("*.png")):
                sid = img.stem
                rows.append(
                    {
                        "dataset": "sipakmed",
                        "prep": "pap",
                        "lab": "ioannina",
                        "src": f"sipakmedcl_{sid}",
                        "path": str(img),
                        "cls5": d5,
                        "cls4": cls4,
                        "gran": "bag",
                    }
                )
    with open(out_manifest, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return rows


if __name__ == "__main__":
    import sys

    raw = Path(sys.argv[1])
    out = Path(sys.argv[2])
    rows = extract_sipakmed(raw, out, use_clusters="--clusters" in sys.argv)
    print(f"wrote {len(rows)} rows -> {out}")
