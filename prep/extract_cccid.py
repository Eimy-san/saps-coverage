import json
import re
import sys
from pathlib import Path

CCCID_DIRS = {
    "1.Superficial-Intermediate_Cells": "NILM",
    "2.Parabasal-Basal_Cells": "NILM",
    "3.Glandular_Cells_Isolated": "NILM",
    "4.Glandular_Cells_Cluster": "NILM",
    "5.Squamous_Metaplastic_Cells": "NILM",
    "6.Repair_Cells": "NILM",
    "7.Atrophic_Vaginitis": "NILM",
    "8.Macrophages": "NILM",
    "9.Neutrophils": "NILM",
    "10.Superficial-type_Dysplastic_Cells": "LSIL",
    "11.Intermediate-type_Dysplastic_Cells": "LSIL",
    "12.Superficial-type_Koilocyte": "LSIL",
    "13.Intermediate-type_Koilocyte": "LSIL",
    "14.Deep-layer_Dysplastic_Cells": "HSIL",
    "15.Carcinoma_In_Situ_Cells": "HSIL",
    "16.SCC_Squamous_Cell_Carcinoma": "SCC",
    "17.AC_Adenocarcinoma": "SCC",
}


def extract_cccid(raw_dir: Path, out_manifest: Path, center_layer=5):
    root = raw_dir / "cccid_raw" / "extract"
    if not root.exists():
        root = raw_dir / "cccid_raw"
    rows = []
    for zdir in sorted(root.glob("CCCID_*.zip")):
        for cdir in sorted(zdir.iterdir()):
            if not cdir.is_dir():
                continue
            name = cdir.name
            base = name.split(".")[0]
            match = next(
                (v for k, v in CCCID_DIRS.items() if k.startswith(base + ".")), None
            )
            if match is None:
                print(f"WARN: unmapped {name}")
                continue
            cells = {}
            pat = re.compile(r"^(.*)_\(.*,(.*),(\d+)\)$")
            for img in sorted(cdir.glob("*.jpeg")):
                if img.name.startswith("._"):
                    continue
                m = pat.match(img.stem)
                if not m:
                    continue
                cid = f"{m.group(1)}_{m.group(2)}"
                layer = int(m.group(3))
                cells.setdefault(cid, []).append((layer, img))
            for cid, layers in cells.items():
                layers.sort(key=lambda t: t[0])
                k = min(center_layer, len(layers) - 1)
                img = layers[k][1]
                rows.append(
                    {
                        "dataset": "cccid",
                        "prep": "pap",
                        "lab": "cccid",
                        "src": f"cccid_{cid}",
                        "path": str(img),
                        "cls4": match,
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
    rows = extract_cccid(raw, out)
    print(f"wrote {len(rows)} rows -> {out}")
