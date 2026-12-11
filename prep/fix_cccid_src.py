"""Rebuild CCCID src fields with the diagnostic category included.

The original CCCID layout is <category dir>/<case>_(H,W,z).jpeg, where the
case index restarts inside every category directory. Grouping by the case
number alone merges same-numbered cases from different diagnostic
categories (the same failure mode as the earlier SIPaKMeD cluster
collision). This script rewrites src to
    cccid_<category-number>_<case>_<width>
by parsing the category directory name from the row path. Paths, crops and
labels are unchanged; only the group identifier is corrected.
"""

import json
import re
import sys
from pathlib import Path

CAT_RE = re.compile(r"/(\d+)\.[A-Za-z_" "-]+/")


def fix_row(row):
    m = CAT_RE.search(row["path"].replace("\\", "/"))
    if not m:
        raise ValueError(f"no category dir in path: {row['path']}")
    cat = m.group(1)
    # old src: cccid_<case>_<width>; new: cccid_<cat>_<case>_<width>
    parts = row["src"].split("_")
    if len(parts) != 3 or parts[0] != "cccid":
        raise ValueError(f"unexpected src {row['src']}")
    row["src"] = f"cccid_{cat}_{parts[1]}_{parts[2]}"
    return row


def main(in_manifest: Path, out_manifest: Path):
    n = 0
    with open(in_manifest) as f, open(out_manifest, "w") as g:
        for line in f:
            r = fix_row(json.loads(line))
            g.write(json.dumps(r) + "\n")
            n += 1
    print(f"rewrote {n} rows -> {out_manifest}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
