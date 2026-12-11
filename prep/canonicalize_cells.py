import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def segment_and_canonicalize(
    manifest, out_dir, cell_size=224, target_nuc_frac=0.5, margin=1.6, device="cuda"
):
    """Segment each cell crop with cellpose 'nuclei' model, then re-crop centered on
    the nucleus with a fixed multiple of the nucleus diameter, resize to cell_size.

    This canonicalizes (a) object scale in frame, (b) physical resolution differences.
    Writes canonical crops to out_dir and updates manifest paths (suffix manifest).
    """
    from cellpose import models

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(manifest)]
    model = models.CellposeModel(gpu=(device == "cuda"), model_type="nuclei")
    out_rows = []
    stats = []
    for i, r in enumerate(rows):
        img = Image.open(r["path"]).convert("RGB")
        a = np.asarray(img)
        masks, flows, styles = model.eval(a, diameter=None, channels=[0, 0])
        if masks.max() == 0:
            continue
        # largest mask = main nucleus
        ids, counts = np.unique(masks[masks > 0], return_counts=True)
        main = ids[np.argmax(counts)]
        ys, xs = np.where(masks == main)
        cy, cx = ys.mean(), xs.mean()
        d = max(np.sqrt(counts.max() / np.pi) * 2.0, 8.0)
        side = int(min(max(d * margin, 24), min(a.shape[0], a.shape[1])))
        x0 = int(np.clip(cx - side / 2, 0, a.shape[1] - side))
        y0 = int(np.clip(cy - side / 2, 0, a.shape[0] - side))
        crop = a[y0 : y0 + side, x0 : x0 + side]
        crop = np.asarray(Image.fromarray(crop).resize((cell_size, cell_size)))
        rel = out_dir / f"{r['dataset']}_{i:06d}.png"
        Image.fromarray(crop).save(rel)
        nr = dict(r)
        nr["path"] = str(rel)
        nr["nuc_d_px_orig"] = float(d)
        nr["frame_px"] = int(min(a.shape[0], a.shape[1]))
        out_rows.append(nr)
        stats.append((r["dataset"], d, min(a.shape[:2])))
        if i % 200 == 0:
            print(i, len(rows), flush=True)
    with open(manifest.replace(".jsonl", "_canon.jsonl"), "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    import collections

    agg = collections.defaultdict(list)
    for ds, d, fr in stats:
        agg[ds].append((d, fr))
    for ds, vals in agg.items():
        arr = np.array(vals)
        print(
            ds,
            "nuc_d median",
            np.median(arr[:, 0]).round(1),
            "frame median",
            np.median(arr[:, 1]),
        )
    print("wrote", len(out_rows))


if __name__ == "__main__":
    segment_and_canonicalize(sys.argv[1], sys.argv[2])
