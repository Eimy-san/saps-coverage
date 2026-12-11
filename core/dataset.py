import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

CLS4 = ["NILM", "LSIL", "HSIL", "SCC"]


def read_manifest(path):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rows.append(r)
    return rows


class CellDataset(Dataset):
    """Single-cell crops from a manifest with fixed-size cell boxes."""

    def __init__(self, rows, cell_size=224, train=True, cls_key="cls4",
                 label_key=None, input_mode="rgb", stain_ref=None):
        self.rows = rows
        self.cell_size = cell_size
        self.train = train
        self.cls_key = cls_key
        self.label_key = label_key
        self.input_mode = input_mode
        self.stain_ref = stain_ref

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torchvision.transforms.functional as TF

        r = self.rows[i]
        img = Image.open(r["path"]).convert("RGB")
        size = self.cell_size
        if self.train:
            import torchvision.transforms as T

            ts = [
                T.Resize((size, size)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomApply([T.RandomRotation(90)], p=0.5),
                T.ColorJitter(0.2, 0.2, 0.1, 0.05),
            ]
            if getattr(self, "pixaug", False):
                import random as _r

                def _pixate(im, r=_r):
                    f = r.uniform(0.12, 1.0)
                    w, h = im.size
                    small = im.resize((max(8, int(w * f)), max(8, int(h * f))),
                                      Image.BILINEAR)
                    return small.resize((w, h), Image.BILINEAR)

                ts += [T.RandomApply([T.Lambda(_pixate)], p=0.7)]
            if getattr(self, "style_aug", False):
                ts += [
                    T.RandomApply([T.ColorJitter(0.4, 0.5, 0.4, 0.1)], p=0.8),
                    T.RandomApply([T.RandomAutocontrast()], p=0.3),
                    T.RandomApply(
                        [
                            T.Lambda(
                                lambda im: Image.eval(
                                    im,
                                    lambda v: np.clip(
                                        v * 1.0 + np.random.normal(0, 12), 0, 255
                                    ),
                                )
                            )
                        ],
                        p=0.5,
                    ),
                ]
            ts += [
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
            t = T.Compose(ts)
        else:
            import torchvision.transforms as T

            t = T.Compose(
                [
                    T.Resize((size, size)),
                    T.ToTensor(),
                    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        x = t(img)
        if self.input_mode == "hed":
            import torch as _t
            hh, ww = img.size[1], img.size[0]
            arr = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0 + 1e-6
            od = -np.log(arr)
            Hmat = np.array([0.65, 0.70, 0.29], np.float32)
            Emat = np.array([0.07, 0.99, 0.11], np.float32)
            M = np.stack([Hmat, Emat])
            Minv = np.linalg.pinv(M)
            st = (od.reshape(-1, 3) @ Minv).reshape(hh, ww, 2)
            for c in range(2):
                ch = st[..., c]
                st[..., c] = (ch - ch.mean()) / (ch.std() + 1e-6)
            od2 = st @ M
            rgb2 = np.clip(np.exp(-od2) - 1e-6, 0, 1)
            x = _t.from_numpy(rgb2.transpose(2, 0, 1)).float()
        if self.label_key:
            y = int(r[self.label_key])
        else:
            y = CLS4.index(r[self.cls_key]) if r.get(self.cls_key) in CLS4 else -1
        return x, y, r["dataset"]


class BagDataset(Dataset):
    """Frame image + detected cell boxes (from a json with boxes per frame)."""

    def __init__(
        self, rows, boxes_json, cell_size=96, max_cells=200, train=False, cls_key="cls4"
    ):
        self.rows = [r for r in rows if Path(r["path"]).name in boxes_json or True]
        self.boxes = boxes_json
        self.cell_size = cell_size
        self.max_cells = max_cells
        self.train = train
        self.cls_key = cls_key

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torchvision.transforms as T

        r = self.rows[i]
        key = Path(r["path"]).stem
        boxes = self.boxes.get(key, [])
        img = Image.open(r["path"]).convert("RGB")
        t_cell = T.Compose(
            [
                T.Resize((self.cell_size, self.cell_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        cells = []
        W, H = img.size
        for b in boxes[: self.max_cells]:
            x0, y0, x1, y1 = b
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            cells.append(t_cell(img.crop((x0, y0, x1, y1))))
        if len(cells) == 0:
            cells = [t_cell(img)]
        cells = torch.stack(cells)
        y = CLS4.index(r[self.cls_key]) if r.get(self.cls_key) in CLS4 else -1
        return cells, y, r["dataset"]
