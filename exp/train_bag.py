import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import CLS4, BagDataset, CellDataset, read_manifest  # noqa: E402
from core.model import CellNet, PrototypeBank  # noqa: E402
from core.styleops import (  # noqa: E402
    RunningStats,
    between_domain_variance,
    canonicalize,
    neutralize,
)
from utils.config import seed_everything  # noqa: E402
from utils.metrics import summarize  # noqa: E402


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="cellnet checkpoint dir")
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--train_domains", nargs="+", required=True)
    p.add_argument("--eval_domains", nargs="+", required=True)
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--bs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_cells", type=int, default=150)
    p.add_argument("--cell_size", type=int, default=96)
    p.add_argument("--agg", default="proto", choices=["proto", "mean", "max"])
    p.add_argument("--out", required=True)
    return p


class BagNet(torch.nn.Module):
    def __init__(self, net, n_classes, dim, tau=0.1):
        super().__init__()
        self.net = net
        self.protos = PrototypeBank(n_classes, dim)
        self.tau = tau

    def forward(self, cells):
        out = self.net.net(cells)
        z = out["z"]
        s = z  # whitening applied by caller per-domain stats
        sims = F.normalize(s, dim=1) @ F.normalize(self.protos.protos, dim=1).T
        att = torch.softmax(sims.max(1).values / self.tau, 0)
        scores = att @ sims
        return scores / self.tau, s


def main():
    args = build_argparser().parse_args()
    seed_everything(args.seed)
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for m in args.manifests:
        rows += read_manifest(m)
    domains = sorted(set(r["dataset"] for r in rows))

    ck = torch.load(
        Path(args.ckpt) / "cellnet.pt", map_location="cpu", weights_only=False
    )
    net = CellNet(n_classes=len(CLS4), n_domains=len(ck["domains"]))
    net.load_state_dict(ck["net"])
    net = net.to(device).eval()

    bag_rows_train = [
        r
        for r in rows
        if r["dataset"] in args.train_domains and r.get("gran") == "frame"
    ]
    # require boxes json per domain
    boxes = {}
    boxes_path = Path(args.out).parent / "boxes.json"
    if boxes_path.exists():
        boxes = json.loads(boxes_path.read_text())

    train_ds = BagDataset(
        bag_rows_train,
        boxes,
        cell_size=args.cell_size,
        max_cells=args.max_cells,
        train=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.bs,
        shuffle=True,
        num_workers=8,
        collate_fn=lambda b: b,
        drop_last=True,
    )

    bag = BagNet(net, len(CLS4), net.feat_dim).to(device)
    opt = torch.optim.AdamW(bag.parameters(), lr=args.lr, weight_decay=1e-4)

    # init prototypes from cell-level stats if available
    proto_init = Path(args.ckpt) / "protos.pt"
    if proto_init.exists():
        bag.protos.protos.copy_(torch.load(proto_init, weights_only=True))
        bag.protos.init = True

    for ep in range(args.epochs):
        bag.train()
        tot = 0.0
        n = 0
        for batch in train_loader:
            for cells, y, dnames in batch:
                cells = cells.to(device)
                feats = net.net(cells)["z"]
                out_b = bag.net.cls_head(feats)  # instance logits as aux
                scores, s = bag(cells)
                y_t = torch.tensor(y, device=device)
                loss = F.cross_entropy(scores[None], y_t[None])
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    bag.protos.update_from_features(
                        s.detach(), y_t[None].repeat(s.shape[0])
                    )
                tot += float(loss)
                n += 1
        print(f"ep{ep} bag_loss={tot / max(n, 1):.4f}", flush=True)

    results = {}
    for d in args.eval_domains:
        drows = [r for r in rows if r["dataset"] == d and r.get("gran") == "frame"]
        if not drows:
            continue
        ds = BagDataset(
            drows, boxes, cell_size=args.cell_size, max_cells=args.max_cells
        )
        loader = DataLoader(ds, batch_size=1, num_workers=6, collate_fn=lambda b: b)
        ys, preds, all_scores = [], [], []
        with torch.no_grad():
            for batch in loader:
                for cells, y, dnames in batch:
                    cells = cells.to(device)
                    scores, _ = bag(cells)
                    ys.append(y)
                    preds.append(int(scores.argmax().item()))
                    all_scores.append(scores.cpu().numpy())
        res = summarize(ys, preds, np.stack(all_scores), len(CLS4))
        results[d] = res
        print(d, json.dumps(res), flush=True)

    torch.save(bag.state_dict(), out / "bagnet.pt")
    with open(out / "bag_results.json", "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)
