import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import CLS4, CellDataset, read_manifest  # noqa: E402
from core.model import CellNet  # noqa: E402
from core.styleops import RunningStats, diag_style_embed, neutralize_diag, style_att  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


def extract(net, rows, device, bs=128):
    ds = CellDataset(rows, cell_size=224, train=False)
    dl = DataLoader(ds, batch_size=bs, num_workers=8)
    net.eval()
    zs, ys = [], []
    with torch.no_grad():
        for x, y, _ in dl:
            z = net(x.to(device))["z"]
            zs.append(z.cpu())
            ys.append(y)
    return torch.cat(zs), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(
        Path(args.ckpt) / "cellnet.pt", map_location="cpu", weights_only=False
    )
    n_domains = len(ck["domains"])
    n_cls = ck["net"]["cls_head.weight"].shape[0]
    net = CellNet(n_classes=n_cls, n_domains=n_domains)
    net.load_state_dict(ck["net"])
    net = net.to(device)

    rows = []
    for m in args.manifests:
        rows += read_manifest(m)
    domains = sorted(set(r["dataset"] for r in rows))

    feats = {}
    for d in domains:
        drows = [r for r in rows if r["dataset"] == d]
        z, y = extract(net, drows, device)
        feats[d] = (z, y)

    # domain stats from raw features
    stats = {d: RunningStats(net.feat_dim) for d in domains}
    for d in domains:
        stats[d].update(feats[d][0])
    seen = [d for d in domains if stats[d].n > 100]
    att, ratio = style_att({d: stats[d] for d in seen}, seen)

    report = {
        "domains": seen,
        "att": att.tolist(),
        "ratio": ratio.tolist(),
        "style_embed": {},
        "probe": {},
        "centroid_shift": {},
        "within_sep": {},    }
    for d in seen:
        report["style_embed"][d] = diag_style_embed(
            stats[d].mean, stats[d].sigma
        ).tolist()

    # style probe: predict domain from raw features (logistic regression)
    X = torch.cat([feats[d][0] for d in seen]).numpy()
    D = np.concatenate([[i] * len(feats[d][0]) for i, d in enumerate(seen)])
    from sklearn.model_selection import cross_val_score

    acc = cross_val_score(LogisticRegression(max_iter=2000), X, D, cv=5).mean()
    report["probe"]["domain_from_raw"] = float(acc)

    # semantic-space probe after neutralization
    S = []
    for i, d in enumerate(seen):
        z, _ = feats[d]
        mu = stats[d].mean
        sig = stats[d].sigma
        S.append(neutralize_diag(z, mu, sig, att, args.lam))
    S = torch.cat(S).numpy()
    acc2 = cross_val_score(LogisticRegression(max_iter=2000), S, D, cv=5).mean()
    report["probe"]["domain_from_neutralized"] = float(acc2)

    # class-centroid cross-domain shift (in neutralized space)
    Sd = {d: S[D == i] for i, d in enumerate(seen)}
    Yd = {d: feats[d][1] for d in seen}
    n_cls_saved = ck["net"]["cls_head.weight"].shape[0]
    for c in range(n_cls_saved):
        cents = {}
        for d in seen:
            m = Yd[d] == c
            if m.sum() > 10:
                cents[d] = torch.tensor(Sd[d][m].mean(0))
        ds_ = list(cents)
        if len(ds_) >= 2:
            dists = []
            for i in range(len(ds_)):
                for j in range(i + 1, len(ds_)):
                    dists.append(float(torch.norm(cents[ds_[i]] - cents[ds_[j]])))
            report["centroid_shift"][CLS4[c]] = dists

    np.savez(out / "features.npz",
             **{f"z_{d}": feats[d][0].numpy() for d in seen},
             **{f"y_{d}": feats[d][1] for d in seen})

    # within-domain class separation reference (mean pairwise centroid distance
    # between different classes inside each domain)
    for d in seen:
        cents = []
        for c in range(n_cls_saved):
            m = Yd[d] == c
            if m.sum() > 10:
                cents.append(torch.tensor(Sd[d][m].mean(0)))
        ds2 = []
        for i in range(len(cents)):
            for j in range(i + 1, len(cents)):
                ds2.append(float(torch.norm(cents[i] - cents[j])))
        if ds2:
            report["within_sep"][d] = float(np.mean(ds2))

    with open(out / "feature_analysis.json", "w") as f:
        json.dump(report, f, indent=2)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k in ("probe", "centroid_shift")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
