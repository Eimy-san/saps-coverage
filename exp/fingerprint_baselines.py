"""Fingerprint vs simple OOD baselines (MSP / energy / Mahalanobis / kNN).

For each LODO fold: extract penultimate features for the 30%-by-src eval
cells (same holdout as fingerprint_ood.py), fit baselines on the three
training domains' eval cells, and score AUROC for separating the unseen
target's eval cells (positive) from training-domain eval cells (negative).
The fingerprint row reuses the confidences saved by fingerprint_ood.py on
the identical cell sets.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import CellDataset, read_manifest  # noqa: E402
from core.model import CellNet  # noqa: E402


def forward_all(net, rs, device, bs=128):
    ds = CellDataset(rs, cell_size=224, train=False)
    dl = DataLoader(ds, batch_size=bs, num_workers=8)
    zs, logits, doms, ys = [], [], [], []
    with torch.no_grad():
        for x, y, d in dl:
            o = net(x.to(device))
            zs.append(o["z"].cpu())
            logits.append(o["logits"].cpu())
            doms += list(d)
            ys += list(y.numpy())
    return torch.cat(zs), torch.cat(logits), np.array(doms), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--fp_npz", required=True, help="scores_fp_<fold>/ood_scores.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(
        Path(args.ckpt) / "cellnet.pt", map_location="cpu", weights_only=False
    )
    trained = ck["args"]["train_domains"]
    net = CellNet(
        n_classes=ck["net"]["cls_head.weight"].shape[0],
        n_domains=len(ck["domains"]),
        backbone=ck["args"].get("arch", "resnet18"),
    )
    net.load_state_dict(ck["net"])
    net = net.to(device).eval()

    rows = []
    for m in args.manifests:
        rows += read_manifest(m)
    domains = sorted(set(r["dataset"] for r in rows))
    z, logits, doms, ys = forward_all(net, rows, device)

    from core.splits import split_holdout_bags

    _, ev_rows = split_holdout_bags(rows, domains, 0)
    ev_paths = set(r["path"] for r in ev_rows)
    ev = np.array([i for i, r in enumerate(rows) if r["path"] in ev_paths])
    z_ev, lg_ev, d_ev, y_ev = z[ev], logits[ev], doms[ev], ys[ev]

    unseen = [d for d in domains if d not in trained][0]
    tr_mask = np.isin(d_ev, trained)
    un_mask = d_ev == unseen

    ztr, ytr = z_ev[tr_mask], y_ev[tr_mask]
    zt = z_ev[un_mask]
    ltr, lt = lg_ev[tr_mask], lg_ev[un_mask]

    res = {
        "trained": trained,
        "unseen": unseen,
        "n_in": int(tr_mask.sum()),
        "n_ood": int(un_mask.sum()),
    }

    # --- MSP ---
    msp_in = F.softmax(ltr, dim=1).max(1).values.numpy()
    msp_un = F.softmax(lt, dim=1).max(1).values.numpy()
    res["msp"] = float(
        roc_auc_score(
            np.r_[np.zeros(len(msp_in)), np.ones(len(msp_un))], np.r_[-msp_in, -msp_un]
        )
    )

    # --- energy ---
    en_in = torch.logsumexp(ltr, dim=1).numpy()
    en_un = torch.logsumexp(lt, dim=1).numpy()
    res["energy"] = float(
        roc_auc_score(
            np.r_[np.zeros(len(en_in)), np.ones(len(en_un))], np.r_[-en_in, -en_un]
        )
    )

    # --- Mahalanobis (class-conditional, tied covariance, train-domain fit) ---
    X = ztr.numpy().astype(np.float64)
    Xt = zt.numpy().astype(np.float64)
    mu = {}
    for c in (0, 1):
        mu[c] = X[ytr == c].mean(0)
    cov = np.zeros((X.shape[1], X.shape[1]))
    for c in (0, 1):
        Xc = X[ytr == c] - mu[c]
        cov += Xc.T @ Xc
    cov /= max(1, len(X) - 2)
    cov += 1e-2 * np.eye(X.shape[1]) * np.trace(cov) / X.shape[1]
    P = np.linalg.inv(cov)

    def maha(A):
        ds = []
        for c in (0, 1):
            dd = A - mu[c]
            ds.append(np.einsum("ij,jk,ik->i", dd, P, dd))
        return np.min(np.stack(ds, 1), axis=1)

    res["mahalanobis"] = float(
        roc_auc_score(
            np.r_[np.zeros(len(X)), np.ones(len(Xt))], np.r_[maha(X), maha(Xt)]
        )
    )

    # --- kNN distance (k=10, euclidean, train-domain gallery) ---
    nn = NearestNeighbors(n_neighbors=10).fit(X)
    d_in = nn.kneighbors(X)[0].mean(1)
    d_un = nn.kneighbors(Xt)[0].mean(1)
    res["knn10"] = float(
        roc_auc_score(np.r_[np.zeros(len(d_in)), np.ones(len(d_un))], np.r_[d_in, d_un])
    )

    # --- our fingerprint (confidences from fingerprint_ood.py, same cells) ---
    fp = np.load(args.fp_npz, allow_pickle=True)
    conf_in, conf_un = fp["train_conf"], fp[f"{unseen}_conf"]
    res["fingerprint"] = float(
        roc_auc_score(
            np.r_[np.zeros(len(conf_in)), np.ones(len(conf_un))],
            np.r_[-conf_in, -conf_un],
        )
    )
    res["fingerprint_conf_in_mean"] = float(np.mean(conf_in))
    res["fingerprint_conf_un_mean"] = float(np.mean(conf_un))

    # raw per-cell scores for the batch-level fairness analysis (all
    # methods scored on identical cell sets, in-coverage vs unseen)
    np.savez_compressed(
        out / "raw_scores.npz",
        msp_in=msp_in, msp_un=msp_un,
        energy_in=en_in, energy_un=en_un,
        maha_in=maha(X), maha_un=maha(Xt),
        knn_in=d_in, knn_un=d_un,
        fp_in=conf_in, fp_un=conf_un,
        cls_in=ytr, cls_un=y_ev[un_mask],
    )

    with open(out / "fingerprint_baselines.json", "w") as f:
        json.dump(res, f, indent=2)
    print(
        "FPBASE",
        unseen,
        json.dumps(
            {
                k: v
                for k, v in res.items()
                if k in ("msp", "energy", "mahalanobis", "knn10", "fingerprint")
            }
        ),
    )


if __name__ == "__main__":
    main()
