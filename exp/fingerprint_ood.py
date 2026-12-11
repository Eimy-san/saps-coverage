"""E4: domain fingerprint / OOD detection.

For each LODO fold (target = held-out unseen domain), train a style
classifier on the three training domains, then measure how confidently
the unseen target is detected as out-of-distribution. Also compute the
per-domain style-embed (diag canonical statistics) and DSI distances.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import CellDataset, read_manifest  # noqa: E402
from core.model import CellNet  # noqa: E402


def feats(net, rs, device, bs=128):
    ds = CellDataset(rs, cell_size=224, train=False)
    dl = DataLoader(ds, batch_size=bs, num_workers=8)
    zs, doms = [], []
    with torch.no_grad():
        for x, _, d in dl:
            zs.append(net(x.to(device))["z"].cpu())
            doms += list(d)
    return torch.cat(zs), np.array(doms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifests", nargs="+", required=True)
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
    z, doms = feats(net, rows, device)

    # hold out 30% of bags per domain for probe evaluation (bag-level split,
    # identical to the corrected eval protocol; no field spans train/eval)
    from core.splits import split_holdout_bags

    _, ev_rows = split_holdout_bags(rows, domains, 0)
    ev_paths = set(r["path"] for r in ev_rows)
    ev_idx = np.array([i for i, r in enumerate(rows) if r["path"] in ev_paths])
    z_ev, d_ev = z[ev_idx], doms[ev_idx]

    rep = {"trained_domains": trained, "probes": {}}
    # in-coverage probe: train on the three training domains' eval halves
    mask_tr = np.isin(d_ev, trained)
    X_tr, y_tr = z_ev[mask_tr].numpy(), d_ev[mask_tr]
    clf = LogisticRegression(max_iter=3000)
    clf.fit(X_tr, y_tr)
    acc_in = cross_val_score(clf, X_tr, y_tr, cv=3).mean()

    # for each unseen domain: max softmax prob over trained classes
    # (a low max-probability => OOD signal)
    conf_in = None
    for d in domains:
        if d in trained:
            continue
        m = d_ev == d
        P = clf.predict_proba(z_ev[m].numpy())
        conf = P.max(1)
        # OOD score = 1 - confidence; AUROC against the training domains
        P_in = clf.predict_proba(X_tr)
        conf_in = P_in.max(1)
        y = np.concatenate([np.ones_like(conf_in), np.zeros_like(conf)])
        s = np.concatenate([conf_in, conf])
        auroc = roc_auc_score(y, s)  # higher conf = in-distribution
        rep["probes"][d] = {
            "probe_acc_train": float(acc_in),
            "ood_auroc": float(auroc),
            "mean_conf_unseen": float(conf.mean()),
            "mean_conf_in": float(conf_in.mean()),
        }
        print(d, json.dumps(rep["probes"][d]), flush=True)

    # save raw confidence arrays for ROC plotting
    conf_save = {"train_conf": conf_in}
    for d in domains:
        if d in trained:
            continue
        m = d_ev == d
        if m.sum() == 0:
            continue
        conf_save[f"{d}_conf"] = clf.predict_proba(z_ev[m].numpy()).max(1)
    if conf_save and conf_in is not None:
        np.savez_compressed(out / "ood_scores.npz", **conf_save)

    # style embed per domain (diag mean/std of features) + DSI
    embeds = {}
    for d in domains:
        m = doms == d
        zd = z[m]
        embeds[d] = {
            "mu": zd.mean(0).tolist()[0:16],
            "sd": zd.std(0).tolist()[0:16],
            "n": int(m.sum()),
        }
    rep["style_embeds_head16"] = embeds
    with open(out / "fingerprint.json", "w") as f:
        json.dump(rep, f, indent=2)


if __name__ == "__main__":
    main()
