"""Frozen DINOv2 feature evaluation under the same prototype protocol.

Bag-level splits (core.splits), own-anchor in-coverage evaluation plus LODO
zero-shot, lam sweep {0, 0.5}, bag and cell metrics. Saves features npz for
downstream analyses (coverage distance, Prop.1 terms).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import timm
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import CellDataset, read_manifest  # noqa: E402
from core.splits import split_holdout_bags  # noqa: E402


def load_unicas(ckpt, device="cuda"):
    import functools

    params = {
        "patch_size": 16,
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "init_values": 1e-5,
        "mlp_ratio": 2.671875 * 2,
        "mlp_layer": functools.partial(timm.layers.mlp.GluMlp, gate_last=False),
        "act_layer": torch.nn.SiLU,
        "no_embed_class": False,
        "img_size": 224,
        "num_classes": 0,
        "in_chans": 3,
    }
    net = timm.models.VisionTransformer(**params)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "student" in state:
        state = state["student"]
    if isinstance(state, dict) and any(k.startswith("backbone.") for k in state):
        state = {
            k[len("backbone."):]: v
            for k, v in state.items()
            if k.startswith("backbone.")
        }
    missing, unexpected = net.load_state_dict(state, strict=False)
    print("missing:", len(missing), "unexpected:", len(unexpected))
    net = net.to(device).eval()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cell_size", type=int, default=224)
    ap.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.5])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump_z", default="")
    args = ap.parse_args()
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    net = load_unicas(args.ckpt, device)

    def embed(rs):
        ds = CellDataset(rs, cell_size=args.cell_size, train=False)
        dl = DataLoader(ds, batch_size=64, num_workers=8)
        zs, ys, doms = [], [], []
        with torch.no_grad():
            for x, y, d in dl:
                f = net(x.to(device))
                if f.ndim > 2:
                    f = f.mean(dim=(2, 3))
                zs.append(f.cpu())
                ys.append(y)
                doms += list(d)
        srcs = np.array([r["src"] for r in rs])
        return (torch.cat(zs), torch.cat(ys).numpy(), np.array(doms), srcs)

    rows = []
    for m in args.manifests:
        rows += read_manifest(m)
    domains = sorted(set(r["dataset"] for r in rows))
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r["dataset"], []).append(r)

    # bag-level holdout per domain (fixed seed): train cells anchor, eval cells test
    tr, ev = [], []
    for d in domains:
        a, b = split_holdout_bags(by_dom[d], [d], args.seed)
        tr += a
        ev += b

    ztr, ytr, dtr, str_ = embed(tr)
    zev, yev, dev, sev = embed(ev)
    ytr_b = (ytr > 0).astype(int)
    yev_b = (yev > 0).astype(int)
    if args.dump_z:
        np.savez_compressed(
            args.dump_z,
            ztr=ztr.numpy(),
            ytr=ytr,
            dtr=dtr,
            zev=zev.numpy(),
            yev=yev,
            dev=dev,
            src_tr=str_,
            src_ev=sev,
        )

    dstats = {}
    for d in domains:
        m = dtr == d
        if m.sum() > 0:
            zd = ztr[m]
            dstats[d] = (zd.mean(0), zd.std(0) + 1e-5)
    mus = torch.stack([dstats[d][0] for d in domains if d in dstats])
    var_w = torch.stack([dstats[d][1] ** 2 for d in domains if d in dstats])
    ratio = mus.var(0, unbiased=False) / var_w.mean(0).clamp_min(1e-8)
    att = (ratio / ratio.max()).clamp(0, 1)

    def standardize(z, d, lam):
        if lam is None:
            return z
        mu, sg = dstats[d]
        s = (z - mu) / sg
        alpha = att.pow(lam)
        return s * (alpha + (1 - alpha) * sg) + (1 - alpha) * mu

    # bag aggregation: mean score over cells of each eval bag
    def bag_scores(scores, srcs, labels):
        agg = {}
        for s, r, y in zip(scores, srcs, labels):
            agg.setdefault(r, []).append((s, y))
        out_s, out_y = [], []
        for r, v in agg.items():
            out_s.append(float(0.5 * np.mean([x[0] for x in v]) + 0.5 * np.max([x[0] for x in v])))
            out_y.append(int(max(x[1] for x in v)))
        return np.array(out_s), np.array(out_y)

    results = {"config": vars(args), "own_anchor": {}, "lodo": {}}

    # (i) own-anchor in-coverage: anchors from target's own train cells
    for target in domains:
        mt = dev == target
        ma = dtr == target
        if mt.sum() < 50 or ma.sum() < 50:
            continue
        row = {}
        for tag, lam in [("raw", None)] + [(str(l), l) for l in args.lams]:
            protos = torch.stack(
                [
                    standardize(ztr[ma], target, lam)[ytr_b[ma] == c].mean(0)
                    for c in range(2)
                ]
            )
            st = zev[mt] if tag == "raw" else standardize(zev[mt], target, lam)
            pred = torch.cdist(st, protos).argmin(1).numpy()
            wdir = protos[1] - protos[0]
            score = ((st - protos[0]) @ wdir).numpy()
            bs, by = bag_scores(score, sev[mt], yev_b[mt])
            row[tag] = {
                "cell_auc": float(roc_auc_score(yev_b[mt], score)),
                "cell_bacc": float(balanced_accuracy_score(yev_b[mt], pred)),
                "bag_auc": float(roc_auc_score(by, bs)) if len(set(by)) > 1 else None,
            }
        results["own_anchor"][target] = row
        print("own", target, json.dumps(row), flush=True)

    # (ii) LODO zero-shot: anchors from the 3 training domains, target unseen
    for target in domains:
        mt = dev == target
        anchor_doms = [d for d in domains if d != target]
        ma = np.isin(dtr, anchor_doms)
        if mt.sum() < 50 or ma.sum() < 100:
            continue
        row = {}
        for tag, lam in [("raw", None)] + [(str(l), l) for l in args.lams]:
            # standardize anchors by their own domain stats, then pool
            pool = []
            for d in anchor_doms:
                md = dtr == d
                pool.append(
                    standardize(ztr[md], d, lam)[ytr_b[md] == 1].mean(0)
                    - standardize(ztr[md], d, lam)[ytr_b[md] == 0].mean(0)
                )
            wdir = torch.stack(pool).mean(0)
            c0 = torch.stack(
                [
                    standardize(ztr[md], d, lam)[ytr_b[md] == 0].mean(0)
                    for d in anchor_doms
                    for md in [dtr == d]
                ]
            ).mean(0)
            st = zev[mt] if tag == "raw" else standardize(zev[mt], target, lam)
            score = ((st - c0) @ wdir).numpy()
            bs, by = bag_scores(score, sev[mt], yev_b[mt])
            row[tag] = {
                "cell_auc": float(roc_auc_score(yev_b[mt], score)),
                "bag_auc": float(roc_auc_score(by, bs)) if len(set(by)) > 1 else None,
                "bag_prevalence": float(by.mean()),
            }
        results["lodo"][target] = row
        print("lodo", target, json.dumps(row), flush=True)

    with open(out / "unicas_eval.json", "w") as f:
        json.dump(results, f, indent=2)
    print("saved", out / "unicas_eval.json")


if __name__ == "__main__":
    main()
