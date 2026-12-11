import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import CellDataset, read_manifest  # noqa: E402


def load_phikon(path="/root/gyn/pretrained/phikonv2", device="cuda"):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(path, trust_remote_code=True)
    model = model.to(device).eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--lams", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0]
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = load_phikon(device=device)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    def embed(rs):
        ds = CellDataset(rs, cell_size=224, train=False)
        dl = DataLoader(ds, batch_size=64, num_workers=8)
        zs, ys, doms = [], [], []
        with torch.no_grad():
            for x, y, d in dl:
                x = x.to(device)
                f = model(x)
                h = f.last_hidden_state if hasattr(f, "last_hidden_state") else f[0]
                v = h[:, 0]  # CLS token
                v = torch.nn.functional.layer_norm(v, (v.shape[-1],))  # dinov2 style
                zs.append(v.cpu())
                ys.append(y)
                doms += list(d)
        return torch.cat(zs), torch.cat(ys).numpy(), np.array(doms)

    rows = []
    for m in args.manifests:
        rows += read_manifest(m)
    domains = sorted(set(r["dataset"] for r in rows))
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r["dataset"], []).append(r)
    held = set()
    for d in domains:
        srcs = sorted(set(r["src"] for r in by_dom[d]))
        rng = random.Random(args.seed)
        k = max(1, int(round(0.3 * len(srcs))))
        held |= {(d, s) for s in rng.sample(srcs, k)}
    tr = [r for r in rows if (r["dataset"], r["src"]) not in held]
    ev = [r for r in rows if (r["dataset"], r["src"]) in held]

    ztr, ytr, dtr = embed(tr)
    zev, yev, dev = embed(ev)
    ytr_b = (ytr > 0).astype(int)
    yev_b = (yev > 0).astype(int)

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
        mu, sg = dstats[d]
        s = (z - mu) / sg
        alpha = att.pow(lam)
        return s * (alpha + (1 - alpha) * sg) + (1 - alpha) * mu

    results = {}
    for anchor in domains:
        ma = dtr == anchor
        if ma.sum() == 0:
            continue
        protos = {}
        for tag, lam in [("raw", None)] + [(str(l), l) for l in args.lams]:
            zs_a = ztr[ma] if tag == "raw" else standardize(ztr[ma], anchor, lam)
            protos[tag] = torch.stack([zs_a[ytr_b[ma] == c].mean(0) for c in range(2)])
        for target in domains:
            if target == anchor:
                continue
            mt = dev == target
            if mt.sum() == 0:
                continue
            row = {}
            for tag, lam in [("raw", None)] + [(str(l), l) for l in args.lams]:
                st = zev[mt] if tag == "raw" else standardize(zev[mt], target, lam)
                pr = protos[tag]
                pred = torch.cdist(st, pr).argmin(1).numpy()
                wdir = pr[1] - pr[0]
                score = ((st - pr[0]) @ wdir).numpy()
                row[tag] = {
                    "bacc": float(balanced_accuracy_score(yev_b[mt], pred)),
                    "f1": float(f1_score(yev_b[mt], pred, zero_division=0)),
                    "auc": float(roc_auc_score(yev_b[mt], score)),
                }
            # logistic probe trained on anchor, tested on target (raw feats)
            lr = LogisticRegression(max_iter=2000)
            lr.fit(ztr[ma].numpy(), ytr_b[ma])
            pl = lr.predict_proba(zev[mt].numpy())[:, 1]
            row["logistic_raw"] = {
                "bacc": float(
                    balanced_accuracy_score(yev_b[mt], (pl > 0.5).astype(int))
                ),
                "f1": float(
                    f1_score(yev_b[mt], (pl > 0.5).astype(int), zero_division=0)
                ),
                "auc": float(roc_auc_score(yev_b[mt], pl)),
            }
            results[f"{anchor}->{target}"] = row
            print(f"{anchor}->{target}", json.dumps(row), flush=True)

    with open(out / "phikon_proto.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
