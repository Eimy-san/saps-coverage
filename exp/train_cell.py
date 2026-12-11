import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import CLS4, CellDataset, read_manifest  # noqa: E402
from core.model import CellNet  # noqa: E402
from core.styleops import (  # noqa: E402
    RunningStats,
    diag_dsi,
    diag_style_embed,
    neutralize_diag,
    style_att,
)
from utils.config import seed_everything  # noqa: E402
from utils.metrics import summarize  # noqa: E402


def build_argparser():
    p = argparse.ArgumentParser()
    p.add_argument("--manifests", nargs="+", required=True)
    p.add_argument("--train_domains", nargs="+", required=True)
    p.add_argument("--eval_domains", nargs="+", required=True)
    p.add_argument("--method", default="our", choices=["erm", "coral", "dann", "our"])
    p.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet50"])
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--adv_w", type=float, default=0.3)
    p.add_argument("--cell_size", type=int, default=224)
    p.add_argument("--task", default="cls4", choices=["cls4", "cls3", "binary"])
    p.add_argument("--style_aug", type=int, default=0)
    p.add_argument("--input_mode", default="rgb", choices=["rgb", "hed"])
    p.add_argument("--pixaug", type=int, default=0)
    p.add_argument(
        "--stainnorm",
        type=int,
        default=0,
        help="1 = Reinhard-normalize all images to pooled train stats",
    )
    p.add_argument("--out", required=True)
    p.add_argument(
        "--canon",
        type=int,
        default=1,
        help="test-time style canonicalization (diag stats)",
    )
    p.add_argument(
        "--indomain",
        type=int,
        default=0,
        help="if 1, eval domains overlap train: hold out 30%% by src",
    )
    return p


def split_by_domain(rows, domains):
    return {d: [r for r in rows if r["dataset"] == d] for d in domains}


def collect_features(net, loader, device):
    net.eval()
    zs, ys, ds = [], [], []
    with torch.no_grad():
        for x, y, d in loader:
            x = x.to(device)
            outb = net(x)
            zs.append(outb["z"].cpu())
            ys.append(y)
            ds.extend(d)
    return torch.cat(zs), torch.cat(ys).numpy(), ds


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
    dom_idx = {d: i for i, d in enumerate(domains)}
    train_rows = sum(
        (split_by_domain(rows, domains).get(d, []) for d in args.train_domains), []
    )
    eval_rows_by_d = split_by_domain(rows, args.eval_domains)
    if args.indomain:
        from core.splits import split_holdout_bags

        tr_hold, ev_hold = split_holdout_bags(
            train_rows, sorted(args.train_domains), args.seed
        )
        train_rows = tr_hold
        for d in args.eval_domains:
            if d in args.train_domains:
                eval_rows_by_d[d] = [r for r in ev_hold if r["dataset"] == d]

    n_domains = len(domains)
    task = args.task
    TASK_REMAP = {
        "cls3": {"NILM": 0, "LSIL": 1, "HSIL": 2, "SCC": None},
        "binary": {"NILM": 0, "LSIL": 1, "HSIL": 1, "SCC": 1},
        "cls4": {"NILM": 0, "LSIL": 1, "HSIL": 2, "SCC": 3},
    }
    remap = TASK_REMAP[task]
    n_cls = len(set(v for v in remap.values() if v is not None))

    def remap_rows(rs):
        out = []
        for r in rs:
            y = remap.get(r["cls4"])
            if y is None:
                continue
            r2 = dict(r)
            r2["task_label"] = y
            out.append(r2)
        return out

    train_rows = remap_rows(train_rows)
    eval_rows_by_d = {d: remap_rows(rs) for d, rs in eval_rows_by_d.items()}

    net = CellNet(n_classes=n_cls, n_domains=n_domains, backbone=args.arch).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    dim = net.feat_dim
    stats = {d: RunningStats(dim) for d in domains}
    use_style = args.method == "our"
    use_adv = args.method in ("our", "dann")
    use_coral = args.method == "coral"

    stain_ref = None
    if args.stainnorm:
        from utils.stainnorm import to_lab

        mus, sds = [], []
        for r in train_rows[:500]:
            a = np.asarray(Image.open(r["path"]).convert("RGB"))
            lab = to_lab(a.astype(np.float32))
            mus.append(lab.reshape(-1, 3).mean(0))
            sds.append(lab.reshape(-1, 3).std(0))
        stain_ref = (np.mean(mus, 0), np.mean(sds, 0))
    train_ds = CellDataset(
        train_rows,
        cell_size=args.cell_size,
        train=True,
        label_key="task_label",
        input_mode=args.input_mode,
        stain_ref=stain_ref,
    )
    train_ds.style_aug = bool(args.style_aug)
    train_ds.pixaug = bool(args.pixaug)
    labels = np.array([r["task_label"] for r in train_rows])
    counts = np.bincount(labels, minlength=n_cls).astype(np.float64)
    w = 1.0 / np.maximum(counts, 1.0)
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.from_numpy(w[labels]).double(),
        num_samples=len(train_rows),
        replacement=True,
    )
    loader = DataLoader(
        train_ds,
        batch_size=args.bs,
        sampler=sampler,
        num_workers=12,
        drop_last=True,
        persistent_workers=True,
    )

    att_cache = None
    history = []
    for ep in range(args.epochs):
        net.train()
        agg = {"loss": 0.0, "ce": 0.0, "adv": 0.0, "n": 0}
        for x, y, dnames in loader:
            x, y = x.to(device), y.to(device)
            didx = torch.tensor([dom_idx[d] for d in dnames], device=device)
            outb = net(x)
            z = outb["z"]
            for d in set(dnames):
                m = torch.tensor(
                    [i for i, dd in enumerate(dnames) if dd == d], device=device
                )
                stats[d].update(z[m])
            if use_style:
                seen = [dd for dd in domains if stats[dd].n > 0]
                att, ratio = style_att({dd: stats[dd] for dd in seen}, seen)
                att = att.to(device)
                att_cache = (att, ratio)
                s = torch.empty_like(z)
                for d in set(dnames):
                    m = torch.tensor(
                        [i for i, dd in enumerate(dnames) if dd == d], device=device
                    )
                    sd = stats[d]
                    s[m] = neutralize_diag(
                        z[m], sd.mean.to(device), sd.sigma.to(device), att, args.lam
                    )
            else:
                s = z
            logits = net.cls_head(s)
            ce = F.cross_entropy(logits, y)
            loss = ce
            if use_adv:
                from core.model import grad_reverse

                adv = F.cross_entropy(net.adv_head(grad_reverse(s, 1.0)), didx)
                loss = loss + args.adv_w * adv
                agg["adv"] += float(adv.detach())
            if use_coral:
                l_coral = torch.zeros((), device=device)
                uniq = list(set(dnames))
                for i, d in enumerate(uniq):
                    mi = torch.tensor(
                        [k for k, dd in enumerate(dnames) if dd == d], device=device
                    )
                    if mi.numel() < 2:
                        continue
                    for e in uniq[i + 1 :]:
                        me = torch.tensor(
                            [k for k, dd in enumerate(dnames) if dd == e], device=device
                        )
                        if me.numel() < 2:
                            continue
                        zi, ze = z[mi], z[me]
                        mu_i, mu_e = zi.mean(0), ze.mean(0)
                        ci = (zi - mu_i).T @ (zi - mu_i) / max(mi.numel() - 1, 1)
                        cee = (ze - mu_e).T @ (ze - mu_e) / max(me.numel() - 1, 1)
                        l_coral = (
                            l_coral
                            + (mu_i - mu_e).pow(2).mean()
                            + (ci - cee).pow(2).mean()
                        )
                loss = loss + 0.1 * l_coral
            opt.zero_grad()
            loss.backward()
            opt.step()
            agg["loss"] += float(loss.detach())
            agg["ce"] += float(ce.detach())
            agg["n"] += 1
        sched.step()
        entry = {"epoch": ep, **{k: v / max(agg["n"], 1) for k, v in agg.items()}}
        history.append(entry)
        print(f"ep{ep}: loss={entry['loss']:.4f} ce={entry['ce']:.4f}", flush=True)

    torch.save(
        {"net": net.state_dict(), "domains": domains, "args": vars(args)},
        out / "cellnet.pt",
    )

    # ---- evaluation ----
    results = {}
    style_stats = {}
    for d, drows in eval_rows_by_d.items():
        if len(drows) == 0:
            continue
        ds = CellDataset(
            drows,
            cell_size=args.cell_size,
            train=False,
            label_key="task_label",
            input_mode=args.input_mode,
            stain_ref=stain_ref,
        )
        dl = DataLoader(ds, batch_size=args.bs, num_workers=8)
        zs, ys, _ = collect_features(net, dl, device)
        if use_style and args.canon:
            mu_t = zs.mean(0).to(device)
            sig_t = zs.var(0, unbiased=False).clamp_min(1e-8).sqrt().to(device)
            att, _ = style_att(
                {dd: stats[dd] for dd in args.train_domains if stats[dd].n > 0},
                [dd for dd in args.train_domains if stats[dd].n > 0],
            )
            att = att.to(device)
            s = neutralize_diag(zs.to(device), mu_t, sig_t, att, args.lam)
            style_stats[d] = {
                "embed": diag_style_embed(mu_t.cpu(), sig_t.cpu()).tolist(),
                "dsi": {
                    t: diag_dsi(
                        mu_t, sig_t, stats[t].mean.to(device), stats[t].sigma.to(device)
                    )
                    for t in args.train_domains
                    if stats[t].n > 0
                },
            }
        else:
            s = zs.to(device)
        with torch.no_grad():
            logits = net.cls_head(s).cpu().numpy()
        pred = logits.argmax(1)
        res = summarize(ys, pred, logits, n_cls)
        results[d] = res
        np.savez(out / f"eval_{d}.npz", ys=ys, pred=pred, logits=logits)
        print(d, json.dumps(res), flush=True)

    with open(out / "results.json", "w") as f:
        json.dump(
            {
                "args": vars(args),
                "results": results,
                "history": history,
                "style_stats": style_stats,
            },
            f,
            indent=2,
        )
    print("SAVED", out)


if __name__ == "__main__":
    main()
