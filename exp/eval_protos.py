import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.dataset import CellDataset, read_manifest  # noqa: E402
from core.model import CellNet  # noqa: E402
from core.splits import bag_key, split_holdout_bags  # noqa: E402


def split_holdout(rows, domains, seed=0, frac=0.3, by="bag"):
    """Hold out a fraction of evaluation units per domain.

    by='bag' (corrected protocol): hold out whole bags/fields so no field or
    case contributes cells to both train and eval.
    by='src' (legacy): hold out individual src ids -- kept only to reproduce
    the old protocol for audit comparisons; it leaks bag members across
    splits for cccid/mend_lbc and was used in pre-audit results.
    """
    if by == "bag":
        return split_holdout_bags(rows, domains, seed, frac)
    by_dom = {}
    for r in rows:
        by_dom.setdefault(r["dataset"], []).append(r)
    held = set()
    for d in domains:
        srcs = sorted(set(r["src"] for r in by_dom[d]))
        rng = random.Random(seed)
        k = max(1, int(round(frac * len(srcs))))
        held |= {(d, s) for s in rng.sample(srcs, k)}
    tr = [r for r in rows if (r["dataset"], r["src"]) not in held]
    ev = [r for r in rows if (r["dataset"], r["src"]) in held]
    return tr, ev


def feats(net, rs, device, bs=128, adabn=False, stain_ref=None):
    ds = CellDataset(rs, cell_size=224, train=False, stain_ref=stain_ref)
    ds.pixaug = False
    ds.style_aug = False
    dl = DataLoader(ds, batch_size=bs, num_workers=8)
    zs, ys, doms = [], [], []
    if adabn:
        net.train()
        with torch.no_grad():
            for x, _, _ in dl:
                net(x.to(device))
        net.eval()
    with torch.no_grad():
        for x, y, d in dl:
            zs.append(net(x.to(device))["z"].cpu())
            ys.append(y)
            doms += list(d)
    return torch.cat(zs), torch.cat(ys).numpy(), np.array(doms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument(
        "--lams", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75, 1.0]
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="binary", choices=["binary", "cls4"])
    ap.add_argument("--anchor_sizes", nargs="+", type=int, default=[0])
    ap.add_argument(
        "--anchor_mode", default="train_split", choices=["train_split", "eval_batch"]
    )
    ap.add_argument("--ensemble", type=int, default=0)
    ap.add_argument("--bag_level", type=int, default=0)
    ap.add_argument(
        "--split_by",
        default="bag",
        choices=["bag", "src"],
        help="bag = corrected field-level holdout (no case spans splits); "
        "src = legacy cell-level holdout (audit only)",
    )
    ap.add_argument(
        "--eval_only_domains",
        nargs="*",
        default=[],
        help="domains whose cells NEVER enter training/anchor pools "
        "(locked external validation: all rows go to eval)",
    )
    ap.add_argument(
        "--dump_z",
        default="",
        help="optional path: save features/labels/srcs npz for reuse",
    )
    ap.add_argument("--stainnorm", type=int, default=0)
    ap.add_argument(
        "--adabn",
        type=int,
        default=0,
        help="1 = adapt BN running stats on target batch before eval",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_cls = 2 if args.task == "binary" else 4

    ck = torch.load(
        Path(args.ckpt) / "cellnet.pt", map_location="cpu", weights_only=False
    )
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
    anchor_domains = [d for d in domains if d not in args.eval_only_domains]
    if args.eval_only_domains:
        tr, ev = split_holdout(
            [r for r in rows if r["dataset"] in anchor_domains],
            anchor_domains, args.seed, by=args.split_by)
        ev = ev + [r for r in rows if r["dataset"] in args.eval_only_domains]
    else:
        tr, ev = split_holdout(rows, domains, args.seed, by=args.split_by)
    stain_ref = None
    if args.stainnorm:
        from PIL import Image

        from utils.stainnorm import to_lab

        mus, sds = [], []
        for r in tr[:500]:
            a = np.asarray(Image.open(r["path"]).convert("RGB"))
            lab = to_lab(a.astype(np.float32))
            mus.append(lab.reshape(-1, 3).mean(0))
            sds.append(lab.reshape(-1, 3).std(0))
        stain_ref = (np.mean(mus, 0), np.mean(sds, 0))
    ztr, ytr, dtr = feats(net, tr, device, stain_ref=stain_ref)
    ds_ev = CellDataset(ev, cell_size=224, train=False, stain_ref=stain_ref)
    ds_ev.pixaug = False
    ds_ev.style_aug = False
    zev, yev, dev = feats(net, ev, device, adabn=bool(args.adabn))
    ytr_b = (ytr > 0).astype(int) if n_cls == 2 else ytr.copy()
    yev_b = (yev > 0).astype(int) if n_cls == 2 else yev.copy()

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

    def standardize(z, d, lam, mu_n=None, sg_n=None):
        if lam >= 99:
            return z
        mu, sg = (mu_n, sg_n) if mu_n is not None else dstats[d]
        s = (z - mu) / sg
        alpha = att.pow(lam)
        return s * (alpha + (1 - alpha) * sg) + (1 - alpha) * mu

    def coral_align(z_t, src_pool):
        zs_all = torch.cat([ztr[dtr == dd] for dd in src_pool])
        mu_s = zs_all.mean(0)
        zs0 = zs_all - mu_s
        cov_s = (zs0.T @ zs0) / max(len(zs0) - 1, 1) + 1e-3 * torch.eye(zs0.shape[1])
        zt0 = z_t - z_t.mean(0)
        cov_t = (zt0.T @ zt0) / max(len(zt0) - 1, 1) + 1e-3 * torch.eye(zt0.shape[1])
        et, evt = torch.linalg.eigh(cov_t)
        wt = evt @ torch.diag(et.clamp_min(1e-4).rsqrt()) @ evt.T
        es, evs = torch.linalg.eigh(cov_s)
        ws = evs @ torch.diag(es.clamp_min(1e-4).sqrt()) @ evs.T
        return (zt0 @ wt @ ws) + mu_s

    def metrics(yt, pred, score):
        r = {
            "bacc": float(balanced_accuracy_score(yt, pred)),
            "f1": float(f1_score(yt, pred, average="macro", zero_division=0)),
        }
        if n_cls == 2 and score is not None:
            r["auc"] = float(roc_auc_score(yt, score))
        return r

    lam_tags = [("raw", 99.0), ("coral", -1.0)] + [(str(l), l) for l in args.lams]

    def target_stats(target, mt, n_anchor=0):
        """Return (mu, sg) for anchoring target features."""
        if args.anchor_mode == "eval_batch":
            return zev[mt].mean(0), zev[mt].std(0) + 1e-5
        idx_t = np.where(dtr == target)[0]
        if len(idx_t) == 0:
            # locked external target: no train rows; anchor from the
            # unlabelled eval batch itself (deployment semantics)
            return zev[mt].mean(0), zev[mt].std(0) + 1e-5
        if n_anchor > 0 and n_anchor < len(idx_t):
            rng_a = random.Random(args.seed + 17)
            sub = rng_a.sample(list(idx_t), n_anchor)
            return ztr[sub].mean(0), ztr[sub].std(0) + 1e-5
        return dstats[target]

    results = {}
    ens_scores = {}
    for anchor in anchor_domains:
        ma = dtr == anchor
        if ma.sum() == 0:
            continue
        protos = {}
        for tag, lam in lam_tags:
            if tag == "coral":
                zs_a = coral_align(
                    ztr[ma], [d for d in domains if d != anchor and d in dstats]
                )
            else:
                zs_a = standardize(ztr[ma], anchor, lam)
            protos[tag] = torch.stack(
                [zs_a[ytr_b[ma] == c].mean(0) for c in range(n_cls)]
            )
        for target in domains:
            if target == anchor:
                continue
            mt = dev == target
            if mt.sum() == 0:
                continue
            row = {}
            variants = (
                [("all", 0)]
                if args.anchor_sizes == [0]
                else [(str(n), n) for n in args.anchor_sizes]
            )
            for v_tag, n_anchor in variants:
                mu_n, sg_n = target_stats(target, mt, n_anchor)
                sub = {}
                for tag, lam in lam_tags:
                    if tag == "coral":
                        st = coral_align(
                            zev[mt], [d for d in domains if d != target and d in dstats]
                        )
                        # prototypes in coral space: align source anchor cells
                        # with target as "source pool" is the other domains;
                        # approximate: build protos from aligned train cells
                        zs_a = coral_align(
                            ztr[ma], [d for d in domains if d != anchor and d in dstats]
                        )
                        pr = torch.stack(
                            [zs_a[ytr_b[ma] == c].mean(0) for c in range(n_cls)]
                        )
                    else:
                        st = standardize(zev[mt], target, lam, mu_n, sg_n)
                        pr = protos[tag]
                    pred = torch.cdist(st, pr).argmin(1).numpy()
                    score = None
                    if n_cls == 2:
                        wdir = pr[1] - pr[0]
                        score = ((st - pr[0]) @ wdir).numpy()
                    sub[tag] = metrics(yev_b[mt], pred, score)
                    if args.ensemble and tag != "raw" and lam >= 0:
                        s2 = score if score is not None else None
                        if s2 is None:
                            s2 = -torch.cdist(st, pr).min(1).values.numpy()
                        s2 = (s2 - s2.mean()) / (s2.std() + 1e-8)
                        ens_scores.setdefault((target, tag), []).append(s2)
                row[v_tag] = sub
            with torch.no_grad():
                lh = net.cls_head(zev[mt].to(device)).cpu().numpy()
            row["learned_raw"] = metrics(
                yev_b[mt], lh.argmax(1), lh[:, 1] if lh.shape[1] == 2 else None
            )
            results[f"{anchor}->{target}"] = row
            print(f"{anchor}->{target}", json.dumps(row.get("all", row)), flush=True)

    if args.ensemble and ens_scores:
        ens = {}
        for (target, tag), lst in ens_scores.items():
            mean_sc = np.mean(lst, axis=0)
            mt = dev == target
            pred = (mean_sc > 0).astype(int)
            ens.setdefault(target, {})[tag] = metrics(
                yev_b[mt], pred, mean_sc if n_cls == 2 else None
            )
        results["ensemble"] = ens
        for t, tags in ens.items():
            print("ENS", t, json.dumps(tags), flush=True)

    # ---------- bag-level aggregation ----------
    # rebuild per-cell scores for chosen tags, aggregate by bag
    bag_results = {}
    if args.bag_level:
        from collections import defaultdict

        variants = [("all", 0)] + [(f"n{n}", n) for n in args.anchor_sizes]
        bags = defaultdict(dict)
        saved_scores = {}
        for anchor in anchor_domains:
            ma = dtr == anchor
            if ma.sum() == 0:
                continue
            protos = {}
            for tag, lam in lam_tags:
                if tag == "coral":
                    zs_a = coral_align(
                        ztr[ma], [d for d in domains if d != anchor and d in dstats]
                    )
                else:
                    zs_a = standardize(ztr[ma], anchor, lam)
                protos[tag] = torch.stack(
                    [zs_a[ytr_b[ma] == c].mean(0) for c in range(n_cls)]
                )
            for target in domains:
                if target == anchor:
                    continue
                mt = dev == target
                if mt.sum() == 0:
                    continue
                srcs_t = [ev[i]["src"] for i in np.where(mt)[0]]
                sub_by_var = {}
                for v_tag, n_anchor in variants:
                    mu_n, sg_n = target_stats(target, mt, n_anchor)
                    sub = {}
                    for tag, lam in lam_tags:
                        if tag == "coral":
                            st = coral_align(
                                zev[mt],
                                [d for d in domains if d != target and d in dstats],
                            )
                            zs_a = coral_align(
                                ztr[ma],
                                [d for d in domains if d != anchor and d in dstats],
                            )
                            pr = torch.stack(
                                [zs_a[ytr_b[ma] == c].mean(0) for c in range(n_cls)]
                            )
                        else:
                            st = standardize(zev[mt], target, lam, mu_n, sg_n)
                            pr = protos[tag]
                        if n_cls == 2:
                            wdir = pr[1] - pr[0]
                            sc = ((st - pr[0]) @ wdir).numpy()
                        else:
                            sc = -torch.cdist(st, pr).min(1).values.numpy()
                        sub[tag] = sc
                    sub_by_var[v_tag] = sub
                bags.setdefault(target, {})[anchor] = (sub_by_var, srcs_t, yev_b[mt])
        for target, anchors in bags.items():
            row = {}
            # pooled over anchors: average z-scored cell scores per tag
            srcs_t = None
            yts0 = None
            for anchor, (sub_by_var, srcs, yt) in anchors.items():
                srcs_t = srcs
                yts0 = yt
            for v_tag, _ in variants:
                tag_scores = defaultdict(list)
                for anchor, (sub_by_var, _, _) in anchors.items():
                    for tag, sc in sub_by_var[v_tag].items():
                        z = (sc - sc.mean()) / (sc.std() + 1e-8)
                        tag_scores[tag].append(z)
                for tag, zs_list in tag_scores.items():
                    sc = np.mean(zs_list, axis=0)
                    if yts0 is None or srcs_t is None:
                        continue
                    key_sfx = "" if v_tag == "all" else f"_{v_tag}"
                    saved_scores[f"{target}__{tag}__cell{key_sfx}"] = sc
                    bag_scores_list = []
                    bag_labels_list = []
                    # aggregate per bag; label = any-abnormal in bag (screening
                    # semantics: flag the field if any abnormal cell is found)
                    agg = defaultdict(list)
                    for s_, src_ in zip(sc, srcs_t):
                        agg[bag_key(target, src_)].append(s_)
                    bag_scores = np.array(
                        [0.5 * np.mean(v) + 0.5 * np.max(v) for v in agg.values()]
                    )
                    any_ab = []
                    for b in agg:
                        idx = [
                            i for i, s2 in enumerate(srcs_t) if bag_key(target, s2) == b
                        ]
                        any_ab.append(max(yts0[idx]) if yts0 is not None else 0)
                    bag_labels = np.array(any_ab)
                    if len(np.unique(bag_labels)) < 2:
                        continue
                    auc = (
                        roc_auc_score(bag_labels, bag_scores)
                        if n_cls == 2
                        else float("nan")
                    )
                    thr = np.quantile(bag_scores, 1 - bag_labels.mean())
                    pred = (bag_scores > thr).astype(int)
                    mkey = tag if v_tag == "all" else f"{tag}@{v_tag}"
                    row[mkey] = {
                        "n_bags": len(agg),
                        "n_pos_bags": int(bag_labels.sum()),
                        "auc": float(auc),
                        "bacc": float(balanced_accuracy_score(bag_labels, pred)),
                    }
                    saved_scores[f"{target}__{tag}__bags{key_sfx}"] = bag_scores
                    saved_scores[f"{target}__{tag}__baglab{key_sfx}"] = bag_labels
            bag_results[target] = row
            print("BAG", target, json.dumps(row), flush=True)
        results["bag_level"] = bag_results
        if saved_scores:
            np.savez_compressed(out / "scores.npz", **saved_scores)

    if args.dump_z:
        np.savez_compressed(
            args.dump_z,
            ztr=ztr.numpy(),
            ytr=ytr,
            dtr=dtr,
            zev=zev.numpy(),
            yev=yev,
            dev=dev,
            src_tr=np.array([r["src"] for r in tr]),
            src_ev=np.array([r["src"] for r in ev]),
            att=att.numpy(),
        )

    with open(out / "proto_eval.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
