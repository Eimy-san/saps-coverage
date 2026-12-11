import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

METHODS = ["erm", "coral", "dann", "our"]


def run_one(cmd):
    print("RUN", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--train_domains", nargs="+", required=True)
    ap.add_argument("--eval_domains", nargs="+", required=True)
    ap.add_argument("--lams", nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--seeds", nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--root", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    for method, lam, seed in itertools.product(args.methods, args.lams, args.seeds):
        if method != "our" and lam != args.lams[0] and seed != args.seeds[0]:
            continue
        name = f"{method}_lam{lam}_seed{seed}"
        out = root / name
        if (out / "results.json").exists():
            print("SKIP", name)
            continue
        cmd = [
            sys.executable,
            str(Path(__file__).parent / "train_cell.py"),
            "--manifests",
            *args.manifests,
            "--train_domains",
            *args.train_domains,
            "--eval_domains",
            *args.eval_domains,
            "--method",
            method,
            "--lam",
            str(lam),
            "--seed",
            str(seed),
            "--epochs",
            str(args.epochs),
            "--out",
            str(out),
        ]
        rc = run_one(cmd)
        print("DONE", name, "rc", rc, flush=True)


if __name__ == "__main__":
    main()
