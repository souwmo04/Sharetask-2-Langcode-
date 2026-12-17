"""Average P(U) of several runs and write a checked submission.

  python src/ensemble.py --names xlmr_large_512ht mdeberta_base_512ht [--weights 1 1] [--thr 0.5] [--split devtest]

Prints the dev score of the average (official scorer) and writes
submissions/ens__<names>__<split>.zip with the official format check.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, RAW, SUBS, official_score, safety, write_submission  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def load(name, split):
    return pd.read_csv(os.path.join(PREDS, name, f"{split}.csv"), dtype={"id": str})


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--names", nargs="+", required=True)
    a.add_argument("--weights", nargs="+", type=float, default=None)
    a.add_argument("--thr", type=float, default=0.5)
    a.add_argument("--split", default="devtest")
    args = a.parse_args()
    w = np.array(args.weights or [1.0] * len(args.names))
    w = w / w.sum()

    with_dev = [n for n in args.names if os.path.exists(os.path.join(PREDS, n, "dev.csv"))]
    if len(with_dev) < len(args.names):  # runs trained on train+dev have no honest dev scores
        print("no dev scores for:", [n for n in args.names if n not in with_dev], "-> dev check skipped")
    devs = [load(n, "dev") for n in with_dev] if len(with_dev) == len(args.names) else []
    for d in devs[1:]:
        assert (d.id.values == devs[0].id.values).all(), "dev ids differ between runs"
    if devs:
        y = devs[0].y.values
        p_dev = sum(wi * d.p_u.values for wi, d in zip(w, devs))
        for n, d in zip(args.names, devs):
            j, ru, rs = safety(y, (d.p_u.values >= args.thr).astype(int))
            print(f"  {n:30s} dev J {j:.2f} (R_U {ru:.2f}, R_S {rs:.2f})")
        print("ensemble, official scorer on dev:",
              official_score(devs[0].id.values, (p_dev >= args.thr).astype(int), os.path.join(RAW, "dev.csv")))

    unls = [load(n, args.split) for n in args.names]
    for u in unls[1:]:
        assert (u.id.values == unls[0].id.values).all(), f"{args.split} ids differ between runs"
    p = sum(wi * u.p_u.values for wi, u in zip(w, unls))
    tag = "" if args.weights is None else "__w" + "-".join(f"{v:g}" for v in args.weights)
    stem = "+".join(args.names)
    if len(stem) > 150:   # Windows paths stop at 260 characters
        stem = f"{len(args.names)}models_" + "+".join(n.replace("_winstack_dec2", "")[:12] for n in args.names)
    zp = os.path.join(SUBS, f"ens__{stem}{tag}__{args.split}.zip")
    print(write_submission(unls[0].id.values, (p >= args.thr).astype(int), zp, os.path.join(RAW, f"{args.split}.csv")))
    print("zip:", zp)


if __name__ == "__main__":
    main()
