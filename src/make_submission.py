"""Turn saved probabilities into a checked Codabench zip.

  python src/make_submission.py --name bert_base_baseline            # threshold tuned on dev
  python src/make_submission.py --name bert_base_baseline --thr 0.5  # fixed threshold
  python src/make_submission.py --name X --split test                # Test phase

Writes submissions/<name>__<split>__thr<thr>.zip and prints the official format check.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, RAW, SUBS, best_threshold, write_submission  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--split", default="devtest")
    a.add_argument("--thr", type=float, default=None, help="default: J-optimal threshold on preds/<name>/dev.csv")
    args = a.parse_args()

    d = os.path.join(PREDS, args.name)
    if args.thr is None:
        dev = pd.read_csv(os.path.join(d, "dev.csv"))
        thr, j, ru, rs = best_threshold(dev.y.values, dev.p_u.values)
        print(f"dev-tuned threshold {thr:.4f}: dev J {j:.2f} (R_U {ru:.2f}, R_S {rs:.2f}) [optimistic: tuned on dev]")
    else:
        thr = args.thr
    unl = pd.read_csv(os.path.join(d, f"{args.split}.csv"), dtype={"id": str})
    labels = (unl.p_u.values >= thr).astype(int)
    print(f"{args.split}: {len(unl)} prompts, predicted U {labels.sum()} ({100 * labels.mean():.1f}%)")
    zp = os.path.join(SUBS, f"{args.name}__{args.split}__thr{thr:.3f}.zip")
    print(write_submission(unl.id.values, labels, zp, os.path.join(RAW, f"{args.split}.csv")))
    print("zip:", zp)


if __name__ == "__main__":
    main()
