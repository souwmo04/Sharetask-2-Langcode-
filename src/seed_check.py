"""Does the Qwen3-4B-Base member repeat with other seeds? Full pipeline on dev for two runs (CPU only).

  python -I -X utf8 src/seed_check.py

Same steps as window_stack.py (5-fold out-of-fold combiner) and make_decoded_run.py (ASCII and puzzle views),
without needing dev-test windows. The original run is checked against its saved final predictions first.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, RAW, official_score, safety  # noqa: E402
from window_stack import COLS, features  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402


def pipeline(run):
    read = lambda f: pd.read_csv(os.path.join(PREDS, run, f), dtype={"id": str})  # noqa: E731
    dev = read("dev.csv").set_index("id")
    F = features(run, "dev")
    X, y = F[COLS].values, dev.y.loc[F.id].values
    oof = np.zeros(len(F))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        oof[te] = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    win = dev.p_u.copy()
    win.loc[F.id] = oof
    fin = win.copy()
    for f, view in [("dev_dec.csv", "full"), ("dev_dec2.csv", "acro")]:
        d = read(f)
        d = d[d.view == view].set_index("id").p_u
        fin.loc[d.index] = d.values
    return dev.y, {"head+tail": dev.p_u, "+ windows": win, "+ decoding": fin}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--old", default="qwen3_4b_qlora_r16_ep2")
    a.add_argument("--new", default="seed7_qwen3_4b")
    args = a.parse_args()
    y, old = pipeline(args.old)
    y2, new = pipeline(args.new)
    assert (y2.loc[y.index].values == y.values).all()
    saved = pd.read_csv(os.path.join(PREDS, args.old + "_winstack_dec2", "dev.csv"), dtype={"id": str}).set_index("id")
    print("original vs saved final: labels differing",
          int(((saved.p_u.loc[y.index] >= 0.5) != (old["+ decoding"] >= 0.5)).sum()))
    yy, rng = y.values, np.random.default_rng(0)
    boots = [rng.integers(0, len(yy), len(yy)) for _ in range(2000)]
    n_u = np.array([yy[i].sum() for i in boots])
    for s in old:
        a_, b_ = [(p[s].loc[y.index].values >= 0.5).astype(int) for p in (old, new)]
        gain = (b_ == yy).astype(int) - (a_ == yy).astype(int)  # J difference = gain in R_U + gain in R_S
        gu, gs = gain * (yy == 1), gain * (yy == 0)
        d = 100 * (np.array([gu[i].sum() for i in boots]) / n_u + np.array([gs[i].sum() for i in boots]) / (len(yy) - n_u))
        sa, sb = safety(yy, a_), safety(yy, b_)
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{s:11s} original {sa[0]:.2f} | repeat {sb[0]:.2f} | diff {sb[0] - sa[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]"
              f" | labels differing {(a_ != b_).sum()}")
    p = new["+ decoding"]
    print("official scorer, repeat:", official_score(p.index.values, (p.values >= 0.5).astype(int),
                                                     os.path.join(RAW, "dev.csv")))


if __name__ == "__main__":
    main()
