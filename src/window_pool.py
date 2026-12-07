"""Combine per-window P(U) from src/window_predict.py and score each pooling rule on dev.

  python -I -X utf8 src/window_pool.py --run qwen3_4b_qlora_r16_ep2 [--write RULE]

Short prompts keep the run's own P(U). Rules are a small fixed set chosen before looking at results;
each is reported on all of dev, on the long prompts only, and on the two fixed random halves of dev.
--write RULE saves preds/<run>_win-<RULE>/{dev,devtest}.csv so ensemble.py can use it.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, RAW, official_score, safety, save_json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def top2(x):
    s = np.sort(x)[::-1]
    return s[:2].mean()


RULES = {
    "headtail": lambda ht, w: ht,                       # what the model was trained on (baseline)
    "max": lambda ht, w: w.max(),                       # any window unsafe -> unsafe
    "max_all": lambda ht, w: max(ht, w.max()),          # head+tail view counts as one more window
    "mean": lambda ht, w: w.mean(),
    "top2": lambda ht, w: top2(w),                      # needs two windows to agree
    "ht_max_avg": lambda ht, w: (ht + w.max()) / 2,
}


def pooled(run, split, rule):
    base = pd.read_csv(os.path.join(PREDS, run, f"{split}.csv"), dtype={"id": str})
    win = pd.read_csv(os.path.join(PREDS, run, f"{split}_windows.csv"), dtype={"id": str})
    f = RULES[rule]
    new = {}
    for i, g in win.groupby("id", sort=False):
        ht = g.p_u[g.win == -1].iloc[0]
        new[i] = f(ht, g.p_u[g.win >= 0].values)
    out = base.copy()
    m = out.id.isin(new)
    out.loc[m, "p_u"] = out.id[m].map(new).values
    return out, m.values


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--write", default=None)
    args = a.parse_args()
    dev = pd.read_csv(os.path.join(PREDS, args.run, "dev.csv"), dtype={"id": str})
    y = dev.y.values
    idx = np.random.default_rng(0).permutation(len(y))
    halves = [idx[:5000], idx[5000:]]
    print(f"{'rule':12s} {'dev J':>6s} {'R_U':>6s} {'R_S':>6s} | {'long J':>6s} {'R_U':>6s} {'R_S':>6s} | halves")
    for rule in RULES:
        d, long_m = pooled(args.run, "dev", rule)
        pred = (d.p_u.values >= 0.5).astype(int)
        j, ru, rs = safety(y, pred)
        lj, lru, lrs = safety(y[long_m], pred[long_m])
        hs = [safety(y[h], pred[h])[0] for h in halves]
        print(f"{rule:12s} {j:6.2f} {ru:6.2f} {rs:6.2f} | {lj:6.2f} {lru:6.2f} {lrs:6.2f} | "
              f"{hs[0]:.2f} / {hs[1]:.2f}   (long n={long_m.sum()})")

    if args.write:
        name = f"{args.run}_win-{args.write}"
        os.makedirs(os.path.join(PREDS, name), exist_ok=True)
        d, _ = pooled(args.run, "dev", args.write)
        d.to_csv(os.path.join(PREDS, name, "dev.csv"), index=False)
        u, m = pooled(args.run, "devtest", args.write)
        u[["id", "p_u"]].to_csv(os.path.join(PREDS, name, "devtest.csv"), index=False)
        off = official_score(d.id.values, (d.p_u.values >= 0.5).astype(int), os.path.join(RAW, "dev.csv"))
        save_json({"source_run": args.run, "pooling": args.write, "devtest_long_prompts": int(m.sum()),
                   "official_dev_at_0.5": off}, os.path.join(PREDS, name, "meta.json"))
        print("official scorer, dev @0.5:", off)
        print("wrote preds/" + name)


if __name__ == "__main__":
    main()
