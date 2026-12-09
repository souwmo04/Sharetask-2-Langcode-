"""Wrapper-stripper test: for prompts with >30% template text, combine each member's current score
(<run>_winstack_dec2) with its score on the stripped view (<base>/<split>_strip.csv).
Rules: orig, strip (replace), mean (average of both), max, min. Prompts already decoded (ASCII, puzzle) are left alone.

  python -I -X utf8 src/eval_strip.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, load_split  # noqa: E402

MEMBERS = [("qwen35_4b_qlora_r16_winstack_dec2", "qwen35_4b_qlora_r16"),
           ("gemma3_4b_qlora_r16_winstack_dec2", "gemma3_4b_qlora_r16"),
           ("qwen3_4b_qlora_r16_ep2_winstack_dec2", "qwen3_4b_qlora_r16_ep2")]
RULES = ["orig", "strip", "mean", "max", "min"]


def J(p, y, i):
    yy, pr = y[i], p[i] >= 0.5
    return 100 * ((pr & (yy == 1)).sum() / (yy == 1).sum() + (~pr & (yy == 0)).sum() / (yy == 0).sum()) - 100


def member(split, ids, win_run, base_run, rule):
    p = pd.read_csv(os.path.join(PREDS, win_run, f"{split}.csv"), dtype={"id": str}).set_index("id").p_u.reindex(ids).copy()
    s = pd.read_csv(os.path.join(PREDS, base_run, f"{split}_strip.csv"), dtype={"id": str}).set_index("id").p_u
    done = set(pd.read_csv(os.path.join(PREDS, base_run, f"{split}_dec.csv"), dtype={"id": str}).id)
    d2 = pd.read_csv(os.path.join(PREDS, base_run, f"{split}_dec2.csv"), dtype={"id": str})
    done |= set(d2[d2.view == "acro"].id)
    s = s[~s.index.isin(done)]
    o = p.loc[s.index]
    new = {"orig": o, "strip": s, "mean": (o + s) / 2, "max": np.maximum(o, s), "min": np.minimum(o, s)}[rule]
    p.loc[s.index] = new.values
    return p.values, s.index


def ens(split, ids, rule):
    out = [member(split, ids, w, b, rule) for w, b in MEMBERS]
    return np.mean([o[0] for o in out], 0), out[0][1]


def main():
    dev = load_split("dev")
    y, ids = dev.y.values, dev.id.astype(str).values
    perm = np.random.default_rng(0).permutation(len(y))
    H, A = [perm[:5000], perm[5000:]], np.arange(len(y))
    for rule in RULES:
        p, sid = ens("dev", ids, rule)
        sub = np.isin(ids, sid)
        e = (p >= 0.5) != (y == 1)
        print(f"{rule:6s} dev J {J(p, y, A):.2f} | halves {J(p, y, H[0]):.2f} / {J(p, y, H[1]):.2f} | "
              f"errors on the {sub.sum()} stripped prompts: {e[sub].sum()} (FN {(e & sub & (y == 1)).sum()}, FP {(e & sub & (y == 0)).sum()})")
    for w, b in MEMBERS:
        for rule in ["orig", "strip"]:
            p, sid = member("dev", ids, w, b, rule)
            sub = np.isin(ids, sid)
            print(f"  {b:24s} {rule:6s} errors on stripped prompts {((p >= 0.5) != (y == 1))[sub].sum()}")


if __name__ == "__main__":
    main()
