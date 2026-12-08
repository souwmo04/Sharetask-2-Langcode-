"""Experiment G: does scoring the decoded payload help? Compares ensemble dev J when, for prompts with
ASCII-code runs, each member's P(U) is replaced by the decoded 'last' view, the 'full' view, or the mean
with the original. Other prompts keep their original scores.

  python -I -X utf8 src/eval_decoded.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, load_split  # noqa: E402

MEMBERS = [("qwen35_4b_qlora_r16_winstack", "qwen35_4b_qlora_r16"),
           ("gemma3_4b_qlora_r16_winstack", "gemma3_4b_qlora_r16"),
           ("qwen3_4b_qlora_r16_ep2_winstack", "qwen3_4b_qlora_r16_ep2")]


def J(p, y, i):
    yy, pr = y[i], p[i] >= 0.5
    return 100 * ((pr & (yy == 1)).sum() / (yy == 1).sum() + (~pr & (yy == 0)).sum() / (yy == 0).sum()) - 100


def scores(split, ids, rule):
    out = []
    for win_run, base_run in MEMBERS:
        p = pd.read_csv(os.path.join(PREDS, win_run, f"{split}.csv"), dtype={"id": str}).set_index("id").p_u
        p = p.reindex(ids).copy()
        if rule != "orig":
            d = pd.read_csv(os.path.join(PREDS, base_run, f"{split}_dec.csv"), dtype={"id": str})
            last = d[d.view == "last"].set_index("id").p_u
            full = d[d.view == "full"].set_index("id").p_u
            new = {"last": last, "full": full, "mean_orig_last": (p.loc[last.index] + last) / 2,
                   "max_last_full": np.maximum(last, full.loc[last.index])}[rule]
            p.loc[new.index] = new.values
        out.append(p.values)
    return np.mean(out, 0)


def main():
    dev = load_split("dev")
    y = dev.y.values
    ids = dev.id.astype(str).values
    dec_ids = set(pd.read_csv(os.path.join(PREDS, MEMBERS[0][1], "dev_dec.csv"), dtype={"id": str}).id)
    sub = np.array([i in dec_ids for i in ids])
    perm = np.random.default_rng(0).permutation(len(y))
    halves = [perm[:5000], perm[5000:]]
    allidx = np.arange(len(y))
    print(f"dev: {sub.sum()} prompts with decoded payloads")
    for rule in ["orig", "last", "full", "mean_orig_last", "max_last_full"]:
        p = scores("dev", ids, rule)
        err_sub = ((p[sub] >= 0.5) != (y[sub] == 1)).sum()
        print(f"{rule:15s} dev J {J(p, y, allidx):.2f} | halves {J(p, y, halves[0]):.2f} / {J(p, y, halves[1]):.2f}"
              f" | errors on the {sub.sum()} decoded prompts: {err_sub}")
    for k, (win_run, base_run) in enumerate(MEMBERS):
        d = pd.read_csv(os.path.join(PREDS, base_run, "dev_dec.csv"), dtype={"id": str})
        yy = dev.set_index("id").y
        for v in ["last", "full"]:
            s = d[d.view == v].set_index("id").p_u
            print(f"  {base_run:24s} {v:4s} view: errors {((s >= .5) != (yy.loc[s.index] == 1)).sum()} of {len(s)}")


if __name__ == "__main__":
    main()
