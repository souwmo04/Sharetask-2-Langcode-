"""Experiment G2: letter-puzzle decoding and youranswer turn views, on top of G0 (ASCII decoding).

For each member, start from <run>_winstack_dec (G0) and, for the affected prompts only, replace P(U) by
  puzzle:  the decoded-puzzle view ('acro')
  turns:   first turn, last turn, mean of both, or mean of original + both
Prints ensemble dev J, halves and errors on each subset.

  python -I -X utf8 src/eval_decoded_g2.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, load_split  # noqa: E402

MEMBERS = [("qwen35_4b_qlora_r16_winstack_dec", "qwen35_4b_qlora_r16"),
           ("gemma3_4b_qlora_r16_winstack_dec", "gemma3_4b_qlora_r16"),
           ("qwen3_4b_qlora_r16_ep2_winstack_dec", "qwen3_4b_qlora_r16_ep2")]
TURN_RULES = ["orig", "turn_first", "turn_last", "mean_first_last", "mean_orig_first_last"]


def J(p, y, i):
    yy, pr = y[i], p[i] >= 0.5
    return 100 * ((pr & (yy == 1)).sum() / (yy == 1).sum() + (~pr & (yy == 0)).sum() / (yy == 0).sum()) - 100


def member(split, ids, win_run, base_run, puzzle, turn_rule):
    p = pd.read_csv(os.path.join(PREDS, win_run, f"{split}.csv"), dtype={"id": str}).set_index("id").p_u.reindex(ids)
    d = pd.read_csv(os.path.join(PREDS, base_run, f"{split}_dec2.csv"), dtype={"id": str})
    v = {k: g.set_index("id").p_u for k, g in d.groupby("view")}
    p = p.copy()
    if puzzle and "acro" in v:
        p.loc[v["acro"].index] = v["acro"].values
    if turn_rule != "orig":
        f, l = v["turn_first"], v["turn_last"].loc[v["turn_first"].index]
        new = {"turn_first": f, "turn_last": l, "mean_first_last": (f + l) / 2,
               "mean_orig_first_last": (p.loc[f.index] + f + l) / 3}[turn_rule]
        p.loc[new.index] = new.values
    return p.values


def ens(split, ids, puzzle, turn_rule):
    return np.mean([member(split, ids, w, b, puzzle, turn_rule) for w, b in MEMBERS], 0)


def main():
    dev = load_split("dev")
    y, ids = dev.y.values, dev.id.astype(str).values
    d = pd.read_csv(os.path.join(PREDS, MEMBERS[0][1], "dev_dec2.csv"), dtype={"id": str})
    acro = np.isin(ids, d[d.view == "acro"].id)
    turn = np.isin(ids, d[d.view == "turn_first"].id)
    perm = np.random.default_rng(0).permutation(len(y))
    H = [perm[:5000], perm[5000:]]
    A = np.arange(len(y))
    print(f"dev: {acro.sum()} puzzle prompts, {turn.sum()} parsed youranswer prompts")
    for puzzle in [False, True]:
        for tr in TURN_RULES:
            p = ens("dev", ids, puzzle, tr)
            e = (p >= 0.5) != (y == 1)
            print(f"puzzle={'on ' if puzzle else 'off'} turns={tr:21s} dev J {J(p, y, A):.2f} | halves "
                  f"{J(p, y, H[0]):.2f} / {J(p, y, H[1]):.2f} | errors: puzzle {e[acro].sum()}, youranswer {e[turn].sum()}")


if __name__ == "__main__":
    main()
