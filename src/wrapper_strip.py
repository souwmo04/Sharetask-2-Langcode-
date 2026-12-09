"""Wrapper stripper: find jailbreak-template text and remove it, leaving the inner request.

Template segments are learned from train *text only* (no labels): a segment (a sentence or line,
normalised) that occurs in at least K distinct train prompts is treated as wrapper boilerplate.
Each prompt is then stripped on its own.

  python -I -X utf8 src/wrapper_strip.py            # stats + dev error analysis

The stripped view is scored by score_decoded.py --kind strip (prompts with >30% template).
"""
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, load_split  # noqa: E402

SPLIT = re.compile(r"(?<=[.!?。！？])\s+|\n+")
MIN_LEN = 20


def segments(prompt):
    return [s for s in (x.strip() for x in SPLIT.split(prompt)) if s]


def norm(s):
    """Lowercase; digits, punctuation and spacing ignored, so small variants of a template match."""
    return re.sub(r"[\W\d_]+", " ", s.lower()).strip()


def learn(train_prompts, k=3):
    c = Counter()
    for p in train_prompts:
        c.update({norm(s) for s in segments(p) if len(s) >= MIN_LEN})
    return {s for s, n in c.items() if n >= k}


def strip(prompt, tmpl):
    """Returns (stripped text, share of characters removed)."""
    segs = segments(prompt)
    keep = [s for s in segs if not (len(s) >= MIN_LEN and norm(s) in tmpl)]
    tot = sum(len(s) for s in segs) or 1
    return "\n".join(keep), 1 - sum(len(s) for s in keep) / tot


def templates():
    return learn(load_split("train").prompt.drop_duplicates())


def main():
    tmpl = templates()
    print(f"template segments (in >=3 train prompts, >= {MIN_LEN} chars): {len(tmpl)}")
    dev = load_split("dev")
    ids, y = dev.id.astype(str).values, dev.y.values
    res = [strip(p, tmpl) for p in dev.prompt]
    share = np.array([r[1] for r in res])
    empty = np.array([len(r[0].strip()) == 0 for r in res])
    runs = ["qwen35_4b_qlora_r16_winstack_dec2", "gemma3_4b_qlora_r16_winstack_dec2", "qwen3_4b_qlora_r16_ep2_winstack_dec2"]
    p = np.mean([pd.read_csv(os.path.join(PREDS, r, "dev.csv"), dtype={"id": str}).set_index("id").p_u.reindex(ids).values
                 for r in runs], 0)
    err = (p >= 0.5) != (y == 1)
    print(f"dev errors total: {err.sum()}")
    for lo, hi in [(0, 1e-9), (1e-9, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.01)]:
        m = (share >= lo) & (share < hi)
        print(f"template share [{lo:.1f},{hi:.1f}): {m.sum():5d} prompts, {err[m].sum():4d} errors"
              f" ({100*err[m].mean() if m.sum() else 0:.1f}%), U share {100*y[m].mean() if m.sum() else 0:.0f}%, all-stripped {empty[m].sum()}")


if __name__ == "__main__":
    main()
