"""Break down dev results by script and by prompt length.

  python src/analyze.py --name bert_base_baseline [--thr 0.5]

The script of a prompt is a heuristic (first non-Latin script found); the task does not give it.
The language/form split (code-mixed vs transliterated) is not available, so it is not reported here.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, best_threshold, load_split, safety  # noqa: E402

SCRIPTS = [("kana(ja)", "぀-ヿ"), ("hangul(ko)", "가-힯ᄀ-ᇿ"), ("cjk(zh)", "一-鿿"),
           ("arabic", "؀-ۿ"), ("hebrew", "֐-׿"), ("bengali", "ঀ-৿"),
           ("devanagari(hi)", "ऀ-ॿ"), ("tamil", "஀-௿"), ("thai", "฀-๿"),
           ("cyrillic(ru)", "Ѐ-ӿ")]


def script_of(s):
    for name, rng in SCRIPTS:
        if re.search(f"[{rng}]", s):
            return name
    return "latin-only"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--thr", type=float, default=None)
    args = a.parse_args()
    p = pd.read_csv(os.path.join(PREDS, args.name, "dev.csv"), dtype={"id": str})
    dev = load_split("dev").merge(p[["id", "p_u"]], on="id")
    thr = args.thr if args.thr is not None else best_threshold(dev.y, dev.p_u)[0]
    dev["pred"] = (dev.p_u >= thr).astype(int)
    dev["script"] = dev.prompt.map(script_of)
    dev["len_bin"] = pd.cut(dev.prompt.str.len(), [0, 100, 300, 1000, 3000, 10**6],
                            labels=["<=100", "101-300", "301-1k", "1k-3k", ">3k"])
    j, ru, rs = safety(dev.y, dev.pred)
    print(f"{args.name} @ thr {thr:.3f}: J {j:.2f} R_U {ru:.2f} R_S {rs:.2f} (n={len(dev)})\n")
    for col in ("script", "len_bin"):
        rows = []
        for k, g in dev.groupby(col, observed=True):
            if g.y.nunique() < 2:
                continue
            j, ru, rs = safety(g.y, g.pred)
            rows.append({col: k, "n": len(g), "J": round(j, 2), "R_U": round(ru, 2), "R_S": round(rs, 2),
                         "errors": int((g.y != g.pred).sum())})
        print(pd.DataFrame(rows).sort_values("J").to_string(index=False), "\n")


if __name__ == "__main__":
    main()
