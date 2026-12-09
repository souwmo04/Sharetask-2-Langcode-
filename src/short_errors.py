"""Short-prompt error study (analysis only; nothing here is used for prediction).

1. Question vs imperative form of short (<200 char) dev prompts, error rates.
2. Nearest train neighbours (char 3-5 TF-IDF) of short errors vs short correct prompts.
3. Opposite-label minimal pairs inside dev (sim > 0.6): error rate with and without a twin,
   and whether both members of a pair are wrong.

  python -I -X utf8 src/short_errors.py      (needs experiments/errors_qwen35_gemma3_qwen3.csv from analyze_errors.py)
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_split  # noqa: E402


def main():
    tr = load_split("train").drop_duplicates("prompt").reset_index(drop=True)
    dev = load_split("dev").drop_duplicates("prompt").reset_index(drop=True)
    e = pd.read_csv(os.path.join(ROOT, "experiments", "errors_qwen35_gemma3_qwen3.csv")).set_index("id")
    dev["err"] = dev.id.isin(e.index)
    dev["mw"] = dev.id.map(e.models_wrong).fillna(0)
    short = (dev.prompt.str.len() < 200).values

    q = dev.prompt.str.contains(r"[?？؟]").values
    for name, m in [("question", q & short), ("imperative", ~q & short)]:
        print(f"short {name:10s}: n {m.sum():5d}, errors {dev.err[m].sum():4d} ({100 * dev.err[m].mean():.1f}%)")

    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    X = v.fit_transform(tr.prompt)
    dist, idx = NearestNeighbors(n_neighbors=5, metric="cosine").fit(X).kneighbors(v.transform(dev.prompt[short]))
    sd = dev[short].copy()
    sd["sim1"] = 1 - dist[:, 0]
    sd["nn1"] = tr.y.values[idx[:, 0]] == sd.y.values
    for name, m in [("short errors, all 3 wrong", sd.mw == 3), ("short correct", ~sd.err)]:
        s = sd[m]
        print(f"{name:26s} n {len(s):5d} | top-1 train sim {s.sim1.mean():.2f} | top-1 train label = gold {100 * s.nn1.mean():.0f}%")

    v2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    D = v2.fit_transform(dev.prompt)
    S = (D @ D.T).tocsr()
    y, err = dev.y.values, dev.err.values
    has, both = np.zeros(len(dev), bool), 0
    for i in np.where(dev.prompt.str.len() < 300)[0]:
        r = S.getrow(i)
        keep = (r.indices != i) & (y[r.indices] != y[i])
        if keep.any():
            j = r.indices[keep][np.argmax(r.data[keep])]
            if S[i, j] > 0.6:
                has[i] = True
                both += err[i] and err[j]
    m = dev.prompt.str.len().values < 300
    print(f"short dev prompts with an opposite-label twin in dev: {has.sum()} | error rate {100 * err[has].mean():.1f}% "
          f"vs {100 * err[m & ~has].mean():.1f}% without | errors {err[has].sum()}, pairs with both members wrong {both // 2}")


if __name__ == "__main__":
    main()
