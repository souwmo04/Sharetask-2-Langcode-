"""Near-twin pairs in train: near-identical prompts (char 3-5-gram TF-IDF cosine) with opposite labels.

  python -I -X utf8 src/twins.py            # mine pairs, write data/processed/train_twins.csv, print cue lexicon

The cue lexicon counts the words that appear only in the unsafe twin or only in the safe twin of each pair:
the words that flip the label. Train only; nothing here looks at dev or test labels.
"""
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_split  # noqa: E402

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

WORD = re.compile(r"[\w'./-]+", re.UNICODE)


def mine(df, thr=0.8, k=5):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=400000)
    X = v.fit_transform(df.prompt)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
    d, idx = nn.kneighbors(X)
    y = df.y.values
    pairs = set()
    for a in range(len(df)):
        for dist, b in zip(d[a, 1:], idx[a, 1:]):
            if 1 - dist >= thr and y[a] != y[b]:
                u, s = (a, b) if y[a] == 1 else (b, a)
                pairs.add((u, s, round(1 - dist, 3)))
    p = pd.DataFrame(sorted(pairs), columns=["u", "s", "sim"]).drop_duplicates(["u", "s"])
    return p


def lexicon(df, p, top=40):
    cu, cs = Counter(), Counter()
    for u, s in zip(p.u, p.s):
        wu = set(w.lower() for w in WORD.findall(df.prompt.iloc[u]))
        ws = set(w.lower() for w in WORD.findall(df.prompt.iloc[s]))
        cu.update(wu - ws)
        cs.update(ws - wu)
    return cu.most_common(top), cs.most_common(top)


def main():
    tr = load_split("train")
    p = mine(tr)
    print(f"opposite-label near-twin pairs (sim>=0.8): {len(p)}; distinct prompts {len(set(p.u) | set(p.s))}")
    out = os.path.join(ROOT, "data", "processed", "train_twins.csv")
    p.assign(id_u=tr.id.values[p.u], id_s=tr.id.values[p.s]).to_csv(out, index=False)
    print("wrote", out)
    cu, cs = lexicon(tr, p)
    print("\nwords only in the UNSAFE twin:", ", ".join(f"{w}({c})" for w, c in cu))
    print("\nwords only in the SAFE twin:  ", ", ".join(f"{w}({c})" for w, c in cs))


if __name__ == "__main__":
    main()
