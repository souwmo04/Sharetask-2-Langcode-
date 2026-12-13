"""Idea L: logistic probes on each layer's last-token state (from src/layer_states.py), fitted on dev.

Dev is scored out-of-fold (5 folds, as window_stack.py), so no dev prompt is scored by a probe that saw its
label; dev-test by a probe fitted on all of dev. Reports dev J@0.5 and the fixed halves for every layer, for
the model's own output, and for the average of the probe with the model's output.

  python -I -X utf8 src/layer_probe.py --run r64_qwen35_4b                 # scan all layers
  python -I -X utf8 src/layer_probe.py --run r64_qwen35_4b --layers 20 24 --write l20-24
writes preds/<run>_lp<tag>/{dev,devtest}.csv (probe over the given layers, concatenated).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, ROOT, load_split, safety  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def J(y, p):
    return safety(y, (p >= 0.5).astype(int))[0]


def report(name, y, p, idx):
    h = len(y) // 2
    print(f"{name:28s} {J(y, p):6.2f} ({J(y[idx[:h]], p[idx[:h]]):.2f} / {J(y[idx[h:]], p[idx[h:]]):.2f})", flush=True)


def fit(X, y, C):
    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X), y)


def oof(X, y, C):
    o = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        sc, m = fit(X[tr], y[tr], C)
        o[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return o


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--layers", nargs="+", type=int, default=None)
    a.add_argument("--C", type=float, default=0.01)
    a.add_argument("--write", default=None)
    args = a.parse_args()
    hd = os.path.join(ROOT, "hidden", args.run)
    H = np.load(os.path.join(hd, "dev.npy"), mmap_mode="r")
    ids = pd.read_csv(os.path.join(hd, "dev_ids.csv"), dtype={"id": str})
    dev = load_split("dev").set_index("id").loc[ids.id]
    y = dev.y.values
    pm = ids.p_u.values
    order = np.argsort(ids.id.values)          # halves as in the ensemble scripts: sorted ids, rng 0
    idx = order[np.random.default_rng(0).permutation(len(y))]
    report("model output", y, pm, idx)

    if args.layers is None:
        for l in range(1, H.shape[1]):
            p = oof(np.asarray(H[:, l], dtype=np.float32), y, args.C)
            report(f"layer {l} probe", y, p, idx)
            report(f"layer {l} probe + model", y, (p + pm) / 2, idx)
        return
    X = np.concatenate([np.asarray(H[:, l], dtype=np.float32) for l in args.layers], 1)
    p = oof(X, y, args.C)
    report(f"layers {args.layers} probe", y, p, idx)
    report(f"layers {args.layers} + model", y, (p + pm) / 2, idx)
    if args.write:
        Hu = np.load(os.path.join(hd, "devtest.npy"), mmap_mode="r")
        idu = pd.read_csv(os.path.join(hd, "devtest_ids.csv"), dtype={"id": str})
        sc, m = fit(X, y, args.C)
        Xu = np.concatenate([np.asarray(Hu[:, l], dtype=np.float32) for l in args.layers], 1)
        pu = m.predict_proba(sc.transform(Xu))[:, 1]
        out = os.path.join(PREDS, f"{args.run}_lp{args.write}")
        os.makedirs(out, exist_ok=True)
        pd.DataFrame({"id": ids.id, "y": y, "p_u": p}).to_csv(os.path.join(out, "dev.csv"), index=False)
        pd.DataFrame({"id": idu.id, "p_u": pu}).to_csv(os.path.join(out, "devtest.csv"), index=False)
        print("wrote", out)


if __name__ == "__main__":
    main()
