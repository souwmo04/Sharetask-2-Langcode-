"""Learned window pooling for long prompts (idea 1, version 2).

Fixed pooling rules hurt (see window_pool.py): a single window read out of context often looks unsafe.
Instead, a small logistic-regression combiner reads the window scores of ONE prompt (head+tail, first,
last, middle mean, max, mean, share of windows >= 0.5, number of windows) and outputs its P(U).
It is fitted on labelled dev prompts only; dev is scored out-of-fold (5-fold, so no dev prompt is
scored by a combiner that saw its label) and dev-test by a combiner fitted on all of dev.
Each prompt is still scored on its own features; nothing is shared between test prompts.

  python -I -X utf8 src/window_stack.py --run qwen3_4b_qlora_r16_ep2
writes preds/<run>_winstack/{dev,devtest}.csv (short prompts keep the run's own P(U)).

For a model trained on train+dev (no honest dev scores of its own), fit the combiner on the dev windows of
the matching train-only run and apply it to this run's dev-test windows:
  python -I -X utf8 src/window_stack.py --run final_qwen35_4b_trdev --fit_run qwen35_4b_qlora_r16
writes preds/<run>_winstack/devtest.csv only.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, RAW, official_score, safety, save_json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

COLS = ["ht", "first", "last", "mid", "mx", "mn", "frac", "logn"]


def logit(x):
    x = np.clip(x, 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


def features(run, split):
    w = pd.read_csv(os.path.join(PREDS, run, f"{split}_windows.csv"), dtype={"id": str})
    rows = []
    for i, g in w.groupby("id", sort=False):
        v = g[g.win >= 0].sort_values("win").p_u.values
        rows.append({"id": i, "ht": logit(g.p_u[g.win == -1].iloc[0]), "first": logit(v[0]), "last": logit(v[-1]),
                     "mid": logit(v[1:-1].mean() if len(v) > 2 else v.mean()), "mx": logit(v.max()),
                     "mn": logit(v.mean()), "frac": (v >= 0.5).mean(), "logn": np.log(len(v))})
    return pd.DataFrame(rows)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--C", type=float, default=1.0)
    a.add_argument("--fit_run", default=None, help="fit on this run's dev windows, apply to --run's dev-test windows")
    a.add_argument("--split", default="devtest", help="unlabelled split to score (devtest, or test in the test phase)")
    args = a.parse_args()
    if args.fit_run:
        return apply_only(args)
    dev = pd.read_csv(os.path.join(PREDS, args.run, "dev.csv"), dtype={"id": str})
    Fd = features(args.run, "dev")
    y = dev.set_index("id").y.loc[Fd.id].values
    X = Fd[COLS].values
    oof = np.zeros(len(Fd))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        oof[te] = LogisticRegression(C=args.C, max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    new_dev = dev.copy()
    new_dev.loc[new_dev.id.isin(Fd.id), "p_u"] = new_dev.id[new_dev.id.isin(Fd.id)].map(dict(zip(Fd.id, oof))).values

    full = LogisticRegression(C=args.C, max_iter=1000).fit(X, y)
    print("combiner weights:", dict(zip(COLS, np.round(full.coef_[0], 2))), "bias", round(full.intercept_[0], 2))
    unl = pd.read_csv(os.path.join(PREDS, args.run, f"{args.split}.csv"), dtype={"id": str})
    Fu = features(args.run, args.split)
    pu = full.predict_proba(Fu[COLS].values)[:, 1]
    unl.loc[unl.id.isin(Fu.id), "p_u"] = unl.id[unl.id.isin(Fu.id)].map(dict(zip(Fu.id, pu))).values

    yy = new_dev.y.values
    idx = np.random.default_rng(0).permutation(len(yy))
    for name, p in [("head+tail", dev.p_u.values), ("learned pooling", new_dev.p_u.values)]:
        pr = (p >= 0.5).astype(int)
        lm = dev.id.isin(Fd.id).values
        print(f"{name:16s} dev J {safety(yy, pr)[0]:.2f} | long-prompt J {safety(yy[lm], pr[lm])[0]:.2f} | halves "
              f"{safety(yy[idx[:5000]], pr[idx[:5000]])[0]:.2f} / {safety(yy[idx[5000:]], pr[idx[5000:]])[0]:.2f}")
    name = f"{args.run}_winstack"
    os.makedirs(os.path.join(PREDS, name), exist_ok=True)
    new_dev.to_csv(os.path.join(PREDS, name, "dev.csv"), index=False)
    unl.to_csv(os.path.join(PREDS, name, f"{args.split}.csv"), index=False)
    off = official_score(new_dev.id.values, (new_dev.p_u.values >= 0.5).astype(int), os.path.join(RAW, "dev.csv"))
    save_json({"source_run": args.run, "method": "logistic combiner over window scores, 5-fold OOF on dev",
               "C": args.C, "weights": dict(zip(COLS, full.coef_[0].round(4).tolist())),
               "official_dev_at_0.5": off}, os.path.join(PREDS, name, "meta.json"))
    print("official scorer, dev @0.5:", off)


def apply_only(args):
    dev = pd.read_csv(os.path.join(PREDS, args.fit_run, "dev.csv"), dtype={"id": str})
    Fd = features(args.fit_run, "dev")
    y = dev.set_index("id").y.loc[Fd.id].values
    full = LogisticRegression(C=args.C, max_iter=1000).fit(Fd[COLS].values, y)
    print(f"combiner fitted on {args.fit_run} dev windows:", dict(zip(COLS, np.round(full.coef_[0], 2))),
          "bias", round(full.intercept_[0], 2))
    unl = pd.read_csv(os.path.join(PREDS, args.run, f"{args.split}.csv"), dtype={"id": str})
    Fu = features(args.run, args.split)
    pu = full.predict_proba(Fu[COLS].values)[:, 1]
    m = unl.id.isin(Fu.id)
    before = (unl.p_u.values >= 0.5)
    unl.loc[m, "p_u"] = unl.id[m].map(dict(zip(Fu.id, pu))).values
    print(f"dev-test: {m.sum()} long prompts rescored, {(before != (unl.p_u.values >= 0.5)).sum()} labels changed")
    name = f"{args.run}_winstack"
    os.makedirs(os.path.join(PREDS, name), exist_ok=True)
    unl.to_csv(os.path.join(PREDS, name, f"{args.split}.csv"), index=False)
    save_json({"source_run": args.run, "fit_run": args.fit_run, "C": args.C,
               "method": "logistic combiner fitted on fit_run's dev windows, applied to run's dev-test windows",
               "weights": dict(zip(COLS, full.coef_[0].round(4).tolist()))}, os.path.join(PREDS, name, "meta.json"))
    print("wrote preds/" + name + f"/{args.split}.csv")


if __name__ == "__main__":
    main()
