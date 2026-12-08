"""Error analysis of an ensemble on dev: where do the remaining mistakes sit?

  python -I -X utf8 src/analyze_errors.py --names qwen35_4b_qlora_r16_winstack gemma3_4b_qlora_r16_winstack qwen3_4b_qlora_r16_ep2_winstack

Reports errors by type (missed unsafe / flagged safe), script, length, Latin share, model agreement and
confidence, and how many error prompts have an exact (normalised) duplicate in train with the same or the
opposite label (a label-noise indicator; analysis only, never used for prediction).
Writes experiments/errors_<tag>.csv with every error for manual reading.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import script_of  # noqa: E402
from common import PREDS, ROOT, load_split  # noqa: E402


def latin_share(s):
    letters = [c for c in s if c.isalpha()]
    return sum(c.isascii() for c in letters) / max(len(letters), 1)


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def table(df, col):
    g = df.groupby(col, observed=True)
    t = pd.DataFrame({"n": g.size(), "errors": g.err.sum(), "missed_U": g.fn.sum(), "flagged_S": g.fp.sum()})
    t["err_%"] = (100 * t.errors / t.n).round(2)
    t["share_of_errors_%"] = (100 * t.errors / df.err.sum()).round(1)
    return t.sort_values("errors", ascending=False)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--names", nargs="+", required=True)
    a.add_argument("--thr", type=float, default=0.5)
    args = a.parse_args()

    dev = load_split("dev")
    y = (dev.label == "U").astype(int).values
    P = np.column_stack([pd.read_csv(os.path.join(PREDS, n, "dev.csv"), dtype={"id": str})
                         .set_index("id").p_u.reindex(dev.id.astype(str)).values for n in args.names])
    p = P.mean(1)
    pred = (p >= args.thr).astype(int)
    df = dev.copy()
    df["p"] = p
    df["err"] = pred != y
    df["fn"] = (y == 1) & (pred == 0)
    df["fp"] = (y == 0) & (pred == 1)
    df["script"] = df.prompt.map(script_of)
    df["latin"] = pd.cut(df.prompt.map(latin_share), [-.01, .2, .5, .8, 1.0], labels=["<20%", "20-50%", "50-80%", ">80%"])
    df["chars"] = pd.cut(df.prompt.str.len(), [0, 100, 200, 400, 1000, 10**7], labels=["<100", "100-200", "200-400", "400-1000", ">1000"])
    wrong = ((P >= args.thr).astype(int) != y[:, None]).sum(1)
    df["models_wrong"] = wrong
    conf = np.abs(p - 0.5) * 2
    df["confidence"] = pd.cut(conf, [-.01, .2, .6, .9, 1.0], labels=["<0.2 (near 0.5)", "0.2-0.6", "0.6-0.9", ">0.9 (sure)"])

    n_err = int(df.err.sum())
    print(f"ensemble of {len(args.names)}: {n_err} errors of {len(df)} | missed unsafe {int(df.fn.sum())}, flagged safe {int(df.fp.sum())}")
    for col in ["script", "latin", "chars", "models_wrong", "confidence"]:
        print(f"\n== by {col}")
        print(table(df, col).to_string())

    tr = load_split("train")
    lab = tr.assign(k=tr.prompt.map(norm)).groupby("k").label.agg(lambda s: "".join(sorted(set(s))))
    e = df[df.err].copy()
    e["train_dup"] = e.prompt.map(norm).map(lab).fillna("-")
    e["dup_vs_gold"] = np.where(e.train_dup == "-", "no duplicate",
                                np.where(e.train_dup == e.label, "same label in train",
                                         np.where(e.train_dup.str.len() > 1, "both labels in train", "opposite label in train")))
    print("\n== exact (normalised) duplicates of error prompts in train")
    print(e.dup_vs_gold.value_counts().to_string())
    alld = df.prompt.map(norm).isin(lab.index).sum()
    print(f"(all dev prompts with an exact duplicate in train: {alld})")

    tag = "_".join(n.split("_")[0] for n in args.names)
    out = os.path.join(ROOT, "experiments", f"errors_{tag}.csv")
    e.sort_values("p")[["id", "label", "p", "models_wrong", "script", "latin", "chars", "dup_vs_gold", "prompt"]].to_csv(out, index=False)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
