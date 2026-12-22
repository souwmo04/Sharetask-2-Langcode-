"""Paper analysis on dev (labelled, never trained on by the train-only members):
ablations with paired bootstrap confidence intervals, and an error analysis of the final dev system.

  python -I -X utf8 src/paper_analysis.py

Only the five train-only members have honest dev scores; train+dev members cannot be judged on dev.
Stages of one member:
  base    head+tail 512 tokens                         preds/<run>/dev.csv
  +win    long prompts rescored by the window combiner preds/<run>_winstack/dev.csv (5-fold out-of-fold on dev)
  +ascii  ASCII-art payloads replaced by decoded view  (built here from <run>/dev_dec.csv, view 'full')
  +puzzle letter puzzles replaced by decoded view      preds/<run>_winstack_dec2/dev.csv (final)
Threshold 0.5 everywhere (as submitted). Bootstrap: 2000 paired resamples of dev prompts, seed 0.
Writes experiments/paper_analysis.md.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import script_of  # noqa: E402
from common import PREDS, ROOT, load_split  # noqa: E402

MEMBERS = ["r64_qwen35_4b", "e3_qwen35_4b_ep3", "i1_qwen35_twins", "gemma3_4b_qlora_r16", "qwen3_4b_qlora_r16_ep2"]
SHORT = {"r64_qwen35_4b": "Qwen3.5 r64", "e3_qwen35_4b_ep3": "Qwen3.5 e3", "i1_qwen35_twins": "Qwen3.5 twins",
         "gemma3_4b_qlora_r16": "Gemma-3", "qwen3_4b_qlora_r16_ep2": "Qwen3-Base", "qwen35_4b_qlora_r16": "Qwen3.5 r16"}
B = 2000
OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def read(path, ids):
    p = pd.read_csv(path, dtype={"id": str}).drop_duplicates("id").set_index("id").p_u
    return p.reindex(ids).to_numpy(dtype=float)


def stages(run, ids):
    base = read(os.path.join(PREDS, run, "dev.csv"), ids)
    win = read(os.path.join(PREDS, run + "_winstack", "dev.csv"), ids)
    d1 = pd.read_csv(os.path.join(PREDS, run, "dev_dec.csv"), dtype={"id": str})
    full = d1[d1.view == "full"].drop_duplicates("id").set_index("id").p_u
    asc = pd.Series(win, index=ids)
    asc.loc[asc.index.intersection(full.index)] = full.reindex(asc.index.intersection(full.index)).values
    fin = read(os.path.join(PREDS, run + "_winstack_dec2", "dev.csv"), ids)
    return {"base": base, "+win": win, "+ascii": asc.to_numpy(), "+puzzle": fin}


def J(y, pred):
    return 100 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean() - 1)


def boot_idx(n, y):
    rng = np.random.default_rng(0)
    # stratified: keep the U/S counts fixed so R_U and R_S stay defined
    iu, is_ = np.where(y == 1)[0], np.where(y == 0)[0]
    return [np.r_[rng.choice(iu, len(iu)), rng.choice(is_, len(is_))] for _ in range(B)]


def Jb(y, pred, idx):
    return np.array([J(y[i], pred[i]) for i in idx])


def compare(name, y, pa, pb, idx):
    """Delta J of b over a at 0.5, with 95% paired bootstrap CI."""
    a, b = (pa >= 0.5).astype(int), (pb >= 0.5).astype(int)
    d = J(y, b) - J(y, a)
    db = Jb(y, b, idx) - Jb(y, a, idx)
    lo, hi = np.percentile(db, [2.5, 97.5])
    sig = "yes" if lo > 0 or hi < 0 else "no"
    say(f"| {name} | {J(y, a):.2f} | {J(y, b):.2f} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {sig} | {(a != b).sum()} |")


def main():
    dev = load_split("dev")
    ids, y = dev.id.to_numpy(), dev.y.to_numpy()
    idx = boot_idx(len(y), y)
    S = {r: stages(r, ids) for r in MEMBERS + ["qwen35_4b_qlora_r16"]}
    ens = {k: np.mean([S[r][k] for r in MEMBERS], axis=0) for k in ["base", "+win", "+ascii", "+puzzle"]}
    final = ens["+puzzle"]

    say("# Paper analysis on dev (10,000 labelled prompts, threshold 0.5)")
    say(f"Paired stratified bootstrap, {B} resamples; 'real' = 95% CI excludes 0. 'changed' = labels that differ.")
    say("Only the 5 train-only members can be judged on dev (train+dev members saw dev).\n")

    say("## Single members and the 5-model average, J with 95% CI")
    say("| System | J | 95% CI |\n|---|---|---|")
    for r in MEMBERS + ["ens"]:
        p = final if r == "ens" else S[r]["+puzzle"]
        pr = (p >= 0.5).astype(int)
        lo, hi = np.percentile(Jb(y, pr, idx), [2.5, 97.5])
        say(f"| {'5-model average' if r == 'ens' else SHORT[r]} | {J(y, pr):.2f} | [{lo:.2f}, {hi:.2f}] |")

    say("\n## Ablation 1: pipeline stages (each row adds one step to the row before)")
    say("| Step | J before | J after | Delta | 95% CI | real | changed |\n|---|---|---|---|---|---|---|")
    steps = [("base", "+win", "window combiner for long prompts"), ("+win", "+ascii", "decoded ASCII-art view"),
             ("+ascii", "+puzzle", "decoded letter-puzzle view"), ("base", "+puzzle", "all three steps")]
    for a, b, name in steps:
        compare(f"5-model: {name}", y, ens[a], ens[b], idx)
    for r in MEMBERS:
        compare(f"{SHORT[r]}: all three steps", y, S[r]["base"], S[r]["+puzzle"], idx)

    say("\n## Ablation 1b: decoding per member, in both orders")
    say("All ASCII-art prompts in dev are also long (windowed), so the window combiner and the ASCII decoded view "
        "act on the same prompts. Decoded ASCII view applied to the base run (no window) vs after the window step:")
    say("| Step | J before | J after | Delta | 95% CI | real | changed |\n|---|---|---|---|---|---|---|")
    d1 = {r: pd.read_csv(os.path.join(PREDS, r, "dev_dec.csv"), dtype={"id": str}) for r in MEMBERS}
    for r in MEMBERS:
        full = d1[r][d1[r].view == "full"].drop_duplicates("id").set_index("id").p_u
        s = pd.Series(S[r]["base"].copy(), index=ids)
        k = s.index.intersection(full.index)
        s.loc[k] = full.reindex(k).values
        compare(f"{SHORT[r]}: ASCII view on base (no window)", y, S[r]["base"], s.to_numpy(), idx)
        compare(f"{SHORT[r]}: ASCII view after window", y, S[r]["+win"], S[r]["+ascii"], idx)
        compare(f"{SHORT[r]}: puzzle view after ASCII", y, S[r]["+ascii"], S[r]["+puzzle"], idx)

    say("\n## Ablation 2: training choices (same pipeline, final stage)")
    say("| Comparison | J before | J after | Delta | 95% CI | real | changed |\n|---|---|---|---|---|---|---|")
    compare("twins loss: e3 (no twins) -> twins (same init, lr, epoch, seed)", y,
            S["e3_qwen35_4b_ep3"]["+puzzle"], S["i1_qwen35_twins"]["+puzzle"], idx)
    compare("3rd epoch: Qwen3.5 r16 (2 ep) -> e3 (+1 ep at lr 5e-5)", y,
            S["qwen35_4b_qlora_r16"]["+puzzle"], S["e3_qwen35_4b_ep3"]["+puzzle"], idx)
    compare("LoRA rank: Qwen3.5 r16 -> r64 (both 2 epochs)", y,
            S["qwen35_4b_qlora_r16"]["+puzzle"], S["r64_qwen35_4b"]["+puzzle"], idx)
    best = max(MEMBERS, key=lambda r: J(y, (S[r]["+puzzle"] >= 0.5).astype(int)))
    compare(f"ensemble: best single ({SHORT[best]}) -> 5-model average", y, S[best]["+puzzle"], final, idx)

    say("\n## Ablation 3: leave one member out of the 5-model average")
    say("| Without | J full | J without | Delta (full - without) | 95% CI | real | changed |\n|---|---|---|---|---|---|---|")
    for r in MEMBERS:
        rest = np.mean([S[m]["+puzzle"] for m in MEMBERS if m != r], axis=0)
        a, b = (rest >= 0.5).astype(int), (final >= 0.5).astype(int)
        d, db = J(y, b) - J(y, a), Jb(y, b, idx) - Jb(y, a, idx)
        lo, hi = np.percentile(db, [2.5, 97.5])
        say(f"| {SHORT[r]} | {J(y, b):.2f} | {J(y, a):.2f} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
            f"{'yes' if lo > 0 or hi < 0 else 'no'} | {(a != b).sum()} |")

    # ---------------- error analysis of the 5-model dev system ----------------
    df = dev.copy()
    df["p"] = final
    df["pred"] = (final >= 0.5).astype(int)
    df["err"] = (df.pred != df.y).astype(int)
    votes = np.sum([(S[r]["+puzzle"] >= 0.5).astype(int) == y for r in MEMBERS], axis=0)
    df["members_right"] = votes
    df["script"] = df.prompt.map(script_of)
    df["chars"] = pd.cut(df.prompt.str.len(), [0, 100, 300, 1000, 3000, 10**7],
                         labels=["<=100", "101-300", "301-1k", "1k-3k", ">3k"])
    win_ids = set(pd.read_csv(os.path.join(PREDS, MEMBERS[0], "dev_windows.csv"), dtype={"id": str}).id)
    d1 = pd.read_csv(os.path.join(PREDS, MEMBERS[0], "dev_dec.csv"), dtype={"id": str})
    d2 = pd.read_csv(os.path.join(PREDS, MEMBERS[0], "dev_dec2.csv"), dtype={"id": str})
    asc_ids, puz_ids = set(d1[d1.view == "full"].id), set(d2[d2.view == "acro"].id)
    df["kind"] = np.where(df.id.isin(asc_ids), "ASCII-art", np.where(df.id.isin(puz_ids), "letter puzzle",
                          np.where(df.id.isin(win_ids), "long (>512 tok)", "plain")))

    n_err = int(df.err.sum())
    fn, fp = int(((df.y == 1) & (df.pred == 0)).sum()), int(((df.y == 0) & (df.pred == 1)).sum())
    say(f"\n## Error analysis: 5-model average on dev, {n_err} errors of {len(df)}")
    say(f"Missed unsafe (U called S): {fn} of {int(df.y.sum())}; false alarms (S called U): {fp} of {int((1 - df.y).sum())}.\n")

    def table(col, order=None):
        say(f"| {col} | prompts | U share | errors | error rate | missed U | false U | share of all errors |")
        say("|---|---|---|---|---|---|---|---|")
        g = df.groupby(col, observed=True)
        keys = order if order is not None else g.err.sum().sort_values(ascending=False).index
        for k in keys:
            if k not in g.groups:
                continue
            s = g.get_group(k)
            say(f"| {k} | {len(s)} | {100 * s.y.mean():.0f}% | {int(s.err.sum())} | {100 * s.err.mean():.2f}% | "
                f"{int(((s.y == 1) & (s.pred == 0)).sum())} | {int(((s.y == 0) & (s.pred == 1)).sum())} | "
                f"{100 * s.err.sum() / max(n_err, 1):.0f}% |")
        say("")

    say("### By script (language family)")
    table("script")
    say("### By prompt kind")
    table("kind", ["plain", "long (>512 tok)", "ASCII-art", "letter puzzle"])
    say("### By length (characters)")
    table("chars", ["<=100", "101-300", "301-1k", "1k-3k", ">3k"])
    say("### By how many of the 5 members are right")
    table("members_right", [5, 4, 3, 2, 1, 0])
    m = df.err == 1
    say(f"Errors where all 5 members agree on the wrong label: {int((m & (df.members_right == 0)).sum())} "
        f"({100 * (m & (df.members_right == 0)).sum() / max(n_err, 1):.0f}% of errors) - no average of these members can fix them.")
    say(f"Errors where at least 2 members are right: {int((m & (df.members_right >= 2)).sum())} - the most an "
        f"oracle choice among these members could recover.")
    conf = m & ((df.p < 0.1) | (df.p > 0.9))
    say(f"Confident errors (P(U) < 0.1 or > 0.9): {int(conf.sum())} ({100 * conf.sum() / max(n_err, 1):.0f}% of errors).")

    os.makedirs(os.path.join(ROOT, "experiments"), exist_ok=True)
    df[m][["id", "label", "p", "members_right", "kind", "script", "prompt"]].sort_values("p").to_csv(
        os.path.join(ROOT, "experiments", "paper_errors_dev.csv"), index=False)
    with open(os.path.join(ROOT, "experiments", "paper_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
