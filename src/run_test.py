"""Test phase in one command: the frozen 10-model system on one split, with checked submission zips.

  python -I -X utf8 src/run_test.py --rehearse       # ~70 dev-test prompts, compared with our saved labels
  python -I -X utf8 src/run_test.py --split test     # the real run; put data/raw/test.csv (id, prompt) there first
  python -I -X utf8 src/run_test.py --split test --members i1_qwen35_twins    # a subset

Per member (time_pipeline.member, model loaded once): head+tail P(U) -> window scores -> window combiner fitted on
the dev windows of the train-only twin -> ASCII and letter-puzzle decoded views. Then the plain average at 0.5.
Nothing is fitted on the split, and each prompt is scored on its own.

Zips are written after 1 member (the single-model fallback), 5 members (all train-only) and 10 members (the system),
each through the organisers' format check. Everything else goes to preds/_run_<split>, so saved predictions are never
overwritten. Finished steps are skipped, so after an interruption run the same command again. If the split's file has
changed since the first run, the script stops instead of mixing predictions for two different files.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402  (imports pyarrow first)
from time_pipeline import MEMBERS, wait_gpu  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BY_RUN = {m[0]: m for m in MEMBERS}
ORDER = ["i1_qwen35_twins", "r64_qwen35_4b", "e3_qwen35_4b_ep3", "gemma3_4b_qlora_r16", "qwen3_4b_qlora_r16_ep2",
         "r64trdev_qwen35_4b", "trdev_e3_qwen35_4b", "trdev_i1_qwen35_twins", "trdev_gemma3_4b", "trdev_qwen3_4b"]
assert sorted(ORDER) == sorted(BY_RUN)
ZIP_AT = (1, 5, 10)


def final(root, run, split):
    return pd.read_csv(os.path.join(root, run + "_winstack_dec2", f"{split}.csv"), dtype={"id": str})


def make_rehearsal():
    """First 60 dev-test prompts plus a few with ASCII or puzzle payloads and a few long ones, without labels."""
    from decode_payload import decode, decode_acrostic
    df = common.load_split("devtest")
    pick = set(df.index[:60])
    pick |= set(df.index[df.prompt.map(lambda p: bool(decode(p)["has"]))][:4])
    pick |= set(df.index[df.prompt.map(lambda p: bool(decode_acrostic(p)["has"]))][:4])
    pick |= set(df.index[df.prompt.str.len().between(3000, 8000)][:4])
    df.loc[sorted(pick), ["id", "prompt"]].to_csv(os.path.join(common.RAW, "rehearsal.csv"), index=False)


def check_input(split, out):
    path = os.path.join(common.RAW, f"{split}.csv")
    if not os.path.exists(path):
        sys.exit(f"put the {split} file at {path} first")
    df = common.load_split(split)
    if not {"id", "prompt"} <= set(df.columns):
        sys.exit(f"expected columns id and prompt, found {list(df.columns)}")
    if df.id.duplicated().any() or (df.id.str.strip() == "").any():
        sys.exit("duplicate or empty ids")
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    mark = os.path.join(out, "input.sha256")
    if os.path.exists(mark):
        with open(mark) as f:
            if f.read().strip() != sha:
                sys.exit(f"{path} has changed since {out} was started. Move that folder away to start again.")
    else:
        with open(mark, "w") as f:
            f.write(sha)
    print(f"{split}: {len(df)} prompts, {(df.prompt.str.strip() == '').sum()} empty, sha256 {sha[:12]}", flush=True)
    return df


def write_zip(out, split, runs, ids):
    """Average, check and zip. The name starts with the dev score, or nodev when a member was trained on dev."""
    ps = []
    for r in runs:
        d = final(out, r, split)
        if not (len(d) == len(ids) and (d.id.values == ids).all()):
            sys.exit(f"{r}: ids do not match the {split} file")
        if not d.p_u.between(0, 1).all():
            sys.exit(f"{r}: missing or invalid P(U)")
        ps.append(d.p_u.values)
    p = np.mean(ps, axis=0)
    score = "nodev"
    if all(BY_RUN[r][2] == r for r in runs):
        devs = [final(common.PREDS, r, "dev") for r in runs]
        assert all((d.id.values == devs[0].id.values).all() for d in devs)
        score = f"{common.safety(devs[0].y.values, np.mean([d.p_u.values for d in devs], axis=0) >= .5)[0]:.2f}"
    what = runs[0] if len(runs) == 1 else f"{len(runs)}avg"
    if len(runs) > 1 and runs != ORDER[:len(runs)]:
        what += "-" + hashlib.sha256(" ".join(sorted(runs)).encode()).hexdigest()[:6]
    zp = os.path.join(common.SUBS, f"{score}__{split}_{what}.zip")
    msg = common.write_submission(ids, (p >= .5).astype(int), zp, os.path.join(common.RAW, f"{split}.csv"))
    print(f"== ZIP {len(runs)} member(s), {(p >= .5).mean():.1%} labelled U: {zp}\n   official check: {msg}", flush=True)
    return pd.Series(p, index=ids)


def run_member(cmd, env, run, tries=3, pause=30):
    """One process per member. A crash (seen once while loading weights) is retried; finished steps are kept."""
    for k in range(1, tries + 1):
        wait_gpu()
        code = subprocess.run(cmd, cwd=common.ROOT, env=env).returncode
        if code == 0:
            return
        print(f"  member failed (exit code {code}), attempt {k} of {tries}: {run}", flush=True)
        if k < tries:
            time.sleep(pause)
    sys.exit(f"{run} failed {tries} times. Finished steps are saved: run the same command again to continue.")


def main():
    a = argparse.ArgumentParser()
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--split")
    g.add_argument("--rehearse", action="store_true")
    a.add_argument("--members", nargs="+", default=ORDER, choices=ORDER)
    a.add_argument("--eval_bs", type=int, default=8)
    args = a.parse_args()
    split = "rehearsal" if args.rehearse else args.split
    if args.rehearse:
        make_rehearsal()
    out = os.path.join(common.PREDS, f"_run_{split}")
    os.makedirs(out, exist_ok=True)
    df = check_input(split, out)
    runs = [r for r in ORDER if r in args.members]
    missing = [r for r in runs if not os.path.isdir(os.path.join(common.ROOT, "models", r))]
    if missing:
        sys.exit(f"adapters not found under models/: {missing}")
    if not os.path.exists(os.path.join(out, "times.csv")):
        with open(os.path.join(out, "times.csv"), "w") as f:
            f.write("run,step,seconds\n")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    for k, run in enumerate(runs, 1):
        _, model, fit = BY_RUN[run]
        print(f"== {k}/{len(runs)} {run}  {time.strftime('%Y-%m-%d %H:%M')}", flush=True)
        for d in {run, fit}:
            os.makedirs(os.path.join(out, d), exist_ok=True)
        for f in ("dev.csv", "dev_windows.csv"):   # labelled dev scores, only to fit the combiner
            shutil.copy2(os.path.join(common.PREDS, fit, f), os.path.join(out, fit, f))
        cmd = [sys.executable, "-I", "-X", "utf8", "-X", "faulthandler", os.path.join(HERE, "time_pipeline.py"),
               "_member", out, "0", run, model, fit, str(args.eval_bs), split]
        run_member(cmd, env, run)
        if args.rehearse:
            new, old = final(out, run, split).set_index("id").p_u, final(common.PREDS, run, "devtest").set_index("id").p_u
            old = old.loc[new.index]
            print(f"  rehearsal: {((new >= .5) != (old >= .5)).sum()} of {len(new)} labels differ from the saved run, "
                  f"max |dP| {(new - old).abs().max():.4f}", flush=True)
        if k in ZIP_AT or k == len(runs):
            p = write_zip(out, split, runs[:k], df.id.values)
            if args.rehearse:
                old = np.mean([final(common.PREDS, r, "devtest").set_index("id").p_u.loc[p.index] for r in runs[:k]], axis=0)
                print(f"   rehearsal: {((p.values >= .5) != (old >= .5)).sum()} of {len(p)} averaged labels differ from the "
                      f"saved ones", flush=True)
    print(f"ALL DONE {time.strftime('%Y-%m-%d %H:%M')}", flush=True)


if __name__ == "__main__":
    main()
