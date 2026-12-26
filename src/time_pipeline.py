"""Timed dry run of the prediction pipeline on dev-test, from the saved adapters.

  python -I -X utf8 src/time_pipeline.py --smoke    # all 10 members on ~70 prompts, preds/_dryrun_smoke
  python -I -X utf8 src/time_pipeline.py            # one member per base model, all of dev-test, preds/_dryrun

Members with the same base model run the same computation, so full timing uses one per base model; --members picks
others. Runs the unchanged scripts (predict_split, window_predict, window_stack, score_decoded, make_decoded_run)
in one process per member, so the model is loaded once, with the prediction folder redirected: saved predictions are
never overwritten. Step times go to <out>/times.csv ("load" = model loading) and each member is compared with its
saved dev-test predictions. Finished steps are
skipped on a re-run. Before each member the script waits while another job holds GPU memory (not timed).
"""
import argparse
import os
import runpy
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402  (imports pyarrow first)

QWEN35, QWEN3, GEMMA3 = "Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B-Base", "models/gemma-3-4b-it-text"
# (run, base model, train-only run whose dev windows fit the combiner)
MEMBERS = [
    ("r64_qwen35_4b", QWEN35, "r64_qwen35_4b"),
    ("gemma3_4b_qlora_r16", GEMMA3, "gemma3_4b_qlora_r16"),
    ("qwen3_4b_qlora_r16_ep2", QWEN3, "qwen3_4b_qlora_r16_ep2"),
    ("e3_qwen35_4b_ep3", QWEN35, "e3_qwen35_4b_ep3"),
    ("i1_qwen35_twins", QWEN35, "i1_qwen35_twins"),
    ("r64trdev_qwen35_4b", QWEN35, "r64_qwen35_4b"),
    ("trdev_e3_qwen35_4b", QWEN35, "e3_qwen35_4b_ep3"),
    ("trdev_i1_qwen35_twins", QWEN35, "i1_qwen35_twins"),
    ("trdev_gemma3_4b", GEMMA3, "gemma3_4b_qlora_r16"),
    ("trdev_qwen3_4b", QWEN3, "qwen3_4b_qlora_r16_ep2"),   # trained on a Kaggle T4 (fp16)
]
S = "devtest"
SAVED = common.PREDS


def member(out, smoke, run, model, fit, bs, S=S):
    """All steps of one member on split S in this process, with common.PREDS redirected and the model loaded once.
    A step counts as finished only if times.csv has its record, which is written after its output file."""
    common.PREDS = out
    if smoke:
        load, cache = common.load_split, {}

        def small(name):
            if name != S:
                return load(name)
            if S not in cache:
                from decode_payload import decode, decode_acrostic
                df = load(S)
                asc = df.index[df.prompt.map(lambda p: bool(decode(p)["has"]))][:4]
                acr = df.index[df.prompt.map(lambda p: bool(decode_acrostic(p)["has"]))][:4]
                cache[S] = df.loc[sorted(set(df.index[:60]) | set(asc) | set(acr))].reset_index(drop=True)
            return cache[S].copy()
        common.load_split = small

    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification
    loaded, spent = {}, {"load": 0.0}

    def once(cls):
        real = cls.from_pretrained

        def f(*args, **kw):
            if cls not in loaded:
                t = time.time()
                loaded[cls] = real(*args, **kw)
                spent["load"] += time.time() - t
            return loaded[cls]
        cls.from_pretrained = f
    once(AutoModelForSequenceClassification)
    once(PeftModel)

    def record(step, sec):
        with open(os.path.join(out, "times.csv"), "a") as f:
            f.write(f"{run},{step},{sec:.1f}\n")
        print(f"  done {step}: {sec:.0f}s", flush=True)

    with open(os.path.join(out, "times.csv")) as f:
        finished = {tuple(line.split(",")[:2]) for line in f}

    c = ["--run", run, "--model", model, "--adapter", f"models/{run}", "--eval_bs", bs]
    w = run + "_winstack"
    for step, target, script, argv in [
        ("head+tail", f"{run}/{S}.csv", "predict_split.py", c + ["--split", S]),
        ("windows", f"{run}/{S}_windows.csv", "window_predict.py", c + ["--splits", S]),
        ("combiner", f"{w}/{S}.csv", "window_stack.py", ["--run", run, "--fit_run", fit, "--split", S]),
        ("ascii", f"{run}/{S}_dec.csv", "score_decoded.py", c + ["--kind", "ascii", "--splits", S]),
        ("puzzle", f"{run}/{S}_dec2.csv", "score_decoded.py", c + ["--kind", "g2", "--splits", S]),
        ("merge", f"{w}_dec2/{S}.csv", "make_decoded_run.py", ["--win_run", w, "--base_run", run, "--splits", S]),
    ]:
        if (run, step) in finished and os.path.exists(os.path.join(out, target)):
            print(f"  skip {step} (done)", flush=True)
            continue
        before, t0 = spent["load"], time.time()
        sys.argv = [script] + argv
        runpy.run_path(os.path.join(HERE, script), run_name="__main__")
        if not os.path.exists(os.path.join(out, target)):
            sys.exit(f"no output from {step}")
        lo = spent["load"] - before
        if lo:
            record("load", lo)
        record(step, time.time() - t0 - lo)


def gpu_used():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return int(r.stdout.split()[0])


def wait_gpu(limit=1000):
    waited = 0
    while gpu_used() > limit:
        if waited % 600 == 0:
            print(f"  waiting: another job holds {gpu_used()} MiB of GPU memory", flush=True)
        time.sleep(30)
        waited += 30


def compare(out, run):
    import pandas as pd
    for label, r in (("head+tail", run), ("final", run + "_winstack_dec2")):
        a = pd.read_csv(os.path.join(out, r, f"{S}.csv"), dtype={"id": str}).set_index("id").p_u
        b = pd.read_csv(os.path.join(SAVED, r, f"{S}.csv"), dtype={"id": str}).set_index("id").p_u.loc[a.index]
        print(f"  check {label}: {((a >= .5) != (b >= .5)).sum()} of {len(a)} labels differ from the saved run, "
              f"max |dP| {(a - b).abs().max():.4f}", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_member":
        return member(sys.argv[2], sys.argv[3] == "1", *sys.argv[4:9])
    a = argparse.ArgumentParser()
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--members", nargs="+", choices=[m[0] for m in MEMBERS])
    a.add_argument("--eval_bs", type=int, default=8)
    args = a.parse_args()
    import pandas as pd
    out = os.path.join(SAVED, "_dryrun_smoke" if args.smoke else "_dryrun")
    os.makedirs(out, exist_ok=True)
    times = os.path.join(out, "times.csv")
    if not os.path.exists(times):
        with open(times, "w") as f:
            f.write("run,step,seconds\n")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    members = [m for m in MEMBERS if m[0] in args.members] if args.members else MEMBERS if args.smoke else MEMBERS[:3]

    for run, model, fit in members:
        print(f"== {run}  {time.strftime('%Y-%m-%d %H:%M')}", flush=True)
        os.makedirs(os.path.join(out, run), exist_ok=True)
        os.makedirs(os.path.join(out, fit), exist_ok=True)
        for f in ("dev.csv", "dev_windows.csv"):   # labelled dev scores, only to fit the combiner
            shutil.copy2(os.path.join(SAVED, fit, f), os.path.join(out, fit, f))
        wait_gpu()
        r = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.abspath(__file__), "_member", out,
                            "1" if args.smoke else "0", run, model, fit, str(args.eval_bs)], cwd=common.ROOT, env=env)
        if r.returncode:
            sys.exit(f"member failed ({r.returncode}): {run}")
        compare(out, run)

    finals = [m[0] + "_winstack_dec2" for m in members]
    avg = lambda root: pd.concat([pd.read_csv(os.path.join(root, r, f"{S}.csv"), dtype={"id": str})  # noqa: E731
                                  .set_index("id").p_u for r in finals], axis=1)
    new = avg(out)
    old = avg(SAVED).loc[new.index]
    print(f"== {len(finals)}-member average: {((new.mean(axis=1) >= .5) != (old.mean(axis=1) >= .5)).sum()} of "
          f"{len(new)} labels differ from the saved predictions", flush=True)
    t = pd.read_csv(times).pivot_table(index="run", columns="step", values="seconds", aggfunc="sum", sort=False)
    t["total_min"] = t.sum(axis=1) / 60
    print(t.round(1).to_string())
    print(f"ALL DONE: {t.total_min.sum() / 60:.2f} h for {len(finals)} members, {len(new)} prompts", flush=True)


if __name__ == "__main__":
    main()
