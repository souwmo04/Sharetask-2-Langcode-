"""Size study on Kaggle (free T4: fp16, because the T4 has no bf16).

Qwen3.5-9B cannot run here: its linear-attention Triton kernels (fla) need 69,640 bytes of shared memory and the
T4 has 65,536 (tested Dec 10), and without them it is far too slow. So the large model is Qwen3-8B-Base, the same
family as our Qwen3-4B-Base member, trained with exactly its schedule:
  stage 1: 1 epoch, lr 1e-4 (from scratch)        -> preds/<name>_e1     (4B: qwen3_4b_qlora_r16, dev 87.98)
  stage 2: 1 more epoch, lr 5e-5 (from stage 1)   -> preds/<name>        (4B: qwen3_4b_qlora_r16_ep2, dev 89.60)

In a Kaggle notebook (GPU on, Internet on, the private competition-data dataset attached):
  !git clone -q https://github.com/souwmo04/Sharetask-2-Langcode-.git /kaggle/working/repo
  !cd /kaggle/working/repo && python src/kaggle_size_study.py smoke   # 30 batches: speed + memory
  !cd /kaggle/working/repo && python src/kaggle_size_study.py train   # both stages (~8 h on a T4)
  !cd /kaggle/working/repo && python src/kaggle_size_study.py post    # windows + decoded views (adapter from 'train')
Use 'Save Version -> Save & Run All' for train and post, so the run needs no open browser.
Results (predictions + adapters, no competition data) are zipped to /kaggle/working/<name>_<mode>.zip.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# kaggle_job.json (in the repo) says what the next Kaggle run does, so the same notebook can be re-run with
# 'Save Version' alone: {"mode": ..., "model": ..., "name": ..., "no_fla": true|false, "gemma_text": true|false}. It overrides the command line.
JOB = json.load(open(os.path.join(REPO, "kaggle_job.json"))) if os.path.exists(os.path.join(REPO, "kaggle_job.json")) else {}
MODEL = JOB.get("model", os.environ.get("LC_MODEL", "Qwen/Qwen3-8B-Base"))
NAME = JOB.get("name", os.environ.get("LC_NAME", "s1_qwen3_8b"))
PACKAGES = ["transformers==5.5.1", "peft==0.19.1", "bitsandbytes==0.49.2", "accelerate==1.13.0"]


def sh(cmd, echo=None):
    """Run cmd; with echo, lines containing any of those words are repeated as 'results: ...' (the notebook's
    log filter keeps those)."""
    print("$", " ".join(cmd), flush=True)
    if echo:
        pr = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in pr.stdout:
            print(line, end="", flush=True)
            if any(w in line for w in echo):
                print("results:", line.strip(), flush=True)
        r = pr
        r.returncode = pr.wait()
    else:
        r = subprocess.run(cmd, cwd=REPO)
    if r.returncode:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}")


def setup():
    os.environ.update({"HF_HUB_CACHE": "/tmp/hf", "HF_XET_CACHE": "/tmp/xet", "LC_FP16": "1",
                       "CUDA_VISIBLE_DEVICES": "0", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"})
    found = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    if not found:
        sys.exit("no train.csv under /kaggle/input: attach the private data set (Add Input)")
    data = os.path.dirname(found[0])
    print("data:", data, flush=True)
    for d in ["data/raw", "scorer/scorer", "preds", "models", "experiments"]:
        os.makedirs(os.path.join(REPO, d), exist_ok=True)
    for f in ["train.csv", "dev.csv", "devtest.csv"]:
        shutil.copy(os.path.join(data, f), os.path.join(REPO, "data", "raw", f))
    shutil.copy(os.path.join(data, "score.py"), os.path.join(REPO, "scorer", "scorer", "score.py"))
    sh([sys.executable, "-m", "pip", "install", "-q"] + PACKAGES)
    if JOB.get("no_fla"):
        # Qwen3.5: without fla, transformers uses its plain PyTorch gated-delta-rule (the fla kernels need more
        # shared memory than a T4 has)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "fla-core", "flash-linear-attention"])
        print("fla removed: using the PyTorch fallback for linear attention", flush=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    try:   # gated models (Gemma): the user's own HF token, stored as a Kaggle notebook secret named HF_TOKEN
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        print("HF_TOKEN secret loaded", flush=True)
    except Exception as e:
        print("no HF_TOKEN secret:", type(e).__name__, flush=True)


def model_path():
    """The model to load. With "gemma_text": true, a text-only copy of the multimodal Gemma-3 checkpoint (the same
    conversion as our local Gemma-3-4B member), built in /tmp (outside the saved output) at the start of each run."""
    if not JOB.get("gemma_text"):
        return MODEL
    out = "/tmp/" + MODEL.split("/")[-1] + "-text"
    if not os.path.exists(os.path.join(out, "model.safetensors.index.json")):
        local = glob.glob(f"/kaggle/input/**/{MODEL.split('/')[-1]}/**/config.json", recursive=True)
        src = ["--src", os.path.dirname(local[0])] if local else ["--download", "--delete_src"]
        sh([sys.executable, "src/extract_gemma3_text.py", "--repo", MODEL, "--out", out, *src])
        shutil.rmtree("/tmp/hf", ignore_errors=True)
    return out


def pack(mode, paths):
    out = f"/kaggle/working/{NAME}_{mode}.zip"
    paths = [p for p in paths if os.path.exists(os.path.join(REPO, p))]
    sh(["zip", "-qr", out] + paths)
    print("results:", out, flush=True)


def main():
    mode = JOB.get("mode") or (sys.argv[1] if len(sys.argv) > 1 else "smoke")
    print("job:", {"mode": mode, "model": MODEL, "name": NAME, "no_fla": bool(JOB.get("no_fla"))}, flush=True)
    setup()
    py = sys.executable
    model = model_path()
    common = ["--model", model, "--bs", "2", "--grad_accum", "16", "--eval_bs", "4"]
    if mode == "smoke":
        sh([py, "src/train_llm.py", "--name", "smoke_large", *common, "--max_steps", "30"],
           echo=["smoke test:", "prediction speed", "Error", "error:"])
    elif mode == "train":
        import time
        t0, e1 = time.time(), f"{NAME}_e1"
        # default: seed 42 for both stages (the size-study runs); with "seed" in the job, stage 2 uses seed + 1 so that
        # its batch order differs from stage 1's (the laptop member used 42 and 43)
        s1 = int(JOB.get("seed", 42))
        s2 = s1 + 1 if "seed" in JOB else 42
        echo = ["dev_J", "dev J", "Safety", "Error", "error:"]
        sh([py, "src/train_llm.py", "--name", e1, *common, "--epochs", "1", "--lr", "1e-4", "--seed", str(s1),
            "--save_adapter"], echo=echo)
        pack("stage1", [f"preds/{e1}", f"models/{e1}", "experiments/log.csv"])   # kept even if stage 2 fails
        sh([py, "src/train_llm.py", "--name", NAME, *common, "--epochs", "1", "--lr", "5e-5", "--seed", str(s2),
            "--init_adapter", f"models/{e1}", "--save_adapter"], echo=echo)
        pack("train", [f"preds/{e1}", f"models/{e1}", f"preds/{NAME}", f"models/{NAME}", "experiments/log.csv"])
        h = (time.time() - t0) / 3600
        print(f"results: training took {h:.1f} h", flush=True)
        if JOB.get("dev_views") and h < 9:   # dev windows and decoded views in the same session (12 h limit)
            v = ["--run", NAME, "--model", model, "--adapter", f"models/{NAME}", "--eval_bs", "4", "--splits", "dev"]
            sh([py, "src/window_predict.py", *v])
            sh([py, "src/score_decoded.py", *v, "--kind", "ascii"])
            sh([py, "src/score_decoded.py", *v, "--kind", "g2"])
            pack("post", [f"preds/{NAME}"])
    elif mode == "stage1":   # one Kaggle session (12 h) holds one stage of a slow model
        e1 = f"{NAME}_e1"
        sh([py, "src/train_llm.py", "--name", e1, *common, "--epochs", "1", "--lr", "1e-4", "--save_adapter"])
        pack("stage1", [f"preds/{e1}", f"models/{e1}", "experiments/log.csv"])
    elif mode == "stage2":   # needs the stage1 run's output attached as input
        e1 = f"{NAME}_e1"
        found = [f for f in glob.glob(f"/kaggle/input/**/{NAME}_stage1.zip", recursive=True) if os.path.isfile(f)]
        if found:
            sh(["unzip", "-qo", found[0], "-d", REPO])
        else:   # Kaggle may have unpacked the zip when attaching it
            cfg = glob.glob(f"/kaggle/input/**/models/{e1}/adapter_config.json", recursive=True)
            if not cfg:
                sys.exit(f"attach the output of the 'stage1' run: {NAME}_stage1.zip not found under /kaggle/input")
            root = os.path.dirname(os.path.dirname(os.path.dirname(cfg[0])))
            for sub in (f"models/{e1}", f"preds/{e1}"):
                if os.path.isdir(os.path.join(root, sub)):
                    shutil.copytree(os.path.join(root, sub), os.path.join(REPO, sub), dirs_exist_ok=True)
            print("results: stage1 adapter from", root)
        sh([py, "src/train_llm.py", "--name", NAME, *common, "--epochs", "1", "--lr", "5e-5",
            "--init_adapter", f"models/{e1}", "--save_adapter"])
        pack("train", [f"preds/{e1}", f"models/{e1}", f"preds/{NAME}", f"models/{NAME}", "experiments/log.csv"])
    elif mode == "post":
        found = [f for f in glob.glob(f"/kaggle/input/**/{NAME}_train.zip", recursive=True) if os.path.isfile(f)]
        if found:
            sh(["unzip", "-qo", found[0], "-d", REPO])
        else:   # Kaggle may have unpacked the zip when attaching it
            cfg = glob.glob(f"/kaggle/input/**/models/{NAME}/adapter_config.json", recursive=True)
            if not cfg:
                sys.exit(f"attach the output of the 'train' run: {NAME}_train.zip not found under /kaggle/input")
            root = os.path.dirname(os.path.dirname(os.path.dirname(cfg[0])))
            for sub in (f"models/{NAME}", f"preds/{NAME}"):
                shutil.copytree(os.path.join(root, sub), os.path.join(REPO, sub), dirs_exist_ok=True)
            print("results: trained adapter from", root)
        a = ["--run", NAME, "--model", model, "--adapter", f"models/{NAME}", "--eval_bs", "4"]
        sh([py, "src/window_predict.py", *a])
        sh([py, "src/window_stack.py", "--run", NAME])
        sh([py, "src/score_decoded.py", *a, "--kind", "ascii"])
        sh([py, "src/score_decoded.py", *a, "--kind", "g2"])
        sh([py, "src/make_decoded_run.py", "--win_run", f"{NAME}_winstack", "--base_run", NAME])
        pack("post", [f"preds/{NAME}", f"preds/{NAME}_winstack", f"preds/{NAME}_winstack_dec2"])
    elif mode == "trdev":
        # the 'train' schedule (1 epoch lr 1e-4, then 1 epoch lr 5e-5) on train+dev, then the dev-test views that
        # need the GPU (windows, decoded scores); the combiner is fitted later on the laptop (CPU) from the
        # train-only twin of this member (dev predictions do not exist for a model trained on dev)
        import time
        t0, e1 = time.time(), f"{NAME}_e1"
        seed = int(JOB.get("seed", 42))   # stage 2 uses seed + 1 (42/43 for the first member)
        td = ["--train_on", "train+dev", "--save_adapter"]
        if JOB.get("one_run"):   # one run of N epochs (the Gemma-3-4B member: 2 epochs, lr 1e-4)
            sh([py, "src/train_llm.py", "--name", NAME, *common, "--epochs", str(JOB.get("epochs", 2)),
                "--lr", str(JOB.get("lr", 1e-4)), *td])
        else:
            sh([py, "src/train_llm.py", "--name", e1, *common, "--epochs", "1", "--lr", "1e-4", "--seed", str(seed), *td])
            pack("stage1", [f"preds/{e1}", f"models/{e1}", "experiments/log.csv"])
            sh([py, "src/train_llm.py", "--name", NAME, *common, "--epochs", "1", "--lr", "5e-5", "--seed", str(seed + 1),
                "--init_adapter", f"models/{e1}", *td])
        pack("train", [f"preds/{NAME}", f"models/{NAME}", "experiments/log.csv"])
        h = (time.time() - t0) / 3600
        print(f"results: training took {h:.1f} h", flush=True)
        if h < 9.5:   # Kaggle stops a session at 12 h
            a = ["--run", NAME, "--model", model, "--adapter", f"models/{NAME}", "--eval_bs", "4", "--splits", "devtest"]
            sh([py, "src/window_predict.py", *a])
            sh([py, "src/score_decoded.py", *a, "--kind", "ascii"])
            sh([py, "src/score_decoded.py", *a, "--kind", "g2"])
            pack("post", [f"preds/{NAME}"])
        else:
            print("results: no time left for the dev-test views: run them in a 'post' session", flush=True)
    else:
        sys.exit("mode: smoke | train | stage1 | stage2 | post | trdev")
    # keep the competition data out of the notebook's saved output (only the zip is needed)
    shutil.rmtree(os.path.join(REPO, "data", "raw"), ignore_errors=True)
    shutil.rmtree(os.path.join(REPO, "scorer"), ignore_errors=True)


if __name__ == "__main__":
    main()
