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
import os
import shutil
import subprocess
import sys

MODEL = os.environ.get("LC_MODEL", "Qwen/Qwen3-8B-Base")
NAME = os.environ.get("LC_NAME", "s1_qwen3_8b")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGES = ["transformers==5.5.1", "peft==0.19.1", "bitsandbytes==0.49.2", "accelerate==1.13.0"]


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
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
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])


def pack(mode, paths):
    out = f"/kaggle/working/{NAME}_{mode}.zip"
    paths = [p for p in paths if os.path.exists(os.path.join(REPO, p))]
    sh(["zip", "-qr", out] + paths)
    print("results:", out, flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    setup()
    py = sys.executable
    common = ["--model", MODEL, "--bs", "2", "--grad_accum", "16", "--eval_bs", "4"]
    if mode == "smoke":
        sh([py, "src/train_llm.py", "--name", "smoke_large", *common, "--max_steps", "30"])
    elif mode == "train":
        e1 = f"{NAME}_e1"
        sh([py, "src/train_llm.py", "--name", e1, *common, "--epochs", "1", "--lr", "1e-4", "--save_adapter"])
        pack("stage1", [f"preds/{e1}", f"models/{e1}", "experiments/log.csv"])   # kept even if stage 2 fails
        sh([py, "src/train_llm.py", "--name", NAME, *common, "--epochs", "1", "--lr", "5e-5",
            "--init_adapter", f"models/{e1}", "--save_adapter"])
        pack("train", [f"preds/{e1}", f"models/{e1}", f"preds/{NAME}", f"models/{NAME}", "experiments/log.csv"])
    elif mode == "post":
        found = glob.glob(f"/kaggle/input/**/{NAME}_train.zip", recursive=True)
        if not found:
            sys.exit(f"attach the output of the 'train' run: {NAME}_train.zip not found under /kaggle/input")
        sh(["unzip", "-qo", found[0], "-d", REPO])
        a = ["--run", NAME, "--model", MODEL, "--adapter", f"models/{NAME}", "--eval_bs", "4"]
        sh([py, "src/window_predict.py", *a])
        sh([py, "src/window_stack.py", "--run", NAME])
        sh([py, "src/score_decoded.py", *a, "--kind", "ascii"])
        sh([py, "src/score_decoded.py", *a, "--kind", "g2"])
        sh([py, "src/make_decoded_run.py", "--win_run", f"{NAME}_winstack", "--base_run", NAME])
        pack("post", [f"preds/{NAME}", f"preds/{NAME}_winstack", f"preds/{NAME}_winstack_dec2"])
    else:
        sys.exit("mode: smoke | train | post")
    # keep the competition data out of the notebook's saved output (only the zip is needed)
    shutil.rmtree(os.path.join(REPO, "data", "raw"), ignore_errors=True)
    shutil.rmtree(os.path.join(REPO, "scorer"), ignore_errors=True)


if __name__ == "__main__":
    main()
