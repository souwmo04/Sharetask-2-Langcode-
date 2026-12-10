"""Size study on Kaggle: Qwen3.5-9B with the laptop pipeline (fp16, because Kaggle T4/P100 have no bf16).

In a Kaggle notebook (GPU on, Internet on, the private competition-data dataset attached):
  !git clone -q https://github.com/souwmo04/Sharetask-2-Langcode-.git /kaggle/working/repo
  !cd /kaggle/working/repo && python src/kaggle_size_study.py smoke      # 30 batches: speed + memory
  !cd /kaggle/working/repo && python src/kaggle_size_study.py full       # 1 epoch + windows + decoded views + zip

Same settings as the laptop runs (QLoRA r16/a32, 512 tokens head+tail, effective batch 32, lr 1e-4); only the size changes.
Results (predictions + adapter, no competition data) are zipped to /kaggle/working/<name>_results.zip.
"""
import glob
import os
import shutil
import subprocess
import sys

MODEL = os.environ.get("LC_MODEL", "Qwen/Qwen3.5-9B")
NAME = os.environ.get("LC_NAME", "s1_qwen35_9b")
EPOCHS = os.environ.get("LC_EPOCHS", "1")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGES = ["transformers==5.5.1", "peft==0.19.1", "bitsandbytes==0.49.2", "accelerate==1.13.0", "fla-core==0.6.1"]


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


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    setup()
    py = sys.executable
    common = ["--model", MODEL, "--bs", "2", "--grad_accum", "16", "--eval_bs", "4"]
    if mode == "smoke":
        sh([py, "src/train_llm.py", "--name", "smoke_9b", *common, "--max_steps", "30"])
        return
    sh([py, "src/train_llm.py", "--name", NAME, *common, "--epochs", EPOCHS, "--lr", "1e-4", "--save_adapter"])
    a = ["--run", NAME, "--model", MODEL, "--adapter", f"models/{NAME}", "--eval_bs", "4"]
    sh([py, "src/window_predict.py", *a])
    sh([py, "src/window_stack.py", "--run", NAME])
    sh([py, "src/score_decoded.py", *a, "--kind", "ascii"])
    sh([py, "src/score_decoded.py", *a, "--kind", "g2"])
    sh([py, "src/make_decoded_run.py", "--win_run", f"{NAME}_winstack", "--base_run", NAME])
    out = f"/kaggle/working/{NAME}_results.zip"
    sh(["zip", "-qr", out, f"preds/{NAME}", f"preds/{NAME}_winstack", f"preds/{NAME}_winstack_dec2",
        f"models/{NAME}", "experiments/log.csv"])
    print("results:", out, flush=True)


if __name__ == "__main__":
    main()
