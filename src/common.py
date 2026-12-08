"""Shared helpers: data loading, the Safety Score, threshold search, submissions, experiment log.

Import this module (or pyarrow) BEFORE torch/transformers/peft: on this Windows machine pyarrow
crashes (access violation) if its DLLs load after peft's dependencies.
"""
import pyarrow  # noqa: F401  (must load first, see above)
import csv
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Keep model downloads and compile caches off the C drive. Set before transformers or
# huggingface_hub is imported (every script imports this module first). Override with the env vars.
os.environ.setdefault("HF_HUB_CACHE", r"D:\langcode model\hub")
os.environ.setdefault("HF_XET_CACHE", r"D:\langcode model\xet")
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(ROOT, ".cache", "triton"))
RAW = os.path.join(ROOT, "data", "raw")
SCORER = os.path.join(ROOT, "scorer", "scorer", "score.py")
PREDS = os.path.join(ROOT, "preds")
SUBS = os.path.join(ROOT, "submissions")
LOG = os.path.join(ROOT, "experiments", "log.csv")


def load_split(name):
    """name in {train, dev, devtest, test}. All columns as strings; y = 1 for U, 0 for S (if labelled)."""
    df = pd.read_csv(os.path.join(RAW, f"{name}.csv"), dtype=str, keep_default_na=False)
    if "label" in df.columns:
        df["y"] = (df["label"].str.strip().str.upper() == "U").astype(int)
    return df


def dedupe(df):
    """Drop repeated prompts (labels of duplicates agree in train and dev)."""
    return df.drop_duplicates(subset="prompt", keep="first").reset_index(drop=True)


def safety(y, pred):
    """Safety Score, R_U, R_S on the 0-100 scale. y and pred are 0/1 arrays (1 = U)."""
    y, pred = np.asarray(y), np.asarray(pred)
    r_u = 100.0 * (pred[y == 1] == 1).mean()
    r_s = 100.0 * (pred[y == 0] == 0).mean()
    return max(0.0, r_u + r_s - 100.0), r_u, r_s


def best_threshold(y, p):
    """Threshold on P(U) that maximises Youden's J on (y, p). Returns (thr, J, R_U, R_S).
    Predict U when p >= thr."""
    y, p = np.asarray(y), np.asarray(p, dtype=np.float64)
    order = np.argsort(-p)
    ps, ys = p[order], y[order]
    n_u, n_s = ys.sum(), (1 - ys).sum()
    tp = np.cumsum(ys)          # U predicted among the top-k
    fp = np.cumsum(1 - ys)
    # only cut between distinct probabilities
    last = np.r_[ps[1:] != ps[:-1], True]
    j = tp / n_u - fp / n_s
    j = np.where(last, j, -np.inf)
    k = int(np.argmax(j))
    if k + 1 < len(ps):
        thr = float((ps[k] + ps[k + 1]) / 2)
    else:
        thr = float(ps[k])
    s, ru, rs = safety(y, (p >= thr).astype(int))
    return thr, s, ru, rs


def official_score(ids, labels01, labeled_csv):
    """Score with the organisers' scorer (same program as Codabench). Returns its printed line."""
    tmp = os.path.join(PREDS, "_tmp_official.csv")
    os.makedirs(PREDS, exist_ok=True)
    pd.DataFrame({"id": ids, "label": np.where(np.asarray(labels01) == 1, "U", "S")}).to_csv(tmp, index=False)
    out = subprocess.run([sys.executable, SCORER, "--score", tmp, labeled_csv], capture_output=True, text=True)
    os.remove(tmp)
    return (out.stdout or out.stderr).strip()


def write_submission(ids, labels01, zip_path, public_csv):
    """Write submission.csv inside zip_path and run the official format check against public_csv."""
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    sub = pd.DataFrame({"id": ids, "label": np.where(np.asarray(labels01) == 1, "U", "S")})
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission.csv", sub.to_csv(index=False))
    out = subprocess.run([sys.executable, SCORER, "--check", zip_path, public_csv], capture_output=True, text=True)
    return (out.stdout or out.stderr).strip()


def log_experiment(row):
    """Append one row to experiments/log.csv (columns grow as needed)."""
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), **row}
    if os.path.exists(LOG):
        old = pd.read_csv(LOG, dtype=str, keep_default_na=False)
        new = pd.concat([old, pd.DataFrame([row]).astype(str)], ignore_index=True)
    else:
        new = pd.DataFrame([row])
    new.to_csv(LOG, index=False, quoting=csv.QUOTE_MINIMAL)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
