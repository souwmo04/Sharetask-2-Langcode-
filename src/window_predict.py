"""Idea 1, window-pooled risk for long prompts (inference only, no retraining).

A trained classifier sees at most max_len tokens; for longer prompts training used head+tail truncation,
so the middle of a long prompt is never read. Here every prompt longer than the window is cut into
overlapping windows that together cover all of it; each window is scored by the same model, and the
per-window P(U) are saved so that pooling rules can be compared offline (src/window_pool.py).

  python -I -X utf8 src/window_predict.py --run qwen3_4b_qlora_r16_ep2 --model Qwen/Qwen3-4B-Base \
      --adapter models/qwen3_4b_qlora_r16_ep2 --splits dev devtest

Writes preds/<run>/<split>_windows.csv: id, n_tokens, win (-1 = the head+tail view the model was trained
on), start, p_u. Each prompt is scored on its own; nothing is shared between prompts.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, ROOT, load_split  # noqa: E402  (imports pyarrow first)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

# GPUs without bf16 (Kaggle T4/P100): set LC_FP16=1 to load and compute in fp16 (training uses a GradScaler)
DT = torch.float16 if os.environ.get("LC_FP16") else torch.bfloat16
from peft import PeftModel, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
import gemma4_cls  # noqa: E402,F401  (registers the Gemma 4 text classification class)

from train_encoder import encode, predict  # noqa: E402


def windows(x, body, stride):
    """Start offsets of windows of length body covering all of x (the last one ends at len(x))."""
    starts = list(range(0, max(len(x) - body, 0) + 1, stride))
    if starts[-1] + body < len(x):
        starts.append(len(x) - body)
    return starts


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True, help="preds/<run> to write into (the run that made the adapter)")
    a.add_argument("--model", required=True)
    a.add_argument("--adapter", required=True)
    a.add_argument("--splits", nargs="+", default=["dev", "devtest"])
    a.add_argument("--max_len", type=int, default=512)
    a.add_argument("--overlap", type=float, default=0.25, help="fraction of a window shared with the next")
    a.add_argument("--eval_bs", type=int, default=8)
    args = a.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    probe = tok("hello", add_special_tokens=False)["input_ids"]
    full = tok("hello", add_special_tokens=True)["input_ids"]
    k = next(i for i in range(len(full)) if full[i:i + len(probe)] == probe)
    pre, suf = full[:k], full[k + len(probe):]
    body = args.max_len - len(pre) - len(suf)
    stride = int(body * (1 - args.overlap))

    # load exactly as in train_llm.py so the head+tail scores reproduce the saved predictions
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=DT,
                             llm_int8_enable_fp32_cpu_offload=gemma4_cls.is_gemma4(args.model))
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, quantization_config=bnb, dtype=DT,
        id2label={0: "S", 1: "U"}, label2id={"S": 0, "U": 1}, device_map=gemma4_cls.device_map(args.model))
    model.config.pad_token_id = tok.pad_token_id
    model = gemma4_cls.prepare(model, args.model)
    model = PeftModel.from_pretrained(model, os.path.join(ROOT, args.adapter) if not os.path.isabs(args.adapter)
                                      else args.adapter)
    model.eval()

    for split in args.splits:
        df = load_split(split)
        ids = tok(list(df.prompt), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        long_i = [i for i, x in enumerate(ids) if len(x) > body]
        items, meta = [], []
        ht = encode(tok, df.prompt.iloc[long_i], args.max_len, "headtail")
        for j, i in enumerate(long_i):
            items.append(ht[j]); meta.append((df.id.iloc[i], len(ids[i]), -1, -1))
            for w, s in enumerate(windows(ids[i], body, stride)):
                items.append(pre + ids[i][s:s + body] + suf); meta.append((df.id.iloc[i], len(ids[i]), w, s))
        print(f"{split}: {len(long_i)} of {len(df)} prompts exceed {body} tokens -> {len(items)} views to score",
              flush=True)
        t0 = time.time()
        p = predict(model, items, args.eval_bs, tok.pad_token_id, DT, "cuda")
        print(f"  scored in {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        out = pd.DataFrame(meta, columns=["id", "n_tokens", "win", "start"])
        out["p_u"] = p
        path = os.path.join(PREDS, args.run, f"{split}_windows.csv")
        out.to_csv(path, index=False)
        # check: the head+tail view must reproduce the run's saved P(U)
        sp = os.path.join(PREDS, args.run, f"{split}.csv")
        if not os.path.exists(sp):
            print("  wrote", path, "(no saved P(U) to check against)", flush=True)
            continue
        saved = pd.read_csv(sp, dtype={"id": str}).set_index("id").p_u
        h = out[out.win == -1].set_index("id").p_u
        diff = (h - saved.loc[h.index]).abs()
        print(f"  head+tail vs saved P(U): max diff {diff.max():.4f}, mean {diff.mean():.5f}; "
              f"label flips at 0.5: {((h >= .5) != (saved.loc[h.index] >= .5)).sum()}", flush=True)
        print("  wrote", path, flush=True)


if __name__ == "__main__":
    main()
