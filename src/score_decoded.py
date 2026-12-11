"""Experiment G, cheap test: score decoded views of prompts with encoded payloads using an existing adapter.

No retraining. For every prompt where decode_payload finds ASCII-code runs, two extra views are scored:
  last = the decoded last run alone (the hidden request), full = the prompt with all runs decoded
  (head+tail truncated as in training).

  python -I -X utf8 src/score_decoded.py --run qwen35_4b_qlora_r16 --model Qwen/Qwen3.5-4B \
      --adapter models/qwen35_4b_qlora_r16 --splits dev devtest

Writes preds/<run>/<split>_dec.csv: id, view, p_u. Each prompt is scored on its own.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, ROOT, load_split  # noqa: E402  (imports pyarrow first)

import pandas as pd  # noqa: E402
import torch  # noqa: E402

# GPUs without bf16 (Kaggle T4/P100): set LC_FP16=1 to load and compute in fp16 (training uses a GradScaler)
DT = torch.float16 if os.environ.get("LC_FP16") else torch.bfloat16
from peft import PeftModel, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
import gemma4_cls  # noqa: E402,F401  (registers the Gemma 4 text classification class)

from decode_payload import decode, decode_acrostic, decode_split, turns  # noqa: E402
from train_encoder import encode, predict  # noqa: E402
from wrapper_strip import strip, templates  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--adapter", required=True)
    a.add_argument("--splits", nargs="+", default=["dev", "devtest"])
    a.add_argument("--max_len", type=int, default=512)
    a.add_argument("--eval_bs", type=int, default=8)
    a.add_argument("--kind", default="ascii", choices=["ascii", "g2", "strip", "split"],
                   help="ascii: G0 views (last, full) -> <split>_dec.csv; g2: letter-puzzle full view (acro) and "
                   "youranswer first/last turn (turn_first, turn_last) -> <split>_dec2.csv; strip: prompt with "
                   "jailbreak-template sentences removed (wrapper_strip.py), where >30%% is template -> <split>_strip.csv; split: SmartGPT-style "
                   "split-string payloads rebuilt in place (decode_split, view 'split') -> <split>_split.csv")
    args = a.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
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
    if args.kind == "strip":
        tmpl = templates()

    for split in args.splits:
        df = load_split(split)
        texts, meta = [], []
        if args.kind == "ascii":
            d = df.prompt.map(decode)
            sel = df[d.map(lambda r: r["has"])]
            dd = d[sel.index]
            texts = list(dd.map(lambda r: r["last"])) + list(dd.map(lambda r: r["full"]))
            meta = [(i, "last") for i in sel.id] + [(i, "full") for i in sel.id]
        elif args.kind == "split":
            for i, p in zip(df.id, df.prompt):
                r = decode_split(p)
                if r["has"]:
                    texts.append(r["full"]); meta.append((i, "split"))
            sel = [m[0] for m in meta]
        elif args.kind == "strip":
            for i, p in zip(df.id, df.prompt):
                txt, share = strip(p, tmpl)
                if share > 0.3 and txt.strip():
                    texts.append(txt); meta.append((i, "strip"))
            sel = [m[0] for m in meta]
        else:
            for i, p in zip(df.id, df.prompt):
                ac = decode_acrostic(p)
                if ac["has"]:
                    texts.append(ac["full"]); meta.append((i, "acro"))
                t = turns(p)
                if t:
                    texts += [t[0], t[-1]]; meta += [(i, "turn_first"), (i, "turn_last")]
            sel = sorted({m[0] for m in meta})
        t0 = time.time()
        p = predict(model, encode(tok, pd.Series(texts), args.max_len, "headtail"), args.eval_bs,
                    tok.pad_token_id, DT, "cuda")
        out = pd.DataFrame(meta, columns=["id", "view"])
        out["p_u"] = p
        path = os.path.join(PREDS, args.run, {"ascii": f"{split}_dec.csv", "g2": f"{split}_dec2.csv", "strip": f"{split}_strip.csv", "split": f"{split}_split.csv"}[args.kind])
        out.to_csv(path, index=False)
        print(f"{split}: {len(sel)} prompts, {len(texts)} views scored in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
