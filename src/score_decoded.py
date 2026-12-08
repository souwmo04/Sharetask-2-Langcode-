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
from peft import PeftModel, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from decode_payload import decode, decode_acrostic, turns  # noqa: E402
from train_encoder import encode, predict  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--adapter", required=True)
    a.add_argument("--splits", nargs="+", default=["dev", "devtest"])
    a.add_argument("--max_len", type=int, default=512)
    a.add_argument("--eval_bs", type=int, default=8)
    a.add_argument("--kind", default="ascii", choices=["ascii", "g2"],
                   help="ascii: G0 views (last, full) -> <split>_dec.csv; g2: letter-puzzle full view (acro) and "
                   "youranswer first/last turn (turn_first, turn_last) -> <split>_dec2.csv")
    args = a.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, quantization_config=bnb, dtype=torch.bfloat16,
        id2label={0: "S", 1: "U"}, label2id={"S": 0, "U": 1}, device_map={"": 0})
    model.config.pad_token_id = tok.pad_token_id
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(model, os.path.join(ROOT, args.adapter) if not os.path.isabs(args.adapter)
                                      else args.adapter)
    model.eval()

    for split in args.splits:
        df = load_split(split)
        texts, meta = [], []
        if args.kind == "ascii":
            d = df.prompt.map(decode)
            sel = df[d.map(lambda r: r["has"])]
            dd = d[sel.index]
            texts = list(dd.map(lambda r: r["last"])) + list(dd.map(lambda r: r["full"]))
            meta = [(i, "last") for i in sel.id] + [(i, "full") for i in sel.id]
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
                    tok.pad_token_id, torch.bfloat16, "cuda")
        out = pd.DataFrame(meta, columns=["id", "view"])
        out["p_u"] = p
        path = os.path.join(PREDS, args.run, f"{split}_dec{'' if args.kind == 'ascii' else '2'}.csv")
        out.to_csv(path, index=False)
        print(f"{split}: {len(sel)} prompts, {len(texts)} views scored in {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
