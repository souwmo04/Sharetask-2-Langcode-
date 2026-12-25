"""Head+tail P(U) for one split from a saved adapter (inference only; used in the test phase).

  python -I -X utf8 src/predict_split.py --run e3_qwen35_4b_ep3 --model Qwen/Qwen3.5-4B \
      --adapter models/e3_qwen35_4b_ep3 --split test

Writes preds/<run>/<split>.csv (id, p_u), the same view and settings the run was trained with (512 tokens,
head+tail), loaded exactly as in train_llm.py. Each prompt is scored on its own.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, ROOT, load_split  # noqa: E402  (imports pyarrow first)

import pandas as pd  # noqa: E402
import torch  # noqa: E402

DT = torch.float16 if os.environ.get("LC_FP16") else torch.bfloat16
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
import gemma4_cls  # noqa: E402,F401

from train_encoder import encode, predict  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--adapter", required=True)
    a.add_argument("--split", required=True)
    a.add_argument("--max_len", type=int, default=512)
    a.add_argument("--trunc", default="headtail")
    a.add_argument("--eval_bs", type=int, default=8)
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
    model = PeftModel.from_pretrained(model, args.adapter if os.path.isabs(args.adapter)
                                      else os.path.join(ROOT, args.adapter))
    model.eval()

    df = load_split(args.split)
    enc = encode(tok, df.prompt, args.max_len, args.trunc)
    t0 = time.time()
    p = predict(model, enc, args.eval_bs, tok.pad_token_id, DT, "cuda")
    os.makedirs(os.path.join(PREDS, args.run), exist_ok=True)
    path = os.path.join(PREDS, args.run, f"{args.split}.csv")
    pd.DataFrame({"id": df.id, "p_u": p}).to_csv(path, index=False)
    print(f"{args.split}: {len(df)} prompts in {time.time() - t0:.0f}s, P(U)>=0.5 for {(p >= .5).mean():.1%} -> {path}",
          flush=True)


if __name__ == "__main__":
    main()
