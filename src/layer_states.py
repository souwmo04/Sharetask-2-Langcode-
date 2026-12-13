"""Idea L (layer probes): save the last-token hidden state of every layer of a fine-tuned member.

Recent work finds harmful/benign prompts most separable in middle layers (about 50-70% of depth), while our
classifiers read only the last layer. This dumps, for each prompt, the hidden state at the token the
classification head reads (last non-pad token), for every layer, so that probes can be fitted offline
(src/layer_probe.py). Same input view as training (512 tokens, head+tail). Each prompt is scored on its own.

  python -I -X utf8 src/layer_states.py --run r64_qwen35_4b --model Qwen/Qwen3.5-4B --adapter models/r64_qwen35_4b

Writes hidden/<run>/<split>.npy (n_prompts x n_layers+1 x hidden, float16) and <split>_ids.csv (outside git).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_split  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

DT = torch.float16 if os.environ.get("LC_FP16") else torch.bfloat16
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
import gemma4_cls  # noqa: E402,F401

from train_encoder import collate, encode  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--adapter", required=True)
    a.add_argument("--splits", nargs="+", default=["dev", "devtest"])
    a.add_argument("--max_len", type=int, default=512)
    a.add_argument("--eval_bs", type=int, default=8)
    args = a.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=DT)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, quantization_config=bnb, dtype=DT,
        id2label={0: "S", 1: "U"}, label2id={"S": 0, "U": 1})
    model.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(model, os.path.join(ROOT, args.adapter))
    model.eval()
    out_dir = os.path.join(ROOT, "hidden", args.run)
    os.makedirs(out_dir, exist_ok=True)
    fn = collate(tok.pad_token_id)

    for split in args.splits:
        df = load_split(split)
        enc = encode(tok, df.prompt, args.max_len, "headtail")
        order = np.argsort([len(x) for x in enc])
        H, P = None, np.zeros(len(enc), dtype=np.float32)
        t0 = time.time()
        for s in range(0, len(order), args.eval_bs):
            idx = order[s:s + args.eval_bs]
            ids, att, _ = fn([(enc[i], 0) for i in idx])
            ids, att = ids.cuda(), att.cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=DT):
                o = model(input_ids=ids, attention_mask=att, output_hidden_states=True)
            last = att.sum(1) - 1
            hs = torch.stack([h[torch.arange(len(idx), device=h.device), last] for h in o.hidden_states], 1)
            if H is None:
                H = np.zeros((len(enc),) + tuple(hs.shape[1:]), dtype=np.float16)
            H[idx] = hs.float().cpu().numpy().astype(np.float16)
            P[idx] = torch.softmax(o.logits.float(), -1)[:, 1].cpu().numpy()
        np.save(os.path.join(out_dir, f"{split}.npy"), H)
        pd.DataFrame({"id": df.id, "p_u": P}).to_csv(os.path.join(out_dir, f"{split}_ids.csv"), index=False)
        print(f"{split}: {H.shape} in {time.time() - t0:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
