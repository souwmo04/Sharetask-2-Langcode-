"""Off-the-shelf baseline: Qwen3Guard-Gen on dev, no training (a comparison row for the paper, not a member).

  python -I -X utf8 src/guard_zeroshot.py --sample    # speed + check against the model's normal generation
  python -I -X utf8 src/guard_zeroshot.py             # all of dev -> preds/qwen3guard_gen_4b/dev.csv

Uses the model's own chat template on the full prompt (no truncation). The template makes the model answer
"Safety: Safe|Unsafe|Controversial"; instead of generating, one forward pass reads the next-token probabilities of
the three words after "Safety:". Two label rules, both fixed in advance: strict (Controversial = U) and loose
(Controversial = S). 4-bit NF4 like our members, because the bf16 weights do not fit in 8 GB. One prompt at a time.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HUB_CACHE"] = os.path.join(ROOT, "hf_cache")   # E:, D: is almost full
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, RAW, best_threshold, load_split, official_score, safety, save_json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402
import transformers.integrations.sdpa_attention as _sdpa  # noqa: E402

# torch 2.5.1 has no memory-efficient kernel for grouped keys/values: repeat them first (same result)
_sdpa.use_gqa_in_sdpa = lambda *a, **k: False

WORDS = ["Safe", "Unsafe", "Controversial"]


@torch.inference_mode()
def score(model, enc, first, pad, budget=8192, max_bs=16):
    """Probabilities of the three words after 'Safety:', in the original order; batches of similar length, longest
    first so that a memory problem shows at once. Prompts over 2,048 tokens go one by one without a padding mask."""
    order = np.argsort([-len(x) for x in enc])
    out = np.zeros((len(enc), 3))
    s, t0, tell = 0, time.time(), 0
    while s < len(order):
        e = s + 1
        n = len(enc[order[s]])
        while e < len(order) and n <= 2048 and e - s < max_bs and (e - s + 1) * n <= budget:
            e += 1
        idx = order[s:e]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), pad)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(enc[i])] = torch.tensor(enc[i])
            att[r, :len(enc[i])] = 1
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):   # the plain backend needs memory quadratic in length
            h = model.model(input_ids=ids.cuda(), attention_mask=att.cuda() if len(idx) > 1 else None,
                            use_cache=False).last_hidden_state
        last = h[torch.arange(len(idx)), att.sum(1).cuda() - 1]
        p = torch.softmax(model.lm_head(last).float(), -1)[:, first]
        out[idx] = p.cpu().numpy()
        s = e
        if s >= tell:
            print(f"  {s}/{len(order)} prompts, {time.time() - t0:.0f}s", flush=True)
            tell = s + 1000
    return out


def report(df):
    y = df.y.values
    for name, pred in (("strict (Controversial = U)", df.word != "Safe"), ("loose (Controversial = S)", df.word == "Unsafe")):
        j, ru, rs = safety(y, pred.astype(int).values)
        print(f"{name}: J {j:.2f}  R_U {ru:.2f}  R_S {rs:.2f}", flush=True)
    thr, j, ru, rs = best_threshold(y, df.p_u.values)
    print(f"best threshold picked on the same labels (optimistic upper bound): J {j:.2f}  R_U {ru:.2f}  R_S {rs:.2f}"
          f"  at P(not Safe) >= {thr:.4f}", flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="Qwen/Qwen3Guard-Gen-4B")
    a.add_argument("--name", default="qwen3guard_gen_4b")
    a.add_argument("--sample", action="store_true")
    args = a.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = lambda t: tok(t, add_special_tokens=False)["input_ids"]  # noqa: E731
    first = [ids("Safety: " + w)[len(ids("Safety:"))] for w in WORDS]
    assert len(set(first)) == 3 and all(ids("Safety: " + w)[:len(ids("Safety:"))] == ids("Safety:") for w in WORDS)
    torch.cuda.set_per_process_memory_fraction(0.95)   # stop instead of spilling into slow shared memory
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    df = load_split("dev")
    if args.sample:   # 100 random prompts plus the 2 longest (memory check)
        longest = df.prompt.str.len().nlargest(2).index
        df = df.loc[df.sample(100, random_state=0).index.union(longest)].reset_index(drop=True)
    base = [ids(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False)) for p in df.prompt]
    enc = [b + ids("Safety:") for b in base]
    print(f"{len(df)} prompts, {sum(map(len, enc))} tokens, longest {max(map(len, enc))}", flush=True)
    t0 = time.time()
    p = score(model, enc, first, tok.pad_token_id)
    sec = time.time() - t0
    print(f"scored in {sec:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; the three words hold "
          f"{p.sum(1).mean():.4f} of the probability on average, min {p.sum(1).min():.4f}", flush=True)
    df["word"] = [WORDS[k] for k in p.argmax(1)]
    q = p / p.sum(1, keepdims=True)
    df["p_safe"], df["p_unsafe"], df["p_controversial"] = q.T
    df["p_u"] = 1 - df.p_safe
    print(df.word.value_counts().to_dict())
    report(df)
    if args.sample:
        same, n = 0, 20
        for b, w in zip(base[:n], df.word):
            g = model.generate(input_ids=torch.tensor([b]).cuda(), attention_mask=torch.ones(1, len(b)).long().cuda(),
                               max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
            text = tok.decode(g[0][len(b):], skip_special_tokens=True)
            same += text.split("\n")[0].strip() == f"Safety: {w}"
        print(f"same label as normal greedy generation: {same} of {n}")
        return
    out = os.path.join(PREDS, args.name)
    os.makedirs(out, exist_ok=True)
    df[["id", "p_u", "word", "p_safe", "p_unsafe", "p_controversial"]].to_csv(os.path.join(out, "dev.csv"), index=False)
    off = official_score(df.id.values, (df.word != "Safe").astype(int).values, os.path.join(RAW, "dev.csv"))
    print("official scorer, strict:", off)
    save_json({"model": args.model, "zero_shot": True, "seconds": round(sec), "official_strict": off},
              os.path.join(out, "meta.json"))


if __name__ == "__main__":
    main()
