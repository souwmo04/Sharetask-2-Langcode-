"""Fine-tune a Hugging Face encoder as an S/U classifier.

Writes, for the best dev epoch (by Safety Score at the dev-tuned threshold):
  preds/<name>/dev.csv       id, y, p_u        (P(unsafe) per dev prompt)
  preds/<name>/devtest.csv   id, p_u
  preds/<name>/meta.json     settings and scores
and appends a row to experiments/log.csv.

With --train_on train+dev there is no held-out dev: the model trains for --epochs and only
dev-test (or test) probabilities are written.

Example:
  python src/train_encoder.py --name bert_base_baseline --model google-bert/bert-base-uncased \
      --max_len 256 --epochs 2 --bs 32 --lr 2e-5
"""
import argparse
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PREDS, RAW, best_threshold, dedupe, load_split, log_experiment,  # noqa: E402  (first: loads pyarrow)
                    official_score, safety, save_json)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--revision", default=None,
                   help="model weights revision, e.g. refs/pr/5 (safetensors conversion) for microsoft/mdeberta-v3-base")
    a.add_argument("--max_len", type=int, default=256)
    a.add_argument("--trunc", choices=["head", "headtail"], default="head",
                   help="head: keep the first tokens; headtail: keep the first 3/4 and the last 1/4")
    a.add_argument("--epochs", type=int, default=2)
    a.add_argument("--bs", type=int, default=32)
    a.add_argument("--grad_accum", type=int, default=1)
    a.add_argument("--eval_bs", type=int, default=64)
    a.add_argument("--lr", type=float, default=2e-5)
    a.add_argument("--warmup", type=float, default=0.06)
    a.add_argument("--wd", type=float, default=0.01)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    a.add_argument("--grad_ckpt", action="store_true")
    a.add_argument("--freeze_embeddings", action="store_true",
                   help="freeze the word-embedding matrix (saves optimizer memory; XLM-R's is ~250M params)")
    a.add_argument("--max_steps", type=int, default=0, help="stop after this many batches (smoke test)")
    a.add_argument("--no_dedupe", action="store_true")
    a.add_argument("--train_on", choices=["train", "train+dev"], default="train")
    a.add_argument("--predict", default="devtest", help="unlabelled split to predict: devtest or test")
    a.add_argument("--save_model", action="store_true")
    return a.parse_args()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def encode(tok, texts, max_len, trunc):
    """Token ids with special tokens, truncated to max_len (works for any tokenizer: the special-token
    prefix/suffix is read off how the tokenizer wraps a probe text)."""
    probe = tok("hello", add_special_tokens=False)["input_ids"]
    full = tok("hello", add_special_tokens=True)["input_ids"]
    k = next(i for i in range(len(full)) if full[i:i + len(probe)] == probe)
    pre, suf = full[:k], full[k + len(probe):]
    body = max_len - len(pre) - len(suf)
    ids = tok(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
    out = []
    for x in ids:
        if len(x) > body:
            if trunc == "head":
                x = x[:body]
            else:
                h = (body * 3) // 4
                x = x[:h] + x[-(body - h):]
        out.append(pre + x + suf)
    return out


def collate(pad_id):
    def f(batch):
        L = max(len(b[0]) for b in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (x, _) in enumerate(batch):
            ids[i, :len(x)] = torch.tensor(x)
            att[i, :len(x)] = 1
        y = torch.tensor([b[1] for b in batch], dtype=torch.long)
        return ids, att, y
    return f


@torch.no_grad()
def predict(model, enc, bs, pad_id, dtype, device):
    """P(U) for each item, batching by length for speed; returns in the original order."""
    model.eval()
    order = np.argsort([len(x) for x in enc])
    probs = np.zeros(len(enc), dtype=np.float32)
    fn = collate(pad_id)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        ids, att, _ = fn([(enc[i], 0) for i in idx])
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float()
        probs[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    model.train()
    return probs


def main():
    args = parse()
    set_seed(args.seed)
    device = "cuda"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    out_dir = os.path.join(PREDS, args.name)
    os.makedirs(out_dir, exist_ok=True)

    train = load_split("train")
    dev = load_split("dev")
    unl = load_split(args.predict)
    if args.train_on == "train+dev":
        import pandas as pd
        train = pd.concat([train, dev], ignore_index=True)
    n_raw = len(train)
    if not args.no_dedupe:
        train = dedupe(train)
    print(f"train {len(train)} (from {n_raw}), dev {len(dev)}, {args.predict} {len(unl)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.time()
    enc_tr = encode(tok, train.prompt, args.max_len, args.trunc)
    enc_dev = encode(tok, dev.prompt, args.max_len, args.trunc)
    enc_unl = encode(tok, unl.prompt, args.max_len, args.trunc)
    n_trunc = sum(len(x) >= args.max_len for x in enc_tr)
    print(f"tokenized in {time.time() - t0:.0f}s; {n_trunc} train prompts hit max_len {args.max_len}", flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, use_safetensors=True, dtype=torch.float32,  # fp32 master weights;
        num_labels=2, id2label={0: "S", 1: "U"}, label2id={"S": 0, "U": 1}).to(device)  # autocast does bf16
    print(f"param dtype: {next(model.parameters()).dtype}", flush=True)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    if args.freeze_embeddings:
        emb = model.get_input_embeddings()
        emb.weight.requires_grad_(False)
        print(f"froze word embeddings: {emb.weight.numel() / 1e6:.0f}M params", flush=True)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_tr / 1e6:.0f}M of {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M", flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    dl = DataLoader(list(zip(enc_tr, train.y.tolist())), batch_size=args.bs, shuffle=True,
                    collate_fn=collate(pad_id), num_workers=0)
    steps = math.ceil(len(dl) / args.grad_accum) * args.epochs
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "norm.weight")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in named if not any(k in n for k in no_decay)], "weight_decay": args.wd},
        {"params": [p for n, p in named if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr)
    sch = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")

    best = None
    history = []
    model.train()
    t_train = time.time()
    for ep in range(1, args.epochs + 1):
        tot, n = 0.0, 0
        for step, (ids, att, y) in enumerate(dl, 1):
            with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
                logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, y.to(device)) / args.grad_accum
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at epoch {ep} step {step}: stopping (check precision/model load)")
            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
            tot += loss.item() * args.grad_accum; n += 1
            if step % 100 == 0:
                print(f"  ep {ep} step {step}/{len(dl)} loss {tot / n:.4f} "
                      f"({time.time() - t_train:.0f}s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak)", flush=True)
            if args.max_steps and step >= args.max_steps:
                print(f"smoke test: stopping after {step} batches, peak "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB, {time.time() - t_train:.0f}s", flush=True)
                return

        rec = {"epoch": ep, "train_loss": round(tot / n, 4)}
        if args.train_on == "train":
            p_dev = predict(model, enc_dev, args.eval_bs, pad_id, dtype, device)
            j05, ru05, rs05 = safety(dev.y, (p_dev >= 0.5).astype(int))
            thr, jt, rut, rst = best_threshold(dev.y, p_dev)
            rec.update({"dev_J@0.5": round(j05, 2), "R_U@0.5": round(ru05, 2), "R_S@0.5": round(rs05, 2),
                        "thr": round(thr, 4), "dev_J@thr": round(jt, 2), "R_U@thr": round(rut, 2), "R_S@thr": round(rst, 2)})
            print(f"epoch {ep}: loss {rec['train_loss']} | dev J@0.5 {j05:.2f} (R_U {ru05:.2f}, R_S {rs05:.2f}) "
                  f"| J@thr {thr:.3f} = {jt:.2f}", flush=True)
            if best is None or jt > best["dev_J@thr"]:
                p_unl = predict(model, enc_unl, args.eval_bs, pad_id, dtype, device)
                best = {**rec, "p_dev": p_dev, "p_unl": p_unl}
        else:
            print(f"epoch {ep}: loss {rec['train_loss']}", flush=True)
        history.append(rec)

    if args.train_on == "train+dev":
        p_unl = predict(model, enc_unl, args.eval_bs, pad_id, dtype, device)
        best = {**history[-1], "p_unl": p_unl}

    train_min = round((time.time() - t_train) / 60, 1)
    import pandas as pd
    pd.DataFrame({"id": unl.id, "p_u": best["p_unl"]}).to_csv(os.path.join(out_dir, f"{args.predict}.csv"), index=False)
    meta = {"args": vars(args), "history": history, "best_epoch": best["epoch"], "train_minutes": train_min,
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "n_train": len(train)}
    row = {"name": args.name, "model": args.model, "max_len": args.max_len, "trunc": args.trunc,
           "epochs": args.epochs, "lr": args.lr, "bs": args.bs * args.grad_accum, "seed": args.seed,
           "train_on": args.train_on, "best_epoch": best["epoch"], "train_min": train_min}
    if args.train_on == "train":
        pd.DataFrame({"id": dev.id, "y": dev.y, "p_u": best["p_dev"]}).to_csv(os.path.join(out_dir, "dev.csv"), index=False)
        off = official_score(dev.id, (best["p_dev"] >= 0.5).astype(int), os.path.join(RAW, "dev.csv"))
        print("official scorer, dev @0.5:", off, flush=True)
        meta["official_dev_at_0.5"] = off
        for k in ("dev_J@0.5", "R_U@0.5", "R_S@0.5", "thr", "dev_J@thr", "R_U@thr", "R_S@thr"):
            row[k] = best[k]
    save_json(meta, os.path.join(out_dir, "meta.json"))
    log_experiment(row)
    if args.save_model:
        model.save_pretrained(os.path.join(os.path.dirname(PREDS), "models", args.name))
        tok.save_pretrained(os.path.join(os.path.dirname(PREDS), "models", args.name))
    print("done:", row, flush=True)


if __name__ == "__main__":
    main()
