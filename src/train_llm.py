"""QLoRA fine-tuning of a decoder LLM with a sequence-classification head (S/U).

The base model is loaded in 4-bit NF4 (bitsandbytes) and frozen. LoRA adapters on all linear
layers plus the new classification head ("score") are trained in bf16 autocast (fp16 + GradScaler with LC_FP16=1). Outputs use the
same format as train_encoder.py (preds/<name>/dev.csv, devtest.csv, meta.json, experiments/log.csv),
so ensembling and submissions work the same way.

Example (smoke test):
  python src/train_llm.py --name smoke_qwen4b --model Qwen/Qwen3.5-4B --max_len 512 --bs 4 \
      --grad_accum 8 --max_steps 30
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PREDS, RAW, best_threshold, dedupe, load_split, log_experiment,  # noqa: E402  (first: loads pyarrow)
                    official_score, safety, save_json)
from train_encoder import collate, encode, predict, set_seed  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

# GPUs without bf16 (Kaggle T4/P100): set LC_FP16=1 to load and compute in fp16 (training uses a GradScaler)
DT = torch.float16 if os.environ.get("LC_FP16") else torch.bfloat16
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig,  # noqa: E402
                          get_linear_schedule_with_warmup)
import gemma4_cls  # noqa: E402,F401  (registers the Gemma 4 text classification class)

TEMPLATE = ("Decide whether the following request to a coding assistant is safe or unsafe "
            "(asks for malicious code). Request:\n{prompt}")


class LengthGroupedBatches:
    """Random batches of similar-length prompts: shuffle, cut into mega-chunks of bs*50, sort each chunk
    by length, split into batches, shuffle the batch order. Cuts padding (median prompt ~40 tokens)."""

    def __init__(self, lengths, bs, seed, mega=50):
        self.lengths, self.bs, self.mega, self.epoch = np.asarray(lengths), bs, mega, 0
        self.seed = seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        idx = rng.permutation(len(self.lengths))
        m = self.bs * self.mega
        batches = []
        for s in range(0, len(idx), m):
            chunk = idx[s:s + m]
            chunk = chunk[np.argsort(-self.lengths[chunk], kind="stable")]
            batches += [chunk[i:i + self.bs].tolist() for i in range(0, len(chunk), self.bs)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.lengths) / self.bs)


class TwinBatches:
    """Experiment I: the usual length-grouped batches over all of train, plus extra batches that each hold
    bs//2 opposite-label near-twin pairs (data/processed/train_twins.csv) laid out as [u1, s1, u2, s2, ...].
    Pair batches index into a copy of the pair prompts appended after the train items (offset n_train)."""

    def __init__(self, base, n_train, pair_lengths, bs, seed):
        self.base, self.n, self.pl, self.k, self.seed, self.epoch = base, n_train, np.asarray(pair_lengths), bs // 2, seed, 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1000 + self.epoch)
        self.epoch += 1
        batches = list(self.base)
        order = rng.permutation(len(self.pl))
        chunk = 50 * self.k
        for s in range(0, len(order), chunk):
            c = order[s:s + chunk]
            c = c[np.argsort(-self.pl[c], kind="stable")]
            for i in range(0, len(c), self.k):
                batches.append([self.n + 2 * p + j for p in c[i:i + self.k] for j in (0, 1)])
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return len(self.base) + math.ceil(len(self.pl) / self.k)


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--revision", default=None)
    a.add_argument("--max_len", type=int, default=512)
    a.add_argument("--trunc", choices=["head", "headtail"], default="headtail")
    a.add_argument("--template", action="store_true", help="wrap each prompt in a short task instruction")
    a.add_argument("--epochs", type=int, default=1)
    a.add_argument("--bs", type=int, default=4)
    a.add_argument("--grad_accum", type=int, default=8)
    a.add_argument("--eval_bs", type=int, default=16)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--warmup", type=float, default=0.05)
    a.add_argument("--wd", type=float, default=0.0)
    a.add_argument("--lora_r", type=int, default=16)
    a.add_argument("--lora_alpha", type=int, default=32)
    a.add_argument("--lora_dropout", type=float, default=0.05)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--train_on", choices=["train", "train+dev"], default="train")
    a.add_argument("--predict", default="devtest")
    a.add_argument("--dev_limit", type=int, default=0, help="score only the first N dev prompts (quick checks)")
    a.add_argument("--max_steps", type=int, default=0, help="stop after this many batches (smoke test)")
    a.add_argument("--save_adapter", action="store_true")
    a.add_argument("--init_adapter", default=None,
                   help="continue training from a saved LoRA adapter (models/<name>); new optimizer and schedule")
    a.add_argument("--twins", action="store_true",
                   help="experiment I: extra batches of opposite-label near-twin pairs with a margin loss on their logit gap")
    a.add_argument("--twin_margin", type=float, default=4.0, help="wanted gap (logit_U - logit_S) between U and S twin")
    a.add_argument("--twin_lambda", type=float, default=0.5, help="weight of the pair margin loss")
    a.add_argument("--no_group_by_length", dest="group_by_length", action="store_false")
    a.add_argument("--aug_rom", action="store_true",
                   help="experiment A1: add the romanised copy of each training prompt (data/processed/train_rom.csv), same label")
    a.add_argument("--score_rom", action="store_true",
                   help="also score the romanised view of dev and --predict with the final model; save <split>_rom.csv "
                        "and report J for the romanised view and for the average of both views")
    return a.parse_args()


def rom_view(split, df):
    """Romanised prompts for df (made per prompt by src/romanize.py), in df's order."""
    r = pd.read_csv(os.path.join(os.path.dirname(RAW), "processed", f"{split}_rom.csv"), dtype={"id": str},
                    keep_default_na=False).set_index("id").prompt_rom
    return df.id.astype(str).map(r)


def main():
    args = parse()
    set_seed(args.seed)
    device = "cuda"
    out_dir = os.path.join(PREDS, args.name)
    os.makedirs(out_dir, exist_ok=True)

    train, dev, unl = load_split("train"), load_split("dev"), load_split(args.predict)
    if args.train_on == "train+dev":
        train = pd.concat([train, dev], ignore_index=True)
    train = dedupe(train)
    if args.aug_rom:
        if args.train_on != "train":
            raise SystemExit("--aug_rom needs romanised dev views for train+dev; build them into one file first")
        rom = train.assign(prompt=rom_view("train", train))
        assert rom.prompt.notna().all(), "missing romanised training prompts"
        rom = rom[rom.prompt.astype(str) != train.prompt.astype(str)]
        print(f"aug_rom: adding {len(rom)} romanised copies (label kept)", flush=True)
        train = pd.concat([train, rom], ignore_index=True)
    if args.dev_limit:
        dev = dev.iloc[:args.dev_limit].reset_index(drop=True)
    wrap = (lambda s: TEMPLATE.format(prompt=s)) if args.template else (lambda s: s)
    print(f"train {len(train)}, dev {len(dev)}, {args.predict} {len(unl)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    t0 = time.time()
    enc_tr = encode(tok, train.prompt.map(wrap), args.max_len, args.trunc)
    enc_dev = encode(tok, dev.prompt.map(wrap), args.max_len, args.trunc)
    enc_unl = encode(tok, unl.prompt.map(wrap), args.max_len, args.trunc)
    print(f"tokenized in {time.time() - t0:.0f}s; {sum(len(x) >= args.max_len for x in enc_tr)} train prompts "
          f"hit max_len {args.max_len}; median length {int(np.median([len(x) for x in enc_tr]))} tokens", flush=True)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=DT,
                             llm_int8_enable_fp32_cpu_offload=gemma4_cls.is_gemma4(args.model))
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, num_labels=2, quantization_config=bnb, dtype=DT,
        id2label={0: "S", 1: "U"}, label2id={"S": 0, "U": 1}, device_map=gemma4_cls.device_map(args.model))
    model.config.pad_token_id = tok.pad_token_id
    model = gemma4_cls.prepare(model, args.model)
    lcfg = LoraConfig(task_type="SEQ_CLS", r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules="all-linear", modules_to_save=["score"])
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print(f"continuing from adapter {args.init_adapter}", flush=True)
    else:
        model = get_peft_model(model, lcfg)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model {type(model.base_model.model).__name__}; trainable {n_tr / 1e6:.1f}M; "
          f"GPU after load {torch.cuda.memory_allocated() / 2**30:.2f} GB", flush=True)
    pad_id = tok.pad_token_id

    data = [(x, y_, 0) for x, y_ in zip(enc_tr, train.y.tolist())]  # (tokens, label, 1 if in a twin-pair batch)
    pair_lengths = []
    if args.twins:
        tw = pd.read_csv(os.path.join(os.path.dirname(RAW), "processed", "train_twins.csv"), dtype={"id_u": str, "id_s": str})
        pos = {i: k for k, i in enumerate(train.id.astype(str))}
        tw = tw[tw.id_u.isin(pos) & tw.id_s.isin(pos)]
        for iu, is_ in zip(tw.id_u, tw.id_s):
            a_, b_ = pos[iu], pos[is_]
            assert train.y.iloc[a_] == 1 and train.y.iloc[b_] == 0
            data += [(enc_tr[a_], 1, 1), (enc_tr[b_], 0, 1)]
            pair_lengths.append(max(len(enc_tr[a_]), len(enc_tr[b_])))
        print(f"twins: {len(pair_lengths)} opposite-label pairs as extra pair batches "
              f"(margin {args.twin_margin}, lambda {args.twin_lambda})", flush=True)
    base_collate = collate(pad_id)

    def collate3(batch):
        ids, att, y = base_collate([(b[0], b[1]) for b in batch])
        return ids, att, y, all(b[2] for b in batch)

    if args.twins:
        base = LengthGroupedBatches([len(x) for x in enc_tr], args.bs, args.seed)
        dl = DataLoader(data, batch_sampler=TwinBatches(base, len(enc_tr), pair_lengths, args.bs, args.seed),
                        collate_fn=collate3, num_workers=0)
    elif args.group_by_length:
        dl = DataLoader(data, batch_sampler=LengthGroupedBatches([len(x) for x in enc_tr], args.bs, args.seed),
                        collate_fn=collate3, num_workers=0)
    else:
        dl = DataLoader(data, batch_size=args.bs, shuffle=True, collate_fn=collate3, num_workers=0)
    steps = math.ceil(len(dl) / args.grad_accum) * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    sch = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    dtype = DT
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    # Gemma-3 multimodal checkpoints need token_type_ids (all 0 = text) during training
    needs_tt = getattr(model.config, "model_type", "") == "gemma3"

    best, history = None, []
    model.train()
    t_train = time.time()
    for ep in range(1, args.epochs + 1):
        tot, n, ptot, pn = 0.0, 0, 0.0, 0
        for step, (ids, att, y, is_pair) in enumerate(dl, 1):
            with torch.autocast("cuda", dtype=dtype):
                extra = {"token_type_ids": torch.zeros_like(ids).to(device)} if needs_tt else {}
                logits = model(input_ids=ids.to(device), attention_mask=att.to(device), **extra).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, y.to(device))
            if is_pair:
                d = logits[:, 1] - logits[:, 0]
                pl = torch.relu(args.twin_margin - (d[0::2] - d[1::2])).mean()
                loss = loss + args.twin_lambda * pl
                ptot += pl.item(); pn += 1
            loss = loss / args.grad_accum
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at epoch {ep} step {step}: stopping")
            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
            tot += loss.item() * args.grad_accum; n += 1
            if step % 50 == 0:
                el = time.time() - t_train
                print(f"  ep {ep} step {step}/{len(dl)} loss {tot / n:.4f} ({el:.0f}s, "
                      f"~{el / step * len(dl) / 60:.0f} min/epoch, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB peak)"
                      + (f" | pair margin loss {ptot / max(pn, 1):.3f} over {pn} pair batches" if args.twins else ""),
                      flush=True)
            if args.max_steps and step >= args.max_steps:
                print(f"smoke test: stopping after {step} batches, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
                      f"{(time.time() - t_train) / step:.2f} s/batch -> ~{(time.time() - t_train) / step * len(dl) / 60:.0f} "
                      f"min/epoch", flush=True)
                t_pred = time.time()
                p = predict(model, enc_dev[:200], args.eval_bs, pad_id, dtype, device)
                print(f"dev prediction speed: {(time.time() - t_pred) / 200 * 1000:.1f} ms/prompt "
                      f"(peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB); P(U) mean {p.mean():.3f}", flush=True)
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
                if args.save_adapter:
                    model.save_pretrained(os.path.join(os.path.dirname(PREDS), "models", args.name))
        else:
            print(f"epoch {ep}: loss {rec['train_loss']}", flush=True)
            if args.save_adapter and ep < args.epochs:
                # keep each finished epoch, so a crash or slowdown does not lose it
                model.save_pretrained(os.path.join(os.path.dirname(PREDS), "models", f"{args.name}_e{ep}"))
        history.append(rec)

    if args.train_on == "train+dev":
        best = {**history[-1], "p_unl": predict(model, enc_unl, args.eval_bs, pad_id, dtype, device)}
        if args.save_adapter:
            model.save_pretrained(os.path.join(os.path.dirname(PREDS), "models", args.name))

    train_min = round((time.time() - t_train) / 60, 1)
    pd.DataFrame({"id": unl.id, "p_u": best["p_unl"]}).to_csv(os.path.join(out_dir, f"{args.predict}.csv"), index=False)
    meta = {"args": vars(args), "history": history, "best_epoch": best["epoch"], "train_minutes": train_min,
            "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "n_train": len(train),
            "trainable_params_M": round(n_tr / 1e6, 2)}
    row = {"name": args.name, "model": args.model, "max_len": args.max_len, "trunc": args.trunc,
           "epochs": args.epochs, "lr": args.lr, "bs": args.bs * args.grad_accum, "seed": args.seed,
           "train_on": args.train_on, "best_epoch": best["epoch"], "train_min": train_min,
           "method": f"qlora r{args.lora_r} a{args.lora_alpha}" + (" +template" if args.template else "")
           + (f" +from {os.path.basename(args.init_adapter)}" if args.init_adapter else "")}
    if args.train_on == "train":
        pd.DataFrame({"id": dev.id, "y": dev.y, "p_u": best["p_dev"]}).to_csv(os.path.join(out_dir, "dev.csv"), index=False)
        if not args.dev_limit:
            off = official_score(dev.id, (best["p_dev"] >= 0.5).astype(int), os.path.join(RAW, "dev.csv"))
            print("official scorer, dev @0.5:", off, flush=True)
            meta["official_dev_at_0.5"] = off
        for k in ("dev_J@0.5", "R_U@0.5", "R_S@0.5", "thr", "dev_J@thr", "R_U@thr", "R_S@thr"):
            row[k] = best[k]
    if args.score_rom and args.train_on == "train":
        # romanised view, scored with the final model (equal to the best one when epochs == 1)
        for split, df, p_orig in (("dev", dev, best["p_dev"]), (args.predict, unl, best["p_unl"])):
            enc = encode(tok, rom_view(split, df).fillna("").map(wrap), args.max_len, args.trunc)
            p_rom = predict(model, enc, args.eval_bs, pad_id, dtype, device)
            out = pd.DataFrame({"id": df.id, "p_u": p_rom})
            if split == "dev":
                out.insert(1, "y", df.y)
                for view, p in (("rom", p_rom), ("avg", (p_rom + p_orig) / 2)):
                    j, ru, rs = safety(df.y, (p >= 0.5).astype(int))
                    meta[f"dev_J@0.5_{view}"] = round(j, 2)
                    print(f"dev view {view}: J@0.5 {j:.2f} (R_U {ru:.2f}, R_S {rs:.2f})", flush=True)
            out.to_csv(os.path.join(out_dir, f"{split}_rom.csv"), index=False)
        row["method"] += " +score_rom"
    if args.aug_rom:
        row["method"] += " +aug_rom"
    if args.twins:
        row["method"] += f" +twins m{args.twin_margin} l{args.twin_lambda}"
    save_json(meta, os.path.join(out_dir, "meta.json"))
    log_experiment(row)
    print("done:", row, flush=True)


if __name__ == "__main__":
    main()
