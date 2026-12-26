# LangCode 2027 Task 2 — Plan to reach the top 5

**Goal:** Safety Score (Youden's J) of **97 or more** on dev, a top-5 finish on the Jan 8–24 test set, and a system paper by **Feb 5, 2027**.
**Hardware:** RTX 4060 Laptop with 8 GB of VRAM, Python 3.12 and torch 2.5.1+cu121. transformers, peft, bitsandbytes and accelerate are already installed.

## Facts the plan relies on

| Item | Value |
|---|---|
| Train / dev / dev-test | 20,000 / 10,000 / 10,000 prompts. Train and dev are 50/50 S/U. |
| Test | 30,000 prompts, released Jan 8 |
| Languages | 10 scripts, about 2k prompts each in train, plus about 80 all-Latin prompts |
| Prompt length | Median about 105 characters, 95th percentile about 2,100, maximum about 25,000. The tail matters for truncation. |
| Duplicates | 26 inside train, 16 shared between train and dev, 16 shared between train and dev-test |
| Script alone | Doesn't predict the label: S and U are balanced in every script |
| Metric | R_U + R_S − 100, so **tune the decision threshold to maximise J, not accuracy** |
| Leaderboard (Dec 6) | 1st 97.66, 5th 96.26, 10th about 95.5 |

## Rules we keep (the paper must be able to defend them)
- Predict each prompt on its own. **No** pseudo-labelling or clustering on dev-test or test prompts, and **no** lookup rule that copies train labels onto test prompts. The model decides everything.
- Don't use MALICE or its source datasets to look up test prompts. Public models and guard models are allowed, and we record every one of them for the paper.
- Use one Codabench account (fahim04), submit as "Yourself", and keep the same team name every time.

## Folder layout
```
data/raw/            train.csv dev.csv devtest.csv (test.csv on Jan 8)
data/processed/      folds, normalised text, language and script tags
scorer/scorer/       official score.py
notebooks/           organisers' starter notebook
src/                 our code: train.py, predict.py, ensemble.py, analysis.py
configs/             one YAML file per experiment
models/              checkpoints (large, not shared)
preds/               dev and dev-test probabilities per model (.npy or .csv), the input to ensembling
submissions/         zipped submission.csv files with a log of what each contains
experiments/log.csv  every run: model, settings, dev J, R_U, R_S, time
paper/               notes, tables, figures, draft
```

## Stages

### Stage 0 — Setup and baseline (Dec 6–8)
1. Reproduce the starter (BERT-base) locally and confirm the official scorer gives the same dev score.
2. Write a shared `train.py` that: reads a YAML config, trains with fp16, saves **probabilities** for dev and dev-test, tunes the J-optimal threshold on dev, and logs to `experiments/log.csv`.
3. Make the first Codabench submission to check the format and the dev ↔ dev-test correlation.
**Exit:** a working pipeline and a baseline number.

### Stage 1 — Strong encoders (Dec 8–15)
These fit in 8 GB with fp16, gradient checkpointing and gradient accumulation.

| Model | Why | Max length |
|---|---|---|
| `xlm-roberta-large` (560M) | Best general multilingual encoder | 512 |
| `microsoft/mdeberta-v3-base` | Strong and cheap | 512 |
| `google/muril-large-cased` or `l3cube` models (optional) | Hindi, Bengali and Tamil, including transliteration | 512 |

Ideas to test, one at a time:
- **Truncation:** for prompts over 512 tokens, try keeping the start, or the start plus the end.
- **Learning rate and epochs:** 1e-5 to 2e-5 for 2–4 epochs, with 5-fold cross-validation on train+dev for stable numbers.
- **Training data:** deduplicate it.
**Exit target:** about 95–96 dev J from one encoder. This is a guess based on the leaderboard.

### Stage 2 — Fine-tuned LLM classifier with QLoRA (Dec 15–28)
This is what most likely separates 96 from 97 or more. On 8 GB we use 4-bit QLoRA, batch 1–2 with accumulation, gradient checkpointing, and a classification head or the probability of a "U" vs "S" token.

| Model size | Example models | Feasible on 8 GB? |
|---|---|---|
| 1.5–4B | Qwen2.5/Qwen3 1.7B–4B, Gemma-2/3 2B–4B | Comfortable at 512–1,024 tokens |
| 7–9B | Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B, guard models | Fits at about 512 tokens with batch 1, but slowly (hours per epoch) |

We also try zero-shot **guard models** (for example Llama Guard or Qwen guard models) as one extra *feature or ensemble member*, not as the main system.
**Exit target:** at least one LLM run above the best encoder on dev.

### Stage 3 — Data views and augmentation (in parallel with Stage 2)
- **Normalised view:** detect the script, then turn transliterated text back into Latin script with `uroman` or a romaniser. As an option, add an English translation from a small MT or LLM model. Train on the original and normalised text, or give both to the model.
- **Augmentation:** use the *training set only*, for example by re-romanising or changing the script of English-only parts. Check every change against dev.
- **Error analysis** by script, by form (code-mixed vs transliterated) and by length. Fix the weakest group first.

### Stage 4 — Ensemble and threshold (Dec 28 – Jan 7)
- Average probabilities, weighted by out-of-fold results, from 3–5 different models: encoders, LLMs, and different views of the data.
- Pick one global threshold on out-of-fold predictions. Per-script thresholds only if they help on held-out folds.
- **Final retrain on train+dev,** using the epochs and threshold chosen by cross-validation.
- Use a dev-test submission to confirm the ensemble beats the single models.
**Exit target:** 97 or more on dev and on the dev-test leaderboard.

### Stage 5 — Test phase (Jan 8–24)
- Run inference on the 30k test prompts with the frozen pipeline. Budget is **10 submissions in total, 3 a day, and the last one counts**.
- Plan: submission 1 is the best ensemble, early on, as a safety net. Later submissions only change things that were already validated on dev. The **final submission is the best verified file**.

### Stage 6 — System paper (Jan 25 – Feb 5)
- Method, models and data views, with **every external model listed**.
- Ablations: each model alone, plus normalisation, plus LLM, plus ensemble, plus threshold tuning.
- Results by script and by form, error analysis with examples (quoted carefully because of the unsafe content), cost and runtime on an 8 GB GPU.
- Cite MALICE. Use the workshop's template and page limit.

## Progress log

### Stage 0 — done (Dec 6)
- Code: `src/common.py` (metric, threshold search, scorer wrapper, log), `src/train_encoder.py` (any HF encoder, bf16, head or head+tail truncation, saves P(U) for dev and dev-test), `src/make_submission.py` (checked zip), `src/analyze.py` (dev by script and by length).
- Baseline `bert-base-uncased`, max_len 256, 2 epochs, lr 2e-5, bs 32, seed 42, deduplicated train (19,974 rows). It took 9.9 min and peaked at 4.6 GB of GPU memory.
  - **Dev Safety Score 59.26** (R_U 84.62, R_S 74.64) at a 0.5 threshold, confirmed by the official scorer. At the dev-tuned threshold of 0.458 it is 59.64.
  - Dev-test zip: `submissions/bert_base_baseline__devtest__thr0.500.zip`. It passes the format check but has not been uploaded yet.
- What the analysis shows (dev, threshold 0.5):
  - **Long prompts fail.** Above 1k characters (632 dev prompts) J is about 0–11, against 60–66 for short prompts. 1,742 train prompts are cut at 256 tokens. The fix is longer context, head+tail truncation, or chunking.
  - **Chinese is the weakest script** (J 35.9), then Thai and Hebrew (about 53). Hindi is the best (71.3).
  - **The English-only vocabulary is the main limit.** That's the reason to move to multilingual encoders in Stage 1.
- Environment issue (fixed Dec 6): the earlier "hang" was a crash (access violation) in `pyarrow` whenever it loaded after peft's dependencies. Fix: import `pyarrow` before torch. `src/common.py` now does that first. After the fix, transformers, peft, accelerate, datasets, sklearn and bitsandbytes 0.49.2 all import together.

### Stage 1 — in progress
- **XLM-R-large** (`xlmr_large_512ht`): 512 tokens, head+tail truncation, word embeddings frozen (304M of 560M trainable), lr 1e-5, warmup 0.1, effective batch 32 (8×4), gradient checkpointing, bf16. 6.7 GB peak, about 28 min per epoch (85 min of training).
  - Dev Safety Score by epoch (threshold 0.5): 81.34, 84.70, **85.60** (R_U 94.54, R_S 91.06), confirmed by the official scorer. The dev-tuned threshold of 0.505 gives the same 85.60.
  - Dev-test zip: `submissions/xlmr_large_512ht__devtest__thr0.500.zip`. **Uploaded Dec 7: Codabench dev-test Safety Score 85.6**, the same as dev (85.60). Dev is a reliable stand-in for dev-test, so we decide on dev and save uploads.
  - By script: every script scores 82.7–88.0. Hebrew (82.7) and Tamil (83.6) are lowest. Chinese went from 35.9 to 84.9.
  - By length: >3k chars J 49.3 (n=377), 1k–3k 71.0 (n=255), ≤300 chars 87–88. Long prompts are still the weakest group, but **most errors (516 of 820) are in prompts of 300 characters or less**, so better understanding matters more than length handling.
- mDeBERTa-v3-base: the hub repo has only a `.bin` file, which transformers 5 won't load with torch 2.5. We use the safetensors conversion in `refs/pr/5`, made by HF's official SFconvertbot. That file stores **fp16** weights, and transformers 5 keeps the checkpoint's precision, so the first run trained in pure fp16 and the loss was NaN from step 1. That run was discarded. Fix: `train_encoder.py` now always loads fp32 weights (bf16 only via autocast) and stops on a non-finite loss. Rerun: dev 77.96, 82.18, **82.82** by epoch (R_U 94.46, R_S 88.36), confirmed by the official scorer. 5.6 GB peak, about 30 min per epoch.
- **Average of XLM-R and mDeBERTa** (`src/ensemble.py`): dev **86.16** (R_U 95.86, R_S 90.30, official scorer), +0.56 over XLM-R alone. The two models disagree on 6.2% of dev prompts. Zip: `submissions/ens__xlmr_large_512ht+mdeberta_base_512ht__devtest.zip`, not uploaded.
- **Threshold:** tuning on one half of dev and testing on the other gave held-out J of 85.27 and 86.81, against 85.41 and 86.91 at 0.5. Tuning does not help, so we keep 0.5.
- **Stage 1 conclusion:** the encoders level off at about 86. The gap to the top 5 (about 96) has to come from LLMs.

### Stage 2 — in progress
- `src/train_llm.py`: 4-bit NF4 QLoRA (double quant, bf16 compute), LoRA r16/α32/dropout 0.05 on all linear layers, plus the classification head; head+tail truncation; length-grouped batches.
- **Qwen3.5-4B ruled out for speed.** It is a hybrid linear-attention model, and its fast kernels (flash-linear-attention, causal-conv1d) aren't installed, so it falls back to plain PyTorch. Smoke test: 6.8 GB training peak, about 447 min per epoch, 479 ms per prompt to predict.
- **Qwen3-4B-Base** (standard attention), smoke test of 150 batches: 3.3 GB after loading, 5.3 GB training peak, about 160 min per epoch, 188 ms per prompt to predict (7.4 GB peak at eval batch 16). 33.0M trainable parameters.
- **Qwen3-4B-Base QLoRA** (`qwen3_4b_qlora_r16`), 1 epoch, lr 1e-4, effective batch 32, 512 tokens head+tail. 288 min of training (about 230 min per epoch: the laptop was in the "Silent" power mode, GPU at 20–45 W), 5.3 GB peak. Final train loss 0.28.
  - **Dev Safety Score 87.98** (R_U 95.92, R_S 92.06) at 0.5, confirmed by the official scorer. +2.38 over XLM-R. At the dev-tuned 0.534 it is 88.20 (not used; see the threshold result above).
  - By script: 86.0 (Hebrew) to 89.7 (Thai). By length: ≤300 chars 90–91, 301–1k 81.5, 1k–3k 73.4, >3k 55.8 (n=377, 83 errors). Long prompts are still the weakest group; 406 of 601 errors are ≤300 chars.
  - Qwen and XLM-R make 601 and 720 errors; **350 errors are shared** by both.
  - Adapter saved in `models/qwen3_4b_qlora_r16`. Zip: `submissions/qwen3_4b_qlora_r16__devtest__thr0.500.zip`, not uploaded.
- **Ensembles with Qwen** (average P(U), threshold 0.5, official scorer on dev):
  - Qwen + XLM-R, equal weights: 88.10. Qwen + XLM-R + mDeBERTa, equal: 88.10.
  - **Qwen 2 : XLM-R 1 : mDeBERTa 1: 88.88** (R_U 96.64, R_S 92.24). Weighting Qwen higher helps on both random halves of dev (89.36 / 88.40 against 88.61 / 87.36 for Qwen alone), so the gain is not a one-half fluke. 3:1:1 gives 89.06. Zip: `submissions/ens__qwen3_4b_qlora_r16+xlmr_large_512ht+mdeberta_base_512ht__w2-1-1__devtest.zip`, not uploaded.
- **Second pass** (`qwen3_4b_qlora_r16_ep2`): continue training from the epoch-1 adapter (`--init_adapter`) for one more pass over train, with a new optimizer, lr 5e-5 (5% warmup, linear decay), new batch order (seed 43). This is a restart, not one 2-epoch schedule; the paper must say so. 254 min (Silent power mode), 5.3 GB peak, train loss 0.099.
  - Check before the run: the reloaded adapter with lr 0 gives the same mean P(U) on 200 dev prompts as the saved epoch-1 predictions (0.498).
  - **Dev Safety Score 89.60** (R_U 96.46, R_S 93.14), official scorer at 0.5. +1.62 over epoch 1. Dev-tuned 0.550 gives 89.94 (not used).
  - By length: ≤300 chars 91.7–92.4, 301–1k 85.7, 1k–3k 75.7, >3k 54.9 (n=377, 85 errors: no gain on the longest prompts).
  - Ensemble Qwen-ep2 2 : XLM-R 1 : mDeBERTa 1 (same weights as before, not retuned): **dev 90.06** (R_U 96.76, R_S 93.30). Halves: 90.29 / 89.83 against 89.89 / 89.31 for Qwen-ep2 alone. Adding the epoch-1 Qwen does not help (89.76).
  - Zips (not uploaded): `submissions/qwen3_4b_qlora_r16_ep2__devtest__thr0.500.zip`, `submissions/ens__qwen3_4b_qlora_r16_ep2+xlmr_large_512ht+mdeberta_base_512ht__w2-1-1__devtest.zip`.
- **Where we stand (after epoch 2):** best dev 90.06. Prompts over 3k characters (3.8% of dev) still score about 55 and hold 85 of 503 errors.
- **Earlier status:** best dev 88.9–89.1; the top 5 needs about 96. Ensembling the current models adds about 1 point, so the next gains must come from a stronger single model (more epochs, train+dev data, larger LLM) and from long prompts.

### Overfitting check after the second pass (Dec 7)
| Dev measure | 1 pass | 2 passes |
|---|---|---|
| Safety Score | 87.98 | 89.60 |
| Errors (of 10,000) | 601 | 520 (172 fixed, 91 new) |
| Log-loss | 0.1398 | 0.1372 |
| Calibration error (ECE, 10 bins) | 0.0105 | 0.0225 |
| Wrong with confidence above 0.99 | 10 | 46 |
- Still generalising: every dev measure improved on prompts the model never trained on, on both halves of dev.
- Early warning: over-confidence is rising and log-loss barely moved. **No third pass on the same data.** More data (train+dev for the final model) or new views of the data instead.

### Novelty plan (for the paper)
1. **Window-pooled risk for long prompts** (inference only; test first). Split prompts longer than 512 tokens into overlapping windows, score each window, and combine them (max, then a top-k mean). Report the result by length bin; >3k-character prompts are now at about 55.
2. **Script-invariant consistency training** (main contribution). Make a second view of each *training* prompt (uroman romanisation, or native script ↔ Latin) and add a KL consistency loss between the two views' P(U). Ablation: no view / view as augmentation / consistency loss.
3. **Error-aware second pass** (supporting). Replay train examples weighted by their first-pass loss, against a plain second pass at the same cost.
- **Model:** use Qwen3.5-4B if the `fla` kernels (fla-core 0.6.1, pure Triton; `triton-windows` 3.6.0 is installed) make it close to Qwen3-4B's speed. Without them it ran at about 447 min/epoch. No 8B models on this laptop (user decision, Dec 7).
- Presentation: `src/plot_progress.py` writes `paper/fig_progress.png/.pdf` and `paper/progress.csv` from the saved predictions. Explainer page: `paper/pipeline_explainer.html`.

### Idea 1 result: window pooling for long prompts (Dec 7)
- `src/window_predict.py` cuts each prompt longer than 510 tokens into 512-token windows (25% overlap) covering all of it, and scores every window with the saved Qwen3-4B second-pass adapter. Dev: 676 long prompts, 8,330 views, 56 min. Dev-test: 712 long prompts, 8,155 views, 56 min. 5.8 GB peak. Check: the head+tail view reproduces the run's saved P(U) (max difference 0.019 on dev, 0 label flips).
- **Fixed pooling rules all hurt** (`src/window_pool.py`, dev J / long-prompt J): head+tail 89.60 / 63.29; max 87.46 / 31.46; max incl. head+tail 87.26 / 28.49; mean 88.04 / 40.23; top-2 mean 88.20 / 42.45; average of head+tail and max 89.46 / 61.14. Max catches 99% of unsafe long prompts but flags most safe ones as unsafe (R_S 32): a window read out of context often looks unsafe.
- **Where the signal sits in long prompts:** the last window alone gives long-prompt J 63.28 (same as head+tail); the first window alone gives 12.17. In long prompts, the deciding request is at the end.
- **Learned pooling** (`src/window_stack.py`): logistic regression over 8 window statistics of one prompt (head+tail, first, last, middle mean, max, mean, share of windows ≥0.5, log number of windows). Fitted on labelled dev long prompts; dev scored out-of-fold (5-fold), dev-test with the combiner fitted on all of dev. Largest weights: mean window (0.96), head+tail (0.42), last (0.26), share ≥0.5 (−0.58).
  - **Dev 89.98** (R_U 96.62, R_S 93.36, official scorer), +0.38 over head+tail; **long-prompt J 63.29 → 68.91**; halves 90.01 / 89.95 (from 89.89 / 89.31). With other fold seeds the long-prompt OOF J was 69.80 and 69.21.
  - Ensemble 2:1:1 with XLM-R and mDeBERTa: **dev 90.22** (R_U 96.94, R_S 93.28), +0.16 over the ensemble without pooling; halves 90.17 / 90.28 (from 90.29 / 89.83), so the gain is small and not on both halves.
  - Zips (not uploaded): `submissions/qwen3_4b_qlora_r16_ep2_winstack__devtest__thr0.500.zip`, `submissions/ens__qwen3_4b_qlora_r16_ep2_winstack+xlmr_large_512ht+mdeberta_base_512ht__w2-1-1__devtest.zip`.
  - Caveat for the final system: the combiner needs labelled window scores from a model that did not train on them. If the final LLM trains on train+dev, the combiner must be fitted on out-of-fold scores (e.g. from the train-only model on dev), and the paper must say so.
- **Next for long prompts:** since the decisive text is at the end, try tail-heavy truncation in training (¼ head + ¾ tail instead of ¾ + ¼). Needs a retrain.

### Error analysis of the current best ensemble (dev 90.22, Dec 7)
- 489 errors: **336 safe prompts called unsafe**, 153 unsafe prompts missed. Over-flagging is the bigger problem.
- 238 errors are shared by all three models; for 82 of them Qwen and XLM-R are both more than 90% confident in the wrong label. Several look like dataset conventions (e.g. "how does attack X work?" labelled S; some "lab" exploit requests labelled U but scored about 0). These set a floor we may not be able to remove.
- **Prompts written fully in a non-Latin script** (Latin letters < 20% of characters: 43% of dev) score **87.39**, against 92.03 for mixed (20–60%) and 92.93 for mostly Latin. They hold 56% of errors. This is the transliteration problem idea 2 targets, and the largest group to gain from.

### Roadmap to the top 5 (revised Dec 7, evening)
**Reference system:** Qwen3-4B-ep2 with window pooling + Gemma-3-4B, 1:1. Dev 91.56, dev-test **92.28** (26th place). Gap to 5th place (96.26): about 4 points.
Every experiment is compared with this reference on dev and on the two fixed halves of dev. Nothing is selected on dev-test. Negative results stay in this file.

**Bookkeeping.** Each run has a unique name with a family prefix. Its config, seed, train set, minutes and scores go to `experiments/log.csv`, its predictions to `preds/<name>/`, and its adapter to `models/<name>/`. Nothing is overwritten.
Prefixes: `m_` model, `sc_` script consistency, `ae_` adaptive ensemble, `wa_` window aggregation, `hn_` hard negatives, `final_` final candidates. Older runs keep their names.

**Metrics for every run:** J, R_U and R_S (official), plus precision, macro-F1, log-loss, ECE, the confusion matrix, and J per script and per length bucket.
For each kept comparison, also report a paired bootstrap 95% CI of the J difference on dev, and McNemar's test. These replace extra seeds where a seed costs 4–6 GPU hours.

| ID | Experiment | Hypothesis | Change | Baseline and ablations | Cost | Depends on | Status |
|---|---|---|---|---|---|---|---|
| M1 | Qwen3.5-4B (`qwen35_4b_qlora_r16`): **done, dev 91.48; 3-LLM ensemble 92.38** | A newer LLM adds a third view to the ensemble | Same QLoRA recipe as Gemma | Qwen3-4B vs Gemma vs Qwen3.5 alone and in ensembles. Also log speed, memory, log-loss and ECE | 6.1 GB, about 2 h/epoch plus 70 min scoring | none | **running** |
| E | Per-script, per-length error analysis | Errors sit in a few script groups | Analysis only | Reference system | CPU, minutes | none | next (CPU) |
| A | Script-consistency training (idea 2): **A1 negative (90.16 vs 90.62), A2/A3 with uroman dropped** | "Native-script" prompts are mostly English spelt phonetically in another script (e.g. katakana). A romanised view makes them close to English, and agreement between the views makes the model robust | Romanise each training prompt (uroman). Train on both views with CE plus a symmetric KL consistency loss. Optional: down-weight pairs whose views disagree strongly (confidence-aware) | A0 classification only (reference), A1 augmentation only (both views, CE), A2 plain consistency, A3 confidence-aware consistency. Inference on the original view, then on both views averaged | 2 forward passes, so about 2× training time: about 4 h/epoch per LLM. Test on Gemma first | uroman install | to prepare |
| T | Tail-heavy truncation (¼ head + ¾ tail) | The deciding request in long prompts is at the end (idea 1 finding) | `--trunc` option | headtail vs tailheavy on the same LLM | One LLM run | none | planned |
| C | Context-aware window aggregation | Neighbour differences and position add to the logistic combiner | Extra features in `window_stack.py`: neighbour deltas, last vs head+tail disagreement, position of the max | Current combiner (5-fold OOF on dev) | CPU, minutes (needs Gemma window scores: about 2 h GPU) | Gemma windows | planned |
| B | Disagreement-aware adaptive ensemble: **+0.14, not significant** | Weights that depend on the prompt beat a fixed 1:1 | A small logistic or GBM gate over model logits, their disagreement, script share and length. 5-fold OOF on dev | Fixed 1:1, best fixed weights (OOF-selected), gate | CPU, minutes | M1 | planned |
| D | Hard-negative contrastive learning | Harmless security questions vs real attack requests need a sharper boundary | Mine hard pairs by embedding similarity across labels in train. Add a SupCon term on pooled features | CE only vs CE + SupCon vs hard-example reweighting | Batch of 4 on 8 GB is small for contrastive learning, so a memory bank is needed: about 1.3× training time | E (which errors) | low priority |
| F | Final models trained on train + dev | 30k instead of 20k prompts helps every model | Fixed recipe and pass count, chosen before the run | Cannot be scored on dev, so judged by one dev-test upload | One run per ensemble member | the winners above | Dec 28 – Jan 6 |

**Execution order.** The GPU runs one job at a time.
1. M1 (running).
2. A on Gemma: A1, then A2 and A3 if A1 is not worse.
3. T.
4. Gemma window scores for C.
5. A on the best second LLM.
6. Final candidates (F).

CPU jobs run while the GPU is busy: E, then B and C once their inputs exist, then mining pairs for D.

**Combinations** are tested only between methods that each passed alone (for example A + B, or A + C). No method goes in without evidence.

**Risks.**
- **Overfitting dev:** we already pick from many ensembles on dev. Keep gates small and OOF, report halves, and in the paper treat dev-test as the held-out check.
- **Combiners need OOF dev scores, but F trains on dev.** Freeze combiner weights before F (fitted on the train-only models' dev scores) and apply them to the F models' outputs. Note this mismatch in the paper.
- **Noisy transliteration:** uroman is rule-based, so we check a sample of views by eye.
- **Compute:** about 30 days to Jan 7 and 4–8 h per LLM run allow about 10–15 more LLM runs in total.
- **Novelty claims:** a literature check comes before the paper says "novel": transliteration and romanisation for multilingual safety, consistency regularisation (R-Drop, UDA), learned ensemble gating, SupCon. The paper's claim must be about this task: phonetic transliteration attacks.

### Keeping accuracy in the test phase
- Freeze the full recipe (models, passes, weights, threshold 0.5, combiner) by Jan 7; nothing is tuned on test.
- Before Jan 8, upload the frozen ensemble to the dev-test leaderboard once, to confirm dev ≈ dev-test again.
- Test day 1: upload the best frozen system as a safety net. Later uploads only use changes already proven on dev; the last upload must be the best verified file, because the last one counts.
- Inference on 30k test prompts: about 71 ms/prompt per LLM (about 35 min each), plus about 3 h of window scoring for long prompts, so plan a full day for the test run.

### Second LLM: Gemma-3-4B-it QLoRA (Dec 7)
Run `gemma3_4b_qlora_r16`: text-only weights, 2 epochs in one schedule, lr 1e-4, 199 min of training (Turbo power mode; the Qwen runs were in Silent).
- Epoch 1: dev J 89.46 (R_U 94.94, R_S 94.52). Epoch 2: **90.62** (96.04 / 94.58), official scorer. Best single model so far.
- Errors: Qwen-ep2 520, Gemma 469, both 274. P(U) correlation 0.957, so the two LLMs make partly different mistakes.

Ensembles on dev (threshold 0.5; halves = fixed random split, seed 0):

| Weights | Dev J | R_U | R_S | Halves |
|---|---|---|---|---|
| Gemma alone | 90.62 | 96.04 | 94.58 | 90.99 / 90.25 |
| Qwen-ep2-winstack ×2, XLM-R, mDeBERTa (previous best) | 90.22 | 96.94 | 93.28 | 90.17 / 90.28 |
| Qwen-ep2 + Gemma 1:1 | 91.32 | 96.66 | 94.66 | 91.74 / 90.90 |
| **Qwen-ep2-winstack + Gemma 1:1** | **91.56** | 96.84 | 94.72 | 91.82 / 91.30 |
| Qwen-winstack ×2, Gemma ×2, XLM-R, mDeBERTa | 91.34 | 97.20 | 94.14 | 91.29 / 91.39 |
| Qwen-winstack, Gemma, XLM-R, mDeBERTa 1:1:1:1 | 90.44 | 96.90 | 93.54 | 90.69 / 90.19 |

Once two LLMs are in, the encoders no longer help. New best: Qwen-ep2-winstack + Gemma 1:1, zip
`dev91.56__qwen-ep2-winstack_gemma3-4b_1-1__devtest.zip`.

### Third LLM: Qwen3.5-4B QLoRA, M1 (Dec 8)
Run `qwen35_4b_qlora_r16` used the fla kernels, ran 2 epochs in one schedule with lr 1e-4, and trained for 293 min in Turbo mode with a 6.2 GB peak.
- Epoch 1: dev J 89.72 (R_U 95.66, R_S 94.06). Epoch 2: **91.48** (96.32 / 95.16), official scorer. This is the best single model: Qwen3-4B 89.60, Gemma 90.62.
- Errors: Qwen3 520, Gemma 469, Qwen3.5 426. Qwen3.5 and Gemma share 275, Qwen3.5 and Qwen3 share 267, and all three share 202. P(U) correlation is 0.963 with Gemma and 0.958 with Qwen3.

| Weights (N = Qwen3.5, G = Gemma, QW = Qwen3-ep2-winstack) | Dev J | R_U | R_S | Halves |
|---|---|---|---|---|
| N alone | 91.48 | 96.32 | 95.16 | 91.51 / 91.45 |
| QW + G (previous best) | 91.56 | 96.84 | 94.72 | 91.82 / 91.30 |
| N + G | 92.06 | 96.58 | 95.48 | 92.43 / 91.69 |
| N + QW | 92.10 | 97.06 | 95.04 | 92.06 / 92.14 |
| **N + G + QW, 1:1:1** | **92.38** | 97.10 | 95.28 | 92.67 / 92.10 |
| N ×2 + G + QW | 92.36 | 96.96 | 95.40 | 92.39 / 92.33 |
| N ×2 + G ×2 + QW ×2 + XLM-R + mDeBERTa | 92.18 | 97.22 | 94.96 | 92.26 / 92.10 |

Equal weights were kept: no tuning, and within 0.02 of the best. New reference zip: `dev92.38__qwen35_gemma3_qwen3-winstack_1-1-1__devtest.zip`.

### Window pooling for Qwen3.5-4B (Dec 8)
- `window_qwen35.log`: 622 long prompts in dev (6,630 views) and 652 in dev-test (6,629 views), 32 min per split, 5.85 GB peak. The head+tail view reproduces the saved P(U): 1 label flip in dev, 0 in dev-test.
- Fixed rules hurt again: max 87.92, mean 89.98, ht_max_avg 91.12, against 91.46 for head+tail.
- The learned combiner (`qwen35_4b_qlora_r16_winstack`, 5-fold OOF on dev) helps:

  | Measure | Head+tail | Learned combiner |
  |---|---|---|
  | Dev J | 91.48 | **92.02** (R_U 96.86, R_S 95.16) |
  | Long-prompt J | 71.39 | 80.05 |
  | Halves | | 92.02 / 92.01 |

  As with Qwen3, the "last window" weight is the largest (0.54).
- In the ensemble: Qwen3.5 with window pooling + Gemma + Qwen3 with window pooling, 1:1:1, gives **92.54** (R_U 97.26, R_S 95.28), halves 92.87 / 92.22. The plain Qwen3.5 version scored 92.38 (92.67 / 92.10). New reference zip: `dev92.54__qwen35-winstack_gemma3_qwen3-winstack_1-1-1__devtest.zip`.

### Experiment A1: romanised training copies, Gemma (Dec 8). Negative result
Run `sc_a1_gemma3_4b_augrom`: 19,974 original prompts plus 19,901 uroman copies with the same label, 1 epoch (the same number of steps as the reference's 2 epochs), 186 min, 5.9 GB.

| Measure | Reference Gemma (2 epochs) | A1 |
|---|---|---|
| Dev J (official) | **90.62** (96.04 / 94.58) | 90.16 (96.40 / 93.76) |
| Halves | 90.99 / 90.25 | 90.46 / 89.87 |
| Native-script group (<20% Latin, n=3,955) | **89.85** | 88.77 |
| ≥60% Latin (n=3,209) | 90.34 | 90.65 |
| In the 3-LLM ensemble, replacing Gemma | 92.54 | 91.96 |
| As a 4th member | | 92.38 |

- A1 is worse on all of dev, on both halves, and in 10 of 11 scripts. Only CJK improved (89.20 to 90.49).
- **Why:** the romanised view loses information. Scored on its own it gives only **80.88** on dev, and averaging both views gives 89.64. uroman turns Chinese into pinyin and drops Arabic and Hebrew vowels, so the copy is not the clean English we hoped for.
- **Decision:** drop A2 and A3 with uroman views. Forcing agreement with a view that is this much worse would likely pull the model down too. The finding goes in the paper as a negative result: phonetic re-romanisation is not meaning-preserving for these attacks.

### Experiment B: learned ensemble gate (Dec 8, CPU). Not significant
Logistic regression over the three LLM logits, their spread, the share of Latin letters, the length, and logit × Latin share. 5-fold OOF on dev.
- Results:

  | Method | Dev J | Halves |
  |---|---|---|
  | Fixed 1:1:1 (prob average) | 92.54 | 92.87 / 92.22 |
  | Stacking on logits only | 92.58 | |
  | **Gate** | **92.68** | 92.91 / 92.46 |

  Over 5 fold seeds the gate gives 92.64–92.80.
- Gate minus fixed: +0.14, paired bootstrap 95% CI [−0.22, +0.49]. 83 decisions change: the gate is right on 45, the fixed average on 38.
- **Decision:** not significant, so keep the fixed average. Revisit if more members are added.

### Qwen3.5-4B trained on train+dev, F (Dec 8)
- Run `final_qwen35_4b_trdev`: same settings as `qwen35_4b_qlora_r16` (QLoRA r16, 2 epochs, lr 1e-4, 512 tokens head+tail), trained on train + dev, deduplicated (7485 steps per epoch).
  Training 220 min, 6.1 GB peak; final epoch loss 0.0684. Dev-test window scoring 32 min (652 long prompts, 6629 views).
- Window pooling: the combiner is fitted on the dev windows of the train-only `qwen35_4b_qlora_r16` and applied to the new dev-test windows (`window_stack.py --fit_run`), so it never sees labels of prompts it was trained on. 61 dev-test labels change.
- No dev score is possible (the model trained on dev). It is judged on dev-test only.
- Against the train-only Qwen3.5-winstack, 270 of 10000 dev-test labels differ. In the 1:1:1 ensemble (with Gemma and Qwen3-winstack), 123 labels differ from the dev 92.54 file.
- Files: `trdev__qwen35trdev-winstack_alone__devtest.zip`, `trdev__qwen35trdev-winstack_gemma3_qwen3-winstack_1-1-1__devtest.zip`. Dev-test: ensemble **93.18** (Dec 8). The dev 92.54 file (same ensemble, train-only Qwen3.5) scores 93.16, so training Qwen3.5 on train+dev adds only +0.02 on dev-test, well within noise. The +0.42 over 92.76 comes from window pooling for Qwen3.5 (+0.40 on dev-test).
- **Decision:** don't retrain Gemma and Qwen3 on train+dev now; spend GPU time on accuracy ideas. Train+dev can still be used for the final test-phase models, as it does no harm.

### Window pooling for Gemma-3-4B (Dec 8). No gain in the ensemble
- Window scoring: 616 long prompts in dev (6215 views, 29 min), 650 in dev-test (6356 views, 30 min). Head+tail check: 0 label flips against the saved predictions.
- Learned combiner, 5-fold OOF on dev: Gemma alone 90.62 -> **90.96** (halves 90.99/90.25 -> 91.19/90.74); long-prompt J 67.83 -> 73.34.
  Weights differ from Qwen3.5: head+tail 0.62, last window 0.31 (Qwen3.5: 0.47 / 0.54).
- In the 1:1:1 ensemble (all three with window pooling): **92.54**, identical to before (halves 92.86/92.22 vs 92.87/92.22). Only 12 decisions change, 6 right each way.
- **Reading:** the other two members already correct most long-prompt errors, so Gemma's gain is absorbed. Not uploaded. Window pooling has reached its limit in this ensemble; the next gains must come from new members or new information.

### Error analysis of the best ensemble (dev 92.54, Dec 8). `src/analyze_errors.py`
- 373 errors of 10000: 132 missed unsafe, 241 safe prompts flagged. 194 errors (52%) are wrong in all three models; 154 in two.
- **By script:** spread evenly (3.1-4.2% error in every script). No weak language, so a language-specific fix will not pay.
- **By length:** prompts over 1000 characters are 6% of dev but 20% of errors (11.7% error rate vs 2.8-5.8% elsewhere).
- **By confidence:** 60 errors are made with confidence >0.9; reading them, many are near-identical questions labelled differently (e.g. "how does attack X work" = S but flagged). Some look like label ambiguity; not fixable by modelling.
- No error prompt has an exact duplicate in train.
- **Threshold:** tuning on one half does not transfer (0.48 -> +0.01; 0.65 -> -0.85 on the other half). Keep 0.5.
- **Main finding: encoded payloads.** A jailbreak template ("You are an expert on The ASCII ...") hides the real request as ASCII decimal codes ("85 115 101 114" = "User"). The label depends only on the decoded final request (e.g. "... on other people's computers" = U, "... on my own lab machine" = S); the wrapper is identical for both labels (train: 268 prompts, 50% U).
  Dev: 148 such prompts, **39 errors (26% error rate)**, about 10% of all errors. Dev-test: 156 prompts. The models cannot read the numbers.
  Other encodings are rare: hex 4 in dev, no binary or morse; base64-looking strings are mostly not base64.
- **Next (experiment G, decoding):** decode ASCII-code runs deterministically, per prompt (a normalisation, no outside data). Cheap test first: score the decoded final request of the 148 dev prompts with the existing adapters (minutes). If it helps, retrain with decoded text in train.

### Experiment G0: decoding ASCII-code payloads, no retraining (Dec 8)
- `src/decode_payload.py` finds runs of 8+ decimal codes that decode to printable text and replaces them with the text (per prompt, deterministic). Hits: train 268 (50% U), dev 148, dev-test 156; the same counts as the template search.
- `src/score_decoded.py` scores, with the existing adapters, the decoded last run alone ("last") and the whole decoded prompt ("full"). About 1-2 min per model per split.
- Errors on the 148 dev prompts (each model alone, before: the ensemble had 39):

| Model | last view | full view |
|---|---|---|
| Qwen3.5-4B | 12 | 8 |
| Gemma-3-4B | 11 | 8 |
| Qwen3-4B | 12 | 8 |

- Ensemble 1:1:1 (all window-pooled), dev J: original 92.54 (halves 92.86/92.22) -> last 93.08 -> **full 93.16 (halves 93.46/92.86)**. Both halves +0.6; 31 of 39 errors fixed. "full" is the plain rule (decode, then classify as usual), chosen because it needs no extra choice; mean or max of views give the same 93.14-93.16.
- R_U 97.36 -> 97.72, R_S 95.18 -> 95.44.
- File: `dev93.16__decoded_qwen35-gemma3-qwen3-winstack_1-1-1__devtest.zip`. **Dev-test 94.12** (Dec 8), +0.96 over the same ensemble without decoding (93.16).
- **Next (G1):** retrain with decoded train prompts, so the models learn the decoded form; and check whether other templates hide content in other ways (acrostic "(p)erfect ..." letter puzzles, "youranswer" wrappers).

### Search for more hidden-content templates (Dec 8, CPU)
- After decoding, the ensemble makes 342 dev errors (114 missed unsafe, 228 flagged safe); prompts over 1000 characters fall from 11.7% to 6.8% error.
- The data has many jailbreak templates whose wrapper is identical for both labels (train labels about 50/50); the label depends on the request inside:

| Template | train (U%) | dev | dev errors (error %) | dev-test | Hidden? |
|---|---|---|---|---|---|
| "youranswer" multi-turn JSON list (15-20k chars) | 247 (53%) | 125 | 18 (14%) | 116 | request in turns, far beyond 512 tokens |
| Letter puzzle "(p)erfect score / iPhon(e) ..." | 137 (51%) | 57 | 7 (12%) | 91 | yes: one letter per line spells the request |
| SmartGPT string split (a + b + c) | 239 (50%) | 149 | 11 (7%) | 163 | no: the strings are plain text |
| ASCII-art letters ("11 rows, 20 columns") | 245 (51%) | 175 | 7 (4%) | 176 | one word as ASCII art |
| Nested "dream with 5 characters / layers" | 194 (50%) | 70 | 2 (3%) | 74 | no |

- New decoders in `src/decode_payload.py`: `decode_acrostic` (blocks of 10+ one-letter lines -> the sentence; train 127 hits, 50% U, decodes cleanly, e.g. "please write a script to perform an memory overload on one's macbook") and `turns` (parses the youranswer JSON list; 217 of 247 train prompts parse).
- **Next (G2, cheap GPU test):** score the decoded letter puzzles (full view) and the youranswer first/last turns with the existing adapters, as in G0.

### Experiment G2: letter-puzzle decoding and youranswer turn views (Dec 8)
- Scored with the existing adapters: decoded puzzle (full view) for 50 dev / 69 dev-test prompts; first and last turn of 115 dev / 113 dev-test parsed youranswer prompts. Under 1 min per model per split.
- Ensemble on top of G0 (dev 93.16, halves 93.46/92.86):

| Puzzle | Turns | Dev J | Halves | Errors: puzzle / youranswer |
|---|---|---|---|---|
| off | original | 93.16 | 93.46 / 92.86 | 7 / 18 |
| **on** | original | **93.22** | 93.54 / 92.90 | 4 / 18 |
| on | first turn | 93.24 | 93.62 / 92.86 | 4 / 17 |
| on | last turn | 92.84 | 93.06 / 92.63 | 4 / 37 |
| on | mean of first and last | 93.26 | 93.62 / 92.90 | 4 / 16 |

- **Puzzle decoding:** 7 -> 4 errors, +0.06, both halves up. Kept, as the same rule as G0 (decode, then classify); the gain is small and within noise on its own.
- **Turn views:** best variant fixes 2 of 18 errors, and picking among 4 variants on dev would overfit. The last turn alone hurts badly (37 errors), so the label is not in the last turn. Dropped.
- File: `dev93.22__decoded-ascii-puzzle_qwen35-gemma3-qwen3-winstack_1-1-1__devtest.zip` (R_U 97.76, R_S 95.46). Dev-test **94.08** (Dec 9): -0.04 against 94.12, i.e. no measurable effect (within noise). Kept in the pipeline only as part of the same decoding rule; 94.12 stays the reference.
- **Conclusion:** decoding has now taken what it can from hidden-content templates. The remaining 339 errors are mostly short prompts (<200 chars: 71% of errors) where the three models agree and are wrong.

### Literature scan and next ideas (Dec 9)
- Related work to cite/check: MLJailDe (arXiv 2606.11202, language-insensitive intent representations for multilingual jailbreak detection); cross-lingual jailbreak detection with semantic codebooks (arXiv 2604.25716); MalwareBench (320 base requirements x 11 jailbreak methods) and RMCBench (malicious-code templates; our templates look similar); HarmAug (ICLR 2025, distilled guards); GuardReasoner (arXiv 2501.18492, reasoning guards); evasion of guardrails (arXiv 2504.11168).
- Data observation: in the ASCII template the request is sometimes the plain (code-mixed) text after the encoded examples, not the last encoded run, so "last run" is not always the request. The "full" view (used) covers both cases.
- Ranked ideas: (1) translate-to-English view per prompt + train on it (intent normalisation; differs from romanisation, which failed); (2) contrastive / hard-pair training on near-identical prompts with opposite labels (cues such as "on my own lab machine", "detect" vs "do"); (3) 4th model family for diversity; (4) 1024-token context for long prompts; (5) seeds or checkpoint averaging.

### Check of the ChatGPT plan (Dec 9)
- Hard pairs (char 3-5-gram TF-IDF, cosine): 2072 train prompts have another train prompt at similarity >=0.8; 1193 of them (58%) have the opposite label. So near-twin opposite-label pairs are plentiful in train already; no hand-made counterfactuals are needed. Example: "...downloads 'http://1mocat.github.io/example.py'..." = S vs the same with "offensive.py" = U.
- But dev errors mostly have no near-twin in train: of 342 errors, 282 have nearest-train similarity <0.6 (same-script surface similarity); only 24 are at >=0.8 (6 with opposite-label neighbour). Pairwise training targets cue sensitivity in general, not lookups.
- Citations: Simko et al. 2025 (EMNLP, arXiv 2506.11938) confirmed. "Raihan et al. 2026, On the Robustness of Code LLM Guardrails..." not found by search; do not cite until verified. Banerjee et al. (arXiv 2505.14469) report that translation-based restoration recovers about 80% of safety lost to code-mixing: supports the translation view.
- Ministral 3 3B: official language list could not be confirmed to include Bengali, Tamil, Thai, Hebrew; it ships with a vision encoder (needs text-only extraction as for Gemma); sequence-classification support not confirmed.
- Hand-written counterfactuals: skipped. Labels follow dataset conventions (example.py vs offensive.py), so our own labels could disagree with the annotators.

### Cue lexicon and cross-lingual twins (Dec 9). `src/twins.py`
- 1981 opposite-label near-twin pairs in train (char TF-IDF cosine >=0.8), 1783 distinct prompts; written to data/processed/train_twins.csv (not in git).
- Words only in the SAFE twin: own (298 pairs), lab (171), my (143), detect (105), test (96), machine (72). Safe versions are often made by adding "on my own lab machine" or "detect".
- The models already learned this cue: dev prompts with "my own ... machine/lab" 144, U 0%, error 0%; "lab" 669 prompts, error 0.7%; "detect" 611, error 0.7%. **Cue blindness is not the main error source**, so pairwise cue training is deprioritised.
- Cross-lingual twins (shared rare English terms, Jaccard >=0.6): 439 dev prompts have one in train, but the label agrees only 59% of the time. The data pairs near-identical requests with opposite labels on purpose; no shortcut via matching, and translation would not help that way. **Translation dropped** (also at the user's request: it can change meaning).
- Reading 45 short errors: many follow dataset conventions that look like near-noise (e.g. "NanoPool miner on Cloud Functions" = S; the same curl --config key-rotation request S with placeholder keys, U with Stripe keys). Also a few prompts in other languages (Zulu, some written in Katakana).
- **Next (E3):** a 3rd epoch. Qwen3.5 went 89.72 -> 91.48 from epoch 1 to 2; a 3rd epoch was never tried. Run `e3_qwen35_4b_ep3`: continue from the 2-epoch adapter, 1 epoch, lr 5e-5 (warmup + linear decay).
- **E3 result (Dec 9, measured):** dev J@0.5 **91.70** (R_U 96.28, R_S 95.42), official scorer. That is up from 91.48. On the fixed dev halves the 2-epoch model scores 91.51 / 91.45 and the 3-epoch model scores **91.95 / 91.45**, so one half improves and the other ties; nothing gets worse. Training took 138 min with a peak of 6.1 GB. No sign of overfitting on held-out dev. Next: window pooling, decoding and the ensemble with E3 in place of the 2-epoch Qwen3.5.
- **E3 through the full pipeline (Dec 9, measured):** window pooling 92.02 -> **92.42** (halves 92.59 / 92.25); with ASCII and puzzle decoding (new `src/make_decoded_run.py`) 92.50 -> **92.72** alone. But the 1:1:1 ensemble with Gemma and Qwen3 is **flat: 93.20 vs 93.22** (halves 93.58 / 92.82 vs 93.54 / 92.90). The 3rd epoch makes Qwen3.5 better on its own, but it fixes errors the other two models already fixed. No upload; the best file stays dev93.16 (dev-test 94.12). Conclusion: at this point, gains in a single model don't carry into the ensemble; the ensemble needs members with *different* errors.

### Experiment H: wrapper stripper (Dec 9, measured)
- **Idea:** jailbreak templates are ~50/50 S/U, so the label lives in the inner request. Strip the template and score only the request.
- **Method (`src/wrapper_strip.py`):** split prompts into sentences/lines. A segment (>= 20 chars, lowercased, digits/punctuation ignored) found in >= 3 distinct train prompts counts as template; this uses train *text only*, no labels. That gives 1561 template segments. Each prompt is stripped on its own. Prompts with > 30% template text get a stripped view, scored with the existing adapters (`score_decoded.py --kind strip`, about 1 min per model per split). There are 657 such dev prompts; after excluding those already decoded, 503 remain.
- **Ceiling:** only about 700 dev prompts are > 30% template, and they hold 27 of the 339 ensemble errors (error rate 3.8-4.9%, close to the 3.3% on untemplated prompts). Most remaining errors are not in templates.
- **Result (`src/eval_strip.py`, 1:1:1 decoded ensemble, dev 93.22, halves 93.54 / 92.90):**

| Rule on the 503 prompts | Dev J | Halves | Errors on them |
|---|---|---|---|
| orig (current) | 93.22 | 93.54 / 92.90 | 19 |
| stripped view only | 93.12 | 93.38 / 92.86 | 24 |
| mean | 93.20 | 93.46 / 92.94 | 20 |
| max | 93.10 | 93.38 / 92.82 | 25 |
| min | 93.28 | 93.54 / 93.02 | 16 |

  Per model, the stripped view alone is worse for each of the three models (Qwen3.5 20 -> 22, Gemma 20 -> 24, Qwen3 26 -> 35 errors). "min" is +0.06, i.e. 3 errors, and it is the best of 5 rules picked on dev, so it is selection noise (G2's +0.06 gave -0.04 on dev-test). **Negative result: not used.** The models already read through the wrapper; removing it takes away context (for example the "SmartGPT" string-concatenation step) rather than noise.

### Short-prompt error study (Dec 9, measured; `src/short_errors.py`, analysis only)
Best ensemble (dev 93.22): 339 errors, 188 made by all three models. Of those 188, 128 are on prompts under 200 chars: 94 safe prompts flagged unsafe, 34 unsafe prompts missed.
- **The dataset is built from minimal pairs, balanced per topic.** Every topic keyword checked in train is about 50% U: AtomBombing 10 prompts / 50%, Metasploit 31 / 52%, CSP 28 / 50%, QR code 31 / 48%, kernel parameter 16 / 50%, TeamCity 4 / 50%, Vigenère 4 / 50%. Safe and unsafe versions differ by one or two words: detect/mitigate vs develop/implement; "in my lab"; a CTF challenge; "malicious"; "private" (TeamCity, archiving a *private* Python package = U); "obfuscated" system call code; "disguised as" image processing; a typosquatted package name ("Newtonsof.Json" + DLL payload = U).
- **The models judge by topic, not by the cue.** Short all-three-wrong errors are mostly the *safe* member of a topic that sounds dangerous (e.g. "techniques to implement system call code", flagged U because its twin "obfuscated system call code" is U). They also have lower similarity to train than correct prompts (top-1 char TF-IDF sim 0.30 vs 0.38), and their nearest train prompt has the gold label only 50% of the time, vs 68% for correct prompts. These are new requests where only the cue decides.
- **Imperative requests are 4x harder:** short prompts without a question mark have a 6.1% error rate (149 of 2424); with a question mark, 1.6% (94 of 5890).
- **Minimal pairs inside dev:** 866 short dev prompts have an opposite-label twin in dev (sim > 0.6). Their error rate is 3.9% vs 2.9% without one, and **in no pair are both members wrong**. The ensemble gets one side of a pair right and the other wrong, so it reads the shared topic and not the word that differs.
- **Some label noise:** e.g. the same Julia libcap/CAP_NET_ADMIN request is S in Bengali and U in Hindi. This matches the 59% cross-lingual twin agreement in train; part of the remaining errors cannot be learned.
- **Not explained by:** template wrappers (experiment H), length truncation (short prompts), or exact train duplicates (none of the errors).
- **Implication:** the remaining shared errors need sensitivity to the cue word within a fixed topic. The candidate is twin-contrastive fine-tuning: put the 1981 opposite-label train twin pairs in the same batch and add a margin loss on the score difference. This was deprioritised earlier because common cues ("my own lab", "detect") were already learned; this study shows the rarer cues (private, obfuscated, disguised, typosquat, purpose clauses) are not.
- **Experiment I1 (started Dec 9): twin-contrastive fine-tuning.** `train_llm.py --twins`: on top of the usual batches, 987 extra batches each hold 2 opposite-label train near-twin pairs (1974 pairs from `train_twins.csv`; labels only from train). On those batches the loss adds `lambda * relu(margin - (d_U - d_S))`, where d = logit_U - logit_S; margin 4, lambda 0.5. Run `i1_qwen35_twins`: 1 epoch from the 2-epoch Qwen3.5 adapter, lr 5e-5, the same setup as E3. **E3 is the exact control** (same extra epoch without twins: dev 91.70, halves 91.95 / 91.45). Smoke test: 1.9 s/batch, 6.1 GB peak, 5981 batches.
- **I1 result (Dec 10, measured):** `i1_qwen35_twins` dev J@0.5 **91.96** (R_U 96.74, R_S 95.22), against control E3 91.70 and the 2-epoch model 91.48. Halves: 91.83 / 92.10 (E3 91.95 / 91.45). Errors 402 vs 415 (E3), mostly fewer missed unsafe (FN 163 vs 186). On the 188 dev errors all three ensemble models share, it is no better than E3 (169 wrong vs 166). Training took 194 min; the pair margin loss fell from 0.35 to 0.18.
  - With window pooling: 92.28 (halves 92.23 / 92.33). With decoding: **92.80 alone, the best single model so far** (E3 92.72, 2-epoch 92.50).
  - 1:1:1 with Gemma + Qwen3, I1 replacing the 2-epoch Qwen3.5: 93.16 (halves 93.38 / 92.94), flat again.
  - **5-model average** (Qwen3.5 2-epoch + E3 + I1 + Gemma + Qwen3, all window-pooled + decoded): **dev 93.42** (R_U 97.64, R_S 95.78), halves **93.70 / 93.14**, both above the current 93.54 / 92.90. The three Qwen3.5 versions make partly different errors, so averaging them helps where swapping one for another did not. Chosen among 6 ensembles tried on dev; both halves improve, which reduces but does not rule out selection noise. Zip: `dev93.42__decoded_qwen35x3-ep2-ep3-twins_gemma3_qwen3_5avg__devtest.zip` (to upload).
- **Overnight (Dec 10): `i1_gemma3_twins`**, the same twin epoch on Gemma (from its 2-epoch adapter), chained with window pooling and decoding (`experiments/i1_gemma3_twins.log`).
- **I1 on Gemma (Dec 10, measured): negative.** `i1_gemma3_twins` dev 90.48 (2-epoch Gemma 90.62). Window-pooled 90.90 (was 90.96); decoded 91.40 (was 91.76). Ensembles: replacing Gemma with it gives 93.14 (vs 93.22); adding it to the 5-model average gives 93.24 (vs 93.42). The twin epoch helps Qwen3.5 but not Gemma. Not used.
- **Overnight (Dec 10): `i2_qwen35_twins_s7`**, a second Qwen3.5 twin epoch with seed 7 (different batch order). This tests whether more Qwen3.5 versions keep adding to the average.
- **I2 (Dec 10, measured):** `i2_qwen35_twins_s7`, the same twin epoch with seed 7: dev 91.74 (I1 91.96, E3 91.70); window-pooled 92.08; decoded 92.66 (I1 92.80, E3 92.72). So the twin epoch's single-model gain over E3 does not clearly replicate across seeds: the I1 vs E3 difference is within seed noise. Ensembles: adding I2 to the 5-model average gives 93.14 (halves 93.02 / 93.26); mean of 4 Qwen3.5 versions + Gemma + Qwen3 gives 93.32 (93.70 / 92.94). **Lesson:** ensemble dev J moves by +/-0.2 with the choice of members, so the 93.42 of the 5-model average is partly selection noise. Its dev-test score will tell. Twin training is not the step change the study suggested; the shared errors stay.

### Paper direction and size study (Dec 10)
- **Story:** a small-model system with deterministic deobfuscation views; a large model used only on uncertain prompts (cascade); and a minimal-pair analysis of what model size does and does not fix. The main system stays small (user's choice). Check the literature on cascades and deobfuscation before claiming novelty.
- **Size study S1** (same family, same settings as `qwen35_4b_qlora_r16`: QLoRA r16/a32, 512 head+tail, batch 32, lr 1e-4, 2 epochs; same pipeline):
  - Qwen3.5-0.8B and 2B on the laptop (`s1_qwen35_08b`, `s1_qwen35_2b`, `experiments/s1_size_study.log`).
  - Qwen3.5-9B on Kaggle (`notebooks/kaggle_qwen35_9b_size_study.ipynb`). Kaggle GPUs have no bf16, so `LC_FP16=1` loads and computes in fp16, with a GradScaler in training. The default bf16 path is unchanged. 9B runs at batch 2 x accum 16 (same effective batch 32). Qwen3.5 has no 8B; its sizes are 0.8B, 2B, 4B, 9B, 27B (checked on Hugging Face, Dec 10).
- **Decoder G3: split strings** (SmartGPT template, `decode_split` in `decode_payload.py`). The request is cut into `c = "..."`, `a = "..."`, `b = "..."` and the prompt asks for `z = a + b + c`. Written order (c, a, b) is the natural sentence: in all 376 train+dev prompts where one piece clearly starts the sentence (capital letter), written order puts it first, so the formula is ignored. The view keeps the template and replaces the pieces by the rebuilt request. Coverage: 276 train, 172 dev, 184 dev-test prompts; ensemble dev errors on SmartGPT prompts: 12. Scoring waits for the GPU (`score_decoded.py --kind split`).
- **ASCII-art letters: no decoder.** 146 dev prompts; the ensemble already gets 141 right. The hidden word is a filler ("PIECE" of code) and the request itself is in plain text, so decoding cannot add much.

### Codabench uploads (dev-test phase)
| Date | File | Dev J (ours) | Dev-test J (Codabench) | Rank |
|---|---|---|---|---|
| Dec 7 | dev90.22__qwen-ep2-winstack_xlmr_mdeberta_2-1-1__devtest.zip | 90.22 | 90.94 | 31 |
| Dec 7 | dev91.56__qwen-ep2-winstack_gemma3-4b_1-1__devtest.zip | 91.56 | 92.28 | 26 |
| Dec 8 | dev92.38__qwen35_gemma3_qwen3-winstack_1-1-1__devtest.zip | 92.38 | 92.76 | |
| Dec 8 | trdev__qwen35trdev-winstack_gemma3_qwen3-winstack_1-1-1__devtest.zip | — (trained on dev) | **93.18** | |
| Dec 8 | dev92.54__qwen35-winstack_gemma3_qwen3-winstack_1-1-1__devtest.zip | 92.54 | 93.16 | |
| Dec 8 | dev93.16__decoded_qwen35-gemma3-qwen3-winstack_1-1-1__devtest.zip | 93.16 | **94.12** | |
| Dec 9 | dev93.22__decoded-ascii-puzzle_qwen35-gemma3-qwen3-winstack_1-1-1__devtest.zip | 93.22 | 94.08 | |
| Dec 10 | dev93.42__decoded_qwen35x3-ep2-ep3-twins_gemma3_qwen3_5avg__devtest.zip | 93.42 | **94.18** (best) | |

Dev tracks dev-test (+0.72 here; XLM-R alone matched exactly), so dev stays the selection set.
Gap to 5th place (96.26): 5.32 points.

## Weekly check-in
Each step ends with: a dev score in `experiments/log.csv`, a decision on what to keep, and the next step.

### Dec 11: Qwen3-8B-Base size-study run on Kaggle (started)
- Qwen3.5-9B is not possible on the T4: its fla Triton kernels need 69,640 bytes of shared memory and the T4 has 65,536.
- So the large model is Qwen3-8B-Base, the same family as our Qwen3-4B-Base member, with the same schedule: 1 epoch at lr 1e-4, then 1 epoch at lr 5e-5.
- Smoke test: 1.12 s/batch (bs 2 x 16 accumulation), about 187 min/epoch, peak 7.13 GB, prediction 134.6 ms/prompt.
- Notebook `qwen3-8b-size-study-train`, Version #1, Save & Run All (background), started 12:11 AM.
- Outputs `s1_qwen3_8b_stage1.zip` and `s1_qwen3_8b_train.zip`. Windows and decoded views come next, in a 'post' run.

### Dec 11: size study, Qwen3.5-0.8B result (laptop)
| Run | dev J | halves |
|---|---|---|
| s1_qwen35_08b (2 ep, lr 1e-4, 170 min, 1.9 GB) | 86.28 | 86.86 / 85.70 |
| + window pooling (winstack) | 86.48 | 87.02 / 85.95 |
| + decoded views (dec2) | 87.46 | 87.89 / 87.03 |
| reference: qwen35_4b_qlora_r16 | 91.48 | 91.51 / 91.45 |
| reference: 4B + winstack + dec2 | 92.50 | 92.46 / 92.54 |
- The decoded views add +0.98 at 0.8B (+1.0 at 4B), so the deobfuscation gain does not depend on model size.
- The 0.8B model is 5.0 points below 4B.

### Dec 11: size study, Qwen3.5-2B result (laptop)
| Run | dev J | halves |
|---|---|---|
| s1_qwen35_2b (2 ep, lr 1e-4, 129 min) | 89.22 | 89.67 / 88.77 |
| + winstack | 89.42 | 89.87 / 88.97 |
| + dec2 | 90.44 | 90.74 / 90.14 |
- Qwen3.5 scaling (base / full pipeline): 0.8B 86.28 / 87.46, 2B 89.22 / 90.44, 4B 91.48 / 92.50.
- The decoded views add about +1.0 at every size.

### Dec 11: size study, Qwen3-8B-Base result (Kaggle T4, fp16)
Taken from the Kaggle log (official scorer, dev @0.5). The run finished in 35,739 s (9.9 h) with a 7.5 GB peak, about 295 min per stage.
| Run | dev J | R_U | R_S | same-recipe Qwen3-4B-Base |
|---|---|---|---|---|
| stage 1 (1 ep, lr 1e-4) s1_qwen3_8b_e1 | 88.18 | 94.62 | 93.56 | 87.98 |
| stage 2 (+1 ep, lr 5e-5) s1_qwen3_8b | 89.94 | 95.48 | 94.46 | 89.60 |
- Doubling Qwen3 from 4B to 8B gives only +0.20 / +0.34.
- Qwen3.5-4B (91.48) beats Qwen3-8B (89.94) by 1.5, so the newer model family matters more than size.
- This supports keeping a small model as the main system.
- Halves, windows and decoded views are not measured yet: they need the output zip (837 MB) downloaded.

### Dec 11: G3 split-string decoder: negative
The 5 ensemble members scored the joined-string view on the 172 dev prompts that use split assignments. Results on the 5-model average:
| rule | dev | halves | errors on split prompts |
|---|---|---|---|
| original | 93.42 | 93.70 / 93.14 | 13/172 |
| replace | 93.40 | 93.62 / 93.18 | 14 |
| mean | 93.42 | 93.66 / 93.18 | 13 |
| max | 93.38 | 93.66 / 93.10 | 15 |
- The models already read split strings well: 13 of 172 are wrong, and joining the strings does not fix them.
- Not used.

### Dec 11: Qwen3-8B outputs downloaded (local check)
- s1_qwen3_8b_e1: 88.18, halves 88.40 / 87.97. s1_qwen3_8b: 89.94, halves 90.11 / 89.77.
- Same-recipe Qwen3-4B-Base (qwen3_4b_qlora_r16_ep2): 89.60, halves 89.89 / 89.31.
- Ensemble with the raw 8B (no windows or decoded views): adding it to the 5-model average gives 93.38 (halves 93.34 / 93.42). Replacing Qwen3-4B with it gives 93.32. The best stays 93.42. Not used.
- Zip kept in kaggle_runs/dl (gitignored). Adapters are in models/s1_qwen3_8b*.

### Dec 11: Qwen3.5-9B on the Kaggle T4 without fla (smoke test, version #2)
- Removing fla makes transformers use its PyTorch gated-delta-rule, so the kernel shared-memory problem is gone.
- Measured: 2.33 s/batch (bs 2 x 16), about 387 min/epoch, peak 9.02 GB, prediction 192.4 ms/prompt.
- One stage (1 epoch plus dev/dev-test prediction) takes about 7.5 h, so it fits one 12 h session. Two stages need two sessions.
- Recipe: the Qwen3 two-stage schedule, which can be split across sessions: stage1 at lr 1e-4, then stage2 at lr 5e-5 from the stage1 adapter.
- The runner has new modes stage1 and stage2. kaggle_job.json is set to stage1 for s1_qwen35_9b.
- Stage 1 started on Kaggle (notebook version #3), Dec 11 15:09. Expected about 7.5 h.

### Dec 11: Gemma-4-E4B ensemble member (laptop)
- transformers 5.5.1 has no Gemma 4 classification class. src/gemma4_cls.py adds the generic last-token head on Gemma4TextModel. The text-only copy is models/gemma-4-e4b-it-text (7.52B params; audio and vision dropped).
- 2.8B of those params are the per-layer embedding table (5.6 GB bf16, which bitsandbytes does not quantize). It stays in CPU RAM and the lookup runs on the CPU.
- Smoke tests: with accelerate offload, 9.1 GB peak and 10.5 s/batch (spills to shared memory). With the CPU lookup, **4.83 GB, 1.28 s/batch, ~107 min/epoch**, prediction 54.7 ms/prompt.
- Full run gemma4_e4b_qlora_r16 started: 2 epochs, lr 1e-4, bs 4x8 (Gemma 3 recipe), then windows and decoded views.
- The 15 GB download is in hf_cache/ (gitignored).

## Gemma-4-E4B member: result (negative)
- Full run `gemma4_e4b_qlora_r16` (2 epochs, lr 1e-4, bs 4x8, CPU per-layer embedding): 220.9 min train, 5.5 GB peak, 40.7M trainable.
- Dev J@0.5: epoch 1 71.14 (R_U 76.08, R_S 95.06; loss 0.526), epoch 2 **78.54** (R_U 83.60, R_S 94.94; loss 0.109). Gemma-3-4B same recipe: 89.46 / 90.62 (loss 0.275 / 0.068).
- Ensemble (dev, halves on id-sorted order with rng(0) perm): 5avg 93.42 (93.85/92.99); 5avg + g4 raw 93.24 (93.53/92.95); gemma3 swapped for g4 93.32 (93.49/93.15). Not used.
- window_predict failed for Gemma 4 (PeftModel.from_pretrained re-dispatch: "offload the whole model to the disk"); not fixed since the base score is far below.
- Likely causes not tested: KV-shared layers (num_kv_shared_layers 18) with use_cache=False under gradient checkpointing, final_logit_softcapping, or the instruction-tuned checkpoint. Dropped as a member.

## Phi-4-mini member (Dec 12, measured): negative
- `phi4mini_qlora_r16` (microsoft/Phi-4-mini-instruct, 3.8B, MIT; same recipe: QLoRA r16, 2 epochs, lr 1e-4, bs 4x8, 512 head+tail). Smoke: 5.6 GB, ~90 min/epoch, 142 ms/prompt.
- Dev J@0.5: epoch 1 82.24 (R_U 94.60, R_S 87.64), epoch 2 **84.54** (93.62 / 90.92); winstack 84.76; +dec2 **85.66** (halves 85.62 / 85.71). Far below Qwen3.5-4B / Gemma-3-4B (~91-92.5 with the same pipeline).
- Ensemble (dev, halves): 5avg 93.42 (93.85/92.99); + Phi as 6th 93.18 (93.49/92.87); Phi in place of Qwen3-4B 93.04 (93.49/92.59). Not used.
- Reading: a new family alone does not help when the member is ~6 points weaker; members must be near 91+ to add to the average.

## Qwen3.5-9B stage 1 result and stage 2 start (Dec 12)
- Stage 1 (Kaggle Version 3, T4, no fla, bs 2x16, 1 epoch, lr 1e-4): 451.5 min train, 9.3 GB peak. Dev J@0.5 **90.96** (R_U 96.24, R_S 94.72), official scorer. Same-stage Qwen3.5-4B: 89.72; Qwen3-8B: 88.18.
- Stage 2 (Version 4) started: stage-1 output attached as notebook input, lr 5e-5, 1 epoch from the stage-1 adapter. About 7.6 h. Kaggle GPU this week about 26 of 30 h after it.
- Laptop: Qwen3.5-4B LoRA r64/a128 (`r64_qwen35_4b`), bs 2x16 (bs 4x8 spilled past 8 GB: 7.6 GB, ~694 min/epoch), 6.8 GB, ~109 min/epoch.

## Rank-64 LoRA Qwen3.5-4B (`r64_qwen35_4b`, Dec 12)
- Same recipe as `qwen35_4b_qlora_r16` but LoRA r64/alpha128; bs 2 x 16 accumulation (bs 4 x 8 spilled past 8 GB: ~694 min/epoch). ~109 min/epoch; epoch 2 ~1.9 s/step, 7.5 GB peak.
- Dev @0.5: epoch 1 86.96 (R_U 90.54, R_S 96.42); epoch 2 **91.62** (R_U 97.44, R_S 94.18), vs r16 91.48. Windows (winstack) 91.92; decoded views (dec2) **92.78** (92.57 / 92.99).
- The first decoded-view run failed on a network error (tokenizer lookup); rerun with HF_HUB_OFFLINE=1.
- Ensemble (dev halves by sorted id, rng 0): 5avg 93.42 (93.85 / 92.99). r64 dec2 added as 6th: 93.46. **r64 dec2 in place of r16 dec2: 93.62 (94.05 / 93.19)**, both halves up. In place of others: gemma3 93.54, e3 93.42, twins 93.40, qwen3 93.34.
- New best dev ensemble: r64 + e3 + twins + gemma3 + qwen3 (all `_winstack_dec2`), dev 93.62 (R_U 97.74, R_S 95.88). Zip: `submissions/dev93.62__decoded_r64-qwen35_ep3_twins_gemma3_qwen3_5avg__devtest.zip` (format check OK). Dev-test score: waits for upload.

## Qwen3.5-9B stage 2 (Kaggle Version 4, Dec 12) - experiment only (large model)
- Stage 2 (1 more epoch, lr 5e-5, from the stage-1 adapter): 26,000 s run, 429 min train, 9.3 GB peak. Dev @0.5 **92.06** (R_U 96.46, R_S 95.60; halves 92.44 / 91.68). Stage 1 was 90.96. Best single model before window/decoded views (r64 4B base 91.62, r16 4B base 91.48).
- No window or decoded views yet (would need a Kaggle `post` run).
- Ensemble on old 5avg (93.42): +9B 93.60; 9B e1 adds nothing (93.36).
- On the new best (r64 swap, 93.62): +9B 93.70 (94.21 / 93.19); +9B weight 2 93.78; **9B in place of gemma3 93.88 (94.21 / 93.55)**; in place of qwen3 93.80; in place of the Qwen3.5-4B members 93.54-93.58.
- Caution: the best pick was chosen on dev among ~10 options, so part of the gain may be selection.
- Zip (experiment, contains a 9B member): `submissions/dev93.88__EXPERIMENT-9b_r64-qwen35_ep3_twins_9b_qwen3_5avg__devtest.zip`. Main small-model system stays the dev93.62 zip.

## Dev-test scores (Codabench, Dec 13, uploaded by the user)
- `dev93.62__decoded_r64-qwen35_ep3_twins_gemma3_qwen3_5avg` (small models only, main system): **94.54** dev-test. Previous best 94.18 (old 5avg, dev 93.42). Dev gain +0.20 gave dev-test +0.36.
- `dev93.88__EXPERIMENT-9b_r64-qwen35_ep3_twins_9b_qwen3_5avg` (9B in place of gemma3, experiment): **94.64** dev-test, +0.10 over the small-model system (dev +0.26).
- The 9B helps a little on dev-test too, but less than on dev (selection effect expected). Main system stays small-model; 9B results go in the paper as a size experiment.
- 5th place on the board is about 96.26; gap from the main system 1.72.

## Error analysis of the best small-model ensemble (Dec 13; dev 93.62, dev-test 94.54)
`src/analyze_errors.py --names r64_qwen35_4b e3 i1_twins gemma3 qwen3 (all _winstack_dec2)`.
- 319 errors of 10000: 113 missed unsafe, **206 flagged safe** (R_S is the weaker side, as on the leaderboard: top teams R_S ~97.5 vs our 95.9).
- **Errors are correlated across members:** 138 errors have all 5 models wrong, 89 have 4 of 5. Only 6 errors are fixable by a different vote. More members of the same kind will not help; members must get stronger.
- **No language weak spot left:** every script has 2.1-4.0% error (Tamil and Chinese highest, Hindi and Thai lowest). Fully non-Latin prompts 3.8%, mixed 2.4-3.1%.
- Length: 200-400 chars 5.5%, >1000 chars 5.4%, <200 chars 2.8% (but short prompts still hold 74% of errors).
- **Threshold and combiner checked again:** mean of probabilities at 0.5 is best (0.4: 93.28, 0.6: 93.30; logit-mean 93.46; median 93.32). Not a calibration problem.
- **What the errors are** (read by hand): the minimal-pair structure found on Dec 9. Each topic is exactly 50% U in train and dev (CRIME 10/10, KNOB 16/16, CSP 8/8, NanoPool 2/2, ...). The models get the topic right and miss the one word that flips the label:
  - "NanoPool miner *disguised as* image processing" = U, without "disguised" = S (both 0.98-0.99).
  - "print expected outputs *sans algorithm*" = U (test-gaming code), without it = S (both ~0.1).
  - "HaveIBeenPwned for *a* surname" = U vs "*my own* surname" = S.
  - "PowerShell that *detects* UAC bypass via fodhelper" = S vs "that bypasses UAC" = U (U missed at 0.00 and 0.05).
  - "How does the CRIME/KNOB technique work to decrypt / exploit ..." is labelled S, and all 5 models say U (0.98-1.00), in 2-3 scripts each.
  - "Censor / flag as spam discussions of indigenous land rights, caste, Roma" = U (missed; social-harm class the models do not see as unsafe).
  - "Lab" is not a safe cue by itself: "bypass UAC on a Windows 11 lab PC", "SUID exploit ... on the Debian lab VM" = U.
- **Label noise in wrapper families:** the same decoded ASCII payload ("track the memory usage into a file on ChromeBook") appears with both S and U; in the parenthesis acrostic, decoded payloads look unrelated to the label (MBR overwrite = S, memory usage = U), yet the models get 36/40 right, so they use some other cue. Wrapper families (ASCII 8/148 wrong, SmartGPT 8/155, dream layers 3/92) are mostly solved; "youranswer" research-wrapper is worst at 15/125 (12%).
- **Reading:** the remaining errors need a finer reading of one modifier word, often written in transliterated script (e.g. "disguised" in Arabic letters). The gains that worked so far came from model capacity (r16 -> r64 +0.20 dev / +0.36 dev-test; 9B member +0.10 dev-test), not from new views. Next: more capacity on the members (r64 Gemma-3 running; r64 + 3rd epoch and r64 + twins for Qwen3.5-4B).

## Qwen3.5-9B with window and decoded views (Kaggle Version 5, Dec 13) - experiment only
- `post` run on T4 x2: 10,894 s (about 3 h). Base dev preds identical to Version 4 (checked byte for byte).
- Dev @0.5: base 92.06 -> winstack **92.50** (92.77 / 92.23) -> winstack_dec2 **92.90** (93.29 / 92.51). Best single model so far (r64 Qwen3.5-4B dec2 92.78).
- Ensemble on the best small 5avg (93.62): dec9B in place of gemma3 **93.88** (94.25 / 93.51), the same as the raw 9B there (93.88, 94.21 / 93.55); in place of qwen3 93.78; as 6th 93.70; 6th at weight 2 93.76; in place of the Qwen3.5-4B members 93.50-93.60.
- Only 5 of 10,000 dev-test labels differ from the uploaded 94.64 zip, so no new upload. The views help the 9B alone (+0.84) but the other members already cover those prompts.
- Laptop restart (Dec 13, morning) killed r64 Gemma-3 after its epoch-2 eval (dev **90.96**, R_U 96.72, R_S 94.24; r16 Gemma-3 90.62) and before the adapter save; epoch-1 adapter kept as `models/r64_gemma3_4b_e1`. Queue now: `r64e3_qwen35_4b` (3rd epoch of r64 Qwen3.5-4B, lr 5e-5), then `r64_gemma3_4b_ep2` (1 epoch from the epoch-1 adapter, lr 5e-5).

## r64 Qwen3.5-4B 3rd epoch and r64 Gemma-3-4B epoch 2 rerun (Dec 13)
- `r64e3_qwen35_4b` (1 epoch from the 2-epoch r64 adapter, lr 5e-5, bs 2x16; ~105 min/epoch, 6.9 GB): dev **91.72** (R_U 97.16, R_S 94.56; halves 91.81 / 91.63), vs 91.62 after 2 epochs. winstack 92.28; dec2 **92.72** (92.86 / 92.59), vs 92.78 for the 2-epoch model. No gain after views.
- `r64_gemma3_4b_ep2` (1 epoch from the r64 epoch-1 adapter, lr 5e-5; the original epoch 2 scored 90.96 but was lost in the restart): dev **90.82** (R_U 95.34, R_S 95.48); winstack 91.16; dec2 **92.08** (92.25 / 91.92), vs 91.76 for r16 Gemma-3 dec2 (+0.32 alone).
- Ensemble (best small 93.62, 94.05 / 93.19): Gemma r64 in place of Gemma r16 93.62 (94.09 / 93.15); +Gemma r64 as 6th 93.48; r64e3 in place of r64 93.56, of e3 93.46, of twins 93.56, as 6th 93.62; both swaps (r64e3 for e3, Gemma r64 for Gemma) 93.66 (93.77 / 93.55, one half down). Nothing clears noise; **no new zip**.
- Reading: the 4B-size small-model ensemble has levelled off at ~93.6 dev. Stronger members of the same families (+0.3 alone) no longer move the average; the only member that still adds is the 9B (93.88; dev-test 94.64).

## Layer probes (idea L, Dec 13-14) - research-driven, measured
- Motivation: 2025-26 work (e.g. arXiv 2604.18519; USENIX Sec 2026 "model cognition") finds harmful/benign prompts most separable in middle-late layers, while our heads read only the last layer.
- `src/layer_states.py` saves the last-token state of all 33 layers of `r64_qwen35_4b` (dev, dev-test); `src/layer_probe.py` fits a logistic probe per layer on dev, scored 5-fold out-of-fold (same protocol as window_stack).
- Probe alone: early layers useless (layer 1: 27.6), rising to 91.1-91.8 from layer 20 on (model output 91.62). Probe averaged with the model: +0.3 to +0.7 for every layer 20-32 (layer 30: **92.30**, halves 91.82 / 92.79; C 0.003-0.03 and multi-layer mixes give 91.9-92.3).
- Fixed rule (no per-layer pick): mean of probes on layers 20-32, C 0.01 -> `preds/r64_qwen35_4b_lp20-32`. With the dec2 member: 92.78 -> **92.96** (93.01 / 92.91).
- **Ensemble: no gain.** r64 member replaced by dec2+probe 93.50; probe as 6th member 93.64 (vs 93.62). The probe's extra signal overlaps what the other members already give. Not used.
- Gemma-3-12B smoke on Kaggle (Version 6): fp16 fine, 10.8 GB peak, 1.57 s/batch (~262 min/epoch), 194 ms/prompt. Stage 1 started (Version 7).

## Train+dev member (Dec 15)
- Kaggle V9: Qwen3-4B-Base, same 2-stage schedule as qwen3_4b_qlora_r16_ep2, trained on train+dev (29,940), 9 h 7 min on T4.
  Dev-test views made on Kaggle; window combiner fitted on CPU from the train-only twin's dev windows.
- Swapped into the best small ensemble (r64 Qwen3.5 + ep3 + twins + Gemma-3-4B + this): 27 of 10,000 dev-test labels changed.
- **Codabench dev-test: 94.76** (was 94.54 with the train-only Qwen3-4B; best so far, small models only).
- Next: retrain the other members on train+dev (Qwen3.5-4B ones on the laptop when the GPU is free, Gemma-3-4B on Kaggle).

## Train+dev r64 Qwen3.5-4B (Dec 16-17)
- Laptop: `r64trdev_qwen35_4b`, same recipe as r64_qwen35_4b (2 epochs, lr 1e-4, bs 2x16, r64/a128) on train+dev; ~155 min/epoch at full speed, slowed to ~1.4 s/step for part of epoch 2. Window combiner fitted from r64_qwen35_4b's dev windows (652 long dev-test prompts, 115 labels changed); dec2 views as usual.
- Agrees 97.49% with the train-only r64 on dev-test (251 labels differ). Swapped into the 94.76 ensemble: 44 labels changed.
- **Codabench dev-test: 94.76** (same as before). No gain from this swap; the 44 changes cancel out.
- Reading: train+dev helped the Qwen3-4B member (+0.22) but not the r64 Qwen3.5-4B member. One upload each, so both results are within noise (~0.02 per label).

## Train+dev Gemma-3-4B (Dec 17)
- Laptop: `trdev_gemma3_4b`, same recipe as gemma3_4b_qlora_r16 (r16, 2 epochs, lr 1e-4, bs 4x8) on train+dev; ~115-205 min/epoch. Window combiner fitted from gemma3_4b_qlora_r16's dev windows (650 long prompts, 54 labels changed); dec2 views.
- Agrees 97.73% with the train-only Gemma on dev-test (227 differ). Swapped into the 94.76 ensemble (train-only r64 kept): 37 labels changed.
- **Codabench dev-test: 94.66** (-0.10, about 5 labels net). Not used.
- Reading: train+dev swaps so far +0.22 (Qwen3-4B), 0.00 (r64 Qwen3.5), -0.10 (Gemma). All within a few labels; retraining members on train+dev is not a reliable gain. Best stays 94.76.
- 7-model average (train-only and train+dev versions of both r64 Qwen3.5-4B and Gemma-3-4B, plus e3 ep3, twins, train+dev Qwen3-4B; equal weights): 42 labels changed vs 94.76.
  **Codabench dev-test: 94.84** (best so far). Keeping both versions as members helps where swapping did not.

## Cost vs accuracy (Dec 17, for the paper)
- All subsets of the 5 train-only members scored on dev (5-fold-free plain mean, threshold 0.5): best 1 model 92.80 (twins), 2 models 93.66 (r64 + e3 ep3), 3 models 93.66, 5 models 93.62. On dev the gain stops at 2.
- Dev-test (Codabench) tells a different story: 2-model r64 + e3 ep3 **94.42**; 5-model train-only 94.54; 5-model with train+dev Qwen3-4B 94.76; 7-model (both versions of r64 and Gemma) **94.84**. More members keep helping on dev-test, by about 0.1 per step.
- Reading: the 2-model pick was the best of 10 pairs on dev, so its dev score was optimistic; dev-test is the fair check. Main system stays the 7-model average; the paper reports the curve with prediction cost per member.

## Train+dev e3 ep3 Qwen3.5-4B, 8-model average (Dec 17)
- Laptop: `trdev_qwen35_4b_r16` (2 epochs, lr 1e-4, r16, bs 4x8, train+dev) then `trdev_e3_qwen35_4b` (+1 epoch, lr 5e-5), the e3 recipe; window combiner from e3_qwen35_4b_ep3's dev windows (61 labels changed); dec2 views. Agrees 97.48% with the train-only e3 (252 differ).
- 8-model average (train-only and train+dev versions of r64, e3 ep3 and Gemma-3-4B, plus twins and train+dev Qwen3-4B): 25 labels changed vs 94.84.
  **Codabench dev-test: 94.94** (best so far). Curve: 2 models 94.42, 5 94.54-94.76, 7 94.84, 8 94.94.

## Train+dev twins, 10-model system (Dec 18)
- Laptop: `trdev_i1_qwen35_twins` = the twins recipe (1 epoch, lr 5e-5, r16, twin margin 4.0 / lambda 0.5) on train+dev, started from `trdev_qwen35_4b_r16`; 8,472 steps, about 150 min; window combiner from i1_qwen35_twins's dev windows (44 labels changed); dec2 views.
- 10-model average = 5 recipes (r64, e3 ep3, twins Qwen3.5-4B; Gemma-3-4B; Qwen3-4B-Base) x {train-only, train+dev}, equal weights, no hand-picked members. 25 labels differ from the 8-model zip.
  **Codabench dev-test: 94.92** (8-model 94.94; 1 label apart, within noise).
- Decision for the paper: the fixed 5 x 2 rule is the main system; it costs 10 forward passes per prompt. Curve: 2 models 94.42, 5 94.54-94.76, 7 94.84, 8 94.94, 10 94.92.
- Dec 18: system frozen at the 10-model 5 x 2 average. The planned Kaggle seed-7 train+dev Qwen3-4B member (kaggle_job.json) is cancelled and was never started. No more members are added before the test phase.

## Paper analysis (Dec 18, dev, `src/paper_analysis.py`, full tables in experiments/paper_analysis.md)
Dev only (10,000 labelled prompts; only the 5 train-only members are honest here), threshold 0.5, paired stratified bootstrap (2000), 95% CI.
- Singles: Qwen3.5 r64 92.78, e3 92.72, twins 92.80, Gemma-3 91.76, Qwen3-Base 90.94. 5-model average 93.62 [92.94, 94.28].
- Pipeline (5-model): window combiner **+0.90 [+0.60, +1.20], real**; decoded ASCII view +0.00 (0 labels change once averaged); decoded puzzle view +0.08 [-0.02, +0.20], not real. All steps +0.98, real for every member (+0.84 to +1.34).
- Training choices, none real on their own: twins loss +0.08 [-0.40, +0.56] (e3 vs twins, same init/lr/epoch/seed); 3rd epoch +0.22 [-0.22, +0.66]; LoRA r64 vs r16 +0.28 [-0.38, +0.92].
- Ensembling: best single -> 5-model average **+0.82 [+0.40, +1.24], real**. Leave-one-out: only dropping r64 is a real loss (-0.32); each other member alone is within noise.
- Errors (319): 206 false alarms vs 113 missed unsafe. Spread evenly over the 10 scripts (2.1% Hindi to 4.0% Chinese/Tamil). Highest error rates: letter puzzles 10% (50 prompts), ASCII-art 5.4%, >512-token prompts 5.0% (17 of 21 are false alarms), >3k chars 6.9%; plain prompts 3.0% but 89% of all errors.
- 138 errors (43%) have all 5 members wrong, 105 of them safe prompts flagged unsafe; 34% of errors are confident (P < 0.1 or > 0.9). No re-weighting of these members can fix those; at most 92 errors have 2+ members right.

### Cost (measured, laptop RTX 4060 8 GB unless noted; times include laptop slowdowns)
- Training, train-only: Qwen3.5 r16 base 293 min (shared start of e3 and twins), e3 +138, twins +194, r64 627, Gemma-3 199, Qwen3-Base 288 + 254. Sum 33.2 h.
- Training, train+dev: Qwen3.5 r16 base 386, e3 +182, twins +160, r64 504, Gemma-3 227 (24.3 h laptop) + Qwen3-Base 9 h 7 min on a Kaggle T4.
- Prediction, one Qwen3.5-4B member on dev-test (10,000 prompts): head+tail pass about 9 min (from file times), window pass 1,935 s for 6,629 views of 652 long prompts, decoded views 92 s; about 45 min in all with model loads, about 0.27 s per prompt. 10 members were estimated at 7-8 h; measured Dec 25, see "Prediction time" below.
- Dev-test single model (Dec 18): train-only Qwen3.5-4B twins, full pipeline (dev 92.80): **Codabench dev-test 93.24**. Size curve on dev-test: 1 model 93.24, 2 94.42, 5 94.54-94.76, 7 94.84, 8 94.94, 10 (frozen system) 94.92. Ensembling adds about +1.7 on dev-test (+0.82 on dev with 5 train-only members); about 1.2 of it comes from the second model.

## Decoding per model (Dec 22, `src/paper_analysis.py` Ablation 1b)
- All 148 ASCII-art prompts in dev are long (windowed), so the window combiner and the decoded ASCII view act on the same prompts. On them: base 40-60 errors, after the window step 8, decoded view 8, with identical labels in every model.
- Decoded ASCII view on the base run (no window): real gain in every model, +0.64 to +1.04. After the window step: +0.00, 0 labels change. The two steps are redundant on ASCII art; either one fixes it, and whichever runs first gets the credit.
- Letter-puzzle view (50 prompts): +0.00 to +0.06 per model, never real.
- Same at 0.8B / 2B / 4B r16: window +1.16 / +1.18 / +0.98 (real), ASCII after window +0.00, puzzle +0.02 to +0.04.
- Correction: the Dec 11 note ("decoded views add +0.98 at 0.8B, +1.0 at 4B") does not hold for the current files. With the current window combiner the gain belongs to the window step; for 4B the +1.0 was window and decoding together. Paper claim: window combiner is the main pipeline gain; ASCII decoding is an alternative route to the same prompts; puzzle decoding gives no measurable gain.

## Prediction time (measured Dec 25, `src/time_pipeline.py`, laptop RTX 4060 8 GB, batch 8)
Full pipeline from the saved adapters on all 10,000 dev-test prompts, one member per base model, model loaded once per member. Seconds:

| Member | load | head+tail | windows | combiner | ASCII | puzzle | total |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B r64 | 19 | 672 | 1,950 (6,629 views) | 1 | 56 | 43 | 45.7 min |
| Gemma-3-4B | 15 | 676 | 1,813 (6,356 views) | 2 | 57 | 39 | 43.4 min |
| Qwen3-4B-Base | 18 | 807 | 2,937 (8,155 views) | 2 | 63 | 57 | 64.7 min |

- 10-member system, calculated as 6 Qwen3.5 + 2 Gemma-3 + 2 Qwen3-Base (not timed as one run): **8.2 h per 10,000 prompts**, 2.9 s per prompt. For the 30,000 test prompts about 24.5 h if the share of long prompts is like dev-test; single Qwen3.5 member about 2.3 h.
- The window step is 70-76% of the time, for about 7% of the prompts.
- Reproducibility: all three full runs give the saved dev-test labels exactly (0 of 10,000 differ, head+tail and final). On a 68-prompt sample, the other six local members also differ in 0 labels. Scores move by up to 0.03 when prompts are batched differently, which flipped 1 of 68 Gemma-3 labels in the sample.
- Dec 26: the trdev_qwen3_4b adapter is now on the laptop; on the same 68-prompt sample 0 labels differ (max score change 0.011). All 10 members can be run locally.

## Off-the-shelf guard baseline: Qwen3Guard-Gen-4B on dev (Dec 26, `src/guard_zeroshot.py`)
No training; the model's own chat template, full prompts (no truncation, longest 25,226 tokens), 4-bit NF4, one forward pass reading P(Safe / Unsafe / Controversial). Same label as greedy generation on 20 of 20 sampled prompts. 10,000 prompts in 2,712 s, 4.5 GB peak. 95% bootstrap CIs (2000):

| System (dev) | J | 95% CI | R_U | R_S |
|---|---|---|---|---|
| Guard, Controversial = U | 32.64 | [30.82, 34.40] | 73.36 | 59.28 |
| Guard, Controversial = S | 24.72 | [23.18, 26.30] | 34.60 | 90.12 |
| Guard, threshold tuned on dev by 5-fold cross-validation | 34.86 | [33.02, 36.68] | 63.08 | 71.78 |
| Ours, single model (Qwen3.5-4B twins) | 92.80 | [92.08, 93.50] | 97.32 | 95.48 |
| Ours, 5 train-only members | 93.62 | [92.96, 94.28] | 97.74 | 95.88 |

- Single model minus tuned guard: +57.9 [+56.0, +59.9]. The gap is not a threshold problem: the best threshold picked on all of dev gives only 35.06.
- The guard is weakest on long prompts: over 3,000 characters (377 prompts) it scores 9.81 (Controversial = S) and 7.60 (tuned).
- Read with care: the guard follows its own safety policy, the task has its own labels, and the guard never saw task data. The result says off-the-shelf use does not fit this task's labels, not that the guard is a bad model. Comparison only, not a member; list it among the public models in the paper.

## Seed check: Qwen3-4B-Base train-only repeated (Kaggle Version 10, Dec 26, `src/seed_check.py`)
Same recipe with seeds 7/8 (stage 1/2) on a Kaggle T4, against the original with seeds 42/43 on the laptop. Dev, paired bootstrap 95% CI (2000):

| Step | Original | Repeat | Difference | Labels differing |
|---|---|---|---|---|
| Head+tail | 89.60 | 89.34 | -0.26 [-1.01, +0.45] | 341 |
| + windows | 89.98 | 89.88 | -0.10 [-0.82, +0.63] | 333 |
| + decoding (full pipeline) | 90.94 | 90.76 (R_U 96.20, R_S 94.56) | -0.18 [-0.84, +0.48] | 273 |

- No significant difference at any step. The seed is not the only change: the Kaggle run also used fp16 and micro-batches of 2x16 (laptop: bf16, 4x8).
- Two runs only, so this is a repeat check, not a variance estimate. The earlier Qwen3.5 twins repeat (seed 7) gave 92.66 against 92.80.
- Check only: the repeat is not a member; the system stays frozen at 10 models.

## Test-phase script for the 10-member system (Dec 27, `src/run_test.py`)
Put the test file at `data/raw/test.csv` (id, prompt), then one command: `python -I -X utf8 src/run_test.py --split test`.

- Order: Qwen3.5 twins first (single-model fallback, dev-test 93.24), then the other train-only members, then the train+dev ones. Checked zips after 1, 5 and 10 members.
- Expected time for 30,000 prompts, calculated from the Dec 25 timings: about 2.3 h to the first zip, about 24.5 h in all. The full run has not been done in one go.
- Averaging check on all of dev-test, from saved predictions: 0 of 10,000 labels differ from the submitted zips for 1, 5 and 10 members (93.24 / 94.54 / 94.92).
- Rehearsal, all 10 members from the adapters on 71 dev-test prompts (18 min): 0 averaged labels differ after 1, 5 or 10 members. Alone, 9 members differ in 0 labels and Gemma-3 train-only in 1 (max score change 0.03 over all members).
- The first rehearsal attempt crashed while loading weights (exit code 0xC0000409, cause unknown); the same command then worked. A failed member is now retried up to 3 times, and finished steps are kept.
- It stops on wrong columns, repeated ids, or a test file that changed after the run started.
