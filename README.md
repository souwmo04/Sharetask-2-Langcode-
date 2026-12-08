# LangCode 2027 Shared Task 2: Adversarial Prompt Detection

Our system for [LangCode 2027 Task 2](https://www.codabench.org/competitions/18479/): classify each prompt as
safe (S) or unsafe (U). Metric: Safety Score = R_U + R_S − 100 at threshold 0.5.

## Results so far (official scorer)

| System | Dev J | Dev-test J |
|---|---|---|
| BERT-base baseline | 59.26 | |
| XLM-R-large (512 tokens, head+tail) | 85.60 | 85.6 |
| Qwen3-4B QLoRA, 2nd pass | 89.60 | |
| Ensemble 2:1:1 (Qwen with learned window pooling, XLM-R, mDeBERTa) | 90.22 | 90.94 |
| Gemma-3-4B-it QLoRA (text-only), 2 epochs | 90.62 | |
| Gemma-3-4B-it with window pooling | 90.96 | |
| Ensemble 1:1: Qwen with window pooling + Gemma | 91.56 | 92.28 |
| Qwen3.5-4B QLoRA (fla kernels), 2 epochs | 91.48 | |
| Ensemble 1:1:1: Qwen3.5 + Gemma + Qwen3 with window pooling | 92.38 | 92.76 |
| **Same, with window pooling for Qwen3.5 too** | **92.54** | **93.16** |
| Qwen3.5-4B trained on train+dev, window pooling (no dev score: trained on dev) | — | |
| Same 1:1:1 ensemble with the train+dev Qwen3.5 | — | **93.18** |
| **All three with window pooling + decoded ASCII payloads (experiment G)** | **93.16** | **94.12** |
| Same + decoded letter puzzles (G2) | 93.22 | 94.08 |

The full log of runs is in `experiments/log.csv`; the plan, results and decisions are in `PLAN.md`.

## Pipeline

1. **Encoders**: `src/train_encoder.py` fine-tunes XLM-R-large and mDeBERTa-v3 (512 tokens, head+tail truncation).
2. **LLM classifier**: `src/train_llm.py` trains a 4-bit QLoRA (r16, all linear layers + score head) sequence classifier
   on Qwen3-4B-Base and Gemma-3-4B-it. `--init_adapter` continues from a saved adapter.
   Gemma-3 is first reduced to its text-only weights with `src/extract_gemma3_text.py`.
3. **Window pooling for long prompts (idea 1)**: `src/window_predict.py` scores overlapping windows covering the whole
   prompt; `src/window_pool.py` compares fixed pooling rules; `src/window_stack.py` learns a combiner (logistic
   regression, 5-fold out-of-fold on dev).
4. **Ensemble**: `src/ensemble.py` takes a weighted average of P(U).
5. **Analysis and figures**: `src/analyze.py`, `src/plot_progress.py`; `src/make_submission.py` builds Codabench zips.

All commands run as `python -I -X utf8 src/<script>.py ...` (Windows, Python 3.12, torch 2.5.1+cu121,
transformers 5.5.1, peft 0.19.1, bitsandbytes 0.49.2) on one RTX 4060 Laptop GPU (8 GB).

## Rules we follow

Each prompt is labelled on its own. No pseudo-labelling or clustering on dev-test/test, no lookup of test prompts in
external datasets, and no rule copying train labels. Model selection uses dev only. All public models used are listed
above and will be listed in the system paper.

## Not in this repository

Competition data (`data/`), the official scorer, model weights (`models/`), predictions (`preds/`) and submission files
(`submissions/`). Place the organisers' `train.csv`, `dev.csv` and `devtest.csv` in `data/raw/` to run the code.
