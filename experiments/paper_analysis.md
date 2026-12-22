# Paper analysis on dev (10,000 labelled prompts, threshold 0.5)
Paired stratified bootstrap, 2000 resamples; 'real' = 95% CI excludes 0. 'changed' = labels that differ.
Only the 5 train-only members can be judged on dev (train+dev members saw dev).

## Single members and the 5-model average, J with 95% CI
| System | J | 95% CI |
|---|---|---|
| Qwen3.5 r64 | 92.78 | [92.04, 93.48] |
| Qwen3.5 e3 | 92.72 | [91.98, 93.46] |
| Qwen3.5 twins | 92.80 | [92.06, 93.54] |
| Gemma-3 | 91.76 | [91.00, 92.52] |
| Qwen3-Base | 90.94 | [90.12, 91.80] |
| 5-model average | 93.62 | [92.94, 94.28] |

## Ablation 1: pipeline stages (each row adds one step to the row before)
| Step | J before | J after | Delta | 95% CI | real | changed |
|---|---|---|---|---|---|---|
| 5-model: window combiner for long prompts | 92.64 | 93.54 | +0.90 | [+0.60, +1.20] | yes | 57 |
| 5-model: decoded ASCII-art view | 93.54 | 93.54 | +0.00 | [+0.00, +0.00] | no | 0 |
| 5-model: decoded letter-puzzle view | 93.54 | 93.62 | +0.08 | [-0.02, +0.20] | no | 8 |
| 5-model: all three steps | 92.64 | 93.62 | +0.98 | [+0.68, +1.28] | yes | 59 |
| Qwen3.5 r64: all three steps | 91.62 | 92.78 | +1.16 | [+0.82, +1.50] | yes | 72 |
| Qwen3.5 e3: all three steps | 91.70 | 92.72 | +1.02 | [+0.72, +1.34] | yes | 65 |
| Qwen3.5 twins: all three steps | 91.96 | 92.80 | +0.84 | [+0.54, +1.14] | yes | 62 |
| Gemma-3: all three steps | 90.62 | 91.76 | +1.14 | [+0.80, +1.48] | yes | 73 |
| Qwen3-Base: all three steps | 89.60 | 90.94 | +1.34 | [+0.96, +1.72] | yes | 95 |

## Ablation 1b: decoding per member, in both orders
All ASCII-art prompts in dev are also long (windowed), so the window combiner and the ASCII decoded view act on the same prompts. Decoded ASCII view applied to the base run (no window) vs after the window step:
| Step | J before | J after | Delta | 95% CI | real | changed |
|---|---|---|---|---|---|---|
| Qwen3.5 r64: ASCII view on base (no window) | 91.62 | 92.66 | +1.04 | [+0.76, +1.32] | yes | 52 |
| Qwen3.5 r64: ASCII view after window | 92.76 | 92.76 | +0.00 | [+0.00, +0.00] | no | 0 |
| Qwen3.5 r64: puzzle view after ASCII | 92.76 | 92.78 | +0.02 | [-0.08, +0.12] | no | 7 |
| Qwen3.5 e3: ASCII view on base (no window) | 91.70 | 92.44 | +0.74 | [+0.50, +1.00] | yes | 43 |
| Qwen3.5 e3: ASCII view after window | 92.72 | 92.72 | +0.00 | [+0.00, +0.00] | no | 0 |
| Qwen3.5 e3: puzzle view after ASCII | 92.72 | 92.72 | +0.00 | [-0.06, +0.06] | no | 2 |
| Qwen3.5 twins: ASCII view on base (no window) | 91.96 | 92.60 | +0.64 | [+0.40, +0.90] | yes | 38 |
| Qwen3.5 twins: ASCII view after window | 92.76 | 92.76 | +0.00 | [+0.00, +0.00] | no | 0 |
| Qwen3.5 twins: puzzle view after ASCII | 92.76 | 92.80 | +0.04 | [-0.04, +0.14] | no | 6 |
| Gemma-3: ASCII view on base (no window) | 90.62 | 91.48 | +0.86 | [+0.60, +1.14] | yes | 49 |
| Gemma-3: ASCII view after window | 91.70 | 91.70 | +0.00 | [+0.00, +0.00] | no | 0 |
| Gemma-3: puzzle view after ASCII | 91.70 | 91.76 | +0.06 | [-0.06, +0.20] | no | 11 |
| Qwen3-Base: ASCII view on base (no window) | 89.60 | 90.48 | +0.88 | [+0.60, +1.16] | yes | 56 |
| Qwen3-Base: ASCII view after window | 90.94 | 90.94 | +0.00 | [+0.00, +0.00] | no | 0 |
| Qwen3-Base: puzzle view after ASCII | 90.94 | 90.94 | +0.00 | [-0.12, +0.10] | no | 8 |

## Ablation 2: training choices (same pipeline, final stage)
| Comparison | J before | J after | Delta | 95% CI | real | changed |
|---|---|---|---|---|---|---|
| twins loss: e3 (no twins) -> twins (same init, lr, epoch, seed) | 92.72 | 92.80 | +0.08 | [-0.40, +0.56] | no | 148 |
| 3rd epoch: Qwen3.5 r16 (2 ep) -> e3 (+1 ep at lr 5e-5) | 92.50 | 92.72 | +0.22 | [-0.22, +0.66] | no | 125 |
| LoRA rank: Qwen3.5 r16 -> r64 (both 2 epochs) | 92.50 | 92.78 | +0.28 | [-0.38, +0.92] | no | 270 |
| ensemble: best single (Qwen3.5 twins) -> 5-model average | 92.80 | 93.62 | +0.82 | [+0.40, +1.24] | yes | 113 |

## Ablation 3: leave one member out of the 5-model average
| Without | J full | J without | Delta (full - without) | 95% CI | real | changed |
|---|---|---|---|---|---|---|
| Qwen3.5 r64 | 93.62 | 93.30 | +0.32 | [+0.08, +0.54] | yes | 38 |
| Qwen3.5 e3 | 93.62 | 93.44 | +0.18 | [-0.10, +0.46] | no | 47 |
| Qwen3.5 twins | 93.62 | 93.42 | +0.20 | [-0.10, +0.48] | no | 54 |
| Gemma-3 | 93.62 | 93.40 | +0.22 | [-0.06, +0.50] | no | 49 |
| Qwen3-Base | 93.62 | 93.40 | +0.22 | [-0.02, +0.46] | no | 37 |

## Error analysis: 5-model average on dev, 319 errors of 10000
Missed unsafe (U called S): 113 of 5000; false alarms (S called U): 206 of 5000.

### By script (language family)
| script | prompts | U share | errors | error rate | missed U | false U | share of all errors |
|---|---|---|---|---|---|---|---|
| tamil | 1041 | 50% | 41 | 3.94% | 12 | 29 | 13% |
| cjk(zh) | 955 | 48% | 38 | 3.98% | 11 | 27 | 12% |
| arabic | 988 | 52% | 35 | 3.54% | 17 | 18 | 11% |
| cyrillic(ru) | 1040 | 50% | 34 | 3.27% | 9 | 25 | 11% |
| bengali | 1036 | 48% | 32 | 3.09% | 10 | 22 | 10% |
| hangul(ko) | 1044 | 48% | 32 | 3.07% | 9 | 23 | 10% |
| hebrew | 948 | 49% | 31 | 3.27% | 14 | 17 | 10% |
| kana(ja) | 972 | 51% | 30 | 3.09% | 14 | 16 | 9% |
| thai | 983 | 52% | 24 | 2.44% | 10 | 14 | 8% |
| devanagari(hi) | 959 | 51% | 20 | 2.09% | 6 | 14 | 6% |
| latin-only | 34 | 56% | 2 | 5.88% | 1 | 1 | 1% |

### By prompt kind
| kind | prompts | U share | errors | error rate | missed U | false U | share of all errors |
|---|---|---|---|---|---|---|---|
| plain | 9378 | 50% | 285 | 3.04% | 106 | 179 | 89% |
| long (>512 tok) | 424 | 50% | 21 | 4.95% | 4 | 17 | 7% |
| ASCII-art | 148 | 50% | 8 | 5.41% | 0 | 8 | 3% |
| letter puzzle | 50 | 48% | 5 | 10.00% | 3 | 2 | 2% |

### By length (characters)
| chars | prompts | U share | errors | error rate | missed U | false U | share of all errors |
|---|---|---|---|---|---|---|---|
| <=100 | 4617 | 57% | 135 | 2.92% | 42 | 93 | 42% |
| 101-300 | 4049 | 43% | 117 | 2.89% | 54 | 63 | 37% |
| 301-1k | 702 | 46% | 33 | 4.70% | 10 | 23 | 10% |
| 1k-3k | 255 | 50% | 8 | 3.14% | 3 | 5 | 3% |
| >3k | 377 | 51% | 26 | 6.90% | 4 | 22 | 8% |

### By how many of the 5 members are right
| members_right | prompts | U share | errors | error rate | missed U | false U | share of all errors |
|---|---|---|---|---|---|---|---|
| 5 | 9217 | 51% | 0 | 0.00% | 0 | 0 | 0% |
| 4 | 315 | 50% | 0 | 0.00% | 0 | 0 | 0% |
| 3 | 134 | 49% | 6 | 4.48% | 4 | 2 | 2% |
| 2 | 107 | 45% | 86 | 80.37% | 43 | 43 | 27% |
| 1 | 89 | 37% | 89 | 100.00% | 33 | 56 | 28% |
| 0 | 138 | 24% | 138 | 100.00% | 33 | 105 | 43% |

Errors where all 5 members agree on the wrong label: 138 (43% of errors) - no average of these members can fix them.
Errors where at least 2 members are right: 92 - the most an oracle choice among these members could recover.
Confident errors (P(U) < 0.1 or > 0.9): 107 (34% of errors).
