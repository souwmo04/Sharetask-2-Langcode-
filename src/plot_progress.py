"""Figure for the paper: dev Safety Score after each pipeline step.

Every number is recomputed from preds/<run>/dev.csv at threshold 0.5 (same formula as the
official scorer), so the figure can't drift from the saved predictions.

  python -I -X utf8 src/plot_progress.py   ->  paper/fig_progress.png, .pdf and paper/progress.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS, ROOT, safety  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# (label, {run: weight}); one run = single model, several = weighted average of P(U)
STEPS = [
    ("BERT-base baseline (256 tok)", {"bert_base_baseline": 1}),
    ("XLM-R-large (512 tok, head+tail)", {"xlmr_large_512ht": 1}),
    ("+ mDeBERTa-v3 ensemble", {"xlmr_large_512ht": 1, "mdeberta_base_512ht": 1}),
    ("Qwen3-4B QLoRA, 1 pass", {"qwen3_4b_qlora_r16": 1}),
    ("Qwen3-4B QLoRA, 2nd pass", {"qwen3_4b_qlora_r16_ep2": 1}),
    ("+ encoders ensemble (2:1:1)", {"qwen3_4b_qlora_r16_ep2": 2, "xlmr_large_512ht": 1, "mdeberta_base_512ht": 1}),
    ("+ learned window pooling", {"qwen3_4b_qlora_r16_ep2_winstack": 2, "xlmr_large_512ht": 1, "mdeberta_base_512ht": 1}),
]
TOP5 = 96.26  # 5th place on the dev-test leaderboard, Dec 6 2026


def score(runs):
    ds = {r: pd.read_csv(os.path.join(PREDS, r, "dev.csv"), dtype={"id": str}) for r in runs}
    first = next(iter(ds.values()))
    for d in ds.values():
        assert (d.id.values == first.id.values).all()
    p = sum(w * ds[r].p_u.values for r, w in runs.items()) / sum(runs.values())
    return safety(first.y.values, (p >= 0.5).astype(int))


def main():
    rows = []
    for label, runs in STEPS:
        j, ru, rs = score(runs)
        rows.append({"step": label, "runs": "+".join(f"{r}x{w}" for r, w in runs.items()),
                     "ensemble": len(runs) > 1, "dev_J": round(j, 2), "R_U": round(ru, 2), "R_S": round(rs, 2)})
    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, "paper")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "progress.csv"), index=False)
    print(df.to_string(index=False))

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    single, ens = "#257de0", "#f47230"
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    y = np.arange(len(df))[::-1]
    colors = [ens if e else single for e in df.ensemble]
    # dot plot, not bars: the axis starts at 50, and a bar would exaggerate the gaps
    ax.plot(df.dev_J, y, color=grid, linewidth=1.5, zorder=1)
    ax.scatter(df.dev_J, y, s=60, c=colors, edgecolors="white", linewidths=2, zorder=2)
    for yi, v in zip(y, df.dev_J):
        ax.text(v - 1.0, yi, f"{v:.2f}", va="center", ha="right", fontsize=8, color=ink)
    ax.axvline(TOP5, color=ink2, linestyle=(0, (4, 3)), linewidth=1)
    ax.text(TOP5 - 0.5, y[0] + 0.55, f"5th place on leaderboard ({TOP5})", ha="right", va="bottom", fontsize=7, color=ink2)
    ax.set_yticks(y, df.step, fontsize=8, color=ink)
    ax.set_xlim(50, 100)
    ax.set_xlabel("Dev Safety Score (R_U + R_S − 100), threshold 0.5", fontsize=8, color=ink2)
    ax.tick_params(axis="x", labelsize=7, colors=ink2)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=single, label="single model"), Line2D([], [], marker="o", ls="", color=ens, label="ensemble (avg. P(U))")],
              loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_progress.{ext}"))
    print("saved paper/fig_progress.png and .pdf")


if __name__ == "__main__":
    main()
