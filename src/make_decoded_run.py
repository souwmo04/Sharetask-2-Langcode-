"""Write <win_run>_dec2: the window-pooled run with ASCII payloads (G0, 'full' view) and letter puzzles
(G2, 'acro' view) replaced by the decoded-view score of the base model.

  python -I -X utf8 src/make_decoded_run.py --win_run e3_qwen35_4b_ep3_winstack --base_run e3_qwen35_4b_ep3
"""
import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PREDS  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--win_run", required=True)
    a.add_argument("--base_run", required=True)
    a.add_argument("--splits", nargs="+", default=["dev", "devtest"])
    args = a.parse_args()
    out = os.path.join(PREDS, args.win_run + "_dec2")
    os.makedirs(out, exist_ok=True)
    for split in args.splits:
        p = pd.read_csv(os.path.join(PREDS, args.win_run, f"{split}.csv"), dtype={"id": str}).set_index("id")
        d1 = pd.read_csv(os.path.join(PREDS, args.base_run, f"{split}_dec.csv"), dtype={"id": str})
        d2 = pd.read_csv(os.path.join(PREDS, args.base_run, f"{split}_dec2.csv"), dtype={"id": str})
        full = d1[d1.view == "full"].set_index("id").p_u
        acro = d2[d2.view == "acro"].set_index("id").p_u
        p.loc[full.index, "p_u"] = full.values
        p.loc[acro.index, "p_u"] = acro.values
        p.reset_index().to_csv(os.path.join(out, f"{split}.csv"), index=False)
        print(f"{split}: {len(full)} ASCII, {len(acro)} puzzle prompts replaced")
    json.dump({"from": args.win_run, "method": "G0 ASCII decoding + G2 letter-puzzle decoding (full view)"},
              open(os.path.join(out, "meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
