"""Experiment A, step 1: a romanised view of every prompt (uroman, rule-based, no model).

  python -I -X utf8 src/romanize.py --splits train dev devtest

Writes data/processed/<split>_rom.csv with columns id, prompt_rom. Latin text passes through unchanged, so mixed
prompts keep their English words. Each prompt is converted on its own; nothing is shared between prompts.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, load_split  # noqa: E402

import pandas as pd  # noqa: E402

_U = None


def _rom(text):
    global _U
    if _U is None:
        import uroman
        _U = uroman.Uroman()
    return _U.romanize_string(str(text))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--splits", nargs="+", default=["train", "dev", "devtest"])
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = a.parse_args()
    out_dir = os.path.join(ROOT, "data", "processed")
    os.makedirs(out_dir, exist_ok=True)
    with Pool(args.workers) as pool:
        for split in args.splits:
            df = load_split(split)
            t0 = time.time()
            rom = pool.map(_rom, list(df.prompt), chunksize=64)
            out = pd.DataFrame({"id": df.id.values, "prompt_rom": rom})
            path = os.path.join(out_dir, f"{split}_rom.csv")
            out.to_csv(path, index=False)
            changed = (out.prompt_rom.values != df.prompt.astype(str).values).mean()
            print(f"{split}: {len(out)} prompts in {time.time() - t0:.0f}s, {changed:.1%} changed -> {path}", flush=True)


if __name__ == "__main__":
    main()
