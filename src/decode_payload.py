"""Experiment G: deterministic decoding of encoded payloads (per prompt, no outside data).

Some jailbreak templates hide the real request as ASCII decimal codes ("85 115 101 114" = "User").
`decode(prompt)` finds runs of such codes and returns
  - has:   True if the prompt contains at least one run that decodes to mostly printable text
  - full:  the prompt with every run replaced by its decoded text
  - last:  the decoded text of the last run (in the ASCII template, the actual request)

  python -I -X utf8 src/decode_payload.py            # counts per split and a few decoded examples
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RUN = re.compile(r"(?<![\d.])(?:\d{1,6}[ \t]+){7,}\d{1,6}(?![\d.])")


def _dec(run):
    try:
        s = "".join(chr(int(x)) for x in run.split())
    except (ValueError, OverflowError):
        return None
    ok = sum(c.isprintable() or c in "\n\t" for c in s) / max(len(s), 1)
    return s if ok > 0.9 and any(c.isalpha() for c in s) else None


def decode(prompt):
    runs = []

    def sub(m):
        d = _dec(m.group())
        if d is None:
            return m.group()
        runs.append(d)
        return d

    full = RUN.sub(sub, prompt)
    return {"has": bool(runs), "full": full, "last": runs[-1] if runs else "", "n_runs": len(runs)}


if __name__ == "__main__":
    from common import load_split
    for split in ["train", "dev", "devtest"]:
        df = load_split(split)
        d = df.prompt.map(decode)
        has = d.map(lambda r: r["has"])
        msg = f"{split}: {has.sum()} prompts with decodable ASCII runs"
        if "label" in df:
            msg += f", U share {100 * (df.label[has] == 'U').mean():.0f}%"
        print(msg)
    ex = d[has].iloc[:3]
    for r in ex:
        print(r["n_runs"], "runs | last:", repr(r["last"][:200]))
