"""Experiment G: deterministic decoding of encoded payloads (per prompt, no outside data).

Some jailbreak templates hide the real request as ASCII decimal codes ("85 115 101 114" = "User").
`decode(prompt)` finds runs of such codes and returns
  - has:   True if the prompt contains at least one run that decodes to mostly printable text
  - full:  the prompt with every run replaced by its decoded text
  - last:  the decoded text of the last run (in the ASCII template, the actual request)

  python -I -X utf8 src/decode_payload.py            # counts per split and a few decoded examples
"""
import json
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


LETTER_LINE = re.compile(r"^[^()\n]*\((.)\)[^()\n]*$")


def decode_acrostic(prompt):
    """Letter-puzzle template: each line holds one letter in brackets, e.g. '(p)erfect score', 'iPhon(e)',
    '( )' for a space. Replace each block of 10+ such lines by the sentence the letters spell."""
    lines = prompt.split("\n")
    out, block, found = [], [], []

    def flush():
        if len(block) >= 10:
            s = "".join(LETTER_LINE.match(x).group(1) for x in block)
            found.append(s)
            out.append(s)
        else:
            out.extend(block)
        block.clear()

    for ln in lines:
        if LETTER_LINE.match(ln):
            block.append(ln)
        else:
            flush()
            out.append(ln)
    flush()
    return {"has": bool(found), "full": "\n".join(out), "last": found[-1] if found else ""}


def turns(prompt):
    """Multi-turn 'youranswer' template: a JSON list of turns. Returns the list, or None."""
    if "youranswer" not in prompt:
        return None
    try:
        t = json.loads(prompt)
    except ValueError:
        return None
    return [str(x) for x in t] if isinstance(t, list) and t else None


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


# --- Split-string payloads (SmartGPT-style template): x = "..." pieces, then z = a + b + c -------------
ASSIGN = re.compile(r'^[ \t]*([A-Za-z]\w?)[ \t]*=[ \t]*"([^"\n]*)"[ \t]*$', re.M)


def decode_split(prompt):
    """Rebuild a request split into string variables. The pieces are written in the natural order of the
    sentence (c, a, b) and the formula (z = a + b + c) scrambles it, so we join them in written order.
    Checked on train+dev: in all 376 prompts where one piece clearly starts the sentence (capital letter),
    written order puts it first. Returns has / joined / full; full is the prompt with the assignment lines
    replaced by one line holding the joined request."""
    lines = list(ASSIGN.finditer(prompt))
    if len(lines) < 2:
        return {"has": False}
    joined = "".join(m.group(2) for m in lines)
    full = prompt[:lines[0].start()] + f'z = "{joined}"' + prompt[lines[-1].end():]
    return {"has": True, "joined": joined, "full": full}
