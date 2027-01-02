"""The arithmetic lesson: can a 10M-parameter model learn to add, and does the format matter?

Evaluates the base Centurion-100 tiny and three fine-tuned versions, one for each
format in centurion/corpus.py (plain, reversed, work), on the 250 sums that were
held out of arithmetic training (held_out(a, b)), so a right answer means the
model added rather than remembered. Also checks the old skills survived.

    python -m centurion train --resume checkpoints/Centurion-100-tiny.pt --arith work --steps 800 --tag arith-work
    python scripts/make_arith.py          # -> docs/data/arith.js

Generation is exactly what the Live lab does (early exit and verifier on).
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from centurion.corpus import FACTS, held_out, sum_answer, sum_prompt  # noqa: E402
from centurion.observe import generate  # noqa: E402
from centurion.train import load  # noqa: E402

CK = os.path.join(ROOT, "checkpoints")
VARIANTS = [
    ("base", "Centurion-100-tiny.pt", "plain", "Before the lesson"),
    ("plain", "Centurion-100-tiny-arith-plain.pt", "plain", "More practice"),
    ("reversed", "Centurion-100-tiny-arith-reversed.pt", "reversed", "Answer backwards"),
    ("work", "Centurion-100-tiny-arith-work.pt", "work", "Show your work"),
]
HELD = [(a, b) for a in range(50) for b in range(50) if held_out(a, b)]
EXAMPLES = [(38, 47), (12, 7), (29, 16), (45, 45)]


def final_number(text: str, fmt: str):
    """The model's answer as an int (None if it wrote no number)."""
    t = text.split(".")[0]
    if fmt == "work":
        t = t.split("=")[-1]
    t = t.strip()
    if fmt == "reversed":
        t = t[::-1]
    return int(t) if t.isdigit() else None


def ask(model, a, b, fmt):
    want = sum_answer(a, b, fmt)
    r = generate(model, sum_prompt(a, b, fmt), len(want))
    return r, final_number(r["text"], fmt)


def exam(model, fmt):
    right = carry = carry_n = units = units_n = first = 0
    wrong_examples = []
    for a, b in HELD:
        r, got = ask(model, a, b, fmt)
        s = a + b
        ok = got == s
        right += ok
        if a % 10 + b % 10 >= 10:
            carry += ok; carry_n += 1
        if got is not None:
            units += got % 10 == s % 10
            first += str(got)[0] == str(s)[0]
        units_n += 1
        if not ok and len(wrong_examples) < 6:
            wrong_examples.append(dict(q=f"{a} + {b}", got=got, want=s))
    rng = random.Random(5)              # stretch: numbers it was never taught at all (50-99)
    beyond = sum(ask(model, a, b, fmt)[1] == a + b for a, b in
                 [(rng.randrange(50, 100), rng.randrange(0, 100)) for _ in range(40)]) / 40
    caps = sum(generate(model, f"The capital of {n} is ", len(c))["text"].startswith(c) for c, n in FACTS) / len(FACTS)
    cnt = sum(generate(model, f"count: {s} {s + 1} ", len(str(s + 2)))["text"].startswith(str(s + 2))
              for s in range(10, 70, 6)) / 10
    n = len(HELD)
    return dict(acc=round(right / n, 3), carry=round(carry / carry_n, 3), no_carry=round((right - carry) / (n - carry_n), 3),
                units=round(units / units_n, 3), beyond=round(beyond, 3), first=round(first / units_n, 3), capitals=round(caps, 3), counting=round(cnt, 3), wrong=wrong_examples, n=n)


def main():
    torch.set_grad_enabled(False)
    out = dict(held_out=len(HELD), variants=[])
    for key, ck, fmt, title in VARIANTS:
        path = os.path.join(CK, ck)
        if not os.path.exists(path):
            print("missing", path); continue
        m = load(path)
        e = exam(m, fmt)
        ex = []
        for a, b in EXAMPLES:
            r, got = ask(m, a, b, fmt)
            ex.append(dict(prompt=r["prompt"], text=r["text"], right=got == a + b,
                           sources=[s["source"] for s in r["steps"]], risk=[s["verifier_risk"] for s in r["steps"]]))
        out["variants"].append(dict(key=key, title=title, fmt=fmt, prompt=sum_prompt(38, 47, fmt),
                                    answer=sum_answer(38, 47, fmt), **e, examples=ex))
        print(f"{key:9s} held-out {e['acc']:.1%}  carry {e['carry']:.1%}  no-carry {e['no_carry']:.1%}  units {e['units']:.1%}"
              f"  capitals {e['capitals']:.0%}  counting {e['counting']:.0%}")
    path = os.path.join(ROOT, "docs", "data", "arith.js")
    with open(path, "w") as f:
        f.write("window.CENTURION_ARITH = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
