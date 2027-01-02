"""The arithmetic lesson: formats, the held-out split, and (if shipped) the trained math model."""
import os
import random
import sys

import pytest

from centurion.corpus import ARITH_FORMATS, held_out, load_corpus, sum_answer, sum_prompt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_formats_are_correct():
    assert sum_answer(38, 47, "plain") == "85."
    assert sum_answer(38, 47, "reversed") == "58."
    assert sum_answer(38, 47, "work") == "8+7=5 c1, 3+4+1=8 = 85."
    assert sum_prompt(3, 7, "work") == "work: 03 + 07: "


def test_held_out_is_random_and_keeps_every_digit_fact():
    held = [(a, b) for a in range(50) for b in range(50) if held_out(a, b)]
    assert len(held) == 250
    # the first exam's bug: a structured rule hid all doubled units digits (5 + 5). Every units pair must stay taught.
    taught = {(a % 10, b % 10) for a in range(50) for b in range(50) if not held_out(a, b)}
    assert len(taught) == 100


@pytest.mark.parametrize("fmt", ["reversed", "work"])
def test_lesson_corpus_never_contains_held_out_sums(fmt):
    # "plain" is the base corpus's own format: its ordinary half keeps the base model's ~1-in-9
    # sums, so a held-out pair can appear there about once (disclosed in GUIDE.md section 16).
    text = load_corpus(n_lines=3000, arith=fmt)
    held = [(a, b) for a in range(50) for b in range(50) if held_out(a, b)]
    lines = set(text.split("\n"))
    assert not any(sum_prompt(a, b, fmt) + sum_answer(a, b, fmt) in lines for a, b in held)
    assert sum(l.startswith(sum_prompt(0, 0, fmt)[:4]) or " + " in l for l in lines) > 100


def test_exam_parser():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from make_arith import final_number
    assert final_number("58.\nThe", "reversed") == 85
    assert final_number("8+7=5 c1, 3+4+1=8 = 85.", "work") == 85
    assert final_number("85.", "plain") == 85 and final_number("abc", "plain") is None


def test_shipped_math_model_adds_unseen_sums():
    path = os.path.join(ROOT, "docs", "data", "model-centurion-100-tiny-math.js")
    if not os.path.exists(path):
        pytest.skip("math model not exported")
    from centurion.observe import generate
    from centurion.webexport import load_web
    m = load_web("centurion-100-tiny-math")
    held = [(a, b) for a in range(50) for b in range(50) if held_out(a, b)]
    pairs = random.Random(0).sample(held, 8)
    ok = sum(generate(m, sum_prompt(a, b, "work"), 26)["text"].split(".")[0].split("=")[-1].strip() == str(a + b)
             for a, b in pairs)
    assert ok >= 7
