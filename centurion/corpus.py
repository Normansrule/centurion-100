"""A small built-in training corpus, generated offline.

It mixes *easy* patterns (counting, the alphabet, repeated phrases) with
*harder* ones (two-digit addition, facts that need context), so the
trained tiny model shows the interesting behaviour: easy tokens exit at an
early tap, hard tokens use the full depth or a second loop pass.
"""
import random

FACTS = [
    ("Paris", "France"), ("Rome", "Italy"), ("Tokyo", "Japan"), ("Cairo", "Egypt"),
    ("Lima", "Peru"), ("Oslo", "Norway"), ("Madrid", "Spain"), ("Berlin", "Germany"),
    ("Ottawa", "Canada"), ("Delhi", "India"), ("Nairobi", "Kenya"), ("Hanoi", "Vietnam"),
]
COLORS = [("sky", "blue"), ("grass", "green"), ("snow", "white"), ("coal", "black"),
          ("blood", "red"), ("sun", "yellow"), ("plum", "purple"), ("pumpkin", "orange")]
ANIMALS = [("cat", "meow"), ("dog", "woof"), ("cow", "moo"), ("duck", "quack"),
           ("sheep", "baa"), ("owl", "hoot"), ("lion", "roar"), ("frog", "ribbit")]

ABOUT = """Centurion is a transformer with one hundred layers. It reads in four stages:
perception, composition, reasoning and expression. Taps let us read its guess in the middle.
A correction layer receives the draft and learns how to fix it. The loop block can think twice.
The verifier asks: is my answer likely wrong? Experts are small networks; a router picks eight.
Attention looks back at earlier tokens. Sliding attention sees nearby text; global attention sees everything.
Memory registers are a scratchpad that every token can read.
"""


def _lines(rng: random.Random):
    k = rng.randrange(9)
    if k == 0:
        s = rng.randrange(0, 80)
        return "count: " + " ".join(str(i) for i in range(s, s + rng.randrange(5, 12))) + "."
    if k == 1:
        a = rng.randrange(0, 50); b = rng.randrange(0, 50)
        return f"{a} + {b} = {a + b}."
    if k == 2:
        c, n = rng.choice(FACTS)
        return f"The capital of {n} is {c}."
    if k == 3:
        t, col = rng.choice(COLORS)
        return f"The {t} is {col}."
    if k == 4:
        an, snd = rng.choice(ANIMALS)
        return f"The {an} says {snd}."
    if k == 5:
        s = rng.randrange(0, 20)
        return "abc: " + "abcdefghijklmnopqrstuvwxyz"[s:s + rng.randrange(6, 12)]
    if k == 6:
        c, n = rng.choice(FACTS)
        return f"{c} is in {n}. So the capital of {n} is {c}."
    if k == 7:
        a = rng.randrange(1, 10); b = rng.randrange(1, 10)
        return f"{a} times {b} is {a * b}."
    return rng.choice(ABOUT.strip().split("\n"))


# ---------------------------------------------------------------- arithmetic lessons
# The base corpus has ~4,400 sums among 40,000 lines: too few to learn adding, so the
# tiny models guess the tens digit and miss the units digit (about 15% right, near chance).
# These formats are used by `python -m centurion train --resume ... --arith <fmt>`.
ARITH_FORMATS = ("plain", "reversed", "work")


_HELD = set(random.Random(2027).sample([(a, b) for a in range(50) for b in range(50)], 250))


def held_out(a: int, b: int) -> bool:
    """250 random pairs (one in ten) never appear in arithmetic training, so the exam tests adding, not memory.

    A first version used (7a + 3b) % 10 == 0, which is true exactly when a and b end in the
    same digit. That hid every single-digit fact like 5 + 5 from training, and no format could
    recover it: a lesson in itself (see GUIDE.md, section 16). A random sample keeps every
    units-digit pair in training.
    """
    return (a, b) in _HELD


def sum_prompt(a: int, b: int, fmt: str) -> str:
    """What you type to ask the model for a + b in a given format."""
    return {"plain": f"{a} + {b} = ", "reversed": f"rev: {a} + {b} = ",
            "work": f"work: {a:02d} + {b:02d}: "}[fmt]


def sum_answer(a: int, b: int, fmt: str) -> str:
    """The text a perfect model writes after sum_prompt."""
    s = a + b
    if fmt == "plain":
        return f"{s}."
    if fmt == "reversed":                 # units digit first, as in column addition
        return f"{str(s)[::-1]}."
    # "work": show the column addition. Units, carry, tens, then the answer.
    u = a % 10 + b % 10
    t = a // 10 + b // 10 + u // 10
    return f"{a % 10}+{b % 10}={u % 10} c{u // 10}, {a // 10}+{b // 10}+{u // 10}={t} = {s}."


def sum_line(rng: random.Random, fmt: str) -> str:
    while True:
        a, b = rng.randrange(0, 50), rng.randrange(0, 50)
        if not held_out(a, b):
            return sum_prompt(a, b, fmt) + sum_answer(a, b, fmt)


def load_corpus(n_lines: int = 40_000, seed: int = 1234, arith: str = None, arith_frac: float = 0.5) -> str:
    rng = random.Random(seed)
    if arith is None:
        return "\n".join(_lines(rng) for _ in range(n_lines)) + "\n"
    assert arith in ARITH_FORMATS, arith
    return "\n".join(sum_line(rng, arith) if rng.random() < arith_frac else _lines(rng)
                     for _ in range(n_lines)) + "\n"
