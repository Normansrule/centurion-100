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


def load_corpus(n_lines: int = 40_000, seed: int = 1234) -> str:
    rng = random.Random(seed)
    return "\n".join(_lines(rng) for _ in range(n_lines)) + "\n"
