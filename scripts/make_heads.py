"""Head atlas: measure what every attention head in the trained tiny models does.

For each softmax-attention head we average, over held-out text, how much
attention goes to a few interpretable places, then name the head after the
strongest one:

  previous   the token just before (i-1)             builds bigrams, "what came last"
  self       the token itself (i)                    mostly a no-op / keep my own info
  register   the 4 memory registers                  the "attention sink": park attention when nothing is useful
  induction  the token AFTER an earlier copy of the  copy machinery: "last time I saw x, y came next"
             current token                           (the classic induction head)
  same       earlier copies of the current token     "where have I seen this character before"
  line       the start of the current line           anchors on the prompt's topic ("count:", "The capital")
  broad      none of the above, spread out           mixing context (high entropy)

Writes docs/data/heads.js (window.CENTURION_HEADS) with scores and one
example attention map per head for the site's Head atlas.

    python scripts/make_heads.py
"""
import json
import os
import random
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from centurion.corpus import _lines            # noqa: E402
from centurion.model import SoftmaxAttention   # noqa: E402
from centurion.tokenizer import ByteTokenizer   # noqa: E402
from centurion.webexport import load_web       # noqa: E402

KINDS = ["previous", "self", "register", "induction", "same", "line", "broad"]
EXAMPLE = "Tokyo is in Japan. So the capital of Japan is Tokyo."


def texts(n=48, seed=4242):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        t = " ".join(_lines(rng) for _ in range(3))
        out.append(t[:120])
    return out


def run(model, text, tok):
    ids = torch.tensor([tok.encode(text)])
    with torch.no_grad():
        model(ids, passes=1)
    maps = {}
    for li, b in enumerate(model.blocks):
        a = getattr(b, "attn", None)
        if isinstance(a, SoftmaxAttention):
            maps[li + 1] = a.last_attn[0]           # [H, S_total, S_total] incl. registers
    return ids[0].tolist(), maps


def scores_for(ids, A, R):
    """A: [H, R+S, R+S]. Returns ({kind: [H]} mean attention share, {kind: chance}).

    "chance" is what a head that spreads attention evenly over everything it may
    see would score, so score / chance says how much a head *prefers* a place.
    """
    H, T, _ = A.shape
    S = T - R
    acc = {k: torch.zeros(H) for k in KINDS}
    chance = {k: 0.0 for k in KINDS}
    counts = {k: 0 for k in KINDS}
    line_start = 0

    def add(kind, value, n_keys, visible):
        acc[kind] += value
        chance[kind] += n_keys / visible
        counts[kind] += 1

    for i in range(S):
        row = A[:, R + i]                         # [H, T]
        visible = R + i + 1
        if i > 0 and ids[i - 1] == 10:
            line_start = i
        add("register", row[:, :R].sum(-1), R, visible)
        add("self", row[:, R + i], 1, visible)
        if i > 0:
            add("previous", row[:, R + i - 1], 1, visible)
        same = [j for j in range(i) if ids[j] == ids[i]]
        if same:
            add("same", row[:, [R + j for j in same]].sum(-1), len(same), visible)
            nxt = [j + 1 for j in same if j + 1 < i]
            if nxt:
                add("induction", row[:, [R + j for j in nxt]].sum(-1), len(nxt), visible)
        if i - line_start > 4:
            add("line", row[:, R + line_start: R + line_start + 2].sum(-1), 2, visible)
        p = row[:, R:R + i + 1].clamp_min(1e-12)
        ent = -(p * p.log()).sum(-1) / max(1.0, torch.log(torch.tensor(i + 1.0)).item())
        acc["broad"] += ent; chance["broad"] += 1.0; counts["broad"] += 1
    sc = {k: acc[k] / max(1, counts[k]) for k in KINDS}
    ch = {k: chance[k] / max(1, counts[k]) for k in KINDS}
    return sc, ch


SPECIFIC = ["previous", "induction", "same", "line", "register", "self"]


def name_head(s, lift):
    """Name a head after the place it prefers most, relative to chance.

    Tiny models' heads are mostly mixed, so we need both: at least 4x chance
    AND a real share of attention (15%). Otherwise it is a "broad" mixer.
    """
    best = max(SPECIFIC, key=lambda k: lift[k])
    if lift[best] >= 4 and s[best] >= 0.15:
        return best
    return "broad"


def atlas(name):
    model = load_web(name)
    for b in model.blocks:
        if isinstance(getattr(b, "attn", None), SoftmaxAttention):
            b.attn.keep_attn = True
    tok, R = ByteTokenizer(), model.cfg.n_registers
    tot, n, chn = {}, 0, {}
    for t in texts():
        ids, maps = run(model, t, tok)
        for layer, A in maps.items():
            s, ch = scores_for(ids, A, R)
            if layer not in tot:
                tot[layer] = {k: torch.zeros_like(v) for k, v in s.items()}
                chn = {k: 0.0 for k in KINDS}
            for k in KINDS:
                tot[layer][k] += s[k]
                chn[k] += ch[k] / len(maps)
        n += 1
    ids, maps = run(model, EXAMPLE, tok)
    heads = []
    for layer in sorted(tot):
        kind = next(b.attn.kind for i, b in enumerate(model.blocks) if i + 1 == layer)
        for h in range(model.cfg.n_heads):
            s = {k: round(float(tot[layer][k][h] / n), 3) for k in KINDS}
            lift = {k: round(s[k] / max(1e-6, chn[k] / n), 1) for k in SPECIFIC}
            ex = maps[layer][h, R:, :]           # queries are text tokens; keys include registers
            heads.append(dict(layer=layer, head=h, attn=kind, scores=s, role=name_head(s, lift), lift=lift,
                              example=[[round(float(x), 2) for x in r] for r in ex]))
    roles = {k: sum(1 for h in heads if h["role"] == k) for k in KINDS}
    chance = {k: round(chn[k] / n, 3) for k in SPECIFIC}
    return dict(model=model.cfg.name, heads=heads, roles=roles, registers=R, chance=chance,
                example_tokens=[tok.decode_one(i) for i in ids], n_texts=n)


def main():
    out = {}
    for name in ("centurion-100-tiny", "centurion-x-tiny"):
        a = atlas(name)
        out[a["model"]] = a
        print(a["model"], a["roles"])
    path = os.path.join(ROOT, "docs", "data", "heads.js")
    with open(path, "w") as f:
        f.write("window.CENTURION_HEADS = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print("wrote", path, os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    main()
