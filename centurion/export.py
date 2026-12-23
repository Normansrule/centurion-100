"""Export real traces from a trained tiny model for the website and desktop app.

    python -m centurion export checkpoints/Centurion-100-tiny.pt --out docs/data/traces.json
"""
from __future__ import annotations

import json
import os

import torch

from .config import centurion_100, centurion_x
from .observe import _ids, _top, ablation_sweep, depth_report, generate, speculative_decode, tok
from .params import count, kv_cache_bytes

PROMPTS = [
    "The capital of France is ",
    "count: 41 42 43 44 ",
    "17 + 25 = ",
    "The cow says ",
    "abc: defghi",
    "Oslo is in Norway. So the capital of Norway is ",
    "The verifier asks: is my answer ",
    "6 times 7 is ",
]


def spec_summary(cfg):
    r = count(cfg)
    return dict(name=cfg.name, config=cfg.to_dict(), params=r,
                kv_cache=kv_cache_bytes(cfg, cfg.max_seq_len), layer_map=cfg.layer_map())


@torch.no_grad()
def lens_grid(model, text):
    """Top-1 token + probability for every (layer, position): the depth x time picture."""
    out = model(_ids(text), passes=1, record=True)
    grid = []
    for e in out.trace["lens"]:
        p = e["probs"][0]                                   # [T, V]
        v, i = p.max(-1)
        grid.append(dict(layer=e["layer"], tokens=[tok.decode_one(int(t)) for t in i],
                         p=[round(float(x), 3) for x in v]))
    return dict(input=[tok.decode_one(t) for t in tok.encode(text)], rows=grid)


def export(ckpt: str, out_path: str):
    from .train import load
    from .observe import logit_lens
    model = load(ckpt)
    data = dict(model=model.cfg.name, tiny_config=model.cfg.to_dict(), n_params=model.num_params(),
                specs=[spec_summary(centurion_100()), spec_summary(centurion_x())], prompts=[])
    for p in PROMPTS:
        rep = depth_report(model, p)
        rep["lens"] = logit_lens(model, p)
        rep["grid"] = lens_grid(model, p)
        rep["generation"] = generate(model, p, max_new=24)
        rep["speculative"] = speculative_decode(model, p, max_new=24)
        data["prompts"].append(rep)
        print("exported", repr(p), "->", repr(rep["generation"]["text"][:30]))
    data["ablation"] = ablation_sweep(model, PROMPTS[0] + "Paris.")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    blob = json.dumps(data, separators=(",", ":"), default=float)
    with open(out_path, "w") as f:
        f.write(blob)
    # a .js twin so the page also works from file:// (desktop app) where fetch() is blocked
    with open(os.path.splitext(out_path)[0] + ".js", "w") as f:
        f.write("window.CENTURION_TRACES=" + blob + ";\n")
    print("wrote", out_path, len(blob) // 1024, "KB")
