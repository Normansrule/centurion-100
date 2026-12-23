"""Showcase functions: the things that make Centurion worth opening up.

Each function takes a model and some text and returns plain Python data
(lists/dicts), so the CLI can print it, the exporter can save it as JSON,
and the website / desktop app can animate it.
"""
from __future__ import annotations

import time
from typing import List

import torch
import torch.nn.functional as F

from .model import CenturionModel
from .tokenizer import ByteTokenizer

tok = ByteTokenizer()


def _ids(text: str, device="cpu"):
    return torch.tensor([tok.encode(text)], device=device)


def _top(probs: torch.Tensor, k: int = 5):
    p, i = probs.topk(k)
    return [dict(token=tok.decode_one(int(t)), p=round(float(q), 4)) for q, t in zip(p, i)]


# ----------------------------------------------------------------------
@torch.no_grad()
def logit_lens(model: CenturionModel, text: str, position: int = -1, k: int = 5) -> List[dict]:
    """Decode the residual stream after *every* layer: watch the guess form."""
    model.eval()
    out = model(_ids(text), record=True)
    rows = []
    for e in out.trace["lens"]:
        p = e["probs"][0, position]
        rows.append(dict(layer=e["layer"], pass_no=e["pass_no"], top=_top(p, k),
                         entropy=round(float(-(p * p.clamp_min(1e-12).log()).sum()), 3)))
    return rows


@torch.no_grad()
def depth_report(model: CenturionModel, text: str) -> dict:
    """Everything at once for one prompt: taps, gates, verifier, loop, experts, attention."""
    model.eval()
    cfg = model.cfg
    out = model(_ids(text), record=True)
    final = out.logits[0, -1].softmax(-1)
    taps = []
    for k, (tl, c) in enumerate(zip(out.tap_logits, out.tap_conf)):
        p = tl[0, -1].softmax(-1)
        taps.append(dict(tap=k + 1, layer=cfg.tap_layers[k], confidence=round(float(c[0, -1]), 4),
                         top=_top(p), agrees_with_final=int(p.argmax()) == int(final.argmax())))
    experts = {}
    for key, counts in out.trace["experts"].items():
        experts[key] = counts
    return dict(
        prompt=text,
        final=_top(final),
        taps=taps,
        correction_gates={str(k): round(v, 4) for k, v in out.gates.items()},
        verifier_risk=round(float(out.verifier_risk[0, -1]), 4),
        loop_passes=out.loop_passes,
        halt_probs=[round(float(p[0, -1]), 4) for p in out.halt_probs],
        attention_entropy=out.trace["attn_entropy"],
        experts=experts,
        extra={k: v for k, v in out.trace["extra"].items() if v},
    )


@torch.no_grad()
def expert_usage(model: CenturionModel, text: str) -> dict:
    """Which experts each MoE layer picked, over every token of the text."""
    return depth_report(model, text)["experts"]


@torch.no_grad()
def ablation_sweep(model: CenturionModel, text: str) -> List[dict]:
    """Skip one layer at a time and measure how much the loss gets worse."""
    model.eval()
    ids = _ids(text)
    x, y = ids[:, :-1], ids[:, 1:]
    base = F.cross_entropy(model(x, passes=1).logits[0], y[0]).item()
    rows = []
    for l in range(1, model.cfg.n_layers + 1):
        loss = F.cross_entropy(model(x, passes=1, ablate=l).logits[0], y[0]).item()
        rows.append(dict(layer=l, delta_loss=round(loss - base, 4)))
    return rows


def _sample(logits, temperature, top_p, gen):
    if temperature <= 0:
        return int(logits.argmax())
    p = (logits / temperature).softmax(-1)
    sp, si = p.sort(descending=True)
    keep = sp.cumsum(-1) - sp < top_p
    sp = sp * keep
    return int(si[torch.multinomial(sp / sp.sum(), 1, generator=gen)])


@torch.no_grad()
def generate(model: CenturionModel, prompt: str, max_new: int = 60, temperature: float = 0.0,
             top_p: float = 0.95, early_exit: bool = True, adaptive: bool = True, seed: int = 0) -> dict:
    """Generate text, logging for every new token *where* the answer came from.

    early_exit: stop at a tap when its confidence beats the threshold.
    adaptive:   let the halting head (and the verifier) choose loop passes.
    """
    model.eval()
    cfg = model.cfg
    gen = torch.Generator().manual_seed(seed)
    ids = tok.encode(prompt)
    steps = []
    layers_used = 0
    for _ in range(max_new):
        x = torch.tensor([ids[-cfg.max_seq_len:]])
        exit_info = None
        if early_exit:
            # cheapest first: try the deepest tap we can afford that is confident
            for k, thr in enumerate(cfg.early_exit_thresholds):
                if thr > 1:
                    continue
                o = model(x, passes=1, stop_after_tap=k)
                if float(o.tap_conf[-1][0, -1]) > thr:
                    exit_info = (k, o)
                    break
        if exit_info:
            k, o = exit_info
            logits, where, risk, passes = o.logits[0, -1], f"TAP-{k + 1}", None, 0
            used = cfg.tap_layers[k]
        else:
            o = model(x, passes=None if adaptive else 1)
            risk = float(o.verifier_risk[0, -1])
            if adaptive and risk > cfg.verifier_rerun_threshold and o.loop_passes < cfg.loop_max_passes:
                o = model(x, passes=cfg.loop_max_passes)     # verifier says "likely wrong": think again
            logits, where, passes = o.logits[0, -1], "FINAL", o.loop_passes
            used = cfg.n_layers + (passes - 1) * (cfg.loop_end - cfg.loop_start + 1)
        t = _sample(logits, temperature, top_p, gen)
        ids.append(t)
        layers_used += used
        steps.append(dict(token=tok.decode_one(t), source=where, layers=used, loop_passes=passes,
                          verifier_risk=None if risk is None else round(risk, 3)))
    full = cfg.n_layers * len(steps)
    return dict(prompt=prompt, text=tok.decode(ids[len(tok.encode(prompt)):]), steps=steps,
                compute_saved=round(1 - layers_used / max(full, 1), 3))


@torch.no_grad()
def speculative_decode(model: CenturionModel, prompt: str, max_new: int = 60, draft_len: int = 4) -> dict:
    """Self-speculative decoding: TAP-2 drafts tokens, the full model checks them in one pass."""
    model.eval()
    ids = tok.encode(prompt)
    start, proposed, accepted, full_passes = len(ids), 0, 0, 0
    t0 = time.perf_counter()
    while len(ids) - start < max_new:
        draft = []
        for _ in range(draft_len):                         # cheap: only layers 1..TAP-2
            o = model(torch.tensor([ids + draft]), passes=1, stop_after_tap=1)
            draft.append(int(o.logits[0, -1].argmax()))
        o = model(torch.tensor([ids + draft]), passes=1)   # one full pass verifies all drafts
        full_passes += 1
        guess = o.logits[0, len(ids) - 1:].argmax(-1).tolist()   # full model's choice at each slot
        n_ok = 0
        while n_ok < draft_len and draft[n_ok] == guess[n_ok]:
            n_ok += 1
        ids += draft[:n_ok] + [guess[n_ok]]                # accepted drafts + one free correction
        proposed += draft_len
        accepted += n_ok
    return dict(prompt=prompt, text=tok.decode(ids[start:]), acceptance=round(accepted / max(proposed, 1), 3),
                tokens_per_full_pass=round((len(ids) - start) / max(full_passes, 1), 2),
                seconds=round(time.perf_counter() - t0, 2))
