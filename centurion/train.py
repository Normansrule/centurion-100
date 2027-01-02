"""Train a tiny Centurion on a laptop, with the spec's training machinery.

    python -m centurion train --preset centurion-100-tiny --steps 600

Included from the spec, at toy scale:
  * Muon for 2-D weight matrices, AdamW for embeddings / norms / gates
  * warmup, then Warmup-Stable-Decay (WSD) learning-rate schedule
  * deep-supervision weights that decay over the last 20% of training
  * random 1-or-2 loop passes + ponder cost (inside the model / loss)
  * aux-loss-free router bias updates after every step
  * gradient clipping at global norm 1.0
  * loss-spike guard (roll back, skip the batch) and NaN/Inf guard
  * periodic checkpoints
"""
from __future__ import annotations

import copy
import math
import os
import random
import time

import torch

from .config import get_config
from .corpus import load_corpus
from .losses import centurion_loss
from .model import CenturionModel
from .tokenizer import ByteTokenizer


# ----------------------------------------------------------------------
# Muon: momentum + Newton–Schulz orthogonalisation of the update
# ----------------------------------------------------------------------

def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float() / (G.norm() + 1e-7)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tall else X).type_as(G)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.setdefault("m", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = newton_schulz(p.grad + g["momentum"] * buf)    # Nesterov-style
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(upd, alpha=-g["lr"] * scale)


def split_params(model):
    muon, adam = [], []
    for name, p in model.named_parameters():
        is_matrix = p.dim() == 2 and "embed" not in name and "lm_head" not in name \
            and "registers" not in name and "pass_embed" not in name and "hc_" not in name
        (muon if is_matrix else adam).append(p)
    return muon, adam


def wsd(step, total, warmup, decay_frac=0.2):
    if step < warmup:
        return (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    return max(0.0, 1 - (step - decay_start) / max(1, total - decay_start))


# ----------------------------------------------------------------------

def train(preset="centurion-100-tiny", steps=600, batch=16, seq=128, lr=3e-3, muon_lr=0.02,
          out="checkpoints", seed=0, log_every=25, ckpt_every=500, threads=None, quiet=False, resume=None, arith=None, tag=None):
    torch.manual_seed(seed)
    random.seed(seed)
    if threads:
        torch.set_num_threads(threads)
    if resume:
        model = load(resume)
        model.train()
        cfg = model.cfg
    else:
        cfg = get_config(preset)
        model = CenturionModel(cfg)
    tok = ByteTokenizer()
    data = torch.tensor(tok.encode(load_corpus(arith=arith)), dtype=torch.long)
    muon_p, adam_p = split_params(model)
    opt_m = Muon(muon_p, lr=muon_lr)
    opt_a = torch.optim.AdamW(adam_p, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    warmup = max(1, min(2000, steps // 10))
    if resume:
        lr, muon_lr = lr * 0.3, muon_lr * 0.3   # gentle continued training
    os.makedirs(out, exist_ok=True)

    ema, history = None, []
    good_state = None                       # (model, optims) snapshot for rollback
    skipped = rollbacks = 0
    t0 = time.time()
    for step in range(steps):
        i = torch.randint(0, len(data) - seq - 1, (batch,))
        xb = torch.stack([data[j:j + seq] for j in i])
        yb = torch.stack([data[j + 1:j + seq + 1] for j in i])
        f = wsd(step, steps, warmup)
        for g in opt_a.param_groups:
            g["lr"] = lr * f
        for g in opt_m.param_groups:
            g["lr"] = muon_lr * f

        model.train()
        out_ = model(xb)
        loss, terms = centurion_loss(out_, yb, cfg, progress=step / steps)

        # ---- NaN / Inf guard
        if not torch.isfinite(loss):
            skipped += 1
            if good_state:
                model.load_state_dict(good_state[0]); opt_a.load_state_dict(good_state[1])
            continue
        # ---- loss-spike guard
        if ema is not None and step > warmup and terms["final"] > 1.5 * ema and good_state:
            model.load_state_dict(good_state[0]); opt_a.load_state_dict(good_state[1])
            rollbacks += 1
            continue

        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_m.step()
        opt_a.step()
        model.update_router_biases()

        ema = terms["final"] if ema is None else 0.98 * ema + 0.02 * terms["final"]
        if step % 50 == 0:
            good_state = (copy.deepcopy(model.state_dict()), copy.deepcopy(opt_a.state_dict()))
        history.append(dict(step=step, **{k: round(v, 4) for k, v in terms.items()}))
        if not quiet and (step % log_every == 0 or step == steps - 1):
            taps = " ".join(f"t{k[-1]}={terms[k]:.2f}" for k in ("tap1", "tap2", "tap3") if k in terms)
            print(f"step {step:5d}  loss {terms['total']:.3f}  final {terms['final']:.3f}  {taps}"
                  f"  verifier {terms.get('verifier', 0):.3f}  lr×{f:.2f}  {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % ckpt_every == 0:
            save(model, cfg, os.path.join(out, f"{cfg.name}{'-' + tag if tag else ''}-step{step + 1}.pt"))

    path = os.path.join(out, f"{cfg.name}{'-' + tag if tag else ''}.pt")
    save(model, cfg, path)
    if not quiet:
        print(f"saved {path}  (skipped {skipped} NaN steps, {rollbacks} spike rollbacks)")
    return model, history


def save(model, cfg, path):
    torch.save(dict(config=cfg.to_dict(), state=model.state_dict()), path)


def load(path) -> CenturionModel:
    from .config import CenturionConfig
    blob = torch.load(path, map_location="cpu", weights_only=False)
    c = blob["config"]
    c = {k: tuple(v) if isinstance(v, list) else v for k, v in c.items()}
    model = CenturionModel(CenturionConfig(**c))
    model.load_state_dict(blob["state"])
    model.eval()
    return model
