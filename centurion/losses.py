"""The full training objective from the spec, term by term.

L = 1.00 * CE(final)
  + 0.10 * CE(tap1) + 0.20 * CE(tap2) + 0.30 * CE(tap3)
  (+ 0.05 * BCE(tap confidence) per tap: the spec's confidence heads need a target)
  + 0.10 * CE(mtp_t+2) + 0.10 * CE(mtp_t+3)
  + 0.05 * BCE(verifier)
  + 0.01 * ponder_cost
  + 1e-3 * router_z + 1e-4 * output_z + 1e-4 * moe_sequence_balance
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import CenturionConfig
from .model import CenturionOutput


def tap_weight_schedule(cfg: CenturionConfig, progress: float):
    """Deep-supervision weights; decay to 0.05 over the last 20% of training."""
    if progress <= 0.8:
        return list(cfg.tap_loss_weights)
    t = (progress - 0.8) / 0.2
    return [w + (0.05 - w) * t for w in cfg.tap_loss_weights]


def _ce(logits, targets):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def centurion_loss(out: CenturionOutput, targets: torch.Tensor, cfg: CenturionConfig,
                   progress: float = 0.0):
    """Returns (total_loss, dict_of_named_terms)."""
    terms = {}
    terms["final"] = _ce(out.logits, targets)
    total = terms["final"]

    for k, (tl, w) in enumerate(zip(out.tap_logits, tap_weight_schedule(cfg, progress))):
        ce = _ce(tl, targets)
        terms[f"tap{k + 1}"] = ce
        total = total + w * ce
        # confidence head learns "is this tap's top guess right?" (drives early exit)
        right = (tl.argmax(-1) == targets).float()
        conf = F.binary_cross_entropy(out.tap_conf[k].clamp(1e-6, 1 - 1e-6), right)
        terms[f"tap{k + 1}_conf"] = conf
        total = total + cfg.verifier_loss_weight * conf
        if cfg.tap_self_distill:
            # Centurion-X: taps also imitate the final layer (teacher is detached)
            kl = F.kl_div(tl.log_softmax(-1), out.logits.detach().log_softmax(-1),
                          log_target=True, reduction="batchmean") / tl.size(1)
            terms[f"tap{k + 1}_distill"] = kl
            total = total + w * cfg.tap_self_distill * kl

    for j, ml in enumerate(out.mtp_logits, start=1):
        ce = _ce(ml, targets[:, j:])
        terms[f"mtp_t+{j + 1}"] = ce
        total = total + cfg.mtp_loss_weight * ce

    if out.verifier_risk is not None:
        wrong = (out.logits.argmax(-1) != targets).float()
        bce = F.binary_cross_entropy(out.verifier_risk.clamp(1e-6, 1 - 1e-6), wrong)
        terms["verifier"] = bce
        total = total + cfg.verifier_loss_weight * bce

    if out.halt_probs:
        # Halting head learns "is the answer already right after this pass?"
        # and pays a small ponder cost for every extra pass it asks for.
        halt_bce, ponder = 0.0, 0.0
        for p, ro in zip(out.halt_probs, out.halt_readouts):
            right = (ro.argmax(-1) == targets).float()
            halt_bce = halt_bce + F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), right)
            ponder = ponder + (1 - p).mean()
        terms["halt"] = halt_bce / len(out.halt_probs)
        terms["ponder"] = ponder
        total = total + cfg.verifier_loss_weight * terms["halt"] + cfg.ponder_cost * ponder

    terms["router_z"] = out.router_z
    terms["output_z"] = torch.logsumexp(out.logits, -1).pow(2).mean()
    terms["moe_balance"] = out.moe_balance
    total = total + cfg.router_z_loss * out.router_z + cfg.output_z_loss * terms["output_z"] \
        + cfg.moe_seq_balance * out.moe_balance
    terms = {k: float(v.detach()) if torch.is_tensor(v) else float(v) for k, v in terms.items()}
    terms["total"] = float(total.detach())
    return total, terms
