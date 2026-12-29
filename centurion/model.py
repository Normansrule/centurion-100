"""Centurion: a 100-layer sparse-MoE transformer built to be *looked inside*.

The code favours clarity over speed: every mechanism from the spec is a
small, named module, and ``forward(..., record=True)`` returns everything a
teacher might want to show (logit lens, tap confidence, correction gates,
attention entropy, expert usage, loop passes, verifier risk).

At full size (``centurion_100()``) this class describes the ~567B model; it
is only *instantiated* at tiny size (``tiny()``), which runs on a laptop CPU.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CenturionConfig, GLOBAL, LINEAR, SLIDING


# ======================================================================
# Small building blocks
# ======================================================================

class RMSNorm(nn.Module):
    """Root-mean-square norm, computed in FP32 (spec: FP32 for norms)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def rope_frequencies(head_dim: int, base: float, yarn_factor: float = 1.0,
                     original_ctx: int = 4096, beta_fast: float = 32.0,
                     beta_slow: float = 1.0) -> torch.Tensor:
    """Inverse frequencies for RoPE, optionally stretched with YaRN.

    YaRN keeps high-frequency dimensions (which encode *local* order) as they
    are and interpolates low-frequency ones (which encode *long-range*
    position) by ``yarn_factor``, with a linear ramp in between.
    """
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    if yarn_factor <= 1.0:
        return inv
    wavelen = 2 * math.pi / inv
    rotations = original_ctx / wavelen                     # full turns inside the original context
    ramp = ((rotations - beta_slow) / (beta_fast - beta_slow)).clamp(0, 1)
    return inv / yarn_factor * (1 - ramp) + inv * ramp


def apply_rope(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D]; pos: [S]
    ang = pos[:, None].float() * inv_freq[None, :].to(x.device)   # [S, D/2]
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


def depth_scaled_init(module: nn.Linear, cfg: CenturionConfig) -> None:
    """Output projections: std 0.02 / sqrt(2 * n_layers) so 100 residual adds stay tame."""
    nn.init.normal_(module.weight, std=cfg.init_std / math.sqrt(2 * cfg.n_layers))


# ======================================================================
# Attention: sliding window, global, and gated DeltaNet (linear)
# ======================================================================

class SoftmaxAttention(nn.Module):
    """GQA attention with QK-Norm, RoPE and a sigmoid output gate.

    ``kind`` is SLIDING (RoPE base 10k, 4096-token window) or GLOBAL (RoPE
    base 1M + YaRN, full context). With ``latent_kv_dim`` > 0, global layers
    store a low-rank latent instead of full K/V (Centurion-X).
    """

    def __init__(self, cfg: CenturionConfig, kind: str):
        super().__init__()
        self.cfg, self.kind = cfg, kind
        H, KV, Dh, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.d_model
        self.q = nn.Linear(D, H * Dh, bias=False)
        self.latent = cfg.latent_kv_dim if kind == GLOBAL else 0
        if self.latent:
            self.kv_down = nn.Linear(D, self.latent, bias=False)
            self.kv_norm = RMSNorm(self.latent)
            self.kv_up = nn.Linear(self.latent, 2 * KV * Dh, bias=False)
        else:
            self.kv = nn.Linear(D, 2 * KV * Dh, bias=False)
        self.q_norm, self.k_norm = RMSNorm(Dh), RMSNorm(Dh)
        self.gate = nn.Linear(D, H, bias=True)       # per-head output gate
        nn.init.constant_(self.gate.bias, 2.0)        # starts mostly open
        self.o = nn.Linear(H * Dh, D, bias=False)
        depth_scaled_init(self.o, cfg)
        if kind == GLOBAL:
            inv = rope_frequencies(Dh, cfg.rope_base_global, cfg.yarn_factor, cfg.yarn_original_ctx)
            self.mscale = 0.1 * math.log(cfg.yarn_factor) + 1.0 if cfg.yarn_factor > 1 else 1.0
        else:
            inv = rope_frequencies(Dh, cfg.rope_base_local)
            self.mscale = 1.0
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, x: torch.Tensor, n_reg: int, stats: Optional[dict]) -> torch.Tensor:
        cfg = self.cfg
        B, S, _ = x.shape
        H, KV, Dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        q = self.q(x).view(B, S, H, Dh).transpose(1, 2)
        kv_src = self.kv_up(self.kv_norm(self.kv_down(x))) if self.latent else self.kv(x)
        k, v = kv_src.view(B, S, 2, KV, Dh).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)                     # QK-Norm
        pos = torch.arange(S, device=x.device)
        q, k = apply_rope(q, pos, self.inv_freq), apply_rope(k, pos, self.inv_freq)
        rep = H // KV                                              # GQA: share K/V across query groups
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)

        i, j = pos[:, None], pos[None, :]
        allowed = j <= i
        if self.kind == SLIDING:
            allowed = allowed & ((i - j < cfg.sliding_window) | (j < n_reg))  # registers always visible
        scores = (q.float() @ k.float().transpose(-1, -2)) * (self.mscale / math.sqrt(Dh))
        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = scores.softmax(-1)                                   # FP32 softmax
        if getattr(self, "keep_attn", False):                       # head atlas (scripts/make_heads.py)
            self.last_attn = attn.detach()
        if stats is not None:
            ent = -(attn.clamp_min(1e-12).log() * attn).sum(-1)    # [B, H, S]
            stats["attn_entropy"] = ent[:, :, n_reg:].mean((0, 2)).detach()
            stats["register_attention"] = attn[:, :, n_reg:, :n_reg].sum(-1).mean().item() if n_reg else 0.0
        out = (attn.type_as(v) @ v)                                  # [B, H, S, Dh]
        g = torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)
        out = (out * g).transpose(1, 2).reshape(B, S, H * Dh)
        return self.o(out)


class GatedDeltaNet(nn.Module):
    """Linear attention with a fixed-size memory per head.

    State S (Dk x Dv) is updated with the *delta rule*:
        S_t = a_t * S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T
        o_t = S_t q_t
    ``a_t`` (decay) forgets, ``b_t`` (write strength) decides how hard to
    overwrite what the key currently maps to. Memory cost is constant in
    sequence length, and no positional encoding is needed.
    """

    def __init__(self, cfg: CenturionConfig):
        super().__init__()
        self.cfg = cfg
        H, Dh, D = cfg.linear_heads, cfg.linear_head_dim, cfg.d_model
        self.qkv = nn.Linear(D, 3 * H * Dh, bias=False)
        self.ab = nn.Linear(D, 2 * H, bias=True)
        nn.init.constant_(self.ab.bias[:H], 3.0)   # decay ~0.95: remember by default
        self.q_norm, self.k_norm = RMSNorm(Dh), RMSNorm(Dh)
        self.gate = nn.Linear(D, H * Dh, bias=False)
        self.out_norm = RMSNorm(Dh)
        self.o = nn.Linear(H * Dh, D, bias=False)
        depth_scaled_init(self.o, cfg)

    def forward(self, x: torch.Tensor, n_reg: int, stats: Optional[dict]) -> torch.Tensor:
        cfg = self.cfg
        B, S, _ = x.shape
        H, Dh = cfg.linear_heads, cfg.linear_head_dim
        q, k, v = self.qkv(x).view(B, S, 3, H, Dh).unbind(2)
        q = self.q_norm(q) / math.sqrt(Dh)
        k = F.normalize(self.k_norm(k).float(), dim=-1)
        a, b = torch.sigmoid(self.ab(x).float()).view(B, S, 2, H).unbind(2)
        state = x.new_zeros(B, H, Dh, Dh, dtype=torch.float32)       # [B, H, Dk, Dv]
        outs = []
        for t in range(S):
            kt, vt, qt = k[:, t], v[:, t].float(), q[:, t].float()   # [B, H, Dh]
            at, bt = a[:, t, :, None, None], b[:, t, :, None, None]
            pred = torch.einsum("bhkv,bhk->bhv", state, kt)          # what memory currently says for k
            state = at * (state - bt * torch.einsum("bhk,bhv->bhkv", kt, pred)) \
                + bt * torch.einsum("bhk,bhv->bhkv", kt, vt)
            outs.append(torch.einsum("bhkv,bhk->bhv", state, qt))
        o = torch.stack(outs, 1).type_as(x)                           # [B, S, H, Dh]
        o = self.out_norm(o) * F.silu(self.gate(x)).view(B, S, H, Dh)
        if stats is not None:
            stats["delta_decay"] = a[:, n_reg:].mean().item()
            stats["delta_write"] = b[:, n_reg:].mean().item()
            stats["state_norm"] = state.norm(dim=(-1, -2)).mean().item()
        return self.o(o.reshape(B, S, H * Dh))


# ======================================================================
# Feed-forward: dense SwiGLU and sparse MoE
# ======================================================================

class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int, cfg: CenturionConfig):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)
        depth_scaled_init(self.w2, cfg)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    """Top-k routed experts + always-on shared experts.

    Router: sigmoid scores (not softmax). Load balancing is *aux-loss-free*:
    a non-learned bias is added to scores only for choosing experts, and is
    nudged after each step towards under-used experts. A tiny sequence-level
    balance loss and a router z-loss are still returned.
    """

    def __init__(self, cfg: CenturionConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.router = nn.Linear(D, cfg.n_experts, bias=False)
        self.register_buffer("route_bias", torch.zeros(cfg.n_experts))
        self.register_buffer("load", torch.zeros(cfg.n_experts))      # running counts since last bias update
        self.experts = nn.ModuleList(SwiGLU(D, cfg.expert_hidden, cfg) for _ in range(cfg.n_experts))
        self.shared = nn.ModuleList(SwiGLU(D, cfg.expert_hidden, cfg) for _ in range(cfg.n_shared_experts))

    def forward(self, x: torch.Tensor, stats: Optional[dict]):
        cfg = self.cfg
        B, S, D = x.shape
        flat = x.reshape(-1, D)
        logits = self.router(flat).float()                    # FP32 router
        scores = torch.sigmoid(logits)
        _, idx = (scores + self.route_bias).topk(cfg.top_k, dim=-1)   # bias only affects *choice*
        w = scores.gather(-1, idx)
        w = (w / w.sum(-1, keepdim=True)).type_as(x)
        out = torch.zeros_like(flat)
        counts = torch.bincount(idx.flatten(), minlength=cfg.n_experts)
        for e in counts.nonzero().flatten().tolist():
            tok, slot = (idx == e).nonzero(as_tuple=True)
            out.index_add_(0, tok, self.experts[e](flat[tok]) * w[tok, slot, None])
        for sh in self.shared:
            out = out + sh(flat)
        if self.training:
            self.load += counts.float().detach()
        # losses
        z = torch.logsumexp(logits, -1).pow(2).mean()
        frac = counts.float() / idx.numel()                   # f_i: share of routed slots
        prob = (scores / scores.sum(-1, keepdim=True)).mean(0)  # P_i: mean normalised affinity
        balance = cfg.n_experts * (frac * prob).sum()
        if stats is not None:
            stats["expert_counts"] = counts.detach().cpu()
            stats["router_entropy"] = -(prob * prob.clamp_min(1e-12).log()).sum().item()
        return out.view(B, S, D), z, balance

    @torch.no_grad()
    def update_bias(self):
        """Aux-loss-free balancing: push bias up for under-loaded experts."""
        if self.load.sum() == 0:
            return
        err = self.load.mean() - self.load
        self.route_bias += self.cfg.router_bias_update * err.sign()
        self.load.zero_()


# ======================================================================
# One block
# ======================================================================

class Block(nn.Module):
    def __init__(self, cfg: CenturionConfig, layer: int):
        super().__init__()
        self.layer, self.kind = layer, cfg.attn_kind(layer)
        self.norm1, self.norm2 = RMSNorm(cfg.d_model), RMSNorm(cfg.d_model)
        self.attn = GatedDeltaNet(cfg) if self.kind == LINEAR else SoftmaxAttention(cfg, self.kind)
        self.dense = cfg.is_dense(layer)
        self.ffn = SwiGLU(cfg.d_model, cfg.dense_ffn_hidden, cfg) if self.dense else MoE(cfg)
        self.mod = nn.Linear(cfg.d_model, 1) if cfg.is_mod(layer) else None
        if self.mod is not None:
            nn.init.zeros_(self.mod.weight)
            nn.init.constant_(self.mod.bias, 1.0)

    def forward(self, h, n_reg, stats):
        zero = h.new_zeros(())
        x = h + self.attn(self.norm1(h), n_reg, stats)
        if self.dense:
            x = x + self.ffn(self.norm2(x))
            z, bal = zero, zero
        else:
            f, z, bal = self.ffn(self.norm2(x), stats)
            x = x + f
        if self.mod is not None:
            # Mixture-of-Depths: a router decides per token whether this layer
            # is worth it. (Educational version: compute happens for all tokens
            # and is masked; a production kernel would gather only chosen ones.)
            p = torch.sigmoid(self.mod(h))                     # [B, S, 1]
            keep = (p > 0.5).float()
            keep = keep + p - p.detach()                       # straight-through gradient
            x = h + keep * (x - h)
            if stats is not None:
                stats["mod_keep"] = (p[:, n_reg:] > 0.5).float().mean().item()
        return x, z, bal


# ======================================================================
# Output of a forward pass
# ======================================================================

@dataclass
class CenturionOutput:
    logits: torch.Tensor                                    # [B, T, V]
    tap_logits: List[torch.Tensor] = field(default_factory=list)
    tap_conf: List[torch.Tensor] = field(default_factory=list)   # each [B, T]
    verifier_risk: Optional[torch.Tensor] = None            # [B, T]
    halt_probs: List[torch.Tensor] = field(default_factory=list) # per loop pass, [B, T]
    halt_readouts: List[torch.Tensor] = field(default_factory=list)
    loop_passes: int = 1
    mtp_logits: List[torch.Tensor] = field(default_factory=list)
    gates: Dict[int, float] = field(default_factory=dict)  # correction layer -> sigmoid(gate)
    router_z: torch.Tensor = None
    moe_balance: torch.Tensor = None
    exited_at: Optional[int] = None
    trace: Optional[dict] = None                           # filled when record=True


# ======================================================================
# The model
# ======================================================================

class CenturionModel(nn.Module):
    def __init__(self, cfg: CenturionConfig):
        super().__init__()
        self.cfg = cfg
        D, V = cfg.d_model, cfg.vocab_size
        self.embed = nn.Embedding(V, D)
        nn.init.normal_(self.embed.weight, std=cfg.init_std)
        self.registers = nn.Parameter(torch.randn(cfg.n_registers, D) * cfg.init_std)
        self.blocks = nn.ModuleList(Block(cfg, l) for l in range(1, cfg.n_layers + 1))
        self.final_norm = RMSNorm(D)
        self.lm_head = nn.Linear(D, V, bias=False)           # untied from embedding, shared with taps
        nn.init.normal_(self.lm_head.weight, std=cfg.init_std)

        # middle outputs
        self.tap_norms = nn.ModuleList(RMSNorm(D) for _ in cfg.tap_layers)
        self.tap_conf = nn.ModuleList(nn.Linear(D, 1) for _ in cfg.tap_layers)
        # draft-and-correct
        self.corr_proj = nn.ModuleList(nn.Linear(D + 1, D, bias=False) for _ in cfg.correction_layers)
        self.corr_gate = nn.Parameter(torch.full((len(cfg.correction_layers),), -4.0))  # sigmoid ~ 0.018
        # verifier + loop
        self.verifier_norm = RMSNorm(D)
        self.verifier = nn.Linear(D, 1)
        self.halt_norm = RMSNorm(D)
        self.halt = nn.Linear(D, 1)
        self.pass_embed = nn.Parameter(torch.zeros(cfg.loop_max_passes, D))
        # hyper-connections: n residual streams mixed by learned weights
        n = cfg.hyper_connections
        if n > 1:
            self.hc_in = nn.Parameter(torch.zeros(cfg.n_layers, n))
            self.hc_out = nn.Parameter(torch.ones(cfg.n_layers, n))
            self.hc_mix = nn.Parameter(torch.eye(n).repeat(cfg.n_layers, 1, 1))
        # multi-token prediction heads (training-time extras)
        self.mtp = nn.ModuleList()
        for _ in range(cfg.mtp_heads):
            m = nn.Module()
            m.norm_h, m.norm_e = RMSNorm(D), RMSNorm(D)
            m.proj = nn.Linear(2 * D, D, bias=False)
            m.attn_norm, m.ffn_norm, m.out_norm = RMSNorm(D), RMSNorm(D), RMSNorm(D)
            m.attn = SoftmaxAttention(cfg, SLIDING)
            m.ffn = SwiGLU(D, cfg.dense_ffn_hidden, cfg)
            self.mtp.append(m)

    # ------------------------------------------------------------------
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def update_router_biases(self):
        for b in self.blocks:
            if isinstance(b.ffn, MoE):
                b.ffn.update_bias()

    # -- helpers -------------------------------------------------------
    def _readout(self, H):
        return H.mean(0) if H.dim() == 4 else H

    def _add(self, H, delta):
        return H + delta.unsqueeze(0) if H.dim() == 4 else H + delta

    def _run_block(self, idx, H, n_reg, stats):
        blk = self.blocks[idx]
        if H.dim() == 3:
            return blk(H, n_reg, stats)
        w_in = torch.softmax(self.hc_in[idx], 0)
        x = torch.einsum("n,nbsd->bsd", w_in, H)
        y, z, bal = blk(x, n_reg, stats)
        H = torch.einsum("mn,nbsd->mbsd", self.hc_mix[idx], H) + self.hc_out[idx][:, None, None, None] * (y - x)
        return H, z, bal

    def head(self, h_tokens, norm=None):
        return self.lm_head((norm or self.final_norm)(h_tokens)).float()

    # -- forward -------------------------------------------------------
    def forward(self, idx: torch.Tensor, passes: Optional[int] = None, record: bool = False,
                stop_after_tap: Optional[int] = None, ablate: Optional[int] = None) -> CenturionOutput:
        """
        idx            [B, T] token ids
        passes         loop-block passes: None = random (training) / adaptive (eval); or an int
        record         collect the teaching trace (logit lens etc.)
        stop_after_tap 0-based tap index: run only up to that tap (early exit / draft model)
        ablate         1-indexed layer to skip entirely (layer-ablation sweep)
        """
        cfg = self.cfg
        B, T = idx.shape
        R = cfg.n_registers
        h = self.embed(idx) * math.sqrt(cfg.d_model)
        h = torch.cat([self.registers.unsqueeze(0).expand(B, -1, -1).type_as(h), h], 1)
        n = cfg.hyper_connections
        H = h.unsqueeze(0).repeat(n, 1, 1, 1) if n > 1 else h

        out = CenturionOutput(logits=None)
        trace = dict(lens=[], layer_info=[], attn_entropy={}, experts={}, extra={}) if record else None
        z_tot, bal_tot = h.new_zeros(()), h.new_zeros(())
        n_moe = 0

        if passes is None and self.training:
            passes = random.randint(1, cfg.loop_max_passes)    # spec: random 1 or 2 passes in training
        adaptive = passes is None

        def lens(Hc, layer, pass_no=1):
            if record:
                with torch.no_grad():
                    p = self.head(self._readout(Hc)[:, R:]).softmax(-1)
                    trace["lens"].append(dict(layer=layer, pass_no=pass_no, probs=p.detach()))

        l = 1
        loop_pass = 0
        drafts = {}
        while l <= cfg.n_layers:
            # ---- draft-and-correct injection at the start of a correction layer
            if l in cfg.correction_layers and loop_pass == 0:
                k = cfg.correction_layers.index(l)
                if k in drafts:
                    probs, conf = drafts[k]
                    tp, ti = probs.topk(cfg.draft_top_k, -1)
                    tp = tp / tp.sum(-1, keepdim=True)
                    e_draft = (tp.unsqueeze(-1).type_as(h) * self.embed(ti)).sum(-2) * math.sqrt(cfg.d_model)
                    inj = self.corr_proj[k](torch.cat([e_draft, conf.unsqueeze(-1).type_as(h)], -1))
                    g = torch.sigmoid(self.corr_gate[k])
                    inj = F.pad(inj * g, (0, 0, R, 0))              # registers get no draft
                    H = self._add(H, inj)
                    out.gates[l] = g.item()

            # ---- loop block entry: say which pass this is
            if l == cfg.loop_start:
                H = self._add(H, self.pass_embed[loop_pass].type_as(h))

            stats = {} if record else None
            if ablate == l:
                z, bal = h.new_zeros(()), h.new_zeros(())
            else:
                H, z, bal = self._run_block(l - 1, H, R, stats)
            if not self.blocks[l - 1].dense:
                z_tot, bal_tot, n_moe = z_tot + z, bal_tot + bal, n_moe + 1
            if record:
                key = f"{l}" if loop_pass == 0 else f"{l}.{loop_pass + 1}"
                if "attn_entropy" in stats:
                    trace["attn_entropy"][key] = stats.pop("attn_entropy").tolist()
                if "expert_counts" in stats:
                    trace["experts"][key] = stats.pop("expert_counts").tolist()
                trace["extra"][key] = stats
                lens(H, l, loop_pass + 1)

            # ---- middle output taps
            if l in cfg.tap_layers and loop_pass == 0:
                k = cfg.tap_layers.index(l)
                ht = self._readout(H)[:, R:]
                hn = self.tap_norms[k](ht)
                tl = self.lm_head(hn).float()
                c = torch.sigmoid(self.tap_conf[k](hn).float()).squeeze(-1)   # confidence reads the normed stream
                out.tap_logits.append(tl)
                out.tap_conf.append(c)
                drafts[k] = (tl.softmax(-1).detach() if not self.training else tl.softmax(-1), c)
                if stop_after_tap is not None and k == stop_after_tap:
                    out.logits, out.exited_at = tl, l
                    out.router_z, out.moe_balance = z_tot / max(n_moe, 1), bal_tot / max(n_moe, 1)
                    out.trace = trace
                    return out

            # ---- loop block exit: halting head decides whether to go round again
            if l == cfg.loop_end:
                hr = self._readout(H)[:, R:]
                p_halt = torch.sigmoid(self.halt(self.halt_norm(hr)).float()).squeeze(-1)
                out.halt_probs.append(p_halt)
                out.halt_readouts.append(self.head(hr))
                loop_pass += 1
                if adaptive:
                    again = loop_pass < cfg.loop_max_passes and p_halt[:, -1].mean().item() < cfg.halt_threshold
                else:
                    again = loop_pass < passes
                if again:
                    l = cfg.loop_start
                    continue
                out.loop_passes = loop_pass
                loop_pass = 0

            # ---- verifier tap
            if l == cfg.verifier_layer:
                hv = self._readout(H)[:, R:]
                out.verifier_risk = torch.sigmoid(self.verifier(self.verifier_norm(hv)).float()).squeeze(-1)
            l += 1

        hf = self._readout(H)[:, R:]
        out.logits = self.head(hf)
        out.router_z, out.moe_balance = z_tot / max(n_moe, 1), bal_tot / max(n_moe, 1)

        # ---- multi-token prediction (sequential chain, DeepSeek-V3 style)
        if self.training and cfg.mtp_heads:
            prev = hf
            for j, m in enumerate(self.mtp, start=1):
                if T <= j:
                    break
                e = self.embed(idx[:, j:]) * math.sqrt(cfg.d_model)      # token t+j is known
                x = m.proj(torch.cat([m.norm_h(prev[:, : T - j]), m.norm_e(e)], -1))
                x = x + m.attn(m.attn_norm(x), 0, None)
                x = x + m.ffn(m.ffn_norm(x))
                out.mtp_logits.append(self.lm_head(m.out_norm(x)).float())  # predicts t+j+1
                prev = F.pad(x, (0, 0, 0, j))
        out.trace = trace
        return out
