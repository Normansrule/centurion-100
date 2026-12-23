"""Count parameters, active parameters and KV-cache size *on paper*.

The full models are far too big to instantiate, so this mirrors
``model.py`` module by module with arithmetic only. For tiny configs the
test-suite checks that this count equals ``sum(p.numel())`` exactly.
"""
from __future__ import annotations

from .config import CenturionConfig, GLOBAL, LINEAR


def _rms(d):
    return d


def _swiglu(d, h):
    return 3 * d * h


def attention_params(cfg: CenturionConfig, kind: str) -> int:
    D = cfg.d_model
    if kind == LINEAR:
        H, Dh = cfg.linear_heads, cfg.linear_head_dim
        return (D * 3 * H * Dh) + (D * 2 * H + 2 * H) + 2 * Dh + D * H * Dh + Dh + H * Dh * D
    H, KV, Dh = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    q = D * H * Dh
    lat = cfg.latent_kv_dim if kind == GLOBAL else 0
    kv = (D * lat + lat + lat * 2 * KV * Dh) if lat else D * 2 * KV * Dh
    return q + kv + 2 * Dh + (D * H + H) + H * Dh * D


def block_breakdown(cfg: CenturionConfig, layer: int) -> dict:
    D = cfg.d_model
    out = dict(norms=2 * D, attention=attention_params(cfg, cfg.attn_kind(layer)))
    if cfg.is_dense(layer):
        out["dense_ffn"] = _swiglu(D, cfg.dense_ffn_hidden)
    else:
        out["router"] = D * cfg.n_experts
        out["experts"] = (cfg.n_experts + cfg.n_shared_experts) * _swiglu(D, cfg.expert_hidden)
    if cfg.is_mod(layer):
        out["mod_router"] = D + 1
    return out


def count(cfg: CenturionConfig, include_mtp: bool = True) -> dict:
    D, V = cfg.d_model, cfg.vocab_size
    groups = dict(attention=0, dense_ffn=0, experts=0, routers=0, norms=0)
    for l in range(1, cfg.n_layers + 1):
        b = block_breakdown(cfg, l)
        groups["attention"] += b["attention"]
        groups["dense_ffn"] += b.get("dense_ffn", 0)
        groups["experts"] += b.get("experts", 0)
        groups["routers"] += b.get("router", 0) + b.get("mod_router", 0)
        groups["norms"] += b["norms"]
    groups["embeddings"] = V * D + D * V
    groups["registers"] = cfg.n_registers * D
    nt, nc = len(cfg.tap_layers), len(cfg.correction_layers)
    groups["taps_correction_verifier_loop"] = (
        nt * (D + D + 1)                       # tap norms + confidence heads
        + nc * (D + 1) * D + nc                # correction projections + gates
        + (D + D + 1) * 2                      # verifier + halting (norm + linear)
        + cfg.loop_max_passes * D              # pass embeddings
    )
    groups["final_norm"] = D
    n = cfg.hyper_connections
    groups["hyper_connections"] = cfg.n_layers * (n + n + n * n) if n > 1 else 0
    mtp = cfg.mtp_heads * (2 * D + 2 * D * D + 3 * D + attention_params(cfg, "sliding")
                           + _swiglu(D, cfg.dense_ffn_hidden))
    total = sum(groups.values())
    res = dict(groups=groups, total=total, mtp=mtp, total_with_mtp=total + mtp)

    # ---- active parameters per token
    active = groups["attention"] + groups["dense_ffn"] + groups["norms"] + groups["routers"]
    n_moe = sum(0 if cfg.is_dense(l) else 1 for l in range(1, cfg.n_layers + 1))
    per_token_experts = (cfg.top_k + cfg.n_shared_experts) * _swiglu(D, cfg.expert_hidden)
    active += n_moe * per_token_experts
    active += D * V                                 # output head (an embedding lookup is ~free)
    active += groups["taps_correction_verifier_loop"] + groups["registers"] + groups["hyper_connections"]
    loop_layers = list(range(cfg.loop_start, cfg.loop_end + 1))
    loop_extra = 0
    for l in loop_layers:
        b = block_breakdown(cfg, l)
        loop_extra += b["attention"] + b.get("dense_ffn", 0) + b["norms"] + b.get("router", 0)
        if not cfg.is_dense(l):
            loop_extra += per_token_experts
    res["active"] = active
    res["active_loop_extra_per_pass"] = loop_extra
    res["active_breakdown"] = dict(attention=groups["attention"], dense_ffn=groups["dense_ffn"],
                                   experts=n_moe * per_token_experts, lm_head=D * V)
    return res


def kv_cache_bytes(cfg: CenturionConfig, context: int, bytes_per: int = 1) -> dict:
    """KV cache per sequence (FP8 = 1 byte/elem by default)."""
    g = s = lin = 0
    for l in range(1, cfg.n_layers + 1):
        kind = cfg.attn_kind(l)
        if kind == GLOBAL:
            per_tok = cfg.latent_kv_dim if cfg.latent_kv_dim else 2 * cfg.n_kv_heads * cfg.head_dim
            g += per_tok * bytes_per * context
        elif kind == LINEAR:
            lin += cfg.linear_heads * cfg.linear_head_dim * cfg.linear_head_dim * 2  # BF16 state
        else:
            s += 2 * cfg.n_kv_heads * cfg.head_dim * bytes_per * min(context, cfg.sliding_window)
    return dict(global_layers=g, sliding_layers=s, linear_layers=lin, total=g + s + lin)


def human(n: float) -> str:
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f}{unit}"
    return str(int(n))


def human_bytes(n: float) -> str:
    for unit, div in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{int(n)} B"
