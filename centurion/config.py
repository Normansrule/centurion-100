"""Model configurations for the Centurion family.

Every number in the original Centurion-100 spec lives here, so the same
``CenturionModel`` class can be built at full size (on paper / for the
parameter counter) or at laptop size (to actually run and inspect).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from typing import List, Tuple


# Attention kinds used in the layer map.
SLIDING = "sliding"
GLOBAL = "global"
LINEAR = "linear"  # gated DeltaNet

# Default 5-layer rhythm: [sliding, sliding, linear, sliding, global]
DEFAULT_PATTERN = (SLIDING, SLIDING, LINEAR, SLIDING, GLOBAL)


@dataclass
class CenturionConfig:
    name: str = "Centurion-100"

    # --- core dimensions -------------------------------------------------
    n_layers: int = 100
    d_model: int = 7168
    n_heads: int = 56
    n_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 200_000
    max_seq_len: int = 262_144

    # --- attention -------------------------------------------------------
    layer_pattern: Tuple[str, ...] = DEFAULT_PATTERN
    sliding_window: int = 4096
    rope_base_local: float = 10_000.0
    rope_base_global: float = 1_000_000.0
    yarn_factor: float = 64.0          # 4k pretrain -> 262k context
    yarn_original_ctx: int = 4096
    linear_heads: int = 32             # gated DeltaNet heads
    linear_head_dim: int = 128         # state is [128 x 128] per head
    latent_kv_dim: int = 0             # >0 => low-rank latent KV on global layers (Centurion-X)

    # --- feed-forward / MoE ---------------------------------------------
    dense_layers: Tuple[int, ...] = (1, 2, 3)   # 1-indexed
    dense_ffn_hidden: int = 18_432
    n_experts: int = 128
    n_shared_experts: int = 1
    top_k: int = 8
    expert_hidden: int = 2048
    router_bias_update: float = 1e-3   # aux-loss-free balancing step size

    # --- memory registers -----------------------------------------------
    n_registers: int = 64

    # --- taps / correction / verifier ----------------------------------
    tap_layers: Tuple[int, ...] = (25, 50, 75)
    correction_layers: Tuple[int, ...] = (26, 51, 76)  # each receives the previous tap's draft
    draft_top_k: int = 16
    verifier_layer: int = 90

    # --- loop block -------------------------------------------------------
    loop_start: int = 56
    loop_end: int = 65
    loop_max_passes: int = 2

    # --- creative modules -------------------------------------------------
    mtp_heads: int = 2                 # predict t+2, t+3
    hyper_connections: int = 1         # 1 = ordinary residual; >1 = parallel streams
    mixture_of_depths: bool = False
    mod_start_layer: int = 76          # Stage D
    mod_capacity: float = 0.5          # fraction of tokens processed in MoD layers

    # --- loss weights -------------------------------------------------------
    tap_loss_weights: Tuple[float, ...] = (0.10, 0.20, 0.30)
    tap_self_distill: float = 0.0      # Centurion-X: KL(final || tap) on top of CE
    mtp_loss_weight: float = 0.10
    verifier_loss_weight: float = 0.05
    ponder_cost: float = 0.01
    router_z_loss: float = 1e-3
    output_z_loss: float = 1e-4
    moe_seq_balance: float = 1e-4

    # --- inference defaults -----------------------------------------------
    temperature: float = 0.7
    top_p: float = 0.95
    early_exit_thresholds: Tuple[float, ...] = (1.01, 0.95, 0.90)  # per tap; >1 disables
    halt_threshold: float = 0.5
    verifier_rerun_threshold: float = 0.5
    init_std: float = 0.02

    # ------------------------------------------------------------------
    def attn_kind(self, layer: int) -> str:
        """1-indexed layer -> attention kind."""
        return self.layer_pattern[(layer - 1) % len(self.layer_pattern)]

    def is_dense(self, layer: int) -> bool:
        return layer in self.dense_layers

    def is_mod(self, layer: int) -> bool:
        return self.mixture_of_depths and layer >= self.mod_start_layer

    def stage_of(self, layer: int) -> str:
        q = self.n_layers / 4
        names = ("A · Perception", "B · Composition", "C · Reasoning", "D · Expression")
        return names[min(3, int((layer - 1) // q))]

    def layer_map(self) -> List[dict]:
        rows = []
        for l in range(1, self.n_layers + 1):
            tags = []
            if l in self.tap_layers:
                tags.append(f"TAP-{self.tap_layers.index(l) + 1}")
            if l in self.correction_layers:
                tags.append("CORRECTION")
            if self.loop_start <= l <= self.loop_end:
                tags.append("LOOP")
            if l == self.verifier_layer:
                tags.append("VERIFIER")
            if self.is_mod(l):
                tags.append("MoD")
            rows.append(dict(layer=l, stage=self.stage_of(l), attention=self.attn_kind(l),
                             ffn="dense" if self.is_dense(l) else "moe", tags=tags))
        return rows

    def to_dict(self) -> dict:
        return asdict(self)

    def scaled(self, **kw) -> "CenturionConfig":
        return replace(self, **kw)


# ----------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------

def centurion_100() -> CenturionConfig:
    """The full spec exactly as written: ~567B total / ~53B active."""
    return CenturionConfig()


def centurion_x() -> CenturionConfig:
    """Centurion-X: the "even better" educational variant.

    Same 100-layer, 4-stage story, with upgrades that each have a clear
    teaching point and published precedent:

    * Fine-grained experts (256 x 1024 hidden, top-16): same expert FLOPs,
      4x more expert *combinations*, so specialisation is easier to see.
    * 2 shared experts: a common "general knowledge" path.
    * Low-rank latent KV on global layers: the 262k-context KV cache shrinks ~4x.
    * Loop block can run up to 3 passes (adaptive computation you can watch).
    * Hyper-connections (2 residual streams) on by default.
    * Mixture-of-Depths in Stage D: easy tokens skip half of the late layers.
    * Tap self-distillation: taps also learn to match the final layer, which
      makes early exit more accurate.
    """
    return CenturionConfig(
        name="Centurion-X",
        n_experts=256,
        n_shared_experts=2,
        top_k=16,
        expert_hidden=1024,
        latent_kv_dim=512,
        loop_max_passes=3,
        hyper_connections=2,
        mixture_of_depths=True,
        tap_self_distill=0.5,
    )


def tiny(base: CenturionConfig | None = None, n_layers: int = 20) -> CenturionConfig:
    """Shrink any preset so it runs on a laptop CPU in seconds.

    Every *structural* feature is preserved: 4 stages, taps, correction
    layers, loop block, verifier, MoE, three attention kinds, registers.
    Layer indices are rescaled proportionally.
    """
    base = base or centurion_100()
    s = n_layers / base.n_layers

    def L(x: int) -> int:
        return max(1, min(n_layers, round(x * s)))

    taps = tuple(L(t) for t in base.tap_layers)
    # keep the loop strictly inside stage C, after its correction layer
    loop_start = max(L(base.loop_start), taps[1] + 2)
    loop_end = max(loop_start + 1, L(base.loop_end))
    return replace(
        base,
        name=base.name + "-tiny",
        n_layers=n_layers,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        vocab_size=256,          # raw bytes: no tokenizer download needed
        max_seq_len=512,
        sliding_window=64,
        yarn_factor=1.0,
        yarn_original_ctx=512,
        linear_heads=4,
        linear_head_dim=32,
        latent_kv_dim=32 if base.latent_kv_dim else 0,
        dense_layers=(1,),
        dense_ffn_hidden=384,
        n_experts=16 if base.n_experts >= 256 else 8,
        n_shared_experts=base.n_shared_experts,
        top_k=4 if base.top_k >= 16 else 2,
        expert_hidden=64 if base.n_experts >= 256 else 128,
        n_registers=4,
        tap_layers=taps,
        correction_layers=tuple(t + 1 for t in taps),
        draft_top_k=8,
        verifier_layer=L(base.verifier_layer),
        loop_start=loop_start,
        loop_end=loop_end,
        mod_start_layer=taps[2] + 1,
    )


PRESETS = {
    "centurion-100": centurion_100,
    "centurion-x": centurion_x,
    "centurion-100-tiny": lambda: tiny(centurion_100()),
    "centurion-x-tiny": lambda: tiny(centurion_x()),
}


def get_config(name: str) -> CenturionConfig:
    try:
        return PRESETS[name]()
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}") from None
