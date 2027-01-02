"""Command line: python -m centurion <command>

  info      [--preset P]                 parameter budget, KV cache, layer map
  train     [--preset P] [--steps N]     train a tiny model on the built-in corpus
  lens      CKPT "text"                  logit lens: the guess after every layer
  report    CKPT "text"                  taps, gates, verifier, loop, experts
  generate  CKPT "text"                  generate with early exit + adaptive loop
  speculate CKPT "text"                  self-speculative decoding with TAP-2
  ablate    CKPT "text"                  zero one layer at a time, measure damage
  export    CKPT [--out docs/data/traces.json]   traces for the website / app
"""
from __future__ import annotations

import argparse
import os
import json
import sys

from .config import PRESETS, get_config
from .params import count, human, human_bytes, kv_cache_bytes

C = dict(a="\033[38;5;214m", b="\033[38;5;45m", c="\033[38;5;171m", d="\033[38;5;84m",
         dim="\033[2m", bold="\033[1m", r="\033[0m")
STAGE_COL = [C["a"], C["b"], C["c"], C["d"]]


def bar(p, width=24):
    n = int(round(p * width))
    return "█" * n + "░" * (width - n)


def cmd_info(a):
    cfg = get_config(a.preset)
    r = count(cfg)
    print(f"{C['bold']}{cfg.name}{C['r']}  ·  {cfg.n_layers} layers  ·  d_model {cfg.d_model}  ·  "
          f"{cfg.n_experts} experts (top-{cfg.top_k} + {cfg.n_shared_experts} shared)")
    print(f"total {human(r['total'])}   active/token {human(r['active'])}   "
          f"(+{human(r['active_loop_extra_per_pass'])} per extra loop pass)   MTP heads {human(r['mtp'])}")
    for k, v in r["groups"].items():
        if v:
            print(f"  {k:32s} {human(v):>9s}  {bar(v / r['total'], 30)}")
    kv = kv_cache_bytes(cfg, cfg.max_seq_len)
    print(f"KV cache @ {cfg.max_seq_len:,} tokens (FP8):",
          ", ".join(f"{k} {human_bytes(v)}" for k, v in kv.items()))
    print("\nlayer map:")
    sym = dict(sliding="▪", global_="◆", linear="≈")
    line = ""
    for row in cfg.layer_map():
        s = "ABCD".index(row["stage"][0])
        ch = {"sliding": "▪", "global": "◆", "linear": "≈"}[row["attention"]]
        if "CORRECTION" in row["tags"]:
            ch = "✚"
        if any(t.startswith("TAP") for t in row["tags"]):
            ch = "★"
        if "VERIFIER" in row["tags"]:
            ch = "◉"
        if "LOOP" in row["tags"]:
            ch = "⟳"
        line += STAGE_COL[s] + ch + C["r"]
        if row["layer"] % 25 == 0:
            print("  " + line + f"  {C['dim']}{row['stage']}{C['r']}")
            line = ""
    if line:
        print("  " + line)
    print(f"  {C['dim']}▪ sliding  ◆ global  ≈ linear(DeltaNet)  ★ tap  ✚ correction  ⟳ loop  ◉ verifier{C['r']}")


def cmd_train(a):
    from .train import train
    train(preset=a.preset, steps=a.steps, batch=a.batch, seq=a.seq, out=a.out, resume=a.resume,
          arith=a.arith, tag=a.tag, threads=a.threads)


def _model(path):
    """A checkpoint path, or `web:centurion-100-tiny` / `web:centurion-x-tiny` for the
    trained weights that ship with the website (no training needed)."""
    if path.startswith("web:"):
        from .webexport import load_web
        return load_web(path[4:])
    from .train import load
    return load(path)


def cmd_lens(a):
    from .observe import logit_lens
    m = _model(a.ckpt)
    for row in logit_lens(m, a.text):
        t = row["top"][0]
        s = m.cfg.stage_of(row["layer"])
        col = STAGE_COL["ABCD".index(s[0])]
        tag = f" (pass {row['pass_no']})" if row["pass_no"] > 1 else ""
        alts = "  ".join(f"{x['token']}:{x['p']:.2f}" for x in row["top"][1:4])
        print(f"{col}L{row['layer']:>3}{tag:9s}{C['r']} {bar(t['p'])} {t['token']!s:>3} {t['p']:.2f}   {C['dim']}{alts}{C['r']}")


def cmd_report(a):
    from .observe import depth_report
    print(json.dumps(depth_report(_model(a.ckpt), a.text), indent=1, default=str)[:6000])


def cmd_generate(a):
    from .observe import generate
    r = generate(_model(a.ckpt), a.text, max_new=a.n, temperature=a.temperature)
    col = {"TAP-1": C["a"], "TAP-2": C["b"], "TAP-3": C["c"], "FINAL": C["d"]}
    print(a.text, end="")
    for s in r["steps"]:
        t = s["token"].replace("␣", " ").replace("⏎", "\n")
        u = "\033[4m" if s["loop_passes"] and s["loop_passes"] > 1 else ""
        print(col[s["source"]] + u + t + C["r"], end="", flush=True)
    print(f"\n{C['dim']}colour = where the token came from: {C['a']}TAP-1 {C['b']}TAP-2 {C['c']}TAP-3 "
          f"{C['d']}FINAL{C['r']}{C['dim']}; underlined = looped twice.  compute saved: "
          f"{r['compute_saved'] * 100:.0f}%{C['r']}")


def cmd_speculate(a):
    from .observe import speculative_decode
    print(json.dumps(speculative_decode(_model(a.ckpt), a.text, max_new=a.n), indent=1))


def cmd_ablate(a):
    from .observe import ablation_sweep
    rows = ablation_sweep(_model(a.ckpt), a.text)
    mx = max(abs(r["delta_loss"]) for r in rows) or 1
    for r in rows:
        print(f"L{r['layer']:>3} {bar(max(0, r['delta_loss']) / mx, 40)} {r['delta_loss']:+.3f}")


def cmd_export(a):
    from .export import export
    export(a.ckpt, a.out)


def cmd_webexport(a):
    from .webexport import export_web
    path = export_web(a.ckpt, a.out, a.steps, key=a.key)
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="centurion", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("info"); s.add_argument("--preset", default="centurion-100", choices=sorted(PRESETS)); s.set_defaults(f=cmd_info)
    s = sub.add_parser("train"); s.add_argument("--preset", default="centurion-100-tiny", choices=sorted(PRESETS))
    s.add_argument("--steps", type=int, default=600); s.add_argument("--batch", type=int, default=16)
    s.add_argument("--seq", type=int, default=96); s.add_argument("--out", default="checkpoints")
    s.add_argument("--resume", default=None, help="continue training from a checkpoint")
    s.add_argument("--arith", default=None, choices=["plain", "reversed", "work"],
                   help="arithmetic lesson: half the lines become sums in this format (see centurion/corpus.py)")
    s.add_argument("--tag", default=None, help="suffix for the saved checkpoint name")
    s.add_argument("--threads", type=int, default=None); s.set_defaults(f=cmd_train)
    for name, fn in (("lens", cmd_lens), ("report", cmd_report), ("generate", cmd_generate),
                     ("speculate", cmd_speculate), ("ablate", cmd_ablate)):
        s = sub.add_parser(name); s.add_argument("ckpt"); s.add_argument("text")
        s.add_argument("-n", type=int, default=60); s.add_argument("--temperature", type=float, default=0.0)
        s.set_defaults(f=fn)
    s = sub.add_parser("export"); s.add_argument("ckpt"); s.add_argument("--out", default="docs/data/traces.json"); s.set_defaults(f=cmd_export)
    s = sub.add_parser("webexport", help="write the weights as docs/data/model-<name>.js for the in-browser lab")
    s.add_argument("ckpt"); s.add_argument("--out", default=None); s.add_argument("--steps", type=int, default=None)
    s.add_argument("--key", default=None, help="name the site loads it by, e.g. centurion-100-tiny-math")
    s.set_defaults(f=cmd_webexport)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
