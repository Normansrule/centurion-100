"""Generate the animated SVGs used in the README from real model traces.

    python scripts/make_media.py docs/data/traces.json media/

Pure CSS/SMIL animation, no JavaScript, so GitHub renders them inline.
"""
import json
import os
import sys
from html import escape

STAGE = ["#ffb547", "#3fd3ff", "#c77dff", "#4ef0a0"]
BG = "#07080d"
FONT = "font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
SANS = "font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif"


def tokshow(t):
    return escape(t)


def stage_of(layer, n):
    return min(3, (layer - 1) * 4 // n)


def svg(w, h, body, style=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            f'<style>{style}</style><rect width="{w}" height="{h}" rx="18" fill="{BG}"/>{body}</svg>')


# ---------------------------------------------------------------------------
def banner():
    w, h = 1200, 420
    bars, n = [], 100
    for l in range(1, n + 1):
        y = 395 - l * 3.6
        s = stage_of(l, n)
        wid = 230 + 50 * __import__("math").sin(l / n * 3.14159)
        x = 950 - wid / 2
        bars.append(f'<rect class="b" x="{x:.1f}" y="{y:.1f}" width="{wid:.1f}" height="2.2" rx="1" fill="{STAGE[s]}" style="animation-delay:{l * 0.025:.3f}s"/>')
    taps = ""
    for i, l in enumerate((25, 50, 75)):
        y = 395 - l * 3.6
        taps += (f'<rect x="1094" y="{y - 1:.1f}" width="18" height="3" fill="#f5d48a" class="tap" style="animation-delay:{l * 0.025:.2f}s"/>'
                 f'<text x="1118" y="{y + 4:.1f}" fill="#f5d48a" font-size="11" style="{FONT}">TAP-{i + 1}</text>')
    y90 = 395 - 90 * 3.6
    taps += (f'<rect x="1094" y="{y90 - 1:.1f}" width="18" height="3" fill="#ff5c7a"/>'
             f'<text x="1118" y="{y90 + 4:.1f}" fill="#ff5c7a" font-size="11" style="{FONT}">VERIFIER</text>')
    ly1, ly2 = 395 - 56 * 3.6, 395 - 65 * 3.6
    loop = (f'<path d="M818 {ly1:.0f} C 780 {ly1:.0f}, 780 {ly2:.0f}, 818 {ly2:.0f}" fill="none" stroke="#c77dff" stroke-width="2" class="dash"/>'
            f'<text x="776" y="{(ly1 + ly2) / 2 + 4:.0f}" fill="#c77dff" font-size="12" text-anchor="end" style="{FONT}">⟳ LOOP</text>')
    dots = "".join(
        f'<circle r="3.2" fill="{c}" cx="{905 + 22 * i}" cy="395"><animate attributeName="cy" values="395;35" dur="{3.2 + i * 0.4}s" begin="{i * 0.7}s" repeatCount="indefinite"/>'
        f'<animate attributeName="opacity" values="0;1;1;0" dur="{3.2 + i * 0.4}s" begin="{i * 0.7}s" repeatCount="indefinite"/></circle>'
        for i, c in enumerate(["#fff", "#f5d48a", "#3fd3ff", "#fff", "#c77dff"]))
    style = (".b{opacity:.18;animation:p 2.5s ease-in-out infinite}@keyframes p{0%,100%{opacity:.18}50%{opacity:.95}}"
             ".tap{animation:f 2.5s infinite}@keyframes f{50%{opacity:.2}}"
             ".dash{stroke-dasharray:5 7;animation:d 1s linear infinite}@keyframes d{to{stroke-dashoffset:-24}}"
             ".t{background:none}")
    body = (f'<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#fff"/><stop offset=".45" stop-color="#f5d48a"/>'
            f'<stop offset=".75" stop-color="#ffb547"/><stop offset="1" stop-color="#c77dff"/></linearGradient></defs>'
            f'<text x="60" y="110" fill="#f5d48a" font-size="15" letter-spacing="4" style="{FONT}">EDUCATIONAL LANGUAGE MODEL</text>'
            f'<text x="56" y="205" fill="url(#g)" font-size="80" font-weight="900" style="{SANS}">Centurion-100</text>'
            f'<text x="60" y="252" fill="#c5cae0" font-size="21" style="{SANS}">A 100-layer Mixture-of-Experts transformer</text>'
            f'<text x="60" y="282" fill="#c5cae0" font-size="21" style="{SANS}">you can watch think, layer by layer.</text>'
            + "".join(f'<g transform="translate({60 + i * 140},318)"><rect width="128" height="62" rx="12" fill="#121522" stroke="#262b40"/>'
                      f'<text x="14" y="30" fill="#fff" font-size="22" font-weight="700" style="{FONT}">{a}</text>'
                      f'<text x="14" y="50" fill="#8c93ad" font-size="12" style="{SANS}">{b}</text></g>'
                      for i, (a, b) in enumerate([("100", "layers"), ("567B", "parameters"), ("53B", "active / token"), ("262k", "context")]))
            + "".join(bars) + taps + loop + dots)
    return svg(w, h, body, style)


# ---------------------------------------------------------------------------
def layer_map():
    w, h = 1200, 300
    cell, gap = 40, 6
    body = ""
    sym = {"sliding": "▪", "global": "◆", "linear": "≈"}
    names = ["A · Perception", "B · Composition", "C · Reasoning", "D · Expression"]
    for s in range(4):
        body += f'<text x="{40 + s * 6.25 * (cell + gap) * 1.0:.0f}" y="44" fill="{STAGE[s]}" font-size="15" style="{SANS}">{names[s]} · L{s * 25 + 1}–{s * 25 + 25}</text>'
    pat = ["sliding", "sliding", "linear", "sliding", "global"]
    for l in range(1, 101):
        r, c = (l - 1) // 25, (l - 1) % 25
        x, y = 40 + c * (cell + gap), 64 + r * (cell + gap)
        s = stage_of(l, 100)
        tag = "★" if l in (25, 50, 75) else "✚" if l in (26, 51, 76) else "⟳" if 56 <= l <= 65 else "◉" if l == 90 else ""
        ch = tag or sym[pat[(l - 1) % 5]]
        fill = STAGE[s] if tag else STAGE[s] + "26"
        tc = "#0b0c12" if tag else STAGE[s]
        d = (l - 1) * 0.03 + r * 0.15
        body += (f'<g class="c" style="animation-delay:{d:.2f}s;transform-origin:{x + cell / 2}px {y + cell / 2}px">'
                 f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="7" fill="{fill}"/>'
                 f'<text x="{x + cell / 2}" y="{y + 26}" fill="{tc}" font-size="16" text-anchor="middle" font-weight="700">{ch}</text></g>')
    body += (f'<text x="40" y="270" fill="#8c93ad" font-size="14" style="{SANS}">▪ sliding window (60)   ◆ global (20)   ≈ linear DeltaNet (20)   '
             f'★ tap   ✚ correction   ⟳ loop block   ◉ verifier</text>')
    style = ".c{animation:pop 9s cubic-bezier(.3,1.6,.5,1) infinite;opacity:0}@keyframes pop{0%{opacity:0;transform:scale(.2)}6%,88%{opacity:1;transform:scale(1)}96%,100%{opacity:0;transform:scale(.6)}}"
    return svg(w, h, body, style)


# ---------------------------------------------------------------------------
def logit_lens(p, n_layers, taps):
    rows = [r for r in p["lens"] if r["pass_no"] == 1]
    w, h = 1200, 120 + 26 * len(rows)
    step, cycle = 0.22, 0.22 * len(rows) + 5
    body = (f'<text x="40" y="48" fill="#3fd3ff" font-size="14" letter-spacing="3" style="{FONT}">LOGIT LENS · REAL TRACE FROM THE TINY MODEL</text>'
            f'<text x="40" y="82" fill="#e9ecf5" font-size="22" style="{FONT}">“{escape(p["prompt"])}<tspan fill="#4ef0a0" font-weight="800">{tokshow(p["final"][0]["token"])}</tspan>”</text>')
    for i, r in enumerate(rows):
        y = 110 + i * 26
        t = r["top"][0]
        col = STAGE[stage_of(r["layer"], n_layers)]
        d = i * step
        width = max(4, 560 * t["p"])
        star = r["layer"] in taps
        alts = "  ".join(f'{escape(a["token"])} {a["p"]:.2f}' for a in r["top"][1:4])
        body += (f'<g class="r" style="animation-delay:{d:.2f}s">'
                 f'<text x="40" y="{y + 15}" fill="{col}" font-size="14" style="{FONT}">L{r["layer"]}{" ★" if star else ""}</text>'
                 f'<rect x="120" y="{y + 3}" width="560" height="15" rx="4" fill="#171b2b"/>'
                 f'<rect class="bar" x="120" y="{y + 3}" width="{width:.1f}" height="15" rx="4" fill="{col}" style="animation-delay:{d:.2f}s"/>'
                 f'<rect x="700" y="{y}" width="34" height="21" rx="5" fill="#171b2b" stroke="{"#f5d48a" if star else "#262b40"}"/>'
                 f'<text x="717" y="{y + 16}" fill="#fff" font-size="15" text-anchor="middle" style="{FONT}">{tokshow(t["token"])}</text>'
                 f'<text x="748" y="{y + 16}" fill="#8c93ad" font-size="13" style="{FONT}">{t["p"] * 100:.0f}%</text>'
                 f'<text x="808" y="{y + 16}" fill="#5f6a8c" font-size="12" style="{FONT}">{alts}</text></g>')
    pct = (len(rows) * step) / cycle * 100
    style = (f".r{{opacity:0;animation:in {cycle:.2f}s infinite}}@keyframes in{{0%{{opacity:0}}2%,96%{{opacity:1}}100%{{opacity:0}}}}"
             f".bar{{transform-box:fill-box;transform-origin:left;animation:grow {cycle:.2f}s cubic-bezier(.2,.8,.2,1) infinite}}"
             f"@keyframes grow{{0%{{transform:scaleX(0)}}6%,96%{{transform:scaleX(1)}}100%{{transform:scaleX(0)}}}}")
    return svg(w, h, body, style)


# ---------------------------------------------------------------------------
def early_exit(p):
    steps = p["generation"]["steps"]
    w, h = 1200, 290
    col = {"TAP-1": STAGE[0], "TAP-2": STAGE[1], "TAP-3": STAGE[2], "FINAL": STAGE[3]}
    x0 = 40 + 14.4 * len(p["prompt"])
    body = (f'<text x="40" y="48" fill="#c77dff" font-size="14" letter-spacing="3" style="{FONT}">EARLY EXIT · EACH CHARACTER COLOURED BY THE LAYER THAT PRODUCED IT</text>'
            f'<text x="40" y="112" fill="#8c93ad" font-size="24" style="{FONT}">{escape(p["prompt"])}</text>')
    cycle = 0.18 * len(steps) + 4
    for i, s in enumerate(steps):
        x = x0 + i * 14.4
        ch = " " if s["token"] == "␣" else s["token"]
        c = col[s["source"]]
        d = i * 0.18
        body += (f'<g class="t" style="animation-delay:{d:.2f}s"><rect x="{x - 1}" y="88" width="14.4" height="32" rx="3" fill="{c}" fill-opacity=".14"/>'
                 f'<text x="{x}" y="112" fill="{c}" font-size="24" style="{FONT}">{escape(ch)}</text>'
                 f'<rect x="{x + 1}" y="{255 - s["layers"] * 2.2:.1f}" width="11" height="{s["layers"] * 2.2:.1f}" rx="2" fill="{c}" fill-opacity=".8"/></g>')
    body += "".join(f'<rect x="{40 + i * 120}" y="140" width="12" height="12" rx="3" fill="{c}"/><text x="{58 + i * 120}" y="151" fill="{c}" font-size="13" style="{FONT}">{k}</text>'
                    for i, (k, c) in enumerate(col.items()))
    body += f'<text x="40" y="276" fill="#8c93ad" font-size="13" style="{SANS}">bars = layers used for that token (taller = deeper)</text>'
    style = f".t{{opacity:0;animation:a {cycle:.2f}s infinite}}@keyframes a{{0%{{opacity:0}}1.5%,95%{{opacity:1}}100%{{opacity:0}}}}"
    return svg(w, h, body, style)


# ---------------------------------------------------------------------------
def moe(n_experts=16, k=4):
    import random
    rng = random.Random(3)
    w, h = 1200, 300
    body = (f'<text x="40" y="48" fill="#c77dff" font-size="14" letter-spacing="3" style="{FONT}">MIXTURE OF EXPERTS · ROUTER PICKS TOP-K, ONE SHARED EXPERT ALWAYS RUNS</text>'
            f'<circle cx="90" cy="170" r="16" fill="#f5d48a"><animate attributeName="fill" values="#ffb547;#3fd3ff;#c77dff;#4ef0a0;#ffb547" dur="6s" repeatCount="indefinite"/></circle>'
            f'<text x="90" y="210" fill="#8c93ad" font-size="13" text-anchor="middle" style="{SANS}">token</text>'
            f'<path d="M108 170 H230" stroke="#f5d48a" stroke-width="2" class="dash"/>'
            f'<rect x="232" y="135" width="120" height="70" rx="14" fill="#171b2b" stroke="#c77dff"/>'
            f'<text x="292" y="168" fill="#c77dff" font-size="16" text-anchor="middle" style="{SANS}">router</text>'
            f'<text x="292" y="188" fill="#8c93ad" font-size="11" text-anchor="middle" style="{FONT}">sigmoid · top-{k}</text>')
    rounds = 4
    picks = [rng.sample(range(n_experts), k) for _ in range(rounds)]
    for e in range(n_experts):
        x, y = 480 + (e % 8) * 70, 90 + (e // 8) * 90
        body += f'<rect x="{x}" y="{y}" width="52" height="52" rx="10" fill="#241c33" stroke="#3a2d52"/>'
        for r, pk in enumerate(picks):
            if e in pk:
                body += f'<rect x="{x}" y="{y}" width="52" height="52" rx="10" fill="#c77dff" class="on" style="animation-delay:{r * 1.5}s"/>'
                body += f'<path d="M352 170 C 420 170, 420 {y + 26}, {x} {y + 26}" fill="none" stroke="#c77dff" stroke-width="1.6" class="ln" style="animation-delay:{r * 1.5}s"/>'
        body += f'<text x="{x + 26}" y="{y + 32}" fill="#e9ecf5" font-size="13" text-anchor="middle" style="{FONT}">E{e}</text>'
    body += (f'<rect x="480" y="262" width="542" height="24" rx="8" fill="#4ef0a0" fill-opacity=".16" stroke="#4ef0a0"/>'
             f'<text x="751" y="279" fill="#4ef0a0" font-size="13" text-anchor="middle" style="{SANS}">shared expert · always on</text>')
    style = (".on,.ln{opacity:0;animation:o 6s infinite}@keyframes o{0%,2%{opacity:0}5%,22%{opacity:1}25%,100%{opacity:0}}"
             ".dash,.ln{stroke-dasharray:5 7}.dash{animation:d 1s linear infinite}@keyframes d{to{stroke-dashoffset:-24}}")
    return svg(w, h, body, style)


# ---------------------------------------------------------------------------
def loop_verifier():
    w, h = 1200, 345
    cx, cy, R = 200, 192, 115
    labels = "".join(
        f'<text x="{cx + R * __import__("math").cos(-1.5708 + i * 0.6283):.1f}" y="{cy + R * __import__("math").sin(-1.5708 + i * 0.6283) + 4:.1f}" '
        f'fill="#fff" font-size="11" text-anchor="middle" style="{FONT}">L{56 + i}</text>' for i in range(10))
    body = (f'<text x="40" y="44" fill="#4ef0a0" font-size="14" letter-spacing="3" style="{FONT}">ADAPTIVE DEPTH · LOOP BLOCK L56–65 + VERIFIER AT L90</text>'
            f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="#1d2236" stroke-width="24"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="#c77dff" stroke-width="24" stroke-linecap="round" class="arc" transform="rotate(-90 {cx} {cy})"/>'
            + labels +
            f'<circle r="9" fill="#f5d48a"><animateMotion dur="2.5s" repeatCount="indefinite" path="M{cx} {cy - R} a{R} {R} 0 1 1 -0.1 0"/></circle>'
            f'<text x="{cx}" y="{cy - 2}" fill="#fff" font-size="26" font-weight="800" text-anchor="middle" style="{FONT}">'
            f'<tspan>pass 1</tspan><animate attributeName="opacity" values="1;1;0;0" keyTimes="0;.49;.5;1" dur="5s" repeatCount="indefinite"/></text>'
            f'<text x="{cx}" y="{cy - 2}" fill="#c77dff" font-size="26" font-weight="800" text-anchor="middle" opacity="0" style="{FONT}">pass 2'
            f'<animate attributeName="opacity" values="0;0;1;1" keyTimes="0;.49;.5;1" dur="5s" repeatCount="indefinite"/></text>'
            f'<text x="{cx}" y="{cy + 22}" fill="#8c93ad" font-size="12" text-anchor="middle" style="{SANS}">same 10 layers, run again</text>')
    bars = [("halting head after pass 1 · p(halt)", "#c77dff", 0.31, "→ think again"),
            ("halting head after pass 2 · p(halt)", "#c77dff", 0.82, "→ done"),
            ("verifier at L90 · p(answer is wrong)", "#ff5c7a", 0.12, "→ confident")]
    for i, (lbl, c, v, note) in enumerate(bars):
        y = 95 + i * 72
        body += (f'<text x="420" y="{y}" fill="#c5cae0" font-size="15" style="{SANS}">{lbl}</text>'
                 f'<rect x="420" y="{y + 12}" width="560" height="18" rx="9" fill="#171b2b"/>'
                 f'<rect x="420" y="{y + 12}" width="{560 * v}" height="18" rx="9" fill="{c}" class="g" style="animation-delay:{i * 1.2}s"/>'
                 f'<text x="1000" y="{y + 26}" fill="{c}" font-size="14" style="{FONT}">{v:.2f} {note}</text>')
    body += f'<text x="420" y="325" fill="#8c93ad" font-size="13" style="{SANS}">illustrative values · 100 distinct layers → up to 110 layer-passes on hard tokens (120 in Centurion-X)</text>'
    style = (f".arc{{stroke-dasharray:{6.283 * R:.0f};animation:a 2.5s linear infinite}}@keyframes a{{from{{stroke-dashoffset:{6.283 * R:.0f}}}to{{stroke-dashoffset:0}}}}"
             ".g{transform-box:fill-box;transform-origin:left;animation:g 5s cubic-bezier(.2,.8,.2,1) infinite}@keyframes g{0%{transform:scaleX(0)}20%,90%{transform:scaleX(1)}100%{transform:scaleX(0)}}")
    return svg(w, h, body, style)


# ---------------------------------------------------------------------------
def draft_correct():
    w, h = 1200, 300
    import math
    cands = [("P", .46), ("R", .21), ("L", .14), ("B", .11), ("M", .08)]
    body = f'<text x="40" y="44" fill="#ffb547" font-size="14" letter-spacing="3" style="{FONT}">DRAFT AND CORRECT · THE MODEL READS ITS OWN ROUGH DRAFT</text>'
    body += f'<text x="40" y="82" fill="#8c93ad" font-size="14" style="{SANS}">1 · TAP top-16 guesses</text>'
    for i, (t, p) in enumerate(cands):
        y = 100 + i * 30
        body += (f'<rect x="40" y="{y}" width="26" height="22" rx="5" fill="#171b2b"/><text x="53" y="{y + 16}" fill="#fff" font-size="14" text-anchor="middle" style="{FONT}">{t}</text>'
                 f'<rect x="76" y="{y + 5}" width="{260 * p:.0f}" height="12" rx="3" fill="#3fd3ff" class="g" style="animation-delay:{i * .15}s"/>'
                 f'<text x="{84 + 260 * p:.0f}" y="{y + 16}" fill="#8c93ad" font-size="12" style="{FONT}">{p:.2f}</text>')
    body += f'<text x="420" y="82" fill="#8c93ad" font-size="14" style="{SANS}">2 · e_draft = Σ pᵢ · Embedding[tokenᵢ]</text>'
    for i, (t, p) in enumerate(cands):
        pts = " ".join(f"{420 + j * 5},{175 + 24 * math.sin(j * (0.3 + i * .11) + i) * math.cos(j * 0.04 * (i + 1)) + (i - 2) * 9:.1f}" for j in range(65))
        body += f'<polyline points="{pts}" fill="none" stroke="hsl({200 + i * 30},90%,65%)" stroke-width="1.5" class="w"/>'
    mix = " ".join(f"{420 + j * 5},{175 + sum(p * 24 * math.sin(j * (0.3 + i * .11) + i) * math.cos(j * 0.04 * (i + 1)) for i, (_, p) in enumerate(cands)) * 1.6:.1f}" for j in range(65))
    body += f'<polyline points="{mix}" fill="none" stroke="#f5d48a" stroke-width="3.5" class="m"/>'
    body += (f'<path d="M750 175 H835" stroke="#f5d48a" stroke-width="2" class="dash"/>'
             f'<circle cx="870" cy="175" r="32" fill="#121522" stroke="#f5d48a" stroke-width="2"/>'
             f'<text x="870" y="171" fill="#f5d48a" font-size="13" text-anchor="middle" style="{FONT}">gate</text>'
             f'<text x="870" y="190" fill="#fff" font-size="14" text-anchor="middle" style="{FONT}">σ≈.02→</text>'
             f'<path d="M902 175 H1000" stroke="#f5d48a" stroke-width="2" class="dash"/>'
             f'<rect x="1005" y="70" width="16" height="210" rx="8" fill="url(#s)"/>'
             f'<defs><linearGradient id="s" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#ffb547"/><stop offset="1" stop-color="#4ef0a0"/></linearGradient></defs>'
             f'<text x="1040" y="170" fill="#e9ecf5" font-size="14" style="{SANS}">residual</text><text x="1040" y="188" fill="#e9ecf5" font-size="14" style="{SANS}">stream</text>'
             f'<text x="420" y="275" fill="#f5d48a" font-size="15" style="{FONT}">h ← h + gate · W_c [e_draft ; confidence]   at L26, L51, L76</text>')
    style = (".w{animation:w 5s infinite}@keyframes w{0%,20%{opacity:.9}55%,100%{opacity:.08}}"
             ".m{stroke-dasharray:900;animation:m 5s infinite}@keyframes m{0%,25%{stroke-dashoffset:900}60%,100%{stroke-dashoffset:0}}"
             ".g{transform-box:fill-box;transform-origin:left;animation:g 5s infinite}@keyframes g{0%{transform:scaleX(0)}12%,100%{transform:scaleX(1)}}"
             ".dash{stroke-dasharray:5 7;animation:d 1s linear infinite}@keyframes d{to{stroke-dashoffset:-24}}")
    return svg(w, h, body, style)


def main(traces, out):
    os.makedirs(out, exist_ok=True)
    T = json.load(open(traces))
    cfg = T["tiny_config"]
    files = {
        "banner.svg": banner(),
        "layer-map.svg": layer_map(),
        "logit-lens.svg": logit_lens(T["prompts"][0], cfg["n_layers"], cfg["tap_layers"]),
        "early-exit.svg": early_exit(T["prompts"][1]),
        "moe.svg": moe(16, 4),
        "loop-verifier.svg": loop_verifier(),
        "draft-correct.svg": draft_correct(),
    }
    for name, s in files.items():
        with open(os.path.join(out, name), "w") as f:
            f.write(s)
        print("wrote", name, len(s) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/data/traces.json", sys.argv[2] if len(sys.argv) > 2 else "media")
