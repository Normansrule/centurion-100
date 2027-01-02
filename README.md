<p align="center">
  <img src="media/banner.svg" alt="Centurion-100: a 100-layer Mixture-of-Experts transformer you can watch think" width="100%">
</p>

<p align="center">
  <a href="https://normansrule.github.io/centurion-100/"><b>🌐 Interactive website</b></a> ·
  <a href="https://github.com/Normansrule/centurion-100/releases/latest"><b>⬇ Desktop app (Windows · macOS · Linux)</b></a> ·
  <a href="GUIDE.md"><b>📖 How it works (guided tour)</b></a> ·
  <a href="#quick-start"><b>🐍 Run it in Python</b></a> ·
  <a href="UBUNTU.md"><b>🐧 Ubuntu commands</b></a> ·
  <a href="#centurion-x-the-even-better-option"><b>✨ Centurion-X</b></a>
</p>

<p align="center">
  <img alt="layers" src="https://img.shields.io/badge/layers-100-ffb547?style=flat-square">
  <img alt="params" src="https://img.shields.io/badge/parameters-567B%20total%20%2F%2053B%20active-c77dff?style=flat-square">
  <img alt="context" src="https://img.shields.io/badge/context-262k-3fd3ff?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-4ef0a0?style=flat-square">
</p>

**Centurion-100** is an *educational* large-language-model design: a 100-layer, sparse Mixture-of-Experts, hybrid-attention transformer whose every unusual part exists so you can **see** what deep networks do. It gives a guess partway up, reads and fixes its own draft, thinks twice on hard tokens, and tells you when it's probably wrong.

This repository contains:

| | What | Where |
|---|---|---|
| 🧠 | The full architecture in readable PyTorch. The **567B config is exact** (the parameter counter matches the spec to the digit), and the **same code runs at tiny size on a laptop CPU** | [`centurion/`](centurion) |
| ✨ | **Centurion-X**, an upgraded variant: same budget, 3.5× smaller long-context memory, sharper experts, deeper adaptive thinking | [`centurion/config.py`](centurion/config.py) |
| 🔬 | **Showcase functions**: logit lens, tap confidence, early exit, self-speculative decoding, draft-correction gates, expert usage, loop/verifier, ablation sweep | [`centurion/observe.py`](centurion/observe.py) |
| 🌐 | An **animated website** driven by real traces from a trained tiny model, with an interactive **3D tower** | [`docs/`](docs) |
| 🖥️ | A **desktop app** for Windows, macOS and Linux (works offline) | [`app/`](app) |

> **A note on scale.** Nobody can train 567B parameters on 20T tokens from a laptop. The full model here is a complete, checkable *design*: every tensor shape, every loss term, every budget number. The tiny presets keep **every mechanism** (4 stages, 3 taps, 3 correction layers, the loop block, the verifier, MoE, 3 attention kinds, memory registers, MTP heads) and shrink only the widths and the layer count, so you can train one in about 20 minutes and look inside it.

---

## The whole model in 3D

<p align="center">
  <img src="media/3d-spin.gif" alt="Spinning 3D render of the 100-layer Centurion tower" width="46%">
  <img src="media/3d-tower.png" alt="3D render of all 100 layers with taps, loop block and verifier labelled" width="52%">
</p>

Every layer is one slab. **Colour** is the stage (A–D), **shape** is the attention kind (wide = global, narrower = sliding-window, round = linear DeltaNet), and the small **lit tiles** on each slab are the experts the router picked for the current token. Tokens climb the residual-stream rail on the right; the **gold arms** are the taps at layers 25, 50 and 75; the **red paths** carry each tap's draft into its correction layer; the **purple ring** sends layers 56–65 round again on hard tokens; the **green gem** at layer 90 is the verifier. Orbit it yourself on the website or in the app (*Explore → Full-screen 3D tower*).

| Taps and correction | Loop block | LM head, MTP and verifier |
|---|---|---|
| <img src="media/3d-taps.png" alt="Close-up of taps and correction paths"> | <img src="media/3d-loop.png" alt="Close-up of the loop block"> | <img src="media/3d-top.png" alt="Close-up of the top of the tower"> |

### Build progress

<img src="media/3d-progress.png" alt="3D progress board: 11 of 13 milestones done" width="100%">

What exists today: the full architecture, the exact parameter count, tests and CI, both tiny models trained, the in-browser engine and Live lab, the website with its guide, the notebook and head atlas, a model that learned to add, and the v1.3.0 desktop app. Still open: turning on GitHub Pages so the site is live, and full-scale training (which needs a GPU cluster). The milestone list lives in [`web3d/src/tower3d.js`](web3d/src/tower3d.js); re-render with `node scripts/render_3d.js`.

---

## Live lab: the real model, running in your browser

<img src="media/lab.png" alt="Live lab: generating '12 + 7 = ' with the inspector open on one character" width="100%">

The website and the desktop app include the **trained tiny models themselves**, so nothing runs on a server. [`docs/assets/engine.js`](docs/assets/engine.js) is a line-by-line JavaScript port of [`centurion/model.py`](centurion/model.py), and [`tests/test_web_engine.py`](tests/test_web_engine.py) checks on every commit that it computes the same numbers as PyTorch. Type any prompt and every generated character is coloured by where it came from. Click a character to see:

- the final top-5 choice, and each tap's guess and confidence
- the **logit lens**: the guess after every layer and loop pass
- the experts each MoE layer picked, and Mixture-of-Depths skips (Centurion-X)
- **attention** from the newest position, for any layer and head, including how much went to the memory registers
- the halting head after each loop pass, the verifier's risk, and whether it forced a rethink

Then switch mechanisms off: early exit, the verifier rethink and draft-and-correct. You can also force 1–3 loop passes, skip any layer, or change the exit threshold and temperature. **Speculative decoding** shows TAP-2's drafts being accepted or struck out, and **Compare** runs Centurion-100 and Centurion-X on the same prompt:

<img src="media/lab-compare.png" alt="The two tiny models side by side on '12 + 7 = '" width="100%">

Neither tiny model can really add. Centurion-X happened to get this sum right, but it scores 0 of 30 on random two-digit sums, and Centurion-100 scores 2. What the lab shows is that both *know* when they are unsure: the tap confidences drop and the verifier flags the digits.

**Share a run:** *Copy link to this run* puts the model, prompt and every setting in the address, so whoever opens it sees the same experiment run, for example [Centurion-X with early exit off](https://normansrule.github.io/centurion-100/#lab?m=centurion-x-tiny&p=Tokyo%20is%20in&exit=0&ver=1&cor=1&pass=auto&abl=&thr=0.95&t=0&n=40). Keyboard: `/` jumps to the prompt, `g` generates, `s` runs speculative decoding, `c` compares, `←` `→` step the inspector through the characters and `Esc` stops.

## Think in 3D, and watch it learn

| Real tokens replayed through the tower | The same prompts at three points in training |
|---|---|
| <img src="media/think-3d.png" alt="3D tower replaying a real token: TAP-2 answered at layer 50"> | <img src="media/timeline.png" alt="Training timeline with held-out metrics and samples"> |

On the 3D page, **Think in 3D** runs the model and replays each character through the tower. The wave stops at the tap that answered, real expert picks light up, tap labels show their actual guesses and confidences, and the verifier gem turns red when it is worried. The **Watch it learn** section shows held-out loss, per-tap accuracy and early-exit rates, plus sample outputs at steps 500, 1,000 and 1,700 (and 1,500 for Centurion-X), with Centurion-X's full training-loss curve.

## The arithmetic lesson: teaching a 10M model to add

<img src="media/arith.png" alt="The arithmetic lesson: 10% before, 82% with more practice, 99% answering backwards, 100% showing its work" width="100%">

Before this lesson, the tiny model got two-digit sums right about 1 time in 10. Looking inside showed why: it got the *first* digit right 64% of the time but the *last* digit only 12%, about what guessing gives. We continued training with half of each batch turned into sums, in three formats, and kept 250 pairs out of every lesson for the exam:

| Lesson | The model writes | Right on 250 unpractised sums |
|---|---|---|
| Before | `38 + 47 = 85.` | 10% |
| More practice | `38 + 47 = 85.` | 82% |
| Answer backwards | `rev: 38 + 47 = 58.` | 99% |
| Show your work | `work: 38 + 47: 8+7=5 c1, 3+4+1=8 = 85.` | **100%** |

All four still get 100% on capitals and counting. The format matters as much as the practice: writing the work down turns one hard silent calculation into a chain of single-digit lookups. Two honest limits: none of them can add numbers from 50 to 99, which no lesson showed them. And our first exam accidentally hid every doubled digit such as 5 + 5, and then *every* format failed those sums. [GUIDE.md §16](GUIDE.md#16-the-arithmetic-lesson) has the full story. The show-your-work model is in the Live lab as **+ math lesson**.

```bash
python -m centurion train --resume checkpoints/Centurion-100-tiny.pt --arith work --steps 1000 --tag arith-work
python scripts/make_arith.py      # exam of all variants -> docs/data/arith.js
```

## Head atlas: what every attention head does

<img src="media/atlas.png" alt="Head atlas: 64 attention heads coloured by role, with one head's real attention map" width="100%">

The trained tiny model has 64 softmax-attention heads. The atlas measures where each one looks on held-out text and names it after the place it prefers most compared with chance. Click a head to see its real attention map on a sentence. About one head in five is a **previous-token head**, most of them in the first six layers. Most of the rest are broad mixers. There are no clean induction heads at this size (see [GUIDE.md §3](GUIDE.md#3-three-kinds-of-attention)).

## Hands-on notebook

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Normansrule/centurion-100/blob/main/notebooks/tour.ipynb)

[`notebooks/tour.ipynb`](notebooks/tour.ipynb) runs on a free Colab CPU or in local Jupyter, and needs no training. In ten short sections it generates with coloured exits, plots when the answer appears in the logit lens, reads the taps and verifier, removes layers one at a time, maps expert usage, measures speculative decoding, gives both models an honest exam (capitals 100%, counting 100%, two-digit sums under 10%) draws the head atlas and puts the math-lesson model through the same exam. The outputs are saved in the file, so it reads well on GitHub too.

## The guided tour

[**GUIDE.md**](GUIDE.md), also on the website as [Learn](https://normansrule.github.io/centurion-100/learn.html), explains every mechanism in 17 sections, with the maths and **worked examples using real numbers** from the trained model. It covers RMSNorm by hand, the delta rule on a 2-D memory, a router choosing experts, a logit-lens table for "Tokyo is in", the verifier catching a wrong sum, the parameter budget digit by digit, and the KV cache for 262k tokens. It ends with the arithmetic lesson, exercises and a 9-question quiz.

<img src="media/learn.png" alt="The Learn page" width="100%">

---

## The layer map

<img src="media/layer-map.svg" alt="Animated layer map: 100 layers in four stages" width="100%">

Layers follow a 5-beat rhythm: **sliding, sliding, linear, sliding, global**. That gives 60 sliding-window layers (4,096 tokens, cheap), 20 global layers (full 262k context, RoPE + YaRN) and 20 **gated DeltaNet** layers (a fixed 128×128 memory per head, constant cost however long the text). Layers 1–3 use a dense SwiGLU; layers 4–100 use MoE with 128 routed experts (top-8) + 1 shared.

| Stage | Layers | Job | Special layers |
|---|---|---|---|
| **A · Perception** | 1–25 | bytes → words → phrases, local grammar | ★ TAP-1 at L25 |
| **B · Composition** | 26–50 | entities, coreference, facts from context | ✚ correction at L26, ★ TAP-2 at L50 (also the speculative drafter) |
| **C · Reasoning** | 51–75 | multi-step inference | ✚ L51, ⟳ loop block L56–65, ★ TAP-3 at L75 |
| **D · Expression** | 76–100 | choose the words | ✚ L76, ◉ verifier at L90, ■ output at L100 |

## Showcase 1 · Logit lens: watch the guess form

<img src="media/logit-lens.svg" alt="Animated logit lens trace" width="100%">

Every layer *adds* to one shared residual stream, so you can decode that stream with the output head after **any** layer. The bars above are a **real trace** from `Centurion-100-tiny` (20 layers, trained on the built-in corpus). Early layers are unsure; by the first tap the answer usually appears; later layers sharpen it.

```bash
python -m centurion lens checkpoints/Centurion-100-tiny.pt "The capital of France is "
```

## Showcase 2 · Middle outputs and early exit

<img src="media/early-exit.svg" alt="Animated early exit: characters coloured by the tap that produced them" width="100%">

Taps at L25, L50 and L75 each predict the next token **and** a confidence. During generation, if a tap is confident enough (0.95 at TAP-2, 0.90 at TAP-3), the model stops there. Predictable text (counting, the alphabet) exits early; hard tokens use the full depth. The same taps power **self-speculative decoding**: TAP-2 drafts 4 tokens cheaply and one full pass verifies them all.

```bash
python -m centurion generate  checkpoints/Centurion-100-tiny.pt "count: 41 42 "
python -m centurion speculate checkpoints/Centurion-100-tiny.pt "abc: def"
```

## Showcase 3 · Draft and correct

<img src="media/draft-correct.svg" alt="Animated draft-and-correct mechanism" width="100%">

At L26, L51 and L76 the previous tap's top-16 guesses are blended into one **soft draft embedding** `e_draft = Σ pᵢ · Embedding[tokenᵢ]` and added to the stream through a learned gate that starts near zero (σ(−4) ≈ 0.018). The next stage then learns "what's wrong with this draft and how do I fix it?" The draft at position *t* uses only position *t*, so there's no leakage from the future (checked by `tests/test_model.py::test_causality`).

## Showcase 4 · Which experts did the work?

<img src="media/moe.svg" alt="Animated mixture-of-experts routing" width="100%">

A **sigmoid** router scores all experts for each token and the top-k win. Load balancing is **auxiliary-loss-free**: a non-learned bias, used only for choosing experts, is nudged toward under-used experts after each step (`MoE.update_bias`). A tiny sequence-level balance loss and a router z-loss remain as safety nets. `depth_report()` returns a per-layer histogram of expert usage.

## Showcase 5 · Think twice, and know when you're wrong

<img src="media/loop-verifier.svg" alt="Animated loop block and verifier" width="100%">

Layers 56–65 form a **loop block**. After L65 a halting head outputs `p_halt`; if it's below 0.5 the block runs again with a "pass 2" embedding added. During training, the pass count is random (1 or 2) and a small ponder cost discourages needless passes. The **verifier** at L90 is trained to predict *"is my final answer wrong?"*. At inference, high risk triggers another loop pass or a lower temperature.

```bash
python -m centurion report checkpoints/Centurion-100-tiny.pt "17 + 25 = "   # taps, gates, verifier, loop, experts
python -m centurion ablate checkpoints/Centurion-100-tiny.pt "The cow says moo."   # zero one layer at a time
```

---

## Quick start

```bash
git clone https://github.com/Normansrule/centurion-100 && cd centurion-100
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or any torch build
pip install -e .

python -m centurion info                                   # the 567B budget, KV cache and layer map
python -m centurion info --preset centurion-x              # the upgraded variant
python -m centurion train --preset centurion-100-tiny      # ~20 min on a laptop CPU
python -m centurion lens checkpoints/Centurion-100-tiny.pt "The capital of France is "
python -m centurion export checkpoints/Centurion-100-tiny.pt   # refresh the website's traces
python scripts/make_media.py                               # refresh the README animations
python -m centurion webexport checkpoints/Centurion-100-tiny.pt --steps 1700   # weights for the in-browser Live lab
python scripts/make_learn.py                               # GUIDE.md → docs/learn.html (needs `pip install markdown`)
python scripts/make_heads.py                               # head atlas data → docs/data/heads.js
python scripts/make_notebook.py                            # rebuild and run notebooks/tour.ipynb
```

No time to train? The trained weights ship with the website, so `web:` loads them directly:

```bash
python -m centurion lens web:centurion-x-tiny "Tokyo is in "
```

Or from Python:

```python
from centurion.observe import logit_lens, generate, depth_report
from centurion.webexport import load_web       # the trained weights the website ships
from centurion.train import load               # or your own checkpoint

model = load_web("centurion-100-tiny")         # or load("checkpoints/Centurion-100-tiny.pt")
for row in logit_lens(model, "17 + 25 = "):
    print(row["layer"], row["top"][0])
print(generate(model, "count: 7 8 9 ")["steps"][:5])   # which tap produced each token
```

**Presets:** `centurion-100`, `centurion-x` (full size, for counting and inspection) · `centurion-100-tiny`, `centurion-x-tiny` (≈10M params, runnable).

## What's implemented, mapped to the spec

| Spec item | Code |
|---|---|
| d_model 7168, 56 query / 8 KV heads (GQA), head_dim 128, QK-Norm, sigmoid output gate | `SoftmaxAttention` |
| Sliding window 4096 (RoPE 10k) · global (RoPE 1M + YaRN ×64) · gated DeltaNet 32×[128×128] | `SoftmaxAttention`, `rope_frequencies`, `GatedDeltaNet` |
| Dense SwiGLU (L1–3, 18432) · MoE 128 routed + 1 shared, top-8, expert hidden 2048 | `SwiGLU`, `MoE` |
| Sigmoid router, aux-loss-free bias balancing, sequence balance loss, router z-loss | `MoE.forward`, `MoE.update_bias` |
| 64 memory registers prepended, dropped before every head | `CenturionModel.registers` |
| Pre-norm RMSNorm (FP32), depth-scaled init 0.02/√(2·100) | `RMSNorm`, `depth_scaled_init` |
| Taps at 25/50/75, per-tap RMSNorm, shared output head, confidence heads (trained with BCE on "is this tap right?") | `tap_norms`, `tap_conf` |
| Draft-and-correct at 26/51/76, top-16 soft draft, gate init ≈ 0 | `corr_proj`, `corr_gate` |
| Loop block 56–65, halting head, pass embedding, random passes in training | `forward` loop logic |
| Verifier at L90 (BCE target "final top token ≠ truth") | `verifier`, `centurion_loss` |
| Multi-token prediction t+2, t+3 (1 dense block each, shared head) | `CenturionModel.mtp` |
| Hyper-connections, Mixture-of-Depths (toggleable) | `hc_*`, `Block.mod` |
| Full loss: CE + taps + MTP + verifier + ponder + z-losses + balance; tap-weight decay | `centurion/losses.py` |
| Muon (2-D weights) + AdamW, warmup + WSD, clip 1.0, spike/NaN guards, checkpoints | `centurion/train.py` |
| Parameter budget & FP8 KV cache arithmetic | `centurion/params.py` |
| Logit lens, tap confidence, gates, attention entropy, expert histograms, loop rate, verifier risk, ablation | `centurion/observe.py` |

`python -m centurion info` reproduces the spec's budget:

```text
Centurion-100  ·  100 layers  ·  d_model 7168  ·  128 experts (top-8 + 1 shared)
total 567.75B   active/token 53.69B   (+5.21B per extra loop pass)   MTP heads 1.23B
KV cache @ 262,144 tokens (FP8): global 10.74 GB, sliding 503 MB, linear 21 MB
```

## Centurion-X: the even better option

Same 100 layers, same four-stage story, same ~567B budget. Each change makes a mechanism **easier to see** or **cheaper to run**, and each is a single config field, so you can switch them on one at a time and compare.

| | Centurion-100 | **Centurion-X** | Why it's better for learning |
|---|---|---|---|
| Experts | 128 × 2048, top-8, 1 shared | **256 × 1024, top-16, 2 shared** | Same FLOPs and size, but ~10²⁵ expert combinations instead of ~10¹², so specialisation is finer and shows up clearly in the histograms |
| Global-layer KV | full K/V | **512-wide latent** | KV cache at 262k drops from **11.3 GB → 3.2 GB** |
| Loop block | up to 2 passes | **up to 3 passes** | Watch adaptive computation spend more depth on harder tokens |
| Residual | 1 stream | **2 hyper-connected streams** | Learned 2×2 stream-mixing matrices per layer, inspectable |
| Late layers | always run | **Mixture-of-Depths in Stage D** | Easy tokens skip layers; compute follows difficulty |
| Tap training | cross-entropy | **+ self-distillation from the final layer** | Early exits agree with the full model more often |

```bash
python -m centurion info  --preset centurion-x
python -m centurion train --preset centurion-x-tiny
```

## The desktop app

Download from **[Releases](https://github.com/Normansrule/centurion-100/releases/latest)**:

| System | File |
|---|---|
| Windows 10/11 | `Centurion-Explorer-…-win-x64.exe` (installer), `…-portable.exe` (no install), arm64 build also included |
| macOS (Apple silicon & Intel) | `Centurion-Explorer-…-mac-universal.dmg` |
| Linux | `…-linux-x86_64.AppImage` (make executable, run) or `…-linux-amd64.deb` |

The app is the same explorer as the website, fully offline, with keyboard shortcuts (Ctrl/Cmd + 1…9) to jump between sections. At start-up it asks GitHub whether a newer release exists and offers to open the download page; it never installs anything by itself (**Help → Check for updates** does the same on demand, and `CENTURION_NO_UPDATE_CHECK=1` turns it off).

The website also works offline once visited: it installs as an app from the browser menu, and the Live lab keeps the model weights cached after the first load. Builds are unsigned: on macOS right-click → **Open** the first time; on Windows choose **More info → Run anyway**.

To build it yourself: `cd app && npm install && npm run dist`. To publish a new release, push a tag (`git tag v1.0.1 && git push --tags`) and the [release workflow](.github/workflows/release.yml) builds all three platforms.

## Repository layout

```text
centurion/        model, losses, training, params, showcase functions, CLI
configs/          centurion-100.json, centurion-x.json (every hyper-parameter)
tests/            spec-number checks, param-count == module, causality, loop/exit
docs/             the website (GitHub Pages), data/traces.json from a real run, sw.js for offline use
notebooks/        tour.ipynb, the hands-on notebook (scripts/make_notebook.py)
app/              Electron desktop app (ships docs/ inside)
media/            README animations: SVGs (scripts/make_media.py), 3D renders (scripts/render_3d.js), screenshots (scripts/render_screens.js)
logs/             training log of Centurion-X tiny (loss curve on the website)
GUIDE.md          the guided tour → docs/learn.html (scripts/make_learn.py)
web3d/            source of the 3D tower (three.js), bundled to docs/assets/tower3d.js
```

## License

MIT. Use it to teach, learn and tinker.
