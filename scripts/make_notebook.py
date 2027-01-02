"""Build and run notebooks/tour.ipynb: a hands-on tour of the trained tiny models.

    pip install nbformat nbconvert ipykernel matplotlib
    python scripts/make_notebook.py           # writes the notebook with outputs

The notebook needs no training: it loads the weights the website ships
(docs/data/model-*.js) with centurion.webexport.load_web.
"""
import os
import sys

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "Normansrule/centurion-100"

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
    md(f"""# Centurion, hands on

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO}/blob/main/notebooks/tour.ipynb)

This notebook pokes at the two **trained** tiny models: Centurion-100 tiny and Centurion-X tiny. Each has 20 layers and about 10M parameters, and was trained for about an hour on a laptop CPU using a small synthetic corpus of facts, sums, counting and the alphabet. You need no GPU and no training: the weights are the same ones the website runs.

Each section asks a question about how the model works, answers it with real numbers, and ends with something for you to try."""),
    code(f"""# On Colab this fetches the code; locally it just uses the repo you're in.
import os, sys
if 'google.colab' in sys.modules and not os.path.exists('centurion-100'):
    !git clone -q --depth 1 https://github.com/{REPO}
    %cd centurion-100
    !pip -q install -e .
elif os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')
sys.path.insert(0, os.getcwd())

import torch, numpy as np, matplotlib.pyplot as plt
from IPython.display import HTML, display
from centurion.webexport import load_web
from centurion import observe
torch.set_grad_enabled(False)
plt.rcParams.update({{'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False}})"""),
    md("## 1 · Load the trained models\n\n`load_web` rebuilds a full PyTorch `CenturionModel` from the website's weight file. The big matrices were stored as 8-bit integers with one scale per row, so these are the exact weights the browser uses."),
    code("""models = {name: load_web(name) for name in ['centurion-100-tiny', 'centurion-x-tiny']}
for name, m in models.items():
    c = m.cfg
    print(f"{c.name:20s} {m.num_params()/1e6:5.1f}M params · {c.n_layers} layers · {c.n_experts} experts, top-{c.top_k} · taps at {c.tap_layers} · trained {m.steps} steps")
m = models['centurion-100-tiny']"""),
    md("## 2 · Generate, and see who answered\n\nEvery character is produced by one of four exits: TAP-1/2/3 if a tap was confident enough to stop early, or the full model. `observe.generate` records which, how many layers ran, how many loop passes, and the verifier's risk."),
    code("""COL = {'TAP-1': '#ffb547', 'TAP-2': '#3fd3ff', 'TAP-3': '#c77dff', 'FINAL': '#4ef0a0'}
def show(r):
    spans = ''.join(f"<span style='color:{COL[s['source']]};{'text-decoration:underline;' if s['loop_passes'] > 1 else ''}' title='{s['source']} · {s['layers']} layers · risk {s['verifier_risk']}'>{s['token'].replace('⏎', '↵<br>').replace('␣', '&nbsp;')}</span>" for s in r['steps'])
    display(HTML(f"<div style='font:15px monospace;background:#0d0f18;color:#888;padding:10px;border-radius:8px'>{r['prompt']}{spans}"
                 f"<div style='font-size:11px;margin-top:6px'>compute saved by early exit: {r['compute_saved']:.0%} · underlined = looped twice</div></div>"))

for p in ['The capital of France is', 'count: 41 42 ', 'Tokyo is in', '12 + 7 = ']:
    show(observe.generate(m, p, 30))"""),
    md("Easy, predictable characters (the counting, the end of a word) tend to leave early at a tap. Facts and sums need the whole stack, and the sum often triggers a second loop pass.\n\n**Try:** change the prompt to `abc: ` or `The owl says`."),
    md("## 3 · Logit lens: when does the answer appear?\n\nThe output head can read the residual stream after **any** layer. Here is the probability of the final answer at each layer, for the last position of several prompts."),
    code("""def answer_curve(model, prompt):
    lens = observe.logit_lens(model, prompt, k=50)
    final = lens[-1]['top'][0]['token']
    ys = [next((t['p'] for t in row['top'] if t['token'] == final), 0.0) for row in lens]
    xs = [row['layer'] + (0.5 if row['pass_no'] > 1 else 0) for row in lens]
    return xs, ys, final

fig, ax = plt.subplots(figsize=(8, 3.6))
for p in ['The capital of France is ', 'count: 41 42 4', 'abc: fgh', 'The cow says ', '12 + 7 = ']:
    xs, ys, fin = answer_curve(m, p)
    ax.plot(xs, ys, marker='o', ms=3, label=f"{p!r} → {fin!r}")
for t in m.cfg.tap_layers: ax.axvline(t, color='gray', ls=':', lw=1)
ax.set_xlabel('layer (dotted = taps)'); ax.set_ylabel('p(final answer)'); ax.legend(fontsize=7, loc='lower right'); ax.set_ylim(0, 1.02)
plt.show()"""),
    md("Counting, the alphabet, animal sounds and even the capital are settled by layer 5, the first tap, so the remaining 15 layers add almost nothing for them. The sum is the odd one out: it never gets confident, and its final answer is wrong (12 + 7 is 19, the model starts with a 2). That gap between easy and hard characters is exactly what early exit exploits.\n\n**Try:** `answer_curve(models['centurion-x-tiny'], '12 + 7 = ')`."),
    md("## 4 · Taps and the verifier\n\n`depth_report` shows each tap's guess, its confidence head, whether it agrees with the final answer, and the verifier's risk score."),
    code("""for p in ['The capital of Italy is ', 'count: 7 8 9 1', '23 + 45 = ']:
    r = observe.depth_report(m, p)
    print(f"{p!r:28s} final={r['final'][0]['token']!r} ({r['final'][0]['p']:.2f})  risk={r.get('verifier_risk', float('nan')):.2f}")
    for t in r['taps']:
        print(f"    TAP-{t['tap']} @L{t['layer']:<2d} conf {t['confidence']:.2f}  guess {t['top'][0]['token']!r}  {'agrees' if t['agrees_with_final'] else 'DISAGREES'}")"""),
    md("## 5 · Break it: which layers matter?\n\n`ablation_sweep` removes one layer at a time and measures how much the loss on the prompt goes up."),
    code("""fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for ax, (name, mm) in zip(axes, models.items()):
    r = observe.ablation_sweep(mm, 'The capital of France is Paris. Tokyo is in Japan.')
    kinds = ['#5b6280' if b.attn.__class__.__name__ == 'GatedDeltaNet' else '#3fd3ff' for b in mm.blocks]
    ax.bar([x['layer'] for x in r], [x['delta_loss'] for x in r], color=kinds)
    ax.set_yscale('log'); ax.set_title(name, fontsize=10); ax.set_xlabel('layer removed')
axes[0].set_ylabel('loss increase (log)'); plt.show()"""),
    md("Layer 1 is by far the most important, because everything downstream depends on it. Grey bars are the gated-DeltaNet (linear attention) layers. Many late layers can be removed almost for free (a missing bar means the loss changed by less than 0.001, or even dropped), which is why early exit works.\n\n**Try:** ablate on a sum instead: `observe.ablation_sweep(m, '12 + 7 = 19.')`."),
    md("## 6 · Experts\n\nEach MoE layer routes every token to its top-k experts. How evenly is the work spread?"),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
text = 'The capital of France is Paris. count: 1 2 3 4 5. The cow says moo. 12 + 7 = 19.'
for ax, (name, mm) in zip(axes, models.items()):
    u = observe.expert_usage(mm, text)
    layers = sorted(u, key=int); M = np.array([u[l] for l in layers], float)
    im = ax.imshow(M / M.sum(1, keepdims=True), aspect='auto', cmap='magma')
    ax.set_yticks(range(len(layers)), [f'L{l}' for l in layers], fontsize=6); ax.set_xlabel('expert'); ax.set_title(name, fontsize=10)
plt.colorbar(im, ax=axes, label='share of routed tokens'); plt.show()"""),
    md("In Centurion-100, aux-loss-free balancing keeps every expert busy in every layer. Centurion-X has twice as many, smaller experts and routes each token to 4 of them; its late layers are pickier, with a few experts taking most of this text, a hint that they have specialised.\n\n**Try:** run `expert_usage` on just digits (`'12 + 7 = 19. 3 + 4 = 7.'`) and see whether some experts specialise."),
    md("## 7 · Speculative decoding\n\nThe early tap drafts several characters cheaply; one full pass checks them all at once. When the drafts are right, you get several characters per full pass."),
    code("""for name, mm in models.items():
    for p in ['count: 41 42 ', 'abc: def', 'The capital of Spain is ']:
        r = observe.speculative_decode(mm, p, 30)
        print(f"{name:20s} {p!r:28s} accepted {r['acceptance']:.0%} · {r['tokens_per_full_pass']:.1f} chars per full pass")"""),
    md("## 8 · How good are they, honestly?\n\nA quick exam on prompts the corpus generator can produce."),
    code("""import random
from centurion.corpus import FACTS
rng = random.Random(7)
def exam(mm):
    caps = sum(observe.generate(mm, f'The capital of {n} is ', len(c))['text'].startswith(c) for c, n in FACTS)
    sums = 0
    for _ in range(30):
        a, b = rng.randrange(50), rng.randrange(50)
        sums += observe.generate(mm, f'{a} + {b} = ', len(str(a + b)))['text'].startswith(str(a + b))
    cnt = sum(observe.generate(mm, f'count: {s} {s+1} ', len(str(s + 2)))['text'].startswith(str(s + 2)) for s in range(10, 70, 6))
    return caps / len(FACTS), sums / 30, cnt / 10
for name, mm in models.items():
    c, s, k = exam(mm)
    print(f"{name:20s} capitals {c:.0%} · counting {k:.0%} · two-digit sums {s:.0%}")"""),
    md("Recall and patterns are easy; arithmetic is not. At this size and with an hour of training, the models memorise facts but have not learned to add. That is a nice reminder that the *architecture* (taps, loops, verifier) can show **where** the model is unsure, but it cannot invent skill the training never gave it."),
    md("## 9 · The head atlas\n\nWhere does each attention head look? `scripts/make_heads.py` measures this (the site has an interactive version). Here is the summary."),
    code("""import json
H = json.loads(open('docs/data/heads.js').read().split('=', 1)[1].rstrip().rstrip(';'))
ROLE = {'previous': '#ffb547', 'self': '#f5d48a', 'register': '#c77dff', 'induction': '#ff5c7a', 'same': '#4ef0a0', 'line': '#3fd3ff', 'broad': '#3a4060'}
fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
for ax, (name, a) in zip(axes, H.items()):
    for h in a['heads']:
        ax.add_patch(plt.Rectangle((h['head'], h['layer'] - 0.4), 0.85, 0.8, color=ROLE[h['role']]))
    ax.set_xlim(-0.2, 4); ax.set_ylim(20.6, 0.4); ax.set_xticks([]); ax.set_yticks([1, 5, 10, 15, 20]); ax.set_ylabel('layer'); ax.set_title(name, fontsize=10)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c, label=k) for k, c in ROLE.items() if any(r for a in H.values() for r in [a['roles'][k]])], loc='lower center', ncol=4, fontsize=8)
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.show()"""),
    md("## 10 · The arithmetic lesson\n\nSection 8 showed the models can't add. `centurion-100-tiny-math` is the same network after a 1,000-step lesson in which it writes out the column addition. None of these sums were in the lesson (see `centurion.corpus.held_out`)."),
    code("""from centurion.corpus import held_out, sum_prompt
math = load_web('centurion-100-tiny-math')
test = [(a, b) for a in range(50) for b in range(50) if held_out(a, b)][::25]
for a, b in test[:6]:
    r = observe.generate(math, sum_prompt(a, b, 'work'), 26)
    print(f"{a} + {b}:  {r['text'].splitlines()[0]}")
ok = sum(observe.generate(math, sum_prompt(a, b, 'work'), 26)['text'].split('.')[0].split('=')[-1].strip() == str(a + b) for a, b in test)
print(f"\\n{ok} of {len(test)} unpractised sums right. Before the lesson: about 1 in 10.")
print('And beyond what it was taught:', observe.generate(math, sum_prompt(73, 58, 'work'), 26)['text'].splitlines()[0], '(73 + 58 = 131)')"""),
    md("Every step is a single-digit fact, and the final answer is a copy. But look at the last line: it never saw a tens digit above 4, and it cannot invent the rule for bigger numbers. GUIDE.md §16 explains both results.\n\n**Try:** `observe.generate(math, 'rev: 38 + 47 = ', 4)`. The backwards format was not this model's lesson, so see what happens."),
    md("""## Where next

* The **Live lab** on the website does all of this interactively, in your browser.
* `GUIDE.md` explains every mechanism with worked examples.
* Train your own: `python -m centurion train --preset centurion-x-tiny --steps 1200` (about an hour on a laptop CPU), then `python -m centurion webexport checkpoints/Centurion-X-tiny.pt` to put it on the site."""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "colab": {"provenance": []}}
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
path = os.path.join(ROOT, "notebooks", "tour.ipynb")
if "--no-run" not in sys.argv:
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": ROOT}})
nbf.write(nb, path)
print("wrote", path)
