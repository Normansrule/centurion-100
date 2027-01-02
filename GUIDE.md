# How Centurion works: a guided tour with worked examples

This guide walks through every mechanism in Centurion-100, the way a teacher would. Each part covers what the mechanism is, why it exists, the exact maths, and a **worked example with real numbers**. The examples come from the trained tiny model in this repo (`checkpoints/Centurion-100-tiny.pt`, 20 layers, 9.8M parameters). You can reproduce every number with the command shown next to it, or in the **Live lab** on the website, where the same model runs in your browser.

> **The tiny model and the big one.** The full Centurion-100 has 100 layers and 567.75 billion parameters. The tiny one has 20 layers, and it keeps every mechanism at the same *relative* depth. Its taps sit at layers 5, 10 and 15 (25, 50 and 75 in the full model) and its correction layers at 6, 11 and 16 (26, 51, 76). Its loop block is layers 12–13 (56–65) and its verifier is at layer 18 (90). Multiply a tiny layer number by 5 to find its place in the big tower.

**Contents**

1. [The residual stream: one running summary](#1-the-residual-stream-one-running-summary)
2. [Reading text: bytes, embeddings and memory registers](#2-reading-text-bytes-embeddings-and-memory-registers)
3. [Three kinds of attention](#3-three-kinds-of-attention)
4. [Mixture of Experts: 128 specialists, 8 at a time](#4-mixture-of-experts-128-specialists-8-at-a-time)
5. [The logit lens: reading the guess at any depth](#5-the-logit-lens-reading-the-guess-at-any-depth)
6. [Taps, confidence and early exit](#6-taps-confidence-and-early-exit)
7. [Draft and correct](#7-draft-and-correct)
8. [The loop block: thinking twice](#8-the-loop-block-thinking-twice)
9. [The verifier: "am I probably wrong?"](#9-the-verifier-am-i-probably-wrong)
10. [Self-speculative decoding](#10-self-speculative-decoding)
11. [Which layers matter? Ablation](#11-which-layers-matter-ablation)
12. [Where 567.75 billion parameters go](#12-where-56775-billion-parameters-go)
13. [Memory for 262,144 tokens of context](#13-memory-for-262144-tokens-of-context)
14. [The training recipe](#14-the-training-recipe)
15. [Centurion-X, compared](#15-centurion-x-compared)
16. [The arithmetic lesson](#16-the-arithmetic-lesson)
17. [Things to try](#17-things-to-try)

---

## 1. The residual stream: one running summary

Every token carries a vector of numbers through the network: 7,168 numbers in the full model, 128 in the tiny one. This is the **residual stream**. Each layer *reads* it, computes something, and *adds* the result back:

```
h ← h + Attention(RMSNorm(h))
h ← h + FeedForward(RMSNorm(h))
```

Nothing is ever overwritten, so the stream at any depth is a sensible, if incomplete, summary of everything the model has worked out so far. Every "look inside" feature in this project depends on that fact.

**RMSNorm** rescales a vector so its root-mean-square is 1, then multiplies by a learned weight per dimension:

```
RMSNorm(x)_i = w_i · x_i / sqrt(mean(x²) + ε)
```

*Worked example.* For x = (3, −4) the mean of squares is (9 + 16) / 2 = 12.5, whose square root is 3.536. RMSNorm(x) is (0.849, −1.131) before the weights. Centurion computes norms in 32-bit floats even when the rest of the model is in 8-bit, because squaring large numbers in low precision overflows.

The 100 layers fall into **four stages** of 25. These are labels for teaching, but the logit lens (section 5) shows that they are real:

| Stage | Layers | What tends to happen there |
|---|---|---|
| A · Perception | 1–25 | spelling, local word shape, which kind of text this is |
| B · Composition | 26–50 | putting phrases together, retrieving facts |
| C · Reasoning | 51–75 | multi-step dependencies; the loop block lives here |
| D · Expression | 76–100 | choosing the exact next token, style, calibration |

## 2. Reading text: bytes, embeddings and memory registers

The full model uses a 200,000-entry byte-level BPE vocabulary. The tiny model uses the 256 raw bytes, so "Tokyo" is the five tokens `T o k y o`. Each token id selects one row of the **embedding** table, multiplied by √d_model (√128 ≈ 11.3) so that its size matches what the layers add later.

In front of the text, the model places **memory registers**: 64 learned vectors in the full model and 4 in the tiny one. They are not words. Every token can attend to them, even in sliding-window layers that otherwise only see nearby text, so they work as a shared scratchpad. In the Live lab's attention view, the blue `regs` badge shows how much of a head's attention went to them.

## 3. Three kinds of attention

Attention lets a token look back at earlier tokens. Centurion repeats one five-layer pattern 20 times: **sliding, sliding, linear, sliding, global**. That gives 60 sliding, 20 linear and 20 global layers.

### Softmax attention (sliding and global)

For each head, the token makes a query q, every earlier token offers a key k and a value v, and the output is a weighted average of the values:

```
weights = softmax(q · kᵀ / √d_head)       (only over allowed positions)
output  = Σ weights_j · v_j
```

Centurion adds four refinements:

- **QK-Norm.** q and k are RMS-normalised before the dot product, so scores cannot blow up during training.
- **RoPE.** Positions are encoded by rotating pairs of numbers in q and k by an angle proportional to position. The dot product then depends only on the *distance* between tokens. Sliding layers use base 10,000. Global layers use base 1,000,000 plus **YaRN** (factor 64): it stretches only the slow-rotating dimensions, so a model trained on 4,096 tokens can read 262,144.
- **GQA.** 56 query heads share 8 key/value heads (7 queries per K/V pair). This cuts the memory the cache needs by 7×.
- **Output gate.** Each head's output is multiplied by sigmoid(gate · x), so a head can switch itself off for tokens where it has nothing useful to add.

*Worked example (one head, three tokens).* Suppose the scaled scores for the newest token against tokens 1–3 are (2.0, 0.5, 1.0). Then softmax gives e^2 : e^0.5 : e^1 = 7.39 : 1.65 : 2.72, which normalises to (0.63, 0.14, 0.23). The output is 63% of v₁, 14% of v₂ and 23% of v₃.

**Sliding** layers only allow the last 4,096 positions (64 in the tiny model), plus the registers. **Global** layers allow everything. Sliding layers are cheap and handle local grammar. Global layers handle long-range facts.

### What the trained heads actually do

The website's **Head atlas** (and `scripts/make_heads.py`) measures, for each of the 64 softmax heads in a tiny model, where its attention lands on held-out text. It compares each share with **chance**, meaning what a head that spread its attention evenly over everything it may see would score.

*Worked example.* In Centurion-100 tiny, layer 2 head 3 puts **77.8%** of its attention on the character just before. An evenly spread head would put only about **3.5%** there on average. So this head prefers the previous character **22× more than chance**: it is a *previous-token head*. It turns single bytes into pairs, so later layers see "th" or "42" instead of single letters.

What the atlas finds:

- About one head in five is a previous-token head: 15 in Centurion-100 tiny and 13 in Centurion-X tiny. Most of them sit in the first six layers.
- Most other heads are **broad mixers**: they spread attention over many places.
- The memory registers would get 15% of attention by chance, and the heads give them less (5.4% on average in Centurion-100 tiny, 7.5% in Centurion-X tiny). No head uses them as a pure "attention sink" at this size.
- Large language models are known for **induction heads**, which find the last time the current token appeared and copy what came next. No head here does that more than about 2× chance, so this small, briefly trained model has not formed a clean copy circuit.


### Linear attention: gated DeltaNet

A DeltaNet layer replaces "look at every past token" with a fixed-size memory matrix S per head (128 × 128). For each new token:

```
pred = S · k                        what the memory currently says for this key
S    ← a · (S − b · k ⊗ pred) + b · k ⊗ v
out  = S · q
```

`a` (between 0 and 1) is the *decay*: how much old memory to keep. `b` is the *write strength*. The `− b · k ⊗ pred` term is the **delta rule**: before writing the new value, remove what the key used to map to, so a key that gets a new value is corrected instead of just piling up.

*Worked example (2-dimensional memory).* Start with S = 0. With key k = (1, 0), value v = (5, 0), a = 1 and b = 1, pred is 0, so S becomes k ⊗ v and reading with q = (1, 0) gives back (5, 0). Now write the same key with a new value v = (2, 0). Then pred = (5, 0), the delta step removes it, and S · q = (2, 0). Plain linear attention would have returned (7, 0), because it only ever adds.

The memory cost does not grow with the length of the text: 32 heads × 128 × 128 numbers per layer, whether the context holds ten tokens or 262,144.

## 4. Mixture of Experts: 128 specialists, 8 at a time

After attention, every layer except the first three has a **Mixture-of-Experts** feed-forward block. There are 128 small SwiGLU networks ("experts", 44 million parameters each). A router picks 8 of them per token, and one shared expert always runs.

```
score_e  = sigmoid(router_e · x)                       for every expert e
chosen   = top-8 of (score_e + bias_e)                  bias only affects the choice
weight_e = score_e / Σ_chosen score                     for the chosen 8
output   = Σ_chosen weight_e · Expert_e(x) + Shared(x)
SwiGLU(x) = W₂ · (silu(W₁x) ⊙ W₃x)
```

*Worked example (4 experts, top-2).* Say the router scores are (0.9, 0.2, 0.7, 0.6) and the balancing biases are (0, 0, −0.2, 0). The adjusted scores are (0.9, 0.2, 0.5, 0.6), so experts 1 and 4 are chosen. Their weights use the *unbiased* scores: 0.9 / 1.5 = 0.6 and 0.6 / 1.5 = 0.4.

**Aux-loss-free balancing.** If a few experts get every token, the rest never learn. Most MoE models add a "balance" loss term, but that term fights the main objective. Centurion instead keeps a running count of how often each expert was chosen. After each step it nudges the bias of busy experts down and of idle experts up, by 0.001. The bias changes *which* experts are picked but not *how much* they contribute. A tiny sequence-level balance loss and a router z-loss (which keeps router logits small) are still used as safety nets.

*Real numbers.* For the prompt "Tokyo is in ", the tiny model's 8 experts in layer 2 were chosen (4, 7, 4, 2, 7, 0, 2, 6) times across the 16 positions. In layer 12 the counts were (1, 6, 3, 8, 3, 4, 5, 2). Load is spread out, and different layers prefer different experts. `python -m centurion report checkpoints/Centurion-100-tiny.pt "Tokyo is in "`

Only 8 + 1 of 129 experts run per token, so the model has **567.75B** parameters but uses only **53.69B** per token.

## 5. The logit lens: reading the guess at any depth

The final layer turns the residual stream into a prediction by applying the final RMSNorm, then the output matrix (the "LM head"), then softmax. The **logit lens** applies that same head to the stream *after every layer*, which shows the guess taking shape.

*Worked example: "Tokyo is in " → next character.* The top guess and its probability after each layer:

| Layer | 1 | 2 | 3 | 4 | 5 (TAP-1) | 6 | 8 | 10 (TAP-2) | 15 (TAP-3) | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Guess | `3` | `i` | `t` | `J` | `J` | `J` | `J` | `J` | `J` | `J` |
| p | 0.09 | 0.15 | 0.16 | 0.31 | 0.92 | 0.82 | 0.80 | 0.99 | 1.00 | 1.00 |

The first layers produce surface noise (`3`, `i`, `t`). By layer 4, still in Stage A, the model has found **J** for Japan, and by layer 10 it is 99% sure. The last ten layers add almost nothing for this token, and that is the waste early exit removes.

*A harder token: "12 + 7 = ".* The guess never settles. It wobbles between `1` and `2` from layer 3 onwards and ends at `2` with p = 0.61 against `1` at 0.36. (The right answer, 19, starts with `1`.) A probability that never firms up is exactly the signal the taps and the verifier learn to read.

`python -m centurion lens checkpoints/Centurion-100-tiny.pt "Tokyo is in "`

## 6. Taps, confidence and early exit

A **tap** is a real output head at layers 25, 50 and 75 (5, 10 and 15 in the tiny model). It has its own RMSNorm, shares the LM head, and is trained to predict the next token (**deep supervision**, loss weights 0.10, 0.20 and 0.30). Each tap also has a **confidence head**: one linear layer and a sigmoid. It is trained with a binary target: *was this tap's top guess right?*

*Real numbers.* The three taps' (confidence, guess, p):

| Prompt | TAP-1 (L5) | TAP-2 (L10) | TAP-3 (L15) | Final |
|---|---|---|---|---|
| "Tokyo is in " | 0.90 · J · 0.99 | 0.98 · J · 1.00 | 0.97 · J · 1.00 | J · 1.00 |
| "The capital of Peru is " | 1.00 · L · 0.99 | 0.99 · L · 1.00 | 0.99 · L · 1.00 | L · 1.00 |
| "12 + 7 = " | **0.18** · 1 · 0.57 | **0.53** · 1 · 0.66 | **0.63** · 2 · 0.61 | 2 · 0.61 |

The confidence heads are *calibrated*: high where the answer is easy and right, low on the sum the model gets wrong. A confidence head is not the same as the tap's own top probability. On "12 + 7 = ", TAP-1 gives `1` 57% probability but only 18% confidence, because it has learned that its arithmetic guesses are often wrong.

**Early exit.** When generating, try the taps in order. If a tap's confidence beats its threshold (TAP-2: 0.95, TAP-3: 0.90; TAP-1 is disabled by default), take its answer and skip the remaining layers.

*Worked example.* Generating 30 characters after "The capital of France is" gives " Paris.\nThe capital of India i". TAP-2 answered 24 of the 30 characters, TAP-3 one, and the full model five. That skips **39.5%** of all layer computations, and the text is identical to running the full model every time. `python -m centurion generate checkpoints/Centurion-100-tiny.pt "The capital of France is" -n 30`

## 7. Draft and correct

Right after each tap comes a **correction layer** (26, 51 and 76). It receives the tap's draft as extra input, so later layers can fix the draft instead of rebuilding it from scratch.

```
top-16 of the tap's probabilities → renormalise → p₁..p₁₆
e_draft = Σ pᵢ · Embedding(tokenᵢ) · √d_model             a "soft" token
inject  = sigmoid(g) · W · [e_draft, confidence]
h ← h + inject                                           (text positions only, not registers)
```

The scalar gate g starts at −4, so sigmoid(g) ≈ 0.018: at the start of training the draft path is almost closed and cannot disrupt learning. The model opens it only if the draft helps.

*Real numbers.* After training, the three gates are **0.049, 0.041 and 0.066**: two to four times wider than at the start. The model learned to use the draft, and leaned on it most in the last correction layer, where drafts are best. In the Live lab, untick *Draft-and-correct* to run without it.

## 8. The loop block: thinking twice

Layers 56–65 (12–13 in the tiny model) form a **loop block**: the same ten layers can run up to two times (three in Centurion-X), sharing weights. A learned **pass embedding** is added on entry so the layers know which pass they are on. At the end of each pass, a **halting head** (RMSNorm → linear → sigmoid) gives the probability that another pass is *not* needed. If it is below 0.5, the model goes round again.

Each extra pass costs 5.21B more active parameters per token (10 layers' worth) but adds no stored parameters. Training uses a random 1 or 2 passes so both paths learn, plus a small *ponder* cost on extra passes, so looping is used when it pays.

*Real numbers.* The halting head said 0.9986 ("done") for "Tokyo is in " and 0.87 for "12 + 7 = ". For the very short prompt "a" it said "go again", and the model ran two passes.

## 9. The verifier: "am I probably wrong?"

At layer 90 (18), a **verifier head** reads the stream and outputs a probability that the model's *final* answer will be wrong. During training its target is exactly that: did the final top-1 miss the true next token?

At generation time: if the verifier's risk is above 0.5 and the loop has passes to spare, rerun the token with the most loop passes.

*Worked example: "12 + 7 = ".* The full trace of the first five generated characters:

| Char | From | Loop passes | Verifier risk |
|---|---|---|---|
| `2` | full model | 1 | 0.22 |
| `5` | full model, **rerun** | 2 | **0.85** |
| `.` | TAP-2 | – | – |
| `⏎` | TAP-2 | – | – |
| `T` | full model, rerun | 2 | 0.68 |

The model writes "25.", which is wrong (12 + 7 = 19). The verifier flagged the `5` at 85% risk, and the extra pass did not fix it. A 9.8M-parameter model trained for an hour cannot really add. The educational point is that the model **knew it was on thin ice**, while "Paris" came out with 0.05% risk. A user interface can show this as a warning, which most language models cannot do.

## 10. Self-speculative decoding

Big models are slow because every token needs a full pass. **Speculative decoding** lets a cheap model draft several tokens and the big model check them all in *one* pass, keeping only the drafts it agrees with. Centurion needs no second model: the first half of itself, ending at TAP-2, is the drafter.

```
repeat:
  draft 4 tokens with layers 1..50 (stop at TAP-2)
  run the full model once on prompt + drafts
  accept drafts while they match the full model's choice; add the full model's next token
```

The output is **exactly** what the full model alone would write. Only the speed changes.

*Real numbers.* On "The capital of France is", 97.2% of drafts were accepted, and each full pass produced 4.89 characters instead of 1. `python -m centurion speculate checkpoints/Centurion-100-tiny.pt "The capital of France is"`

## 11. Which layers matter? Ablation

To ablate a layer is to skip it and measure how much worse the loss gets. On "The capital of Japan is Tokyo. 3 times 4 is 12.":

| Layer skipped | 1 | 2 | 5 | 8 | 13 | 11 |
|---|---|---|---|---|---|---|
| Loss increase | **+3.94** | +0.71 | +0.07 | +0.07 | +0.07 | +0.06 |

Layer 1, the only dense layer, does the heavy lifting of turning bytes into features. After layer 2, no single layer is critical: the residual stream is redundant, because many layers each add a little. That robustness is also why early exit works. `python -m centurion ablate checkpoints/Centurion-100-tiny.pt "..."`. In the Live lab, choose *Ablate → Skip layer 1* and watch the text fall apart.

## 12. Where 567.75 billion parameters go

`python -m centurion info` prints this breakdown, computed exactly. A test checks that the same counter matches PyTorch's real parameter count to the last digit on the tiny presets.

| Part | Parameters | How |
|---|---|---|
| Experts | 551.07B | 97 MoE layers × 129 experts × 3 × 7,168 × 2,048 |
| Attention | 12.37B | q, k, v, o, gates and DeltaNet projections over 100 layers |
| Embeddings | 2.87B | 200,000 × 7,168 in, and the same out (untied) |
| Dense FFN | 1.19B | layers 1–3, hidden 18,432 |
| Taps, correction, verifier, loop | 154M | small heads |
| Routers | 89M | 97 × 128 × 7,168 |
| **Total** | **567.75B** | |
| Active per token | **53.69B** | 9 of 129 experts, plus everything that isn't an expert |
| Per extra loop pass | +5.21B | 10 more layers |
| MTP heads (training only) | 1.23B | 2 small blocks predicting t+2 and t+3 |

*Worked example: one expert.* W₁ and W₃ are 7,168 × 2,048 and W₂ is 2,048 × 7,168, so 3 × 14.68M = 44.04M parameters. 129 experts × 97 layers × 44.04M = 551.07B.

## 13. Memory for 262,144 tokens of context

While generating, a model keeps the keys and values of every past token: the **KV cache**. At FP8 (1 byte per number):

| Layer kind | Per layer | × layers | Total |
|---|---|---|---|
| Global | 262,144 tokens × 2 × 8 heads × 128 = 537 MB | 20 | **10.74 GB** |
| Sliding | only the last 4,096 tokens = 8.4 MB | 60 | 503 MB |
| Linear (DeltaNet) | 32 × 128 × 128 state, BF16 = 1 MB | 20 | 21 MB |

The global layers cost 95% of the memory, which is why Centurion-X compresses exactly those.

## 14. The training recipe

The training code is in `centurion/train.py` and the loss in `centurion/losses.py`.

- **Loss.** The final cross-entropy, plus three tap losses (0.10, 0.20, 0.30), which fade out over the last 20% of training so the taps don't compete with the final layer at the end. It also has MTP (0.10), the verifier BCE (0.05), the tap-confidence BCEs, the halting BCE plus a ponder cost, and the MoE balance and z-losses.
- **Optimisers.** Muon for 2-D weight matrices: momentum, then Newton–Schulz iterations that orthogonalise the update so every direction learns at a similar rate. AdamW handles embeddings, norms and gates.
- **Schedule.** Warm-up, then **WSD**: a long flat learning rate, then a short decay. A run can be extended without restarting.
- **Safety.** Gradient clipping at 1.0. If the loss goes NaN, or jumps above 1.5× its running average, the model rolls back to its last good weights and skips that batch.
- **Initialisation.** Output projections use std 0.02 / √(2 × layers), so 100 residual additions don't snowball.

The tiny models trained for 1,700 steps on a laptop-class CPU. That took about an hour each, on 40,000 lines of synthetic text: capitals, colours, animals, counting, the alphabet, times tables, two-digit sums, and a short description of Centurion itself.

## 15. Centurion-X, compared

<!-- centurion-x-numbers -->
Centurion-X keeps the same parameter budget (567.64B, 53.58B active) and changes five things:

| | Centurion-100 | Centurion-X | Why |
|---|---|---|---|
| Experts | 128 × 2,048 wide, top-8 | 256 × 1,024, top-16, 2 shared | finer-grained mixtures for the same compute |
| Global-layer cache | full K and V (2,048 numbers / token) | a 512-number latent | 3.5× less long-context memory (3.21 GB) |
| Residual streams | 1 | 2 (hyper-connections) | layers can keep separate "tracks" |
| Late layers | every token | Mixture-of-Depths: a router lets easy tokens skip | compute where it is needed |
| Loop passes | up to 2 | up to 3 | more thinking for the hardest tokens |
| Tap self-distillation | – | taps also learn from the final layer's probabilities | better drafts, so more early exits |

**The two tiny models, measured.** Both were trained for 1,700 steps on the same data, and the numbers below are on held-out text. `python scripts/make_timeline.py` reproduces them.

| | Centurion-100 tiny | Centurion-X tiny |
|---|---|---|
| Held-out loss | 0.2273 | **0.2254** |
| Next character right | **92.8%** | 92.6% |
| Correction gates after training | 0.049 · 0.041 · 0.066 | **0.092 · 0.200 · 0.149** |
| Speculative decoding, "The capital of France is" | 97.2% of drafts accepted | **100%** |
| Layers skipped on the same prompt | 39.5% | 38.8% |
| Verifier risk on "12 + 7 = " | 0.22 | **0.58** |
| Two-digit sums right (30 random) | 2 | 0 |

At this tiny size the two are close, and that is the honest result: Centurion-X's advantages are about memory and compute at scale, which a 20-layer model can barely show. Two differences stand out, though. Centurion-X opened its correction gates three to five times wider, so it leans much more on its own drafts. Its verifier is also more cautious about arithmetic: it flags "12 + 7 = " as risky, where Centurion-100 did not. Neither model can really add.

## 16. The arithmetic lesson

The tiny model knows every capital and can count, but before this lesson it got two-digit sums right only about **1 time in 10**. This section shows how we found out why, how three different lessons fixed it, and what the model still cannot do.

### Why it could not add

On 250 sums, the base Centurion-100 tiny got the **first** digit of the answer right 64% of the time but the **last** digit only 12%, barely better than the 10% a guess would get. It had learned roughly how big the answer is ("38 + 47 is eighty-something"), which only needs the two tens digits. It had not learned the last digit, which needs two particular characters, the units digits, combined exactly. Sums were only 1 line in 9 of its corpus, and there are 2,500 possible pairs, so it saw each pair only a few times in all of training.

### Three lessons

We continued training for 1,000 steps (about 40 minutes on one CPU core each) with half of every batch turned into sums, in one of three formats (`python -m centurion train --resume … --arith <format>`):

| Lesson | What the model writes for 38 + 47 | Right on 250 unpractised sums |
|---|---|---|
| Before | `38 + 47 = 85.` | 10% |
| More practice | `38 + 47 = 85.` | 82% |
| Answer backwards | `rev: 38 + 47 = 58.` | 99% |
| Show your work | `work: 38 + 47: 8+7=5 c1, 3+4+1=8 = 85.` | **100%** |

One pair in ten (250 pairs) was **held out** of every lesson, so these scores measure adding, not remembering. (One caveat for *More practice*: its format is the same as the original corpus, whose ordinary lines still include about 1 sum in 9. So a held-out pair may have appeared there about once, as it did for the base model, which still scored 10%.) The old skills survived: all four models still get 100% of capitals and counting.

*Why does the format matter so much?* A transformer writes one character at a time, left to right. In the plain format the first thing it must write is the tens digit of the answer, and that depends on whether the units carry, a sum it has not written yet. It has to do the whole calculation silently, in one forward pass, before writing anything. Writing the answer **backwards** puts the units digit first, so each digit only needs digits that are already on the page. **Show your work** goes further: every step is a single-digit fact (8 + 7 = 15, so write 5 and carry 1) that the model can simply look up. The answer at the end is then just a copy. This is the same reason large models do better at maths when they "think step by step".

*Worked example.* For 29 + 16, the show-your-work model writes `9+6=5 c1, 2+1+1=4 = 45.`. Each step reads only two or three characters: 9 and 6 from the question, then 2, 1 and the carry it just wrote.

### Two honest limits

- **Bigger numbers.** On 40 sums using a number from 50 to 99, every model scores **0%**. No lesson ever showed a tens digit above 4, and a 20-layer model trained for an hour learns the sums it was taught, not the rule for any size. It would need lessons with bigger numbers.
- **Facts it never saw.** Our first exam had a bug. It held out every pair where `(7a + 3b) % 10 == 0`, and that is true exactly when a and b end in the **same digit**: 45 + 45, 12 + 2, 0 + 0 and so on. So no lesson ever showed 5 + 5 or any other doubled digit, and *every* model failed those sums. The show-your-work model confidently wrote `5+5=2 c1`. Careful step-by-step reasoning cannot produce a fact the model was never shown. The fixed exam holds out 250 random pairs instead, and every units-digit combination still appears in the lessons.

Try it: in the Live lab, pick **+ math lesson** and type `work: 38 + 47: ` or `rev: 12 + 9 = `. Then press **Compare** to see the same prompt before and after the lesson.

## 17. Things to try

All of these can be done in the Live lab on the website or in the desktop app, without installing anything.

1. **Find an easy token and a hard one.** Run "count: 41 42 " and "12 + 7 = ". Click each character and compare the tap confidences.
2. **Break the model.** Choose *Ablate → Skip layer 1*. Then try skipping layer 12, inside the loop. Which hurts more, and why?
3. **Turn off early exit** and check that the text does not change, only the speed. Then lower *Exit confidence* to 0.6 and watch errors creep in.
4. **Force the loop.** Set *Loop passes* to 2 on "12 + 7 = ". Does thinking twice help this model? (Honestly: not much. It is tiny.)
5. **Watch attention.** On "The capital of Peru is ", open the attention view for the global layers and look for a head that looks back at "Peru" (or at the registers instead).
6. **Speculative decoding.** Compare the acceptance rate on "The capital of France is" with "abc: fghi". Which text is easier for the first half of the model to predict?
7. **Compare the models.** Press *Compare both models* and see whether Centurion-X's finer experts change where tokens exit.
8. **Read the code.** `docs/assets/engine.js` is a line-by-line JavaScript port of `centurion/model.py`. A test checks that the two agree to 0.002 on every output.
