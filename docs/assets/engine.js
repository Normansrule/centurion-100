/* Centurion in the browser: a line-by-line JavaScript port of centurion/model.py
 * (inference only) that runs the trained tiny models with no server.
 *
 *   const m = CenturionEngine.load('centurion-100-tiny');   // needs data/model-centurion-100-tiny.js
 *   const out = m.forward(ids, { record: true });          // one full forward pass
 *   for await (const step of m.generate('The capital of France is', { maxNew: 40 })) { ... }
 *
 * Every mechanism of the PyTorch model is here: registers, sliding / global
 * attention with QK-Norm, RoPE and output gates, gated DeltaNet, dense SwiGLU,
 * MoE with sigmoid router and route bias, Mixture-of-Depths, hyper-connections,
 * taps with confidence heads, draft-and-correct, the loop block with its
 * halting head, the verifier, early exit and self-speculative decoding.
 * tests/test_web_engine.py checks it against PyTorch.
 */
(function (root) {
  'use strict';

  // ------------------------------------------------------------ weights
  function b64ToBytes(b64) {
    if (typeof atob === 'function') {
      const s = atob(b64), out = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(b64, 'base64')); // node, for tests
  }

  function unpack(pack) {
    const bytes = b64ToBytes(pack.b64), buf = bytes.buffer, W = {};
    for (const [name, shape, kind, off, soff] of pack.tensors) {
      const n = shape.reduce((a, b) => a * b, 1);
      if (kind === 'f32') {
        W[name] = new Float32Array(buf.slice(off, off + 4 * n));
      } else {
        const rows = shape[0], cols = shape[1];
        const q = new Int8Array(buf, off, n), sc = new Float32Array(buf.slice(soff, soff + 4 * rows));
        const a = new Float32Array(n);
        for (let r = 0; r < rows; r++) { const s = sc[r], o = r * cols; for (let c = 0; c < cols; c++) a[o + c] = q[o + c] * s; }
        W[name] = a;
      }
      W[name].shape = shape;
    }
    return W;
  }

  // ------------------------------------------------------------ math helpers (row-major [S, D] Float32Arrays)
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  const silu = (x) => x / (1 + Math.exp(-x));

  // y[S, out] = x[S, in] · Wᵀ (+ b);  W is [out, in] like torch.nn.Linear
  function linear(x, S, inD, W, outD, b) {
    const y = new Float32Array(S * outD);
    for (let s = 0; s < S; s++) {
      const xo = s * inD, yo = s * outD;
      for (let o = 0; o < outD; o++) {
        const wo = o * inD;
        let acc = b ? b[o] : 0;
        for (let i = 0; i < inD; i++) acc += x[xo + i] * W[wo + i];
        y[yo + o] = acc;
      }
    }
    return y;
  }
  // RMSNorm over the last `dim` numbers of every group (works for [S, D] and [S, H, Dh]).
  function rmsnorm(x, dim, w, eps = 1e-6) {
    const y = new Float32Array(x.length);
    for (let o = 0; o < x.length; o += dim) {
      let ss = 0; for (let i = 0; i < dim; i++) ss += x[o + i] * x[o + i];
      const r = 1 / Math.sqrt(ss / dim + eps);
      for (let i = 0; i < dim; i++) y[o + i] = x[o + i] * r * w[i];
    }
    return y;
  }
  const addInto = (a, b) => { for (let i = 0; i < a.length; i++) a[i] += b[i]; return a; };
  function softmax(v) {
    let m = -Infinity; for (const x of v) if (x > m) m = x;
    const out = new Float32Array(v.length); let s = 0;
    for (let i = 0; i < v.length; i++) { out[i] = Math.exp(v[i] - m); s += out[i]; }
    for (let i = 0; i < v.length; i++) out[i] /= s;
    return out;
  }
  function topk(v, k) {
    const idx = Array.from(v.keys()).sort((a, b) => v[b] - v[a]).slice(0, k);
    return idx;
  }
  function ropeFreqs(dh, base, factor, origCtx) {
    const inv = new Float32Array(dh / 2);
    for (let i = 0; i < dh / 2; i++) {
      const f = 1 / Math.pow(base, (2 * i) / dh);
      if (factor <= 1) { inv[i] = f; continue; }
      const rot = origCtx / (2 * Math.PI / f), ramp = Math.min(1, Math.max(0, (rot - 1) / (32 - 1)));
      inv[i] = f / factor * (1 - ramp) + f * ramp;
    }
    return inv;
  }
  // x: [S, H, Dh] in place, interleaved pairs (0::2, 1::2) like apply_rope
  function rope(x, S, H, Dh, inv) {
    for (let s = 0; s < S; s++) for (let h = 0; h < H; h++) {
      const o = (s * H + h) * Dh;
      for (let i = 0; i < Dh / 2; i++) {
        const a = s * inv[i], c = Math.cos(a), sn = Math.sin(a), x1 = x[o + 2 * i], x2 = x[o + 2 * i + 1];
        x[o + 2 * i] = x1 * c - x2 * sn; x[o + 2 * i + 1] = x1 * sn + x2 * c;
      }
    }
  }

  // ------------------------------------------------------------ the model
  function Model(name, pack) {
    this.name = name;
    this.cfg = pack.config;
    this.params = pack.params;
    this.steps = pack.steps;
    this.W = unpack(pack);
    const c = this.cfg;
    this.invLocal = ropeFreqs(c.head_dim, c.rope_base_local, 1, c.yarn_original_ctx);
    this.invGlobal = ropeFreqs(c.head_dim, c.rope_base_global, c.yarn_factor, c.yarn_original_ctx);
    this.mscaleGlobal = c.yarn_factor > 1 ? 0.1 * Math.log(c.yarn_factor) + 1 : 1;
  }
  const P = Model.prototype;
  P.kind = function (l) { const p = this.cfg.layer_pattern; return p[(l - 1) % p.length]; };
  P.isDense = function (l) { return this.cfg.dense_layers.includes(l); };
  P.isMod = function (l) { return this.cfg.mixture_of_depths && l >= this.cfg.mod_start_layer; };

  // Softmax attention (sliding or global). Returns [S, D]; records last-token attention if asked.
  P.attention = function (x, S, l, kind, rec) {
    const c = this.cfg, W = this.W, p = `blocks.${l - 1}.attn.`;
    const D = c.d_model, H = c.n_heads, KV = c.n_kv_heads, Dh = c.head_dim, R = c.n_registers;
    let q = linear(x, S, D, W[p + 'q.weight'], H * Dh);
    let kv;
    if (kind === 'global' && c.latent_kv_dim) {
      const lat = rmsnorm(linear(x, S, D, W[p + 'kv_down.weight'], c.latent_kv_dim), c.latent_kv_dim, W[p + 'kv_norm.weight']);
      kv = linear(lat, S, c.latent_kv_dim, W[p + 'kv_up.weight'], 2 * KV * Dh);
    } else kv = linear(x, S, D, W[p + 'kv.weight'], 2 * KV * Dh);
    const k = new Float32Array(S * KV * Dh), v = new Float32Array(S * KV * Dh);
    for (let s = 0; s < S; s++) { k.set(kv.subarray(s * 2 * KV * Dh, s * 2 * KV * Dh + KV * Dh), s * KV * Dh); v.set(kv.subarray(s * 2 * KV * Dh + KV * Dh, (s + 1) * 2 * KV * Dh), s * KV * Dh); }
    q = rmsnorm(q, Dh, W[p + 'q_norm.weight']);
    const kn = rmsnorm(k, Dh, W[p + 'k_norm.weight']);
    const inv = kind === 'global' ? this.invGlobal : this.invLocal;
    rope(q, S, H, Dh, inv); rope(kn, S, KV, Dh, inv);
    const scale = (kind === 'global' ? this.mscaleGlobal : 1) / Math.sqrt(Dh), rep = H / KV;
    const gate = linear(x, S, D, W[p + 'gate.weight'], H, W[p + 'gate.bias']);
    const out = new Float32Array(S * H * Dh), sc = new Float32Array(S);
    let lastAttn = rec ? [] : null;
    for (let h = 0; h < H; h++) {
      const g = Math.floor(h / rep);
      for (let i = 0; i < S; i++) {
        let m = -Infinity;
        const qo = (i * H + h) * Dh;
        for (let j = 0; j <= i; j++) {
          if (kind === 'sliding' && !(i - j < c.sliding_window || j < R)) { sc[j] = -Infinity; continue; }
          const ko = (j * KV + g) * Dh; let d = 0;
          for (let e = 0; e < Dh; e++) d += q[qo + e] * kn[ko + e];
          sc[j] = d * scale; if (sc[j] > m) m = sc[j];
        }
        let z = 0; for (let j = 0; j <= i; j++) { sc[j] = sc[j] === -Infinity ? 0 : Math.exp(sc[j] - m); z += sc[j]; }
        const gh = sigmoid(gate[i * H + h]);
        for (let j = 0; j <= i; j++) {
          const a = sc[j] / z; if (!a) continue;
          const vo = (j * KV + g) * Dh;
          for (let e = 0; e < Dh; e++) out[qo + e] += a * v[vo + e];
        }
        for (let e = 0; e < Dh; e++) out[qo + e] *= gh;
        if (rec && i === S - 1) lastAttn.push(Array.from(sc.subarray(0, S), (a) => a / z));
      }
    }
    if (rec) rec.attn = lastAttn;
    return linear(out, S, H * Dh, W[p + 'o.weight'], D);
  };

  // Gated DeltaNet: per-head memory matrix updated with the delta rule.
  P.deltanet = function (x, S, l, rec) {
    const c = this.cfg, W = this.W, p = `blocks.${l - 1}.attn.`;
    const D = c.d_model, H = c.linear_heads, Dh = c.linear_head_dim;
    const qkv = linear(x, S, D, W[p + 'qkv.weight'], 3 * H * Dh);
    let q = new Float32Array(S * H * Dh), k = new Float32Array(S * H * Dh), v = new Float32Array(S * H * Dh);
    for (let s = 0; s < S; s++) {
      const o = s * 3 * H * Dh;
      q.set(qkv.subarray(o, o + H * Dh), s * H * Dh);
      k.set(qkv.subarray(o + H * Dh, o + 2 * H * Dh), s * H * Dh);
      v.set(qkv.subarray(o + 2 * H * Dh, o + 3 * H * Dh), s * H * Dh);
    }
    q = rmsnorm(q, Dh, W[p + 'q_norm.weight']); for (let i = 0; i < q.length; i++) q[i] /= Math.sqrt(Dh);
    k = rmsnorm(k, Dh, W[p + 'k_norm.weight']);
    for (let o = 0; o < k.length; o += Dh) { let n = 0; for (let e = 0; e < Dh; e++) n += k[o + e] * k[o + e]; n = Math.max(Math.sqrt(n), 1e-12); for (let e = 0; e < Dh; e++) k[o + e] /= n; }
    const ab = linear(x, S, D, W[p + 'ab.weight'], 2 * H, W[p + 'ab.bias']);
    const out = new Float32Array(S * H * Dh), pred = new Float32Array(Dh);
    let aSum = 0, bSum = 0, stateNorm = 0;
    for (let h = 0; h < H; h++) {
      const st = new Float32Array(Dh * Dh); // [k, v]
      for (let t = 0; t < S; t++) {
        const a = sigmoid(ab[t * 2 * H + h]), b = sigmoid(ab[t * 2 * H + H + h]), o = (t * H + h) * Dh;
        if (t >= c.n_registers) { aSum += a; bSum += b; }
        pred.fill(0);
        for (let i = 0; i < Dh; i++) { const ki = k[o + i]; if (!ki) continue; for (let j = 0; j < Dh; j++) pred[j] += st[i * Dh + j] * ki; }
        for (let i = 0; i < Dh; i++) {
          const ki = k[o + i];
          for (let j = 0; j < Dh; j++) st[i * Dh + j] = a * (st[i * Dh + j] - b * ki * pred[j]) + b * ki * v[o + j];
        }
        for (let j = 0; j < Dh; j++) { let acc = 0; for (let i = 0; i < Dh; i++) acc += st[i * Dh + j] * q[o + i]; out[o + j] = acc; }
      }
      let n = 0; for (const z of st) n += z * z; stateNorm += Math.sqrt(n) / H;
    }
    const gate = linear(x, S, D, W[p + 'gate.weight'], H * Dh);
    const on = rmsnorm(out, Dh, W[p + 'out_norm.weight']);
    for (let i = 0; i < on.length; i++) on[i] *= silu(gate[i]);
    if (rec) { const n = Math.max(1, (S - c.n_registers) * H); rec.delta = { decay: aSum / n, write: bSum / n, stateNorm }; }
    return linear(on, S, H * Dh, W[p + 'o.weight'], D);
  };

  P.swiglu = function (x, S, pre, hidden) {
    const W = this.W, D = this.cfg.d_model;
    const a = linear(x, S, D, W[pre + 'w1.weight'], hidden), b = linear(x, S, D, W[pre + 'w3.weight'], hidden);
    for (let i = 0; i < a.length; i++) a[i] = silu(a[i]) * b[i];
    return linear(a, S, hidden, W[pre + 'w2.weight'], D);
  };

  P.moe = function (x, S, l, rec) {
    const c = this.cfg, W = this.W, p = `blocks.${l - 1}.ffn.`, D = c.d_model, E = c.n_experts;
    const logits = linear(x, S, D, W[p + 'router.weight'], E), bias = W[p + 'route_bias'];
    const out = new Float32Array(S * D), groups = Array.from({ length: E }, () => []);
    let lastPick = null;
    for (let s = 0; s < S; s++) {
      const sc = new Float32Array(E), pick = new Float32Array(E);
      for (let e = 0; e < E; e++) { sc[e] = sigmoid(logits[s * E + e]); pick[e] = sc[e] + bias[e]; }
      const idx = topk(pick, c.top_k); let z = 0; for (const e of idx) z += sc[e];
      for (const e of idx) groups[e].push([s, sc[e] / z]);
      if (s === S - 1) lastPick = idx.map((e) => ({ expert: e, weight: sc[e] / z, score: sc[e] }));
    }
    for (let e = 0; e < E; e++) {
      const g = groups[e]; if (!g.length) continue;
      const xs = new Float32Array(g.length * D);
      g.forEach(([s], r) => xs.set(x.subarray(s * D, (s + 1) * D), r * D));
      const y = this.swiglu(xs, g.length, `${p}experts.${e}.`, c.expert_hidden);
      g.forEach(([s, w], r) => { for (let d = 0; d < D; d++) out[s * D + d] += w * y[r * D + d]; });
    }
    for (let k = 0; k < c.n_shared_experts; k++) addInto(out, this.swiglu(x, S, `${p}shared.${k}.`, c.expert_hidden));
    if (rec) { rec.experts = lastPick; rec.load = groups.map((g) => g.length); }
    return out;
  };

  P.block = function (h, S, l, rec) {
    const c = this.cfg, W = this.W, p = `blocks.${l - 1}.`, D = c.d_model, kind = this.kind(l);
    const n1 = rmsnorm(h, D, W[p + 'norm1.weight']);
    const x = Float32Array.from(h);
    addInto(x, kind === 'linear' ? this.deltanet(n1, S, l, rec) : this.attention(n1, S, l, kind, rec));
    const n2 = rmsnorm(x, D, W[p + 'norm2.weight']);
    addInto(x, this.isDense(l) ? this.swiglu(n2, S, p + 'ffn.', c.dense_ffn_hidden) : this.moe(n2, S, l, rec));
    if (this.isMod(l)) {
      const pr = linear(h, S, D, W[p + 'mod.weight'], 1, W[p + 'mod.bias']);
      let kept = 0;
      for (let s = 0; s < S; s++) {
        if (sigmoid(pr[s]) > 0.5) { if (s >= c.n_registers) kept++; continue; }
        x.set(h.subarray(s * D, (s + 1) * D), s * D); // skipped: the token passes through untouched
      }
      if (rec) rec.modKeep = kept / Math.max(1, S - c.n_registers), rec.modSkipLast = sigmoid(pr[S - 1]) <= 0.5;
    }
    return x;
  };

  // Hyper-connections: n residual streams, mixed by learned weights around every block.
  P.runBlock = function (Hs, S, l, rec) {
    const c = this.cfg, n = c.hyper_connections;
    if (n <= 1) return [this.block(Hs[0], S, l, rec)];
    const W = this.W, i = l - 1, win = softmax(W.hc_in.subarray(i * n, (i + 1) * n));
    const x = new Float32Array(Hs[0].length);
    for (let a = 0; a < n; a++) for (let t = 0; t < x.length; t++) x[t] += win[a] * Hs[a][t];
    const y = this.block(x, S, l, rec), out = [];
    for (let m = 0; m < n; m++) {
      const o = new Float32Array(x.length), hout = W.hc_out[i * n + m];
      for (let a = 0; a < n; a++) { const w = W.hc_mix[i * n * n + m * n + a]; if (w) for (let t = 0; t < o.length; t++) o[t] += w * Hs[a][t]; }
      for (let t = 0; t < o.length; t++) o[t] += hout * (y[t] - x[t]);
      out.push(o);
    }
    return out;
  };
  P.readout = function (Hs) {
    if (Hs.length === 1) return Hs[0];
    const r = new Float32Array(Hs[0].length);
    for (const h of Hs) for (let t = 0; t < r.length; t++) r[t] += h[t] / Hs.length;
    return r;
  };
  // Logits for the last position only (cheap lens).
  P.headLast = function (vec, normW) {
    const c = this.cfg, D = c.d_model;
    return linear(rmsnorm(vec, D, normW), 1, D, this.W['lm_head.weight'], c.vocab_size);
  };

  /**
   * One forward pass over ids (array of byte ids). Options:
   *   passes      number of loop passes, or null for adaptive (halting head decides)
   *   stopAt      0-based tap index to exit at (early exit / draft model)
   *   exitIfConf  [thr1, thr2, thr3]: exit at the first tap whose confidence beats its threshold
   *   ablate      1-indexed layer to skip
   *   noCorrect   turn draft-and-correct off
   *   record      collect the lens, experts, attention, gates... for the last position
   * Returns { logits (last position), probs, exitedAt, taps[], gates{}, risk, halts[], passes, trace }.
   */
  P.forward = function (ids, o = {}) {
    const c = this.cfg, W = this.W, D = c.d_model, R = c.n_registers, T = ids.length, S = T + R;
    const sq = Math.sqrt(D), rec = !!o.record;
    let h = new Float32Array(S * D);
    h.set(W.registers.subarray(0, R * D), 0);
    for (let t = 0; t < T; t++) for (let d = 0; d < D; d++) h[(R + t) * D + d] = W['embed.weight'][ids[t] * D + d] * sq;
    let Hs = Array.from({ length: Math.max(1, c.hyper_connections) }, () => Float32Array.from(h));
    const out = { taps: [], gates: {}, halts: [], passes: 1, risk: null, exitedAt: null, layersRun: 0 };
    const trace = rec ? { lens: [], layers: [] } : null;
    const adaptive = o.passes == null;
    const drafts = {};
    const lastVec = (H) => { const r = this.readout(H); return r.subarray((S - 1) * D, S * D); };
    let l = 1, loopPass = 0;
    while (l <= c.n_layers) {
      const ci = c.correction_layers.indexOf(l);
      if (ci >= 0 && loopPass === 0 && drafts[ci] && !o.noCorrect) {
        const { probs, conf } = drafts[ci], g = sigmoid(W.corr_gate[ci]);
        const inj = new Float32Array(T * (D + 1));
        for (let t = 0; t < T; t++) {
          const pr = probs[t], top = topk(pr, c.draft_top_k); let z = 0; for (const i of top) z += pr[i];
          for (const i of top) { const w = pr[i] / z * sq; for (let d = 0; d < D; d++) inj[t * (D + 1) + d] += w * W['embed.weight'][i * D + d]; }
          inj[t * (D + 1) + D] = conf[t];
        }
        const y = linear(inj, T, D + 1, W[`corr_proj.${ci}.weight`], D);
        for (const H of Hs) for (let i = 0; i < y.length; i++) H[R * D + i] += g * y[i];
        out.gates[l] = g;
      }
      if (l === c.loop_start) { const pe = W.pass_embed.subarray(loopPass * D, (loopPass + 1) * D); for (const H of Hs) for (let s = 0; s < S; s++) for (let d = 0; d < D; d++) H[s * D + d] += pe[d]; }

      const lr = rec ? { layer: l, pass: loopPass + 1, kind: this.kind(l), dense: this.isDense(l) } : null;
      if (o.ablate !== l) { Hs = this.runBlock(Hs, S, l, lr); out.layersRun++; }
      if (rec) {
        const p = softmax(this.headLast(lastVec(Hs), W['final_norm.weight']));
        trace.lens.push({ layer: l, pass: loopPass + 1, probs: p });
        trace.layers.push(lr);
      }

      const ti = c.tap_layers.indexOf(l);
      if (ti >= 0 && loopPass === 0) {
        const r = this.readout(Hs).subarray(R * D);
        const hn = rmsnorm(r, D, W[`tap_norms.${ti}.weight`]);
        const conf = linear(hn, T, D, W[`tap_conf.${ti}.weight`], 1, W[`tap_conf.${ti}.bias`]).map(sigmoid);
        const lastLogits = linear(hn.subarray((T - 1) * D), 1, D, W['lm_head.weight'], c.vocab_size);
        out.taps.push({ layer: l, conf: conf[T - 1], logits: lastLogits, probs: softmax(lastLogits) });
        const needDraft = c.correction_layers[ti] && !o.noCorrect && !(o.stopAt === ti);
        if (needDraft) {
          const all = linear(hn, T, D, W['lm_head.weight'], c.vocab_size), probs = [];
          for (let t = 0; t < T; t++) probs.push(softmax(all.subarray(t * c.vocab_size, (t + 1) * c.vocab_size)));
          drafts[ti] = { probs, conf };
        }
        const thr = o.exitIfConf && o.exitIfConf[ti];
        if (o.stopAt === ti || (thr != null && thr <= 1 && conf[T - 1] > thr)) {
          out.logits = lastLogits; out.probs = softmax(lastLogits); out.exitedAt = l; out.trace = trace;
          return out;
        }
      }
      if (l === c.loop_end) {
        const v = lastVec(Hs), hp = sigmoid(linear(rmsnorm(v, D, W['halt_norm.weight']), 1, D, W['halt.weight'], 1, W['halt.bias'])[0]);
        out.halts.push(hp); loopPass++;
        const again = adaptive ? (loopPass < c.loop_max_passes && hp < c.halt_threshold) : loopPass < o.passes;
        if (again) { l = c.loop_start; continue; }
        out.passes = loopPass; loopPass = 0;
      }
      if (l === c.verifier_layer) {
        out.risk = sigmoid(linear(rmsnorm(lastVec(Hs), D, W['verifier_norm.weight']), 1, D, W['verifier.weight'], 1, W['verifier.bias'])[0]);
      }
      l++;
    }
    out.logits = this.headLast(lastVec(Hs), W['final_norm.weight']);
    out.probs = softmax(out.logits);
    out.trace = trace;
    return out;
  };

  // ------------------------------------------------------------ text helpers
  const enc = new TextEncoder();
  const decodeBytes = (b) => new TextDecoder('utf-8').decode(new Uint8Array(b));
  function sym(i) {
    if (i === 10) return '⏎'; if (i === 32) return '␣'; if (i === 9) return '⇥';
    if (i < 32 || i === 127) return '<' + i.toString(16).padStart(2, '0') + '>';
    if (i >= 128) return '·';
    return String.fromCharCode(i);
  }
  function top(probs, k = 5) { return topk(probs, k).map((i) => ({ id: i, token: sym(i), p: probs[i] })); }
  function sample(probs, temperature, topP, rand) {
    if (!temperature) return topk(probs, 1)[0];
    const lg = Array.from(probs, (p) => Math.log(Math.max(p, 1e-30)) / temperature), p = softmax(lg);
    const order = topk(p, p.length); let cum = 0; const keep = [];
    for (const i of order) { if (cum >= topP) break; keep.push(i); cum += p[i]; }
    let r = rand() * keep.reduce((a, i) => a + p[i], 0);
    for (const i of keep) { r -= p[i]; if (r <= 0) return i; }
    return keep[keep.length - 1];
  }
  function mulberry(seed) { return function () { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const tick = () => new Promise((r) => setTimeout(r, 0));

  /**
   * Generate like centurion.observe.generate: each step tries an early exit at a confident tap,
   * otherwise runs the full model with the adaptive loop, and reruns with the maximum passes
   * when the verifier says the answer is risky. Yields one record per new token.
   */
  P.generate = async function* (prompt, o = {}) {
    const c = this.cfg, maxNew = o.maxNew || 40, ids = Array.from(enc.encode(prompt));
    const thr = o.thresholds || c.early_exit_thresholds, rand = mulberry(o.seed || 0);
    const verify = o.verifier !== false, earlyExit = o.earlyExit !== false;
    for (let n = 0; n < maxNew; n++) {
      const x = ids.slice(-(o.context || 256)), t0 = performance.now();
      let r = null, source = 'FINAL', layers;
      if (earlyExit) {
        r = this.forward(x, { passes: 1, exitIfConf: thr, record: o.record, noCorrect: o.noCorrect });
        if (r.exitedAt == null) r = null; else { source = 'TAP-' + (c.tap_layers.indexOf(r.exitedAt) + 1); layers = r.exitedAt; }
      }
      let rerun = false;
      if (!r) {
        r = this.forward(x, { passes: o.passes == null ? null : o.passes, record: o.record, noCorrect: o.noCorrect, ablate: o.ablate });
        if (verify && o.passes == null && r.risk > c.verifier_rerun_threshold && r.passes < c.loop_max_passes) {
          r = this.forward(x, { passes: c.loop_max_passes, record: o.record, noCorrect: o.noCorrect, ablate: o.ablate });
          rerun = true;
        }
        layers = c.n_layers + (r.passes - 1) * (c.loop_end - c.loop_start + 1);
      }
      const id = sample(r.probs, o.temperature || 0, o.topP || 0.95, rand);
      ids.push(id);
      yield { id, token: sym(id), text: decodeBytes(ids.slice(enc.encode(prompt).length)), source, layers, rerun,
        passes: r.exitedAt ? 0 : r.passes, risk: r.risk, taps: r.taps.map((t) => ({ layer: t.layer, conf: t.conf, top: top(t.probs, 3) })),
        top: top(r.probs, 5), gates: r.gates, halts: r.halts, trace: r.trace, ms: performance.now() - t0 };
      await tick();
    }
  };

  /** Self-speculative decoding: TAP-2 drafts `k` tokens, one full pass checks them all. */
  P.speculate = async function* (prompt, o = {}) {
    const c = this.cfg, k = o.draftLen || 4, maxNew = o.maxNew || 40, start = enc.encode(prompt).length;
    const ids = Array.from(enc.encode(prompt)); let proposed = 0, accepted = 0, fullPasses = 0;
    while (ids.length - start < maxNew) {
      const draft = [];
      for (let i = 0; i < k; i++) draft.push(topk(this.forward(ids.concat(draft), { passes: 1, stopAt: 1 }).logits, 1)[0]);
      // The full model's guess at every drafted slot (one pass in PyTorch; here, one per slot for clarity).
      const guess = [];
      for (let i = 0; i <= k; i++) guess.push(topk(this.forward(ids.concat(draft.slice(0, i)), { passes: 1 }).logits, 1)[0]);
      fullPasses++;
      let ok = 0; while (ok < k && draft[ok] === guess[ok]) ok++;
      const add = draft.slice(0, ok).concat([guess[ok]]);
      ids.push(...add); proposed += k; accepted += ok;
      yield { draft: draft.map(sym), accepted: ok, added: add.map(sym), text: decodeBytes(ids.slice(start)),
        acceptance: accepted / proposed, tokensPerPass: (ids.length - start) / fullPasses };
      await tick();
    }
  };

  // ------------------------------------------------------------ registry
  const cache = {};
  root.CenturionEngine = {
    available() { return Object.keys(root.CENTURION_MODELS || {}); },
    load(name) {
      if (cache[name]) return cache[name];
      const pack = (root.CENTURION_MODELS || {})[name];
      if (!pack) throw new Error('model not loaded: ' + name);
      cache[name] = new Model(name, pack);
      delete root.CENTURION_MODELS[name].b64; // free the 14 MB string once unpacked
      return cache[name];
    },
    encode: (s) => Array.from(enc.encode(s)), sym, top, softmax, topk,
  };
})(typeof window !== 'undefined' ? window : globalThis);
