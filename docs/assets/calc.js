/* Port of centurion/params.py + config presets, so the page can do live maths. */
(function () {
  const PATTERN = ["sliding", "sliding", "linear", "sliding", "global"];

  function base() {
    return {
      name: "Centurion-100", n_layers: 100, d_model: 7168, n_heads: 56, n_kv_heads: 8, head_dim: 128,
      vocab_size: 200000, max_seq_len: 262144, sliding_window: 4096, linear_heads: 32, linear_head_dim: 128,
      latent_kv_dim: 0, dense_layers: [1, 2, 3], dense_ffn_hidden: 18432, n_experts: 128, n_shared_experts: 1,
      top_k: 8, expert_hidden: 2048, n_registers: 64, tap_layers: [25, 50, 75], correction_layers: [26, 51, 76],
      verifier_layer: 90, loop_start: 56, loop_end: 65, loop_max_passes: 2, mtp_heads: 2, hyper_connections: 1,
      mixture_of_depths: false, mod_start_layer: 76,
    };
  }
  function centurionX() {
    return Object.assign(base(), {
      name: "Centurion-X", n_experts: 256, n_shared_experts: 2, top_k: 16, expert_hidden: 1024,
      latent_kv_dim: 512, loop_max_passes: 3, hyper_connections: 2, mixture_of_depths: true,
    });
  }
  const kind = (c, l) => PATTERN[(l - 1) % PATTERN.length];
  const isDense = (c, l) => c.dense_layers.includes(l);
  const isMod = (c, l) => c.mixture_of_depths && l >= c.mod_start_layer;
  const swiglu = (d, h) => 3 * d * h;

  function attn(c, k) {
    const D = c.d_model;
    if (k === "linear") {
      const H = c.linear_heads, Dh = c.linear_head_dim;
      return D * 3 * H * Dh + (D * 2 * H + 2 * H) + 2 * Dh + D * H * Dh + Dh + H * Dh * D;
    }
    const H = c.n_heads, KV = c.n_kv_heads, Dh = c.head_dim;
    const lat = k === "global" ? c.latent_kv_dim : 0;
    const kv = lat ? D * lat + lat + lat * 2 * KV * Dh : D * 2 * KV * Dh;
    return D * H * Dh + kv + 2 * Dh + (D * H + H) + H * Dh * D;
  }

  function block(c, l) {
    const D = c.d_model, o = { norms: 2 * D, attention: attn(c, kind(c, l)) };
    if (isDense(c, l)) o.dense_ffn = swiglu(D, c.dense_ffn_hidden);
    else { o.router = D * c.n_experts; o.experts = (c.n_experts + c.n_shared_experts) * swiglu(D, c.expert_hidden); }
    if (isMod(c, l)) o.mod = D + 1;
    return o;
  }

  function count(c) {
    const D = c.d_model, V = c.vocab_size;
    const g = { attention: 0, dense_ffn: 0, experts: 0, routers: 0, norms: 0 };
    let nMoe = 0;
    for (let l = 1; l <= c.n_layers; l++) {
      const b = block(c, l);
      g.attention += b.attention; g.dense_ffn += b.dense_ffn || 0; g.experts += b.experts || 0;
      g.routers += (b.router || 0) + (b.mod || 0); g.norms += b.norms;
      if (!isDense(c, l)) nMoe++;
    }
    g.embeddings = 2 * V * D;
    g.other = c.n_registers * D + 3 * (2 * D + 1) + 3 * (D + 1) * D + 3 + 2 * (2 * D + 1) + c.loop_max_passes * D + D
      + (c.hyper_connections > 1 ? c.n_layers * (2 * c.hyper_connections + c.hyper_connections ** 2) : 0);
    const total = Object.values(g).reduce((a, b) => a + b, 0);
    const perTokExperts = (c.top_k + c.n_shared_experts) * swiglu(D, c.expert_hidden);
    const active = g.attention + g.dense_ffn + g.norms + g.routers + nMoe * perTokExperts + D * V + g.other;
    let loopExtra = 0;
    for (let l = c.loop_start; l <= c.loop_end; l++) {
      const b = block(c, l);
      loopExtra += b.attention + (b.dense_ffn || 0) + b.norms + (b.router || 0) + (isDense(c, l) ? 0 : perTokExperts);
    }
    return { groups: g, total, active, loopExtra, nMoe };
  }

  function kv(c, ctx) {
    let g = 0, s = 0, lin = 0;
    for (let l = 1; l <= c.n_layers; l++) {
      const k = kind(c, l);
      if (k === "global") g += (c.latent_kv_dim || 2 * c.n_kv_heads * c.head_dim) * ctx;
      else if (k === "linear") lin += c.linear_heads * c.linear_head_dim ** 2 * 2;
      else s += 2 * c.n_kv_heads * c.head_dim * Math.min(ctx, c.sliding_window);
    }
    return { global: g, sliding: s, linear: lin, total: g + s + lin };
  }

  function human(n) {
    for (const [u, d] of [["T", 1e12], ["B", 1e9], ["M", 1e6], ["K", 1e3]]) if (Math.abs(n) >= d) return (n / d).toFixed(1) + u;
    return String(Math.round(n));
  }
  function humanBytes(n) {
    for (const [u, d] of [["TB", 1e12], ["GB", 1e9], ["MB", 1e6], ["KB", 1e3]]) if (n >= d) return (n / d).toFixed(n / d >= 100 ? 0 : 1) + " " + u;
    return Math.round(n) + " B";
  }
  // log10 of n-choose-k, for "how many expert combinations?"
  function log10Choose(n, k) {
    let s = 0;
    for (let i = 0; i < k; i++) s += Math.log10(n - i) - Math.log10(i + 1);
    return s;
  }

  function stageOf(c, l) { return Math.min(3, Math.floor((l - 1) / (c.n_layers / 4))); }
  function layerMap(c) {
    const rows = [];
    for (let l = 1; l <= c.n_layers; l++) {
      const tags = [];
      if (c.tap_layers.includes(l)) tags.push("TAP-" + (c.tap_layers.indexOf(l) + 1));
      if (c.correction_layers.includes(l)) tags.push("CORRECTION");
      if (l >= c.loop_start && l <= c.loop_end) tags.push("LOOP");
      if (l === c.verifier_layer) tags.push("VERIFIER");
      if (isMod(c, l)) tags.push("MoD");
      rows.push({ layer: l, stage: stageOf(c, l), attention: kind(c, l), ffn: isDense(c, l) ? "dense" : "moe", tags, params: block(c, l) });
    }
    return rows;
  }

  window.Calc = { base, centurionX, count, kv, human, humanBytes, log10Choose, layerMap, block };
})();
