/* Centurion-100 explorer: all animations are hand-rolled (no libraries) so
   the page works offline inside the desktop app too. */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const STAGE = ["#ffb547", "#3fd3ff", "#c77dff", "#4ef0a0"];
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const T = window.CENTURION_TRACES || null;
  const sleep = (ms) => new Promise((r) => setTimeout(r, reduce ? 0 : ms));
  const ease = (t) => 1 - Math.pow(1 - t, 3);
  function tween(dur, fn) {
    return new Promise((res) => {
      if (reduce) { fn(1); return res(); }
      const t0 = performance.now();
      (function f(now) {
        const t = Math.min(1, (now - t0) / dur);
        fn(ease(t));
        t < 1 ? requestAnimationFrame(f) : res();
      })(t0);
    });
  }
  const el = (tag, attrs = {}, html = "") => { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; };
  const svgEl = (tag, attrs = {}) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  const show = (t) => esc(t === "␣" ? "␣" : t);
  const stageColor = (layer, n) => STAGE[Math.min(3, Math.floor((layer - 1) / (n / 4)))];

  // run `fn` the first time `node` scrolls into view
  function onView(node, fn, threshold = 0.25) {
    if (!node) return;
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { io.disconnect(); fn(); } }), { threshold });
    io.observe(node);
  }

  // ---------------------------------------------------------------- chrome
  const progress = $("#progress");
  addEventListener("scroll", () => {
    const h = document.documentElement;
    progress.style.width = (100 * h.scrollTop / (h.scrollHeight - h.clientHeight)) + "%";
  }, { passive: true });
  const rio = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && e.target.classList.add("in")), { threshold: 0.12 });
  $$(".reveal").forEach((n) => rio.observe(n));
  const tip = $("#tip");
  function showTip(html, ev) { tip.innerHTML = html; tip.style.opacity = 1; tip.style.left = Math.min(innerWidth - 270, ev.clientX + 14) + "px"; tip.style.top = (ev.clientY + 14) + "px"; }
  function hideTip() { tip.style.opacity = 0; }

  // counters in hero
  $$("[data-count]").forEach((n) => {
    const to = +n.dataset.count, suf = n.dataset.suffix || "";
    setTimeout(() => tween(1800, (t) => (n.textContent = Math.round(to * t) + suf)), 400);
  });

  // ---------------------------------------------------------------- hero tower
  (function hero() {
    const cv = $("#heroCanvas"), ctx = cv.getContext("2d");
    let W, H, dpr, particles = [], t = 0;
    const N = 100, taps = [25, 50, 75], loop = [56, 65];
    function size() { dpr = Math.min(2, devicePixelRatio || 1); W = cv.clientWidth; H = cv.clientHeight; cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); }
    size(); addEventListener("resize", size);
    const glow = new Float32Array(N + 1);
    function geom() {
      const narrow = W < 860;
      const cx = narrow ? W * 0.5 : W * 0.74, top = H * 0.1, bot = H * 0.92;
      return { cx, top, bot, w: narrow ? W * 0.7 : Math.min(360, W * 0.3), step: (bot - top) / N, alpha: narrow ? 0.35 : 1 };
    }
    function spawn() {
      const exitAt = Math.random() < 0.35 ? taps[Math.floor(Math.random() * 3)] : 0;
      particles.push({ l: 0, x: (Math.random() - 0.5) * 0.8, v: 0.18 + Math.random() * 0.22, exitAt, loops: Math.random() < 0.3 ? 1 : 0, life: 1, out: 0 });
    }
    function frame() {
      t++;
      const g = geom();
      ctx.clearRect(0, 0, W, H);
      ctx.globalAlpha = g.alpha;
      // slabs
      for (let l = 1; l <= N; l++) {
        const y = g.bot - l * g.step, s = Math.min(3, Math.floor((l - 1) / 25));
        const wob = Math.sin(t * 0.02 + l * 0.2) * 3;
        const w = g.w * (0.82 + 0.18 * Math.sin(l / N * Math.PI));
        glow[l] *= 0.92;
        ctx.fillStyle = STAGE[s];
        ctx.globalAlpha = g.alpha * (0.13 + glow[l] * 0.7);
        ctx.fillRect(g.cx - w / 2 + wob, y, w, Math.max(1.5, g.step * 0.55));
        if (taps.includes(l) || l === 90) {
          ctx.globalAlpha = g.alpha * (0.6 + 0.4 * Math.sin(t * 0.05 + l));
          ctx.fillStyle = l === 90 ? "#ff5c7a" : "#f5d48a";
          ctx.fillRect(g.cx + w / 2 + 10 + wob, y - 1, 26, 3);
          ctx.font = "11px ui-monospace, monospace";
          ctx.fillText(l === 90 ? "VERIFIER" : "TAP-" + (taps.indexOf(l) + 1), g.cx + w / 2 + 42 + wob, y + 4);
        }
      }
      // loop arc
      const y1 = g.bot - loop[0] * g.step, y2 = g.bot - loop[1] * g.step;
      ctx.globalAlpha = g.alpha * 0.5; ctx.strokeStyle = "#c77dff"; ctx.lineWidth = 2; ctx.setLineDash([4, 6]); ctx.lineDashOffset = -t * 0.6;
      ctx.beginPath(); ctx.ellipse(g.cx - g.w / 2 - 18, (y1 + y2) / 2, 14, (y1 - y2) / 2, 0, Math.PI / 2, Math.PI * 1.5); ctx.stroke(); ctx.setLineDash([]);
      ctx.globalAlpha = g.alpha * 0.8; ctx.fillStyle = "#c77dff"; ctx.font = "11px ui-monospace, monospace"; ctx.textAlign = "right";
      ctx.fillText("⟳ LOOP", g.cx - g.w / 2 - 38, (y1 + y2) / 2 + 4); ctx.textAlign = "left";
      // particles
      if (t % 7 === 0 && particles.length < 60) spawn();
      for (const p of particles) {
        if (p.out) { p.out += 1; p.life -= 0.03; }
        else {
          p.l += p.v;
          const li = Math.floor(p.l);
          if (li >= 1 && li <= N) glow[li] = Math.min(1, glow[li] + 0.25);
          if (p.loops && p.l >= loop[1] + 1) { p.l = loop[0]; p.loops = 0; }
          if (p.exitAt && p.l >= p.exitAt) { p.out = 1; }
          if (p.l > N) { p.out = 1; }
        }
        const y = g.bot - p.l * g.step;
        const x = g.cx + p.x * g.w * 0.5 + (p.out ? p.out * 3 : 0);
        const s = Math.min(3, Math.floor(Math.max(0, p.l - 1) / 25));
        ctx.globalAlpha = Math.max(0, p.life) * g.alpha;
        ctx.fillStyle = p.out && p.exitAt ? "#f5d48a" : STAGE[s];
        ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = 12;
        ctx.beginPath(); ctx.arc(x, y, p.out ? 3 + p.out * 0.1 : 2.6, 0, 7); ctx.fill();
        ctx.shadowBlur = 0;
      }
      particles = particles.filter((p) => p.life > 0);
      ctx.globalAlpha = 1;
      requestAnimationFrame(frame);
    }
    if (reduce) { for (let i = 0; i < 40; i++) spawn(); }
    requestAnimationFrame(frame);
  })();

  // ---------------------------------------------------------------- anatomy
  (function anatomy() {
    const box = $("#anatomy"), steps = $$("#anatSteps .step");
    const g = $("#miniExperts");
    for (let i = 0; i < 16; i++) g.appendChild(svgEl("rect", { x: 196 + i * 8.2, y: 178, width: 6, height: 8, rx: 1.5, fill: "#3a2d52" }));
    const rects = $$("rect", g);
    setInterval(() => {
      const pick = new Set(); while (pick.size < 4) pick.add(Math.floor(Math.random() * 16));
      rects.forEach((r, i) => r.setAttribute("fill", pick.has(i) ? "#c77dff" : "#3a2d52"));
    }, 900);
    let auto = 0, timer;
    function set(i) {
      steps.forEach((s, j) => s.classList.toggle("on", j === i));
      box.classList.add("focus");
      const part = steps[i].dataset.part;
      $$(".part", box).forEach((p) => p.classList.toggle("hot", p.dataset.part === part));
    }
    steps.forEach((s, i) => s.addEventListener("click", () => { clearInterval(timer); set(i); }));
    onView(box, () => { set(0); timer = setInterval(() => set(auto = (auto + 1) % steps.length), 3200); });
  })();

  // ---------------------------------------------------------------- layer map
  (function layerMap() {
    const host = $("#layermap"), detail = $("#layerDetail");
    const cfgs = [Calc.base(), Calc.centurionX()];
    let cur = 0, filter = null;
    const sym = { sliding: "▪", global: "◆", linear: "≈" };
    const tagSym = (t) => t.startsWith("TAP") ? "★" : t === "CORRECTION" ? "✚" : t === "LOOP" ? "⟳" : t === "VERIFIER" ? "◉" : t === "MoD" ? "»" : "";
    function render(animate) {
      const c = cfgs[cur], rows = Calc.layerMap(c);
      host.innerHTML = "";
      rows.forEach((r, i) => {
        const special = r.tags.filter((t) => t !== "MoD");
        const cell = el("div", { className: `cell st-${"abcd"[r.stage]}` + (special.length ? " tag" : "") });
        const s = special.length ? tagSym(special[0]) : r.tags.includes("MoD") ? "»" : sym[r.attention];
        cell.innerHTML = special.length ? `<i>${s}</i>` : s;
        cell.dataset.kind = r.attention;
        if (filter === "tags" ? !r.tags.length : filter && r.attention !== filter) cell.classList.add("dim");
        cell.addEventListener("mouseenter", (ev) => showTip(`<b>L${r.layer}</b> · ${r.attention}${r.ffn === "dense" ? " · dense FFN" : " · MoE"}<br>${r.tags.join(" · ") || "&nbsp;"}`, ev));
        cell.addEventListener("mousemove", (ev) => showTip(tip.innerHTML, ev));
        cell.addEventListener("mouseleave", hideTip);
        cell.addEventListener("click", () => { $$(".cell", host).forEach((x) => x.classList.remove("sel")); cell.classList.add("sel"); describe(c, r); });
        host.appendChild(cell);
        if (animate) setTimeout(() => cell.classList.add("in"), reduce ? 0 : 12 * i + (r.stage * 60));
        else cell.classList.add("in");
      });
    }
    const explain = {
      sliding: "Sliding-window attention over the last 4,096 tokens with RoPE base 10,000. Cheap, local: syntax and nearby facts.",
      global: "Global attention over the whole 262k context, RoPE base 1,000,000 + YaRN scaling. Long-range retrieval.",
      linear: "Gated DeltaNet: a fixed 32 × [128×128] memory updated by the delta rule. Constant memory however long the text.",
      "TAP-1": "TAP-1: reads out a next-token guess + confidence. Deep supervision weight 0.10.",
      "TAP-2": "TAP-2: reads out a guess; also the draft model for self-speculative decoding. Weight 0.20.",
      "TAP-3": "TAP-3: last middle output before Stage D. Weight 0.30.",
      CORRECTION: "Correction layer: receives the previous tap's soft draft embedding through a learned gate.",
      LOOP: "Loop block (L56–65): may run again with a pass embedding added, if the halting head or verifier asks.",
      VERIFIER: "Verifier tap: predicts the probability that the final top token is wrong.",
      MoD: "Mixture-of-Depths (Centurion-X): a router lets easy tokens skip this layer.",
    };
    function describe(c, r) {
      const p = r.params, total = Object.values(p).reduce((a, b) => a + b, 0);
      const act = p.attention + p.norms + (p.dense_ffn || 0) + (p.router || 0) + (p.experts ? (c.top_k + c.n_shared_experts) * 3 * c.d_model * c.expert_hidden : 0);
      detail.innerHTML = `<h3 style="color:${STAGE[r.stage]}">Layer ${r.layer} · Stage ${"ABCD"[r.stage]}</h3>
        <p>${explain[r.attention]}${r.tags.map((t) => " " + explain[t]).join("")}</p>
        <div class="grid2" style="gap:0 24px">
          <div class="row"><span>attention params</span><span>${Calc.human(p.attention)}</span></div>
          <div class="row"><span>feed-forward</span><span>${r.ffn === "dense" ? "dense SwiGLU " + Calc.human(p.dense_ffn) : `${c.n_experts}+${c.n_shared_experts} experts · ${Calc.human(p.experts)}`}</span></div>
          <div class="row"><span>total in this layer</span><span>${Calc.human(total)}</span></div>
          <div class="row"><span>active per token</span><span>${Calc.human(act)}</span></div>
        </div>`;
    }
    $$("#mapToggle .chip").forEach((ch) => ch.addEventListener("click", () => {
      if (ch.dataset.v !== undefined) { cur = +ch.dataset.v; $$("#mapToggle [data-v]").forEach((x) => x.classList.toggle("on", x === ch)); render(true); }
      else { filter = filter === ch.dataset.f ? null : ch.dataset.f; $$("#mapToggle [data-f]").forEach((x) => x.classList.toggle("on", x.dataset.f === filter)); render(false); }
    }));
    render(false); $$(".cell", host).forEach((c) => c.classList.remove("in"));
    onView(host, () => render(true));
  })();

  // ---------------------------------------------------------------- traces needed below
  if (!T) {
    $$("#lens .panel, #taps .panel, #correct .panel, #moe .panel, #loop .panel").forEach((p) => (p.innerHTML = '<p class="muted">Trace data missing. Run <code>python -m centurion export</code>.</p>'));
  }
  const prompts = T ? T.prompts : [];
  const nL = T ? T.tiny_config.n_layers : 20;
  const tapLayers = T ? T.tiny_config.tap_layers : [5, 10, 15];
  let sel = 0;
  const listeners = [];
  function select(i) { sel = i; listeners.forEach((f) => f(prompts[i])); $$(".chip[data-prompt]").forEach((c) => c.classList.toggle("on", +c.dataset.prompt === i)); }
  function promptChips(host) {
    prompts.forEach((p, i) => {
      const c = el("span", { className: "chip" + (i === 0 ? " on" : "") }); c.dataset.prompt = i;
      c.textContent = p.prompt.length > 34 ? "…" + p.prompt.slice(-32) : p.prompt;
      c.addEventListener("click", () => select(i)); host.appendChild(c);
    });
  }
  if (T) { promptChips($("#lensPrompts")); promptChips($("#loopPrompts")); }

  // ---------------------------------------------------------------- logit lens
  let lensRun = 0;
  async function playLens(p) {
    const run = ++lensRun, rows = $("#lensRows"), big = $("#bigGuess");
    rows.innerHTML = ""; big.textContent = "·"; big.style.color = "#fff";
    const list = p.lens.filter((r) => r.pass_no === 1 || true);
    for (const r of list) {
      if (run !== lensRun) return;
      const t = r.top[0], col = stageColor(r.layer, nL);
      const row = el("div", { className: "lrow" + (tapLayers.includes(r.layer) ? " tap" : "") });
      row.innerHTML = `<span style="color:${col}">L${r.layer}${r.pass_no > 1 ? "′" : ""}</span><div class="bar"><i style="background:${col}"></i></div><span class="tk">${show(t.token)}</span><span class="muted">${(t.p * 100).toFixed(0)}%</span>`;
      row.title = r.top.map((x) => `${x.token} ${(x.p * 100).toFixed(1)}%`).join("   ");
      rows.appendChild(row);
      requestAnimationFrame(() => { row.classList.add("in"); $("i", row).style.width = Math.max(2, t.p * 100) + "%"; });
      big.textContent = t.token; big.style.color = col;
      await sleep(140);
    }
    big.textContent = p.final[0].token;
    big.animate && !reduce && big.animate([{ transform: "scale(1.4)" }, { transform: "scale(1)" }], { duration: 500, easing: "cubic-bezier(.3,1.6,.5,1)" });
    playHeat(p, run);
  }
  async function playHeat(p, run) {
    const h = $("#heat"), g = p.grid, cols = g.input.length;
    h.style.gridTemplateColumns = `34px repeat(${cols}, minmax(20px, 1fr))`;
    h.innerHTML = '<div class="hdr"></div>' + g.input.map((c) => `<div class="hdr">${show(c)}</div>`).join("");
    const cells = [];
    for (let r = g.rows.length - 1; r >= 0; r--) {
      const row = g.rows[r];
      h.insertAdjacentHTML("beforeend", `<div class="hdr">L${row.layer}</div>`);
      row.tokens.forEach((tk, j) => {
        const d = el("div"), col = stageColor(row.layer, nL);
        d.textContent = tk; d.style.background = col + Math.round(row.p[j] * 200 + 20).toString(16).padStart(2, "0");
        d.title = `L${row.layer} after “${g.input[j]}”: ${tk} (${(row.p[j] * 100).toFixed(0)}%)`;
        h.appendChild(d); cells.push([r, d]);
      });
    }
    for (let r = 0; r < g.rows.length; r++) {
      if (run !== lensRun) return;
      cells.filter((c) => c[0] === r).forEach((c) => c[1].classList.add("in"));
      await sleep(60);
    }
  }
  if (T) {
    listeners.push((p) => playLens(p));
    $("#lensPlay").addEventListener("click", () => playLens(prompts[sel]));
    onView($("#lensRows"), () => playLens(prompts[sel]));
  }

  // ---------------------------------------------------------------- taps / generation
  function gauge(label, conf, tok, color) {
    const r = 44, C = 2 * Math.PI * r;
    const g = el("div", { className: "gauge" });
    g.innerHTML = `<svg viewBox="0 0 110 110"><circle cx="55" cy="55" r="${r}" fill="none" stroke="#1d2236" stroke-width="9"/>
      <circle cx="55" cy="55" r="${r}" fill="none" stroke="${color}" stroke-width="9" stroke-linecap="round" transform="rotate(-90 55 55)" stroke-dasharray="0 ${C}"/>
      <text x="55" y="52" text-anchor="middle" fill="#fff" font-size="18" font-family="monospace" font-weight="700">0%</text>
      <text x="55" y="72" text-anchor="middle" fill="#8c93ad" font-size="10">confidence</text></svg>
      <div class="lbl">${label}</div><div class="tok" style="color:${color}">${show(tok)}</div>`;
    const arc = g.querySelectorAll("circle")[1], txt = g.querySelector("text");
    g.play = () => tween(1200, (t) => { arc.setAttribute("stroke-dasharray", `${C * conf * t} ${C}`); txt.textContent = Math.round(conf * 100 * t) + "%"; });
    return g;
  }
  let genRun = 0;
  async function playTaps(p) {
    const host = $("#gauges"); host.innerHTML = "";
    const cols = [STAGE[0], STAGE[1], STAGE[2]];
    const gs = p.taps.map((t, i) => gauge(`TAP-${t.tap} · L${t.layer}${t.agrees_with_final ? " ✓" : ""}`, t.confidence, t.top[0].token, cols[i]));
    gs.push(gauge(`FINAL · L${nL}`, 1 - p.verifier_risk, p.final[0].token, STAGE[3]));
    gs[3].querySelector("text + text").textContent = "1 − risk";
    gs.forEach((g) => host.appendChild(g));
    for (const g of gs) { g.play(); await sleep(250); }
  }
  async function playGen(p) {
    const run = ++genRun, host = $("#gen"), bars = $("#depthbars");
    host.innerHTML = `<span class="p">${esc(p.prompt)}</span>`; bars.innerHTML = "";
    const steps = p.generation.steps, maxL = nL + (T.tiny_config.loop_end - T.tiny_config.loop_start + 1) * (T.tiny_config.loop_max_passes - 1);
    for (const s of steps) {
      if (run !== genRun) return;
      const ch = s.token === "␣" ? " " : s.token === "⏎" ? "⏎" : s.token;
      const sp = el("span", { className: `t src-${s.source}` + (s.loop_passes > 1 ? " loop" : "") });
      sp.textContent = ch; sp.title = `${s.source} · ${s.layers} layers` + (s.verifier_risk != null ? ` · risk ${s.verifier_risk}` : "");
      host.appendChild(sp);
      const b = el("i"); b.style.background = { "TAP-1": STAGE[0], "TAP-2": STAGE[1], "TAP-3": STAGE[2], FINAL: STAGE[3] }[s.source];
      bars.appendChild(b); requestAnimationFrame(() => (b.style.height = (100 * s.layers / maxL) + "%"));
      await sleep(110);
    }
    const saved = p.generation.compute_saved, acc = p.speculative.acceptance, tpp = p.speculative.tokens_per_full_pass;
    tween(900, (t) => { $("#saved").textContent = Math.round(saved * 100 * t) + "%"; $("#specAcc").textContent = Math.round(acc * 100 * t) + "%"; $("#specTok").textContent = (tpp * t).toFixed(1); });
  }
  if (T) {
    listeners.push((p) => { playTaps(p); playGen(p); });
    $("#genPlay").addEventListener("click", () => playGen(prompts[sel]));
    onView($("#gauges"), () => { playTaps(prompts[sel]); playGen(prompts[sel]); });
  }

  // ---------------------------------------------------------------- correction
  let corrK = 0;
  function playCorr(p) {
    if (!p) return;
    const tap = p.taps[corrK], host = $("#cands");
    const tot = tap.top.reduce((a, b) => a + b.p, 0);
    host.innerHTML = "";
    tap.top.forEach((c, i) => {
      const r = el("div", { className: "cand" });
      r.innerHTML = `<span class="tk" style="text-align:center;background:#171b2b;border-radius:5px">${show(c.token)}</span><div class="bar"><i style="background:${STAGE[corrK]}"></i></div><span class="muted">${(c.p / tot * 100).toFixed(0)}%</span>`;
      host.appendChild(r);
      setTimeout(() => ($("i", r).style.width = (c.p / tot * 100) + "%"), 80 * i + 50);
    });
    host.appendChild(el("div", { className: "muted", style: "font-size:.75rem" }, "… top-16 in the model; top-5 shown"));
    const gates = Object.values(p.correction_gates || {});
    const gv = gates[corrK] || 0.018;
    tween(1000, (t) => ($("#gateVal").textContent = (gv * t).toFixed(3)));
    blend(tap.top.map((c) => c.p / tot));
  }
  let blendT = 0, blendW = [1];
  function blend(w) { blendW = w; blendT = 0; }
  (function blendLoop() {
    const cv = $("#blendCanvas"); if (!cv) return; const ctx = cv.getContext("2d");
    function f() {
      const W = cv.clientWidth, H = cv.clientHeight; if (cv.width !== W * 2) { cv.width = W * 2; cv.height = H * 2; ctx.scale(2, 2); }
      blendT = Math.min(1, blendT + 0.012);
      ctx.clearRect(0, 0, W, H);
      // each candidate is a coloured wave (its "embedding"); they fade into a weighted mixture
      const k = blendW.length, mix = new Float32Array(64);
      for (let i = 0; i < k; i++) {
        ctx.globalAlpha = (1 - blendT) * 0.7 + 0.05;
        ctx.strokeStyle = `hsl(${200 + i * 30},90%,65%)`; ctx.lineWidth = 1.5; ctx.beginPath();
        for (let j = 0; j < 64; j++) {
          const v = Math.sin(j * (0.25 + i * 0.13) + i * 2 + performance.now() / 900) * Math.cos(j * 0.05 * (i + 1));
          mix[j] += v * blendW[i];
          const x = j / 63 * W, y = H / 2 + v * H * 0.18 + (i - k / 2) * 6 * (1 - blendT);
          j ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = blendT; ctx.strokeStyle = "#f5d48a"; ctx.lineWidth = 3; ctx.shadowColor = "#f5d48a"; ctx.shadowBlur = 10; ctx.beginPath();
      for (let j = 0; j < 64; j++) { const x = j / 63 * W, y = H / 2 + mix[j] * H * 0.3; j ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke(); ctx.shadowBlur = 0; ctx.globalAlpha = 1;
      ctx.fillStyle = "#f5d48a"; ctx.font = "11px monospace"; ctx.fillText("e_draft", 8, 16);
      requestAnimationFrame(f);
    }
    f();
  })();
  if (T) {
    $$("#corrPick .chip").forEach((c) => c.addEventListener("click", () => { corrK = +c.dataset.k; $$("#corrPick .chip").forEach((x) => x.classList.toggle("on", x === c)); playCorr(prompts[sel]); }));
    listeners.push(playCorr);
    onView($("#cands"), () => playCorr(prompts[sel]));
  }

  // ---------------------------------------------------------------- MoE
  (function moe() {
    const svg = $("#moeSvg"); if (!svg) return;
    const nE = T ? T.tiny_config.n_experts : 16, k = T ? T.tiny_config.top_k : 4;
    const ex = [];
    const cols = nE > 8 ? 8 : nE, rows = Math.ceil(nE / cols);
    svg.appendChild(svgEl("text", { x: 20, y: 150, fill: "#8c93ad", "font-size": 12 })).textContent = "token";
    const tok = svgEl("circle", { cx: 40, cy: 170, r: 12, fill: "#f5d48a" }); svg.appendChild(tok);
    const router = svgEl("rect", { x: 110, y: 140, width: 70, height: 60, rx: 10, fill: "#171b2b", stroke: "#c77dff" }); svg.appendChild(router);
    svg.appendChild(svgEl("text", { x: 145, y: 175, fill: "#c77dff", "font-size": 13, "text-anchor": "middle" })).textContent = "router";
    const lines = svgEl("g"); svg.appendChild(lines);
    for (let i = 0; i < nE; i++) {
      const x = 230 + (i % cols) * 30, y = 30 + Math.floor(i / cols) * (240 / rows) + 20;
      const r = svgEl("rect", { x, y, width: 22, height: 22, rx: 5, fill: "#241c33", stroke: "#3a2d52" });
      svg.appendChild(r); ex.push({ r, x: x + 11, y: y + 11 });
    }
    const shared = svgEl("rect", { x: 230, y: 268, width: 232, height: 22, rx: 6, fill: "rgba(78,240,160,.15)", stroke: "#4ef0a0" }); svg.appendChild(shared);
    svg.appendChild(svgEl("text", { x: 346, y: 283, fill: "#4ef0a0", "font-size": 11, "text-anchor": "middle" })).textContent = "shared expert (always on)";
    let tick = 0;
    function route() {
      tick++;
      lines.innerHTML = "";
      const pick = new Set(); while (pick.size < k) pick.add(Math.floor(Math.random() * nE));
      tok.setAttribute("fill", STAGE[tick % 4]);
      ex.forEach((e, i) => { e.r.setAttribute("fill", pick.has(i) ? "#c77dff" : "#241c33"); });
      pick.forEach((i) => {
        const e = ex[i], p = svgEl("path", { d: `M180 170 C 205 170, 205 ${e.y}, ${e.x - 11} ${e.y}`, stroke: "#c77dff", "stroke-width": 1.5, fill: "none", class: "flow" });
        lines.appendChild(p);
      });
      lines.appendChild(svgEl("path", { d: "M52 170 L110 170", stroke: "#f5d48a", "stroke-width": 2, class: "flow" }));
    }
    route(); setInterval(route, 1400);
    if (!T) return;
    const slider = $("#moeSlider");
    function keys(p) { return Object.keys(p.experts).sort((a, b) => parseFloat(a) - parseFloat(b)); }
    function draw() {
      const p = prompts[sel], ks = keys(p);
      slider.max = ks.length - 1; const key = ks[Math.min(+slider.value, ks.length - 1)];
      const counts = p.experts[key], mx = Math.max(...counts, 1);
      const h = $("#hist");
      if (h.children.length !== counts.length) { h.innerHTML = ""; counts.forEach(() => h.appendChild(el("i"))); }
      counts.forEach((c, i) => { h.children[i].style.height = (100 * c / mx) + "%"; h.children[i].title = `expert ${i}: ${c}`; });
      $("#moeLayerLbl").textContent = "layer " + key.replace(".", " (pass ") + (key.includes(".") ? ")" : "");
      const s = counts.reduce((a, b) => a + b, 0), ent = -counts.reduce((a, c) => a + (c ? c / s * Math.log(c / s) : 0), 0);
      $("#moeEnt").textContent = `balance ${(ent / Math.log(counts.length) * 100).toFixed(0)}%`;
    }
    slider.addEventListener("input", draw);
    listeners.push(draw);
    onView($("#hist"), draw);
  })();

  // ---------------------------------------------------------------- loop / verifier
  (function loopViz() {
    const svg = $("#loopSvg"); if (!svg) return;
    const cx = 200, cy = 200, R = 140;
    svg.appendChild(svgEl("circle", { cx, cy, r: R, fill: "none", stroke: "#1d2236", "stroke-width": 26 }));
    const arc = svgEl("circle", { cx, cy, r: R, fill: "none", stroke: "#c77dff", "stroke-width": 26, "stroke-linecap": "round", transform: `rotate(-90 ${cx} ${cy})`, "stroke-dasharray": `0 ${2 * Math.PI * R}`, opacity: .8 });
    svg.appendChild(arc);
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + i / 10 * 2 * Math.PI;
      const t = svgEl("text", { x: cx + Math.cos(a) * R, y: cy + Math.sin(a) * R + 4, fill: "#fff", "font-size": 10, "text-anchor": "middle", "font-family": "monospace" });
      t.textContent = "L" + (56 + i); svg.appendChild(t);
    }
    const label = svgEl("text", { x: cx, y: cy - 6, fill: "#fff", "font-size": 30, "text-anchor": "middle", "font-family": "monospace", "font-weight": 800 }); svg.appendChild(label);
    const sub = svgEl("text", { x: cx, y: cy + 20, fill: "#8c93ad", "font-size": 12, "text-anchor": "middle" }); svg.appendChild(sub);
    const dot = svgEl("circle", { r: 9, fill: "#f5d48a" }); svg.appendChild(dot);
    let run = 0;
    async function play(p) {
      const me = ++run, C = 2 * Math.PI * R;
      const passes = p ? p.loop_passes : 2;
      ["#halt1", "#halt2", "#risk"].forEach((s) => ($(s).style.width = 0));
      for (let k = 0; k < passes; k++) {
        label.textContent = `pass ${k + 1}`; sub.textContent = k ? "pass embedding #2 added at L56" : "layers 56–65";
        await tween(1600, (t) => {
          if (me !== run) return;
          const a = -Math.PI / 2 + t * 2 * Math.PI;
          dot.setAttribute("cx", cx + Math.cos(a) * R); dot.setAttribute("cy", cy + Math.sin(a) * R);
          arc.setAttribute("stroke-dasharray", `${C * t} ${C}`);
        });
        if (me !== run) return;
        if (p && p.halt_probs[k] != null) $(k ? "#halt2" : "#halt1").style.width = (p.halt_probs[k] * 100) + "%";
        await sleep(400);
      }
      label.textContent = passes === 1 ? "1 pass" : passes + " passes";
      sub.textContent = passes === 1 ? "halting head: good enough" : "halting head: think again";
      if (p) {
        $("#risk").style.width = (p.verifier_risk * 100) + "%";
        $("#loopTxt").innerHTML = `next token <b style="color:var(--d)">${show(p.final[0].token)}</b> · p(halt) after pass 1 = ${p.halt_probs[0].toFixed(2)} · verifier risk = ${(p.verifier_risk * 100).toFixed(0)}%` +
          (p.verifier_risk > 0.5 ? " → <span style='color:var(--red)'>high risk: rerun loop / lower temperature</span>" : " → confident");
      }
    }
    listeners.push(play);
    onView(svg, () => play(prompts[sel]));
  })();

  // ---------------------------------------------------------------- ablation
  if (T) onView($("#abl"), () => {
    const host = $("#abl"), rows = T.ablation, mx = Math.max(...rows.map((r) => r.delta_loss), 0.01);
    rows.forEach((r, i) => {
      const b = el("i"); b.style.background = stageColor(r.layer, nL); b.title = `L${r.layer}: +${r.delta_loss.toFixed(3)} loss`;
      host.appendChild(b); setTimeout(() => (b.style.height = Math.max(1, 100 * Math.max(0, r.delta_loss) / mx) + "%"), 40 * i);
    });
    $("#ablLast").textContent = "L" + rows.length;
  });

  // ---------------------------------------------------------------- calculator
  (function calc() {
    const presets = [Calc.base(), Calc.centurionX(),
      Object.assign(Calc.base(), { name: "dense", n_experts: 1, n_shared_experts: 0, top_k: 1, expert_hidden: 18432 }),
      Object.assign(Calc.base(), { name: "tiny", n_layers: 20, d_model: 128, n_heads: 4, n_kv_heads: 2, head_dim: 32, vocab_size: 256, n_experts: 8, top_k: 2, expert_hidden: 128, dense_ffn_hidden: 384, linear_heads: 4, linear_head_dim: 32, max_seq_len: 512, sliding_window: 64, n_registers: 4, dense_layers: [1], tap_layers: [5, 10, 15], correction_layers: [6, 11, 16], loop_start: 12, loop_end: 13, verifier_layer: 18 })];
    let c = Object.assign({}, presets[0]);
    const S = [
      ["n_layers", "layers", 4, 200, 1], ["d_model", "d_model (width)", 128, 16384, 128], ["n_heads", "query heads", 1, 128, 1],
      ["n_kv_heads", "KV heads (GQA)", 1, 64, 1], ["n_experts", "routed experts", 1, 512, 1], ["top_k", "experts per token", 1, 64, 1],
      ["expert_hidden", "expert hidden", 64, 20480, 64], ["vocab_size", "vocabulary", 256, 400000, 256],
      ["max_seq_len", "context (KV calc)", 512, 1048576, 512], ["latent_kv_dim", "latent KV (0 = off)", 0, 2048, 32],
    ];
    const host = $("#sliders");
    S.forEach(([key, lbl, mn, mx, st]) => {
      const d = el("div", { className: "sl" });
      d.innerHTML = `<label>${lbl}<b></b></label><input type="range" min="${mn}" max="${mx}" step="${st}">`;
      const inp = $("input", d), b = $("b", d);
      inp.addEventListener("input", () => { c[key] = +inp.value; if (key === "top_k" && c.top_k > c.n_experts) c.top_k = c.n_experts; update(); });
      d.sync = () => { inp.value = c[key]; b.textContent = key === "max_seq_len" ? c[key].toLocaleString() : c[key]; };
      host.appendChild(d);
    });
    const GC = { attention: "#3fd3ff", experts: "#c77dff", dense_ffn: "#ffb547", embeddings: "#f5d48a", routers: "#4ef0a0", norms: "#8c93ad", other: "#ff5c7a" };
    const legend = $("#cLegend"), stack = $("#cStack");
    Object.keys(GC).forEach((k) => { stack.appendChild(el("i", { style: `background:${GC[k]};width:0` })); legend.appendChild(el("span", {}, `<b style="color:${GC[k]}">■</b>${k.replace("_", " ")} <span data-g="${k}"></span>`)); });
    let shown = { t: 0, a: 0 };
    function update() {
      $$(".sl", host).forEach((d) => d.sync());
      const r = Calc.count(c), kv = Calc.kv(c, c.max_seq_len);
      const from = Object.assign({}, shown);
      tween(500, (t) => { $("#cTotal").textContent = Calc.human(from.t + (r.total - from.t) * t); $("#cActive").textContent = Calc.human(from.a + (r.active - from.a) * t); });
      shown = { t: r.total, a: r.active };
      Object.keys(GC).forEach((k, i) => { stack.children[i].style.width = (100 * r.groups[k] / r.total) + "%"; $(`[data-g="${k}"]`).textContent = Calc.human(r.groups[k]); });
      $("#cKV").textContent = Calc.humanBytes(kv.total);
      const mxkv = Math.max(kv.global, kv.sliding, kv.linear, 1);
      $("#cKVrows").innerHTML = [["global", kv.global, "#3fd3ff"], ["sliding", kv.sliding, "#ffb547"], ["linear", kv.linear, "#4ef0a0"]]
        .map(([n, v, col]) => `<div class="kvrow"><span class="muted">${n} layers</span><div class="bar"><i style="width:${100 * v / mxkv}%;background:${col}"></i></div><span class="mono">${Calc.humanBytes(v)}</span></div>`).join("");
    }
    $$("#calcPresets .chip").forEach((ch) => ch.addEventListener("click", () => {
      c = Object.assign({}, presets[+ch.dataset.p]); $$("#calcPresets .chip").forEach((x) => x.classList.toggle("on", x === ch)); update();
    }));
    update();
  })();

  // ---------------------------------------------------------------- Centurion-X
  (function cx() {
    const up = [
      ["🧩", "Fine-grained experts", "256 experts × 1024 hidden, top-16 (was 128 × 2048, top-8). Same FLOPs and size, but 10<sup>" + Math.round(Calc.log10Choose(256, 16)) + "</sup> expert combinations instead of 10<sup>" + Math.round(Calc.log10Choose(128, 8)) + "</sup>, so specialisation is sharper and easier to see."],
      ["🗜️", "Latent KV on global layers", "Global layers cache a 512-wide latent instead of full keys and values. The KV cache at 262k tokens drops from 11.3 GB to 3.2 GB."],
      ["⟳", "Up to 3 loop passes", "The loop block can run three times on genuinely hard tokens: 100 distinct layers → up to 120 layer-passes, decided by the halting head."],
      ["»", "Mixture-of-Depths in Stage D", "A router lets easy tokens skip late layers. Combined with early exit, compute follows difficulty."],
      ["🔀", "Hyper-connections", "Two residual streams mixed by learned weights, which eases signal flow through 100 layers. Visible as a 2×2 mixing matrix per layer."],
      ["🎓", "Tap self-distillation", "Taps learn from the final layer's distribution as well as the labels, so early exits agree with the full model more often."],
    ];
    const host = $("#upgrades");
    up.forEach(([ic, h, p]) => host.appendChild(el("div", { className: "upg" }, `<div class="ic">${ic}</div><h3>${h}</h3><p>${p}</p>`)));
    const a = Calc.base(), b = Calc.centurionX(), ra = Calc.count(a), rb = Calc.count(b), ka = Calc.kv(a, 262144), kb = Calc.kv(b, 262144);
    const rows = [["", "Centurion-100", "Centurion-X"], ["total parameters", Calc.human(ra.total), Calc.human(rb.total)], ["active per token", Calc.human(ra.active), Calc.human(rb.active)],
      ["experts (routed / shared / top-k)", "128 / 1 / 8", "256 / 2 / 16"], ["KV cache @ 262k", Calc.humanBytes(ka.total), Calc.humanBytes(kb.total)],
      ["max layer-passes", "110", "120"], ["residual streams", "1", "2"], ["early-exit training", "CE", "CE + self-distill"], ["late-layer skipping", "—", "Mixture-of-Depths"]];
    const vs = $("#vs");
    rows.forEach((r, i) => r.forEach((v, j) => vs.appendChild(el("div", { className: (i === 0 ? "h" : "") + (j === 2 && i ? " x" : "") }, v))));
  })();

  // ---------------------------------------------------------------- download: point at the right file
  (function dl() {
    const ua = navigator.userAgent, os = /Win/.test(ua) ? "win" : /Mac/.test(ua) ? "mac" : /Linux/.test(ua) ? "linux" : null;
    if (os) { const a = $(`.dl[data-os="${os}"]`); if (a) a.style.borderColor = "var(--gold)"; }
    if (window.centurionDesktop) {
      $("#download").style.display = "none";
      $$('a[href="#download"]').forEach((a) => (a.style.display = "none"));
    }
  })();
})();
