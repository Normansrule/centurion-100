/* Live Lab: the trained tiny Centurion models running in your browser.
 * Loads data/model-<name>.js on demand (about 14 MB, once) and drives CenturionEngine.
 * Every coloured character can be clicked to open the inspector for that step.
 */
(function () {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const el = (tag, props = {}, kids = []) => { const e = Object.assign(document.createElement(tag), props); for (const k of [].concat(kids)) if (k != null) e.append(k); return e; };
  const pct = (x) => (x * 100).toFixed(x >= 0.995 || x < 0.1 ? 1 : 0) + '%';
  const STAGE = ['#ffb547', '#3fd3ff', '#c77dff', '#4ef0a0'];
  const SRC = { 'TAP-1': STAGE[0], 'TAP-2': STAGE[1], 'TAP-3': STAGE[2], FINAL: STAGE[3] };
  const MODELS = {
    'centurion-100-tiny': { label: 'Centurion-100 tiny', file: 'data/model-centurion-100-tiny.js' },
    'centurion-x-tiny': { label: 'Centurion-X tiny', file: 'data/model-centurion-x-tiny.js' },
    'centurion-100-tiny-math': { label: 'Centurion-100 tiny + math lesson', file: 'data/model-centurion-100-tiny-math.js' },
  };
  const root = $('#lab');
  if (!root) return;

  const state = { model: 'centurion-100-tiny', running: false, stop: false, steps: [], sel: -1 };
  const loading = {};
  function loadModel(name) {
    if (window.CenturionEngine && (window.CENTURION_MODELS || {})[name]) return Promise.resolve(CenturionEngine.load(name));
    if (loading[name]) return loading[name];
    loading[name] = new Promise((res, rej) => {
      const s = el('script', { src: MODELS[name].file });
      s.onload = () => { try { res(CenturionEngine.load(name)); } catch (e) { rej(e); } };
      s.onerror = () => { delete loading[name]; rej(new Error('Could not load ' + MODELS[name].file)); };
      document.body.append(s);
    });
    return loading[name];
  }

  // ------------------------------------------------------------ controls
  const ui = {
    prompt: $('#labPrompt'), go: $('#labGo'), stopB: $('#labStop'), spec: $('#labSpec'), cmp: $('#labCompare'),
    out: $('#labOut'), status: $('#labStatus'), stats: $('#labStats'), insp: $('#labInspect'),
    n: $('#labN'), temp: $('#labTemp'), exit: $('#labExit'), verify: $('#labVerify'), correct: $('#labCorrect'),
    passes: $('#labPasses'), ablate: $('#labAblate'), exitThr: $('#labThr'), thrVal: $('#labThrVal'), tempVal: $('#labTempVal'),
  };
  $$('#labModel .chip').forEach((c) => c.addEventListener('click', () => {
    if (state.running) return;
    state.model = c.dataset.model; $$('#labModel .chip').forEach((x) => x.classList.toggle('on', x === c));
    warm();
  }));
  $$('#labPrompts .chip').forEach((c) => c.addEventListener('click', () => {
    if (state.running) return;
    if (c.dataset.model && c.dataset.model !== state.model) {      // some prompts only make sense for one model
      state.model = c.dataset.model; $$('#labModel .chip').forEach((x) => x.classList.toggle('on', x.dataset.model === state.model));
    }
    ui.prompt.value = c.dataset.p; run();
  }));
  ui.temp.addEventListener('input', () => { ui.tempVal.textContent = (+ui.temp.value).toFixed(2); });
  ui.exitThr.addEventListener('input', () => { ui.thrVal.textContent = (+ui.exitThr.value).toFixed(2); });
  ui.go.addEventListener('click', () => run());
  ui.prompt.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); run(); } });
  ui.stopB.addEventListener('click', () => { state.stop = true; });
  ui.spec.addEventListener('click', () => speculate());
  ui.cmp.addEventListener('click', () => compare());
  for (let l = 1; l <= 20; l++) ui.ablate.append(el('option', { value: l, textContent: 'Skip layer ' + l }));

  function opts(model) {
    const c = model.cfg, thr = +ui.exitThr.value;
    return {
      maxNew: +ui.n.value, temperature: +ui.temp.value, record: true,
      earlyExit: ui.exit.checked, verifier: ui.verify.checked, noCorrect: !ui.correct.checked,
      passes: ui.passes.value === 'auto' ? null : +ui.passes.value,
      ablate: ui.ablate.value ? +ui.ablate.value : undefined,
      // TAP-1 stays off as in the CLI; TAP-2 and TAP-3 exit above the slider value (TAP-3 a little lower).
      thresholds: [1.01, thr, Math.max(0.5, thr - 0.05)],
      context: 256, seed: 1, _c: c,
    };
  }
  function setRunning(on, what) {
    state.running = on; state.stop = false;
    [ui.go, ui.spec, ui.cmp].forEach((b) => (b.disabled = on)); ui.stopB.disabled = !on;
    root.classList.toggle('busy', on);
    if (what) ui.status.textContent = what;
  }
  async function warm() {
    ui.status.textContent = 'Loading ' + MODELS[state.model].label + ' (about 14 MB, once)…';
    try {
      const m = await loadModel(state.model);
      ui.status.textContent = `${MODELS[state.model].label} ready: ${(m.params / 1e6).toFixed(1)}M parameters, ${m.cfg.n_layers} layers, trained ${m.steps || '?'} steps. Everything runs on this device.`;
      return m;
    } catch (e) {
      ui.status.textContent = e.message + (state.model === 'centurion-x-tiny' ? ' (the Centurion-X weights may not be exported yet)' : '');
      throw e;
    }
  }

  // ------------------------------------------------------------ generation
  async function run() {
    if (state.running) return;
    let m; try { m = await warm(); } catch (e) { return; }
    const prompt = ui.prompt.value || ' ';
    setRunning(true, 'Thinking…');
    ui.out.innerHTML = ''; state.steps = []; state.sel = -1;
    ui.out.append(el('span', { className: 'lab-prompt', textContent: prompt }));
    const caret = el('span', { className: 'lab-caret' }); ui.out.append(caret);
    let ms = 0, layers = 0;
    try {
      for await (const s of m.generate(prompt, opts(m))) {
        state.steps.push(s); ms += s.ms; layers += s.layers;
        const i = state.steps.length - 1;
        const ch = s.token === '⏎' ? '\n' : s.token === '␣' ? ' ' : s.token;
        const sp = el('span', { className: `t src-${s.source}` + (s.passes > 1 ? ' loop' : '') + (s.rerun ? ' rerun' : ''), textContent: ch, title: `${s.source} · click to inspect` });
        if (ch === '\n') sp.textContent = '⏎\n';
        sp.addEventListener('click', () => inspect(i));
        caret.before(sp);
        inspect(i);
        stats(m, ms, layers);
        if (state.stop) break;
      }
    } catch (e) { console.error(e); ui.status.textContent = 'Error: ' + e.message; }
    caret.remove();
    setRunning(false, ui.status.textContent === 'Thinking…' ? 'Done. Click any coloured character to see how it was made.' : ui.status.textContent);
  }
  function stats(m, ms, layers) {
    const n = state.steps.length, full = n * m.cfg.n_layers;
    const by = {}; state.steps.forEach((s) => (by[s.source] = (by[s.source] || 0) + 1));
    ui.stats.innerHTML = '';
    const add = (b, s) => ui.stats.append(el('div', { className: 'lab-stat' }, [el('b', { textContent: b }), el('span', { textContent: s })]));
    add(n, 'tokens');
    add((1000 * n / Math.max(ms, 1)).toFixed(1), 'tokens / second');
    add(pct(Math.max(0, 1 - layers / Math.max(full, 1))), 'layers skipped by early exit');
    add(Object.entries(by).map(([k, v]) => `${k} ${v}`).join(' · '), 'where tokens came from');
  }

  // ------------------------------------------------------------ inspector
  function bar(label, p, color, extra) {
    return el('div', { className: 'lab-bar' }, [
      el('code', { textContent: label }),
      el('div', { className: 'lab-track' }, [el('i', { style: `width:${Math.max(1, p * 100)}%;background:${color}` })]),
      el('span', { textContent: extra || pct(p) }),
    ]);
  }
  function inspect(i) {
    state.sel = i; const s = state.steps[i]; if (!s) return;
    $$('#labOut .t').forEach((t, k) => t.classList.toggle('sel', k === i));
    const box = ui.insp; box.innerHTML = '';
    const head = el('div', { className: 'lab-ihead' }, [
      el('span', { className: `big src-${s.source}`, textContent: s.token }),
      el('div', {}, [
        el('b', { textContent: s.source === 'FINAL' ? `Answered by the full model (${s.layers} layers${s.passes > 1 ? `, loop ran ${s.passes}×` : ''})` : `Answered early by ${s.source} after ${s.layers} of 20 layers` }),
        el('div', { className: 'muted', textContent: s.rerun ? 'The verifier flagged the first answer as risky, so the model thought again with the most loop passes.' : s.source === 'FINAL' ? 'No tap was confident enough to stop early.' : 'The tap\'s confidence beat the exit threshold, so the remaining layers were skipped.' }),
      ]),
    ]);
    box.append(head);

    const g1 = el('div', { className: 'lab-card' }, [el('h4', { textContent: 'Final choice: top 5' })]);
    s.top.forEach((t) => g1.append(bar(t.token, t.p, SRC[s.source])));
    const g2 = el('div', { className: 'lab-card' }, [el('h4', { textContent: 'The taps: guess and confidence' })]);
    s.taps.forEach((t, k) => g2.append(bar(`TAP-${k + 1} “${t.top[0].token}”`, t.conf, STAGE[k], 'conf ' + pct(t.conf))));
    if (!s.taps.length) g2.append(el('p', { className: 'muted', textContent: 'No tap readings.' }));
    const g3 = el('div', { className: 'lab-card' }, [el('h4', { textContent: 'Loop and verifier' })]);
    if (s.halts && s.halts.length) s.halts.forEach((h, k) => g3.append(bar(`halt? pass ${k + 1}`, h, STAGE[2])));
    if (s.risk != null) g3.append(bar('verifier risk', s.risk, s.risk > 0.5 ? '#ff5c7a' : STAGE[3]));
    if (!s.halts.length && s.risk == null) g3.append(el('p', { className: 'muted', textContent: 'Exited before the loop block and the verifier.' }));
    const gates = Object.entries(s.gates || {});
    if (gates.length) g3.append(el('p', { className: 'muted small', textContent: 'Correction gates: ' + gates.map(([l, g]) => `L${l} ${pct(g)}`).join(', ') }));
    box.append(el('div', { className: 'lab-grid' }, [g1, g2, g3]));

    if (s.trace) {
      box.append(lensView(s));
      box.append(expertView(s));
      box.append(attnView(s, i));
    }
  }

  // Logit lens: the top guess after every layer, shaded by probability.
  function lensView(s) {
    const card = el('div', { className: 'lab-card' }, [el('h4', { textContent: 'Logit lens: the guess after every layer' }),
      el('p', { className: 'muted small', textContent: 'Each cell decodes the residual stream at that depth. Watch the right answer appear and firm up. Darker = less sure.' })]);
    const row = el('div', { className: 'lab-lens' });
    s.trace.lens.forEach((e) => {
      const t = CenturionEngine.top(e.probs, 1)[0];
      const st = Math.min(3, Math.floor((e.layer - 1) / 5));
      const c = el('div', { className: 'lab-lcell', title: `layer ${e.layer}${e.pass > 1 ? ' pass ' + e.pass : ''}: “${t.token}” ${pct(t.p)}` }, [
        el('b', { textContent: t.token }), el('small', { textContent: (e.pass > 1 ? `${e.layer}·${e.pass}` : e.layer) }),
      ]);
      c.style.background = `color-mix(in srgb, ${STAGE[st]} ${Math.round(15 + 70 * t.p)}%, #0d0f18)`;
      if (t.id === s.id) c.classList.add('hit');
      row.append(c);
    });
    card.append(row);
    return card;
  }
  // Which experts each MoE layer picked for this token.
  function expertView(s) {
    const layers = s.trace.layers.filter((l) => l && l.experts);
    const card = el('div', { className: 'lab-card' }, [el('h4', { textContent: 'Experts picked for this token' }),
      el('p', { className: 'muted small', textContent: 'One row per MoE layer, one square per expert. Brightness is the routing weight. The always-on shared expert is not shown.' })]);
    if (!layers.length) { card.append(el('p', { className: 'muted', textContent: 'No MoE layers ran.' })); return card; }
    const E = layers[0].load.length, grid = el('div', { className: 'lab-experts', style: `grid-template-columns: 54px repeat(${E}, 1fr)` });
    layers.forEach((l) => {
      grid.append(el('code', { textContent: `L${l.layer}${l.pass > 1 ? '·' + l.pass : ''}` + (l.modSkipLast ? ' ↷' : '') }));
      const st = Math.min(3, Math.floor((l.layer - 1) / 5));
      for (let e = 0; e < E; e++) {
        const pick = l.experts.find((x) => x.expert === e);
        const sq = el('i', { title: pick ? `expert ${e}: weight ${pct(pick.weight)}` : `expert ${e}` });
        if (pick) sq.style.background = `color-mix(in srgb, ${STAGE[st]} ${Math.round(30 + 70 * pick.weight)}%, #0d0f18)`;
        grid.append(sq);
      }
    });
    card.append(grid);
    if (layers.some((l) => l.modSkipLast)) card.append(el('p', { className: 'muted small', textContent: '↷ = Mixture-of-Depths skipped this layer for this token.' }));
    return card;
  }
  // Attention of the newest token over the text, for one chosen layer and head.
  function attnView(s, i) {
    const att = s.trace.layers.filter((l) => l && l.attn);
    const card = el('div', { className: 'lab-card' }, [el('h4', { textContent: 'Where it looked: attention from the newest position' })]);
    if (!att.length) { card.append(el('p', { className: 'muted', textContent: 'No attention layers ran.' })); return card; }
    const pick = el('select', { className: 'lab-sel' });
    att.forEach((l, k) => pick.append(el('option', { value: k, textContent: `Layer ${l.layer}${l.pass > 1 ? ' pass ' + l.pass : ''} · ${l.kind}` })));
    const hp = el('select', { className: 'lab-sel' });
    const text = el('div', { className: 'lab-attn' });
    const R = 4, ids = CenturionEngine.encode(ui.prompt.value || ' ').concat(state.steps.slice(0, i).map((x) => x.id)).slice(-256);
    function draw() {
      const l = att[+pick.value], h = +hp.value; text.innerHTML = '';
      const w = l.attn[h], regs = w.slice(0, R).reduce((a, b) => a + b, 0);
      text.append(el('span', { className: 'reg', title: 'memory registers', style: `background: rgba(63,211,255,${Math.min(1, regs * 1.5)})`, textContent: `regs ${pct(regs)}` }));
      ids.forEach((id, k) => {
        const a = w[R + k] || 0;
        text.append(el('span', { textContent: CenturionEngine.sym(id), title: pct(a), style: `background: rgba(245,212,138,${Math.min(1, a * 2.2)})` }));
      });
    }
    const nh = att[0].attn.length; for (let h = 0; h < nh; h++) hp.append(el('option', { value: h, textContent: 'head ' + (h + 1) }));
    pick.value = String(att.length - 1);
    pick.addEventListener('change', draw); hp.addEventListener('change', draw);
    card.append(el('div', { className: 'lab-row' }, [pick, hp]),
      el('p', { className: 'muted small', textContent: 'Gold = how much this head attends to each earlier character when producing the next one. Sliding-window layers can only see the last 64 characters, plus the registers.' }), text);
    draw();
    return card;
  }

  // ------------------------------------------------------------ speculative decoding
  async function speculate() {
    if (state.running) return;
    let m; try { m = await warm(); } catch (e) { return; }
    setRunning(true, 'Self-speculative decoding: TAP-2 drafts 4 characters, the full model checks them…');
    ui.out.innerHTML = ''; ui.insp.innerHTML = ''; state.steps = [];
    ui.out.append(el('span', { className: 'lab-prompt', textContent: ui.prompt.value }));
    let last;
    for await (const r of m.speculate(ui.prompt.value || ' ', { maxNew: +ui.n.value, draftLen: 4 })) {
      last = r;
      r.draft.forEach((t, k) => ui.out.append(el('span', { className: 't ' + (k < r.accepted ? 'spec-ok' : 'spec-no'), textContent: t === '␣' ? ' ' : t === '⏎' ? '⏎\n' : t, title: k < r.accepted ? 'draft accepted' : 'draft rejected' })));
      const f = r.added[r.added.length - 1]; // the full model's own next character, always added
      ui.out.append(el('span', { className: 't spec-fix', textContent: f === '␣' ? ' ' : f === '⏎' ? '⏎\n' : f, title: 'from the full model' }));
      ui.stats.innerHTML = '';
      [[pct(r.acceptance), 'drafts accepted'], [r.tokensPerPass.toFixed(2), 'characters per full-model check'], [r.text.length, 'characters']].forEach(([b, s]) => ui.stats.append(el('div', { className: 'lab-stat' }, [el('b', { textContent: b }), el('span', { textContent: s })])));
      if (state.stop) break;
    }
    ui.insp.append(el('div', { className: 'lab-card' }, [el('h4', { textContent: 'How to read this' }),
      el('p', { innerHTML: '<span class="spec-ok">Green</span> characters were drafted by the cheap first half of the model (layers 1–10, ending at TAP-2) and confirmed by the full model. <span class="spec-no">Struck-out red</span> drafts were rejected. <span class="spec-fix">Underlined</span> characters come from the full model itself. The output is exactly what the full model would write; with a good draft it needs far fewer full passes.' })]));
    setRunning(false, last ? `Done: ${pct(last.acceptance)} of drafts accepted.` : 'Done.');
  }

  // ------------------------------------------------------------ compare the two models
  async function compare() {
    if (state.running) return;
    const prompt = ui.prompt.value || ' ';
    setRunning(true, 'Loading both models…');
    let ms;
    // the math model is compared with itself before the lesson; otherwise Centurion-100 vs Centurion-X
    const mathPair = state.model === 'centurion-100-tiny-math';
    const pair = mathPair ? ['centurion-100-tiny', 'centurion-100-tiny-math'] : ['centurion-100-tiny', 'centurion-x-tiny'];
    try { ms = await Promise.all(pair.map(loadModel)); } catch (e) { setRunning(false, 'Compare needs both models: ' + e.message); return; }
    ui.out.innerHTML = ''; ui.insp.innerHTML = ''; ui.stats.innerHTML = '';
    const cols = ms.map((m, k) => {
      const col = el('div', { className: 'lab-cmpcol' }, [el('h4', { textContent: MODELS[m.name].label }), el('div', { className: 'lab-cmptext' }, [el('span', { className: 'lab-prompt', textContent: prompt })]), el('div', { className: 'lab-cmpstats' })]);
      return col;
    });
    ui.out.append(el('div', { className: 'lab-cmp' }, cols));
    const res = [];
    for (let k = 0; k < ms.length; k++) {
      const m = ms[k], o = opts(m); let msum = 0, layers = 0, n = 0, by = {};
      ui.status.textContent = 'Running ' + MODELS[m.name].label + '…';
      for await (const s of m.generate(prompt, o)) {
        n++; msum += s.ms; layers += s.layers; by[s.source] = (by[s.source] || 0) + 1;
        cols[k].querySelector('.lab-cmptext').append(el('span', { className: `t src-${s.source}` + (s.passes > 1 ? ' loop' : ''), textContent: s.token === '␣' ? ' ' : s.token === '⏎' ? '⏎\n' : s.token }));
        if (state.stop) break;
      }
      res.push({ m, n, msum, layers, by });
      const st = cols[k].querySelector('.lab-cmpstats');
      st.innerHTML = '';
      [[`${(m.params / 1e6).toFixed(1)}M`, 'parameters'], [`${m.cfg.n_experts} × top-${m.cfg.top_k}`, 'experts'], [pct(Math.max(0, 1 - layers / (n * m.cfg.n_layers))), 'layers skipped'], [(1000 * n / msum).toFixed(1), 'tokens / s here']]
        .forEach(([b, s]) => st.append(el('div', { className: 'lab-stat' }, [el('b', { textContent: b }), el('span', { textContent: s })])));
      if (state.stop) break;
    }
    if (mathPair) {
      ui.insp.append(el('div', { className: 'lab-card' }, [el('h4', { textContent: 'Same model, before and after the lesson' }), el('p', { innerHTML:
        'Both columns are the same 20-layer network. The right one had an extra arithmetic lesson (see <a href="#arith-s">The arithmetic lesson</a>). Try a format it learned: <code>work: 38 + 47: </code> or <code>rev: 38 + 47 = </code>.' })]));
      setRunning(false, 'Same prompt, before and after the arithmetic lesson.');
      return;
    }
    ui.insp.append(el('div', { className: 'lab-card' }, [el('h4', { textContent: 'What is different inside' }), el('ul', { innerHTML:
      '<li><b>Centurion-X</b> has twice as many, half-size experts and picks 4 instead of 2, so each token gets a finer-grained mix.</li>' +
      '<li>Its global-attention layers store a 32-number <b>latent</b> instead of full keys and values (the full-size model saves 3.5× cache memory this way).</li>' +
      '<li>It keeps <b>two residual streams</b> (hyper-connections) mixed by learned weights, and lets tokens <b>skip</b> late layers (Mixture-of-Depths).</li>' +
      '<li>Its loop block may run <b>3</b> passes instead of 2.</li>' })]));
    setRunning(false, 'Same prompt, same settings, both models. Colours show where each character came from.');
  }

  // ------------------------------------------------------------ share links
  // #lab?m=centurion-x-tiny&p=Tokyo%20is%20in&exit=0&ver=1&cor=1&pass=auto&abl=&thr=0.95&t=0&n=40
  // opens the lab with exactly these settings and runs the prompt.
  const KN = { exit: ui.exit, ver: ui.verify, cor: ui.correct, pass: ui.passes, abl: ui.ablate, thr: ui.exitThr, t: ui.temp, n: ui.n };
  function shareURL() {
    const q = new URLSearchParams({ m: state.model, p: ui.prompt.value });
    for (const [k, e] of Object.entries(KN)) q.set(k, e.type === 'checkbox' ? (e.checked ? 1 : 0) : e.value);
    return location.href.split('#')[0] + '#lab?' + q.toString();
  }
  function applyHash() {
    if (!location.hash.startsWith('#lab?')) return false;
    const q = new URLSearchParams(location.hash.slice(5));
    if (MODELS[q.get('m')]) { state.model = q.get('m'); $$('#labModel .chip').forEach((x) => x.classList.toggle('on', x.dataset.model === state.model)); }
    if (q.has('p')) ui.prompt.value = q.get('p').slice(0, 200);
    for (const [k, e] of Object.entries(KN)) if (q.has(k)) { if (e.type === 'checkbox') e.checked = q.get(k) === '1'; else e.value = q.get(k); }
    ui.tempVal.textContent = (+ui.temp.value).toFixed(2); ui.thrVal.textContent = (+ui.exitThr.value).toFixed(2);
    root.closest('section').scrollIntoView();
    run();
    return true;
  }
  const shareB = el('button', { className: 'btn', id: 'labShare', textContent: '🔗 Copy link to this run' });
  shareB.addEventListener('click', async () => {
    const u = shareURL();
    try { await navigator.clipboard.writeText(u); shareB.textContent = '✓ Link copied'; }
    catch (e) { window.prompt('Copy this link:', u); }
    history.replaceState(null, '', u.slice(u.indexOf('#')));
    setTimeout(() => (shareB.textContent = '🔗 Copy link to this run'), 1800);
  });
  $('.lab-actions', root).append(shareB);
  window.addEventListener('hashchange', applyHash);

  // ------------------------------------------------------------ keyboard
  // g generate, s speculative, c compare, Esc stop, left/right step through characters, / focus the prompt
  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName);
    if (e.key === 'Escape' && state.running) { state.stop = true; return; }
    if (typing) return;
    const r = root.getBoundingClientRect();
    if (r.bottom < 0 || r.top > innerHeight) return;          // only while the lab is on screen
    const k = e.key;
    if (k === '/') { e.preventDefault(); ui.prompt.focus(); ui.prompt.select(); }
    else if (k === 'g') run();
    else if (k === 's') speculate();
    else if (k === 'c') compare();
    else if ((k === 'ArrowLeft' || k === 'ArrowRight') && state.steps.length) {
      e.preventDefault();
      const i = Math.max(0, Math.min(state.steps.length - 1, (state.sel < 0 ? 0 : state.sel) + (k === 'ArrowRight' ? 1 : -1)));
      inspect(i);
    }
  });
  $('.lab-actions', root).append(el('span', { className: 'lab-keys muted', innerHTML: 'Keys: <kbd>/</kbd> prompt · <kbd>g</kbd> generate · <kbd>s</kbd> speculative · <kbd>c</kbd> compare · <kbd>←</kbd><kbd>→</kbd> step through characters · <kbd>Esc</kbd> stop' }));

  if (applyHash()) return;
  // Warm up the default model when the section comes into view.
  if ('IntersectionObserver' in window) {
    new IntersectionObserver((es, io) => { if (es[0].isIntersecting) { io.disconnect(); warm().catch(() => {}); } }, { rootMargin: '300px' }).observe(root);
  }
})();
