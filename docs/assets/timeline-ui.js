/* "Watch it learn": the same prompts at three moments of training, with held-out
 * metrics and the training-loss curve. Data: data/timeline.js (scripts/make_timeline.py). */
(function () {
  'use strict';
  const T = window.CENTURION_TIMELINE, root = document.getElementById('learnTL');
  if (!root) return;
  if (!T || !Object.keys(T).length) { root.innerHTML = '<p class="muted">Timeline data missing. Run <code>python scripts/make_timeline.py</code>.</p>'; return; }
  const $ = (s) => root.querySelector(s);
  const NAMES = { 'centurion-100-tiny': 'Centurion-100 tiny', 'centurion-x-tiny': 'Centurion-X tiny' };
  const STAGE = ['#ffb547', '#3fd3ff', '#c77dff', '#4ef0a0'];
  let model = Object.keys(T)[0], idx = T[model].points.length - 1;

  const mchips = $('#tlModels');
  Object.keys(T).forEach((k) => {
    const b = document.createElement('button'); b.className = 'chip' + (k === model ? ' on' : ''); b.textContent = NAMES[k] || k;
    b.onclick = () => { model = k; idx = Math.min(idx, T[k].points.length - 1); mchips.querySelectorAll('.chip').forEach((c) => c.classList.toggle('on', c === b)); draw(); };
    mchips.append(b);
  });
  const slider = $('#tlStep');
  slider.addEventListener('input', () => { idx = +slider.value; draw(); });
  $('#tlPlay').addEventListener('click', async () => {
    for (let i = 0; i < T[model].points.length; i++) { idx = i; draw(); await new Promise((r) => setTimeout(r, 1400)); }
  });

  function esc(s) { return s.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c])); }
  function draw() {
    const pts = T[model].points, p = pts[idx];
    slider.max = pts.length - 1; slider.value = idx;
    $('#tlStepLabel').textContent = `step ${p.step.toLocaleString()} of ${pts[pts.length - 1].step.toLocaleString()}`;
    const cards = [
      [p.loss.toFixed(3), 'held-out loss (lower is better)'],
      [(p.acc * 100).toFixed(1) + '%', 'next characters right (full model)'],
      ...p.taps.map((t, k) => [(t.acc * 100).toFixed(1) + '%', `TAP-${k + 1} right` + (t.exit_rate ? ` · exits ${(t.exit_rate * 100).toFixed(0)}%` : '')]),
    ];
    $('#tlCards').innerHTML = cards.map(([b, s], k) => `<div class="lab-stat"${k > 1 ? ` style="border-color:${STAGE[k - 2]}55"` : ''}><b>${b}</b><span>${s}</span></div>`).join('');
    $('#tlSamples').innerHTML = p.samples.map((s) => {
      const chars = Array.from(s.text);
      const body = chars.map((c, k) => `<span class="t src-${s.sources[k] || 'FINAL'}">${c === '\n' ? '⏎' : esc(c)}</span>`).join('');
      return `<div class="tl-sample"><span class="lab-prompt">${esc(s.prompt)}</span>${body}</div>`;
    }).join('');
    drawCurve();
  }
  function drawCurve() {
    const c = T[model].curve, svg = $('#tlCurve');
    if (!c || !c.length) { svg.innerHTML = ''; svg.style.display = 'none'; svg.parentNode.style.gridTemplateColumns = '1fr'; return; }
    svg.style.display = ''; svg.parentNode.style.gridTemplateColumns = '';
    const W = 640, H = 220, L = 42, B = 26, maxS = c[c.length - 1][0], ys = c.map((r) => r[2]).concat(c.map((r) => r[5]));
    const top = Math.min(3.5, Math.max(...ys)), lo = 0;
    const X = (s) => L + (W - L - 10) * s / maxS, Y = (v) => 10 + (H - B - 10) * (1 - (Math.min(v, top) - lo) / (top - lo));
    const line = (col, i) => `<polyline fill="none" stroke="${col}" stroke-width="2" points="${c.map((r) => `${X(r[0]).toFixed(1)},${Y(r[i]).toFixed(1)}`).join(' ')}"/>`;
    const grid = [0, 1, 2, 3].filter((v) => v <= top).map((v) => `<line x1="${L}" x2="${W - 10}" y1="${Y(v)}" y2="${Y(v)}" stroke="#262b40"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`).join('');
    const step = T[model].points[idx].step;
    svg.innerHTML = grid + line(STAGE[0], 3) + line(STAGE[1], 4) + line(STAGE[2], 5) + line(STAGE[3], 2) +
      `<line x1="${X(step)}" x2="${X(step)}" y1="8" y2="${H - B}" stroke="#e9ecf5" stroke-dasharray="4 4"/>` +
      `<text x="${W / 2}" y="${H - 4}" text-anchor="middle">training step</text>` +
      `<g class="tl-key"><text x="${W - 14}" y="24" text-anchor="end"><tspan fill="${STAGE[3]}">final</tspan> · <tspan fill="${STAGE[2]}">TAP-3</tspan> · <tspan fill="${STAGE[1]}">TAP-2</tspan> · <tspan fill="${STAGE[0]}">TAP-1</tspan> loss</text></g>`;
  }
  draw();
})();
