/* Head atlas: what every attention head in the trained tiny models does.
 * Data: data/heads.js (scripts/make_heads.py). Each head gets scores for a few
 * interpretable places it can look, a "lift" over chance, a role, and one real
 * attention map on an example sentence. */
(function () {
  'use strict';
  const D = window.CENTURION_HEADS, root = document.getElementById('atlas');
  if (!root) return;
  if (!D) { root.innerHTML = '<p class="muted">Head data missing. Run <code>python scripts/make_heads.py</code>.</p>'; return; }
  const $ = (s) => root.querySelector(s);
  const ROLE = {
    previous: ['#ffb547', 'Previous token', 'Looks at the character just before. Builds pairs like "th" and "qu" so later layers see whole fragments, not single letters.'],
    self: ['#f5d48a', 'Self', 'Mostly looks at its own position. It keeps the current character\'s information and adds little from elsewhere.'],
    register: ['#c77dff', 'Register sink', 'Parks attention on the memory registers when nothing in the text is useful. Real models do this too ("attention sinks").'],
    induction: ['#ff5c7a', 'Induction', 'Copy machinery: finds an earlier copy of this character and looks at what came next.'],
    same: ['#4ef0a0', 'Same character', 'Looks back at earlier copies of the current character.'],
    line: ['#3fd3ff', 'Line start', 'Anchors on the start of the line, where the topic word is ("count:", "The capital").'],
    broad: ['#5b6280', 'Broad mixer', 'Spreads its attention over many places at once. In a model this small, most heads are mixers.'],
  };
  const PLACES = ['previous', 'induction', 'same', 'line', 'register', 'self'];
  let model = Object.keys(D)[0], sel = null, filter = null;

  const mchips = $('#atModels');
  Object.keys(D).forEach((k) => {
    const b = document.createElement('button'); b.className = 'chip' + (k === model ? ' on' : ''); b.textContent = k.replace('-tiny', ' tiny');
    b.onclick = () => { model = k; sel = null; mchips.querySelectorAll('.chip').forEach((c) => c.classList.toggle('on', c === b)); draw(); };
    mchips.append(b);
  });

  function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }

  function draw() {
    const M = D[model], heads = M.heads, H = Math.max(...heads.map((h) => h.head)) + 1;
    // legend doubles as a filter
    $('#atLegend').innerHTML = Object.entries(ROLE).map(([k, [c, n]]) =>
      `<button class="at-key${filter === k ? ' on' : ''}${filter && filter !== k ? ' dim' : ''}" data-r="${k}"><i style="background:${c}"></i>${n} <b>${M.roles[k] || 0}</b></button>`).join('');
    $('#atLegend').querySelectorAll('button').forEach((b) => b.onclick = () => { filter = filter === b.dataset.r ? null : b.dataset.r; draw(); });

    // grid: one row per layer 1..20; DeltaNet layers have no attention map, shown as a bar
    const byL = {}; heads.forEach((h) => (byL[h.layer] = byL[h.layer] || []).push(h));
    const nL = 20; let rows = '';
    for (let l = 1; l <= nL; l++) {
      const hs = byL[l];
      rows += `<div class="at-row"><span class="at-l">L${l}</span>`;
      if (!hs) rows += `<span class="at-delta">gated DeltaNet · no attention map (a running memory instead)</span>`;
      else {
        hs.forEach((h) => {
          const c = ROLE[h.role][0], best = h.role === 'broad' ? 0 : h.lift[h.role];
          const a = h.role === 'broad' ? 0.55 : Math.min(1, 0.45 + best / 25);
          const hide = filter && filter !== h.role;
          const on = sel && sel.layer === h.layer && sel.head === h.head;
          rows += `<button class="at-cell${on ? ' on' : ''}" style="background:${c};opacity:${hide ? 0.12 : a}" data-l="${h.layer}" data-h="${h.head}" title="L${h.layer} head ${h.head}: ${ROLE[h.role][1]}" aria-label="Layer ${h.layer} head ${h.head}, ${ROLE[h.role][1]}"></button>`;
        });
        rows += `<span class="at-kind">${hs[0].attn}</span>`;
      }
      rows += '</div>';
    }
    $('#atGrid').innerHTML = rows;
    $('#atGrid').querySelectorAll('.at-cell').forEach((b) => b.onclick = () => { sel = heads.find((h) => h.layer === +b.dataset.l && h.head === +b.dataset.h); draw(); });
    if (!sel) sel = heads.slice().sort((a, b) => (b.lift.previous || 0) - (a.lift.previous || 0))[0];
    detail(M, sel);
  }

  function detail(M, h) {
    const [c, n, why] = ROLE[h.role];
    const bars = PLACES.map((k) => {
      const v = h.scores[k], ch = M.chance[k];
      return `<div class="at-bar"><span>${k}</span><div><i style="width:${Math.min(100, v * 100)}%;background:${ROLE[k][0]}"></i><em style="left:${Math.min(100, ch * 100)}%" title="chance"></em></div><b>${(v * 100).toFixed(0)}%</b><small>${h.lift[k]}× chance</small></div>`;
    }).join('');
    $('#atDetail').innerHTML = `<div class="at-title"><i style="background:${c}"></i><b>Layer ${h.layer} · head ${h.head}</b> <span class="muted">${h.attn} attention</span></div>
      <h3 style="color:${c}">${n}</h3><p class="muted">${why}</p>
      <div class="at-bars">${bars}</div>
      <p class="muted" style="font-size:.8rem">Bars show the share of this head's attention that lands on each kind of place, averaged over ${M.n_texts} held-out snippets. The thin mark is what an evenly spread head would score.</p>`;
    heat(M, h);
  }

  // the real attention map on the example sentence: rows = the character reading, columns = what it looks at
  function heat(M, h) {
    const cv = $('#atHeat'), toks = M.example_tokens, R = M.registers, S = toks.length;
    const cell = 11, padL = 18, padT = 18 + R * 0;
    const W = padL + (R + S) * cell + 4, Ht = padT + S * cell + 4;
    const dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr; cv.height = Ht * dpr; cv.style.width = '100%'; cv.style.maxWidth = W + 'px';
    const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = '#0d0f18'; g.fillRect(0, 0, W, Ht);
    g.font = '9px ui-monospace, monospace'; g.textAlign = 'center'; g.textBaseline = 'middle';
    const col = ROLE[h.role][0], rgb = [1, 3, 5].map((i) => parseInt(col.slice(i, i + 2), 16));
    for (let j = 0; j < R + S; j++) {
      g.fillStyle = j < R ? '#c77dff' : '#8c93ad';
      g.fillText(j < R ? 'r' : (toks[j - R] === ' ' ? '·' : toks[j - R]), padL + j * cell + cell / 2, 9);
    }
    for (let i = 0; i < S; i++) {
      g.fillStyle = '#8c93ad'; g.fillText(toks[i] === ' ' ? '·' : toks[i], 8, padT + i * cell + cell / 2);
      const row = h.example[i];
      for (let j = 0; j < R + i + 1; j++) {
        const v = Math.sqrt(row[j] || 0);   // sqrt so small weights stay visible
        g.fillStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${v.toFixed(3)})`;
        g.fillRect(padL + j * cell, padT + i * cell, cell - 1, cell - 1);
      }
    }
    g.strokeStyle = '#c77dff66'; g.beginPath(); g.moveTo(padL + R * cell - 0.5, padT); g.lineTo(padL + R * cell - 0.5, Ht); g.stroke();
  }

  draw();
})();
