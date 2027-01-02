/* The arithmetic lesson: base model vs three fine-tuned formats, on 250 held-out sums.
 * Data: data/arith.js (scripts/make_arith.py). */
(function () {
  'use strict';
  const D = window.CENTURION_ARITH, root = document.getElementById('arith');
  if (!root) return;
  if (!D || !D.variants.length) { root.innerHTML = '<p class="muted">Arithmetic data missing. Run <code>python scripts/make_arith.py</code>.</p>'; return; }
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const pct = (x) => Math.round(x * 100) + '%';
  const COL = { base: '#8c93ad', plain: '#ffb547', reversed: '#3fd3ff', work: '#4ef0a0' };
  const WHY = {
    base: 'Sums are 1 line in 9 of the original corpus. The model learned roughly how big the answer is, but not the last digit.',
    plain: 'Same format, but half of the lesson is sums. To write the first digit it must already know whether the units carry, before it has written them.',
    reversed: 'The answer is written units first (85 becomes 58), like column addition. Each digit only needs digits the model has already seen or written.',
    work: 'The model writes the column addition: units, carry, tens, then the answer. Every step is one single-digit sum it can look up.',
  };
  const best = D.variants.reduce((a, b) => (b.acc > a.acc ? b : a));
  const base = D.variants.find((v) => v.key === 'base');
  const diag = document.getElementById('arDiag');
  if (diag && base) diag.innerHTML = [
    [pct(base.first), 'first digit right, before the lesson', 'It knows roughly how big the answer is: 38 + 47 is "eighty-something".'],
    [pct(base.units), 'last digit right, before the lesson', 'About what guessing would get. The last digit needs two specific digits combined exactly.'],
    [pct(best.acc), `after the "${best.title.toLowerCase()}" lesson`, `On ${best.n} sums it never practised, and it still knows its capitals (${pct(best.capitals)}) and counting (${pct(best.counting)}).`],
  ].map(([b, t, d]) => `<div class="lab-stat"><b>${b}</b><span>${t}</span><small class="muted">${d}</small></div>`).join('');
  const find = document.getElementById('arFind');
  if (find) find.innerHTML = '<b>What we learned.</b> The format matters as much as the practice. Writing the answer in the order the work is done (units first, or the whole column sum) turns a hard jump into a chain of easy steps, each one a single-digit fact. ' +
    '<b>Two honest limits:</b> none of the models can add numbers from 50 to 99, because no lesson ever showed them a tens digit above 4, so they learned the sums they were taught rather than the rule for any size. ' +
    'And our first exam had a bug: it held out every sum whose last digits match (like 45 + 45), so the models never saw 5 + 5 and <i>every</i> format failed those sums, even "show your work", which confidently wrote 5+5=2. A model cannot reason its way to a fact it was never shown. ' +
    '<a href="#lab?m=centurion-100-tiny-math&p=work%3A%2038%20%2B%2047%3A%20&exit=1&ver=1&cor=1&pass=auto&abl=&thr=0.95&t=0&n=40">Try the math model in the Live lab →</a>';
  root.querySelector('#arCards').innerHTML = D.variants.map((v) => {
    const c = COL[v.key];
    const ex = v.examples.map((e) => `<div class="ar-ex"><span class="${e.right ? 'ok' : 'bad'}">${e.right ? '✓' : '✗'}</span><code><span class="muted">${esc(e.prompt)}</span>${
      Array.from(e.text.split('\n')[0]).map((ch, k) => `<span class="src-${e.sources[k] || 'FINAL'}">${esc(ch)}</span>`).join('')}</code></div>`).join('');
    return `<div class="ar-card${v === best ? ' best' : ''}" style="--c:${c}">
      <div class="ar-head"><b>${esc(v.title)}</b>${v === best ? '<span class="ar-badge">best</span>' : ''}</div>
      <code class="ar-fmt"><span class="muted">${esc(v.prompt)}</span>${esc(v.answer)}</code>
      <div class="ar-big">${pct(v.acc)}</div><div class="muted ar-sub">of ${v.n} sums it never practised</div>
      <div class="ar-bar"><i style="width:${v.acc * 100}%"></i></div>
      <div class="ar-mini"><span>with a carry <b>${pct(v.carry)}</b></span><span>no carry <b>${pct(v.no_carry)}</b></span><span>last digit right <b>${pct(v.units)}</b></span><span title="40 sums with a number from 50 to 99, which no lesson used">numbers 50–99 <b>${pct(v.beyond)}</b></span></div>
      <p class="ar-why">${WHY[v.key] || ''}</p>
      <div class="ar-keep muted">Old skills: capitals ${pct(v.capitals)}, counting ${pct(v.counting)}</div>
      <div class="ar-exs">${ex}</div>
    </div>`;
  }).join('');
})();
