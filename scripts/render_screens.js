// Screenshots of the interactive features for the README: node scripts/render_screens.js
// (needs Playwright with Chromium; the Live lab runs the real model, so this takes a minute or two)
const { chromium } = require('playwright');
const path = require('path');
const root = path.resolve(__dirname, '..'), site = 'file://' + path.join(root, 'docs');
const out = (n) => path.join(root, 'media', n);
const idle = (p) => p.waitForFunction(() => !document.getElementById('lab').classList.contains('busy'), null, { timeout: 300000 });

(async () => {
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const errs = [];
  const page = async (w, h) => { const p = await b.newPage({ viewport: { width: w, height: h }, deviceScaleFactor: 1.5 }); p.on('pageerror', (e) => errs.push(String(e))); return p; };

  let p = await page(1240, 900);
  await p.goto(site + '/index.html');
  await p.evaluate(() => document.querySelectorAll('.reveal').forEach((e) => e.classList.add('in', 'visible', 'shown')));
  await p.evaluate(() => document.getElementById('lab').scrollIntoView());
  await p.waitForFunction(() => /ready/.test(document.getElementById('labStatus').textContent), null, { timeout: 60000 });
  await p.fill('#labPrompt', '12 + 7 = '); await p.selectOption('#labN', '20');
  await p.click('#labGo'); await idle(p);
  await p.click('#labOut .t >> nth=1');
  await (await p.$('#lab .panel')).screenshot({ path: out('lab.png') });
  await p.click('#labCompare'); await idle(p);
  await (await p.$('#labOut')).screenshot({ path: out('lab-compare.png') });
  await p.evaluate(() => document.getElementById('learning').scrollIntoView());
  await (await p.$('#learnTL')).screenshot({ path: out('timeline.png') });
  await p.evaluate(() => document.getElementById('atlas-s').scrollIntoView());
  await p.click('.at-cell[data-l="2"][data-h="3"]'); await p.waitForTimeout(300);
  await p.addStyleTag({ content: 'nav.top{display:none!important}' });
  await (await p.$('#atlas')).screenshot({ path: out('atlas.png') });
  await p.evaluate(() => document.getElementById('arith-s').scrollIntoView());
  await (await p.$('#arith-s .wrap')).screenshot({ path: out('arith.png') });
  await p.close();

  p = await page(1400, 900);
  await p.goto(site + '/3d.html'); await p.waitForTimeout(1000);
  await p.fill('#thinkIn', 'Tokyo is in'); await p.click('#thinkGo');
  await p.waitForFunction(() => document.querySelectorAll('#thinkTxt span').length >= 4, null, { timeout: 120000 });
  await p.waitForTimeout(1500); await p.screenshot({ path: out('think-3d.png') });
  await p.close();

  p = await page(1300, 860);
  await p.goto(site + '/learn.html');
  await p.evaluate(() => window.scrollTo({ top: document.getElementById('6-taps-confidence-and-early-exit').offsetTop - 70, behavior: 'instant' }));
  await p.waitForTimeout(500); await p.screenshot({ path: out('learn.png') });
  await b.close();
  if (errs.length) { console.error(errs.join('\n')); process.exit(1); }
  console.log('wrote media/lab.png, lab-compare.png, timeline.png, think-3d.png, learn.png');
})();
