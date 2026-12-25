// Renders the 3D tower to PNG stills and a spinning GIF for the README.
// Usage (from the repo root): node scripts/render_3d.js
// Needs Playwright with Chromium, Python 3 with Pillow, and ffmpeg (optional, for the MP4).
const { chromium } = require('playwright');
const path = require('path'), fs = require('fs'), os = require('os');
const { execFileSync } = require('child_process');

const root = path.resolve(__dirname, '..');
const page3d = 'file://' + path.join(root, 'docs', '3d.html');
const out = path.join(root, 'media');

const STILLS = [
  { name: '3d-tower', mode: 'architecture', view: 'front', t: 4.2, w: 1600, h: 1000 },
  { name: '3d-taps', mode: 'architecture', view: 'taps', t: 6.0, w: 1600, h: 1000 },
  { name: '3d-loop', mode: 'architecture', view: 'loop', t: 7.5, w: 1600, h: 1000 },
  { name: '3d-top', mode: 'architecture', view: 'top', t: 12.0, w: 1600, h: 1000 },
  { name: '3d-progress', mode: 'progress', view: 'front', t: 9.0, w: 1600, h: 1000 },
];

(async () => {
  const browser = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'] });
  const errors = [];
  async function open(s, dpr) {
    const page = await browser.newPage({ viewport: { width: s.w, height: s.h }, deviceScaleFactor: 1 });
    page.on('pageerror', (e) => errors.push(String(e)));
    page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto(`${page3d}?still&mode=${s.mode}&view=${s.view}&dpr=${dpr}${s.extra || ''}`);
    await page.waitForFunction(() => window.__ready);
    return page;
  }
  for (const s of STILLS) {
    const page = await open(s, 1);
    await page.evaluate((t) => window.__ctl.renderAt(t), s.t);
    await page.screenshot({ path: path.join(out, s.name + '.png') });
    await page.close();
    console.log('wrote media/' + s.name + '.png');
  }
  // Spinning GIF: one full turn, frames as JPEG from the canvas, assembled by Pillow.
  const frames = 72, tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'c3d-'));
  const gs = { mode: 'architecture', view: 'spin', w: 600, h: 600, extra: '&labels=0' };
  const page = await open(gs, 1);
  for (let i = 0; i < frames; i++) {
    const data = await page.evaluate(([t, o]) => { window.__ctl.renderAt(t, o); return window.__ctl.canvas.toDataURL('image/jpeg', 0.92); }, [i / 12, i === 0 ? 0 : (Math.PI * 2) / frames]);
    fs.writeFileSync(path.join(tmp, `f${String(i).padStart(3, '0')}.jpg`), Buffer.from(data.split(',')[1], 'base64'));
  }
  await page.close(); await browser.close();
  execFileSync('python3', ['-c', `
import glob, sys
from PIL import Image
fs = sorted(glob.glob(sys.argv[1] + '/f*.jpg'))
im = [Image.open(f).convert('RGB') for f in fs]
pal = im[len(im)//3].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
q = [i.quantize(palette=pal, dither=Image.Dither.NONE) for i in im]
q[0].save(sys.argv[2], save_all=True, append_images=q[1:], duration=70, loop=0, disposal=1)
`, tmp, path.join(out, '3d-spin.gif')]);
  console.log('wrote media/3d-spin.gif');
  try {
    execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', '14', '-i', path.join(tmp, 'f%03d.jpg'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', path.join(out, '3d-spin.mp4')]);
    console.log('wrote media/3d-spin.mp4');
  } catch (e) { console.log('ffmpeg not available, skipped the MP4'); }
  if (errors.length) { console.error('page errors:\n' + errors.join('\n')); process.exit(1); }
})();
