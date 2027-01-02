// Centurion-100 in 3D: the 100-layer tower, its side paths, and a build-progress view.
// Bundled to docs/assets/tower3d.js as a classic script (window.Tower3D), so it also
// works from file:// inside the desktop app, where ES modules are not allowed.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';

// ---------------------------------------------------------------- the spec
// Same numbers as centurion/config.py → centurion_100().
export const SPEC = {
  layers: 100,
  pattern: ['sliding', 'sliding', 'linear', 'sliding', 'global'],
  dense: [1, 2, 3],
  taps: [25, 50, 75],
  corrections: [26, 51, 76],
  loop: [56, 65],
  verifier: 90,
  mtp: 2,
  experts: 16, // drawn per layer (the real model has 128, top-8 + 1 shared)
};

const COL = {
  bg: 0x07080d, A: 0xffb547, B: 0x3fd3ff, C: 0xc77dff, D: 0x4ef0a0,
  gold: 0xf5d48a, red: 0xff5c7a, muted: 0x8c93ad, line: 0x262b40, white: 0xe9ecf5,
};
const STAGE = ['A', 'B', 'C', 'D'];
const stageOf = (l) => STAGE[Math.min(3, Math.floor((l - 1) / 25))];
const kindOf = (l) => SPEC.pattern[(l - 1) % SPEC.pattern.length];

// Build progress, kept honest: what exists in the repo today.
export const MILESTONES = [
  { t: 'Spec → config', d: 'every number', s: 'done' },
  { t: 'Full model code', d: 'PyTorch, all parts', s: 'done' },
  { t: 'Exact size', d: '567.75B / 53.69B', s: 'done' },
  { t: 'Tests + CI', d: '22 / 22 passing', s: 'done' },
  { t: 'Tiny model trained', d: '1,700 CPU steps', s: 'done' },
  { t: 'Centurion-X tiny', d: 'trained, 1,700 steps', s: 'done' },
  { t: 'Runs in the browser', d: 'Live lab, JS engine', s: 'done' },
  { t: 'Website + guide', d: '3D, lab, Learn page', s: 'done' },
  { t: 'Notebook + atlas', d: 'Colab tour, 64 heads', s: 'done' },
  { t: 'Learns to add', d: '10% → 100% on new sums', s: 'done' },
  { t: 'Desktop app', d: 'v1.3.0 · 3 OSes', s: 'done' },
  { t: 'Site live', d: 'needs Pages switch', s: 'wait' },
  { t: 'Full 567B training', d: 'needs a GPU cluster', s: 'out' },
];
const STATUS_COL = { done: COL.D, wait: COL.A, todo: COL.muted, out: 0x4a5070 };

// ---------------------------------------------------------------- geometry constants
const H = 0.1, GAP = 0.045, STEP = H + GAP;
const W = { global: 2.8, sliding: 2.35, linear: 2.1 };
const yOf = (l) => (l - 1) * STEP + H / 2 + 0.6; // 0.6 leaves room for the embedding slab
const RAIL_X = 2.05; // residual-stream rail on the right side
const TOP = yOf(SPEC.layers);

function label(text, opts = {}) {
  const { size = 44, color = '#e9ecf5', sub = null, subColor = '#8c93ad', weight = 700, height = 0.42, bg = null } = opts;
  const pad = 18, c = document.createElement('canvas'), g = c.getContext('2d');
  const font = `${weight} ${size}px Inter, "Segoe UI", system-ui, sans-serif`;
  const subFont = `500 ${Math.round(size * 0.7)}px Inter, "Segoe UI", system-ui, sans-serif`;
  g.font = font; let w = g.measureText(text).width;
  if (sub) { g.font = subFont; w = Math.max(w, g.measureText(sub).width); }
  c.width = Math.ceil(w + pad * 2); c.height = Math.ceil(size * (sub ? 2.05 : 1.3) + pad);
  if (bg) { g.fillStyle = bg; g.beginPath(); g.roundRect(0, 0, c.width, c.height, 14); g.fill(); }
  g.textBaseline = 'top'; g.font = font; g.fillStyle = color; g.fillText(text, pad, pad * 0.6);
  if (sub) { g.font = subFont; g.fillStyle = subColor; g.fillText(sub, pad, pad * 0.6 + size * 1.15); }
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, depthTest: true }));
  const hh = height * (sub ? 1.55 : 1);
  s.scale.set(hh * c.width / c.height, hh, 1);
  s.renderOrder = 10;
  return s;
}

const glowMat = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: opacity < 1, opacity, toneMapped: false });

// ---------------------------------------------------------------- scene builders
function buildTower(root) {
  const parts = { tapLabels: [], verLabel: null, slabs: [], tiles: null, tileLayers: [], rail: null, particles: [], loopDot: null, tapHeads: [], verifier: null, labels: [] };
  const geoms = {
    global: new THREE.BoxGeometry(W.global, H, W.global * 0.62),
    sliding: new THREE.BoxGeometry(W.sliding, H, W.sliding * 0.62),
    linear: new THREE.CylinderGeometry(W.linear / 2, W.linear / 2, H, 48, 1),
  };
  for (let l = 1; l <= SPEC.layers; l++) {
    const k = kindOf(l), st = stageOf(l), col = new THREE.Color(COL[st]);
    const mat = new THREE.MeshStandardMaterial({
      color: col.clone().multiplyScalar(0.55), emissive: col, emissiveIntensity: 0.16,
      metalness: 0.35, roughness: 0.45,
    });
    const m = new THREE.Mesh(geoms[k], mat);
    if (k === 'linear') m.scale.z = 0.62;
    m.position.y = yOf(l);
    m.userData = { layer: l, kind: k, stage: st, base: 0.16 };
    root.add(m); parts.slabs.push(m);
    if (SPEC.corrections.includes(l)) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1.0, 0.025, 8, 64), glowMat(COL.red));
      ring.rotation.x = Math.PI / 2; ring.scale.set(1.62, 1.08, 1); ring.position.y = yOf(l);
      root.add(ring);
    }
    if (SPEC.taps.includes(l)) {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(1.0, 0.035, 8, 64), glowMat(COL.gold));
      ring.rotation.x = Math.PI / 2; ring.scale.set(1.68, 1.12, 1); ring.position.y = yOf(l);
      root.add(ring);
    }
  }
  // Expert tiles on the front face of every MoE layer: one instanced mesh, recoloured per frame.
  const moe = []; for (let l = 1; l <= SPEC.layers; l++) if (!SPEC.dense.includes(l)) moe.push(l);
  const tileGeo = new THREE.BoxGeometry(0.095, 0.06, 0.02);
  const tiles = new THREE.InstancedMesh(tileGeo, new THREE.MeshBasicMaterial({ toneMapped: false }), moe.length * SPEC.experts);
  const m4 = new THREE.Matrix4();
  moe.forEach((l, i) => {
    const w = W[kindOf(l)], z = (kindOf(l) === 'linear' ? W.linear / 2 * 0.62 : w * 0.31) + 0.012;
    const span = Math.min(w - 0.5, 1.75);
    for (let e = 0; e < SPEC.experts; e++) {
      m4.makeTranslation(-span / 2 + span * e / (SPEC.experts - 1), yOf(l), z);
      tiles.setMatrixAt(i * SPEC.experts + e, m4);
      tiles.setColorAt(i * SPEC.experts + e, new THREE.Color(0x1b2034));
    }
  });
  root.add(tiles); parts.tiles = tiles; parts.tileLayers = moe;

  // Embedding slab at the bottom, final norm + LM head and MTP heads on top.
  const emb = new THREE.Mesh(new THREE.BoxGeometry(3.3, 0.22, 2.1), new THREE.MeshStandardMaterial({ color: 0x1d2236, emissive: COL.B, emissiveIntensity: 0.08, metalness: 0.5, roughness: 0.4 }));
  emb.position.y = 0.3; root.add(emb);
  const head = new THREE.Mesh(new THREE.BoxGeometry(3.3, 0.22, 2.1), new THREE.MeshStandardMaterial({ color: 0x3a3220, emissive: COL.gold, emissiveIntensity: 0.35, metalness: 0.6, roughness: 0.35 }));
  head.position.y = TOP + 0.35; root.add(head);
  for (let i = 0; i < SPEC.mtp; i++) {
    const mt = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.14, 1.0), new THREE.MeshStandardMaterial({ color: 0x2a2440, emissive: COL.C, emissiveIntensity: 0.4 }));
    mt.position.set(0.9 + i * 0.35, TOP + 0.75 + i * 0.32, -0.1 - i * 0.1); root.add(mt);
  }
  // Memory registers: a column of small cubes behind the tower, read by every layer.
  for (let i = 0; i < 16; i++) {
    const r = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.16, 0.16), new THREE.MeshStandardMaterial({ color: 0x18304a, emissive: COL.B, emissiveIntensity: 0.6 }));
    r.position.set(-2.35, 1.2 + i * 0.9, -0.55); r.rotation.y = i * 0.4; root.add(r);
  }

  // Residual-stream rail with rising tokens.
  const rail = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, TOP + 0.4, 12), glowMat(0x9fe8ff, 0.55));
  rail.position.set(RAIL_X, (TOP + 0.4) / 2, 0); root.add(rail); parts.rail = rail;
  for (let i = 0; i < 14; i++) {
    const p = new THREE.Mesh(new THREE.SphereGeometry(0.075, 16, 12), glowMat(0xffffff));
    p.userData.phase = i / 14; root.add(p); parts.particles.push(p);
  }

  // Taps: an arm out to an exit head, and a return path into the next (correction) layer.
  SPEC.taps.forEach((l, i) => {
    const y = yOf(l), hx = 4.6;
    const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, hx - RAIL_X, 10), glowMat(COL.gold));
    arm.rotation.z = Math.PI / 2; arm.position.set((hx + RAIL_X) / 2, y, 0); root.add(arm);
    const headM = new THREE.Mesh(new THREE.SphereGeometry(0.24, 32, 20), new THREE.MeshStandardMaterial({ color: 0x5a4a20, emissive: COL.gold, emissiveIntensity: 0.9 }));
    headM.position.set(hx, y, 0); root.add(headM); parts.tapHeads.push(headM);
    const gauge = new THREE.Mesh(new THREE.TorusGeometry(0.4, 0.03, 8, 48, Math.PI * 1.5), glowMat(COL.gold, 0.9));
    gauge.position.set(hx, y, 0); gauge.rotation.z = -Math.PI * 0.25; root.add(gauge);
    const back = new THREE.CatmullRomCurve3([
      new THREE.Vector3(hx, y - 0.05, 0), new THREE.Vector3(hx - 0.6, y + 0.25, 0.55),
      new THREE.Vector3(RAIL_X + 0.5, yOf(SPEC.corrections[i]) + 0.05, 0.5), new THREE.Vector3(1.2, yOf(SPEC.corrections[i]), 0.2),
    ]);
    root.add(new THREE.Mesh(new THREE.TubeGeometry(back, 40, 0.022, 8), glowMat(COL.red, 0.9)));
    const lb = label(`TAP-${i + 1} · L${l}`, { sub: `early exit + draft → L${SPEC.corrections[i]}`, color: '#f5d48a', height: 0.5 });
    lb.position.set(hx + 0.55, y + 0.05, 0); lb.center.set(0, 0.5); root.add(lb); parts.labels.push(lb); parts.tapLabels.push(lb);
  });

  // Loop block: a ring on the left that sends L65's output back into L56.
  const [ls, le] = SPEC.loop, y0 = yOf(ls), y1 = yOf(le), lx = -1.55;
  for (let l = ls; l <= le; l++) { parts.slabs[l - 1].userData.loop = true; }
  const loopCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(lx, y1, 0), new THREE.Vector3(lx - 1.1, y1 + 0.2, 0.2), new THREE.Vector3(lx - 1.9, (y0 + y1) / 2, 0.3),
    new THREE.Vector3(lx - 1.1, y0 - 0.2, 0.2), new THREE.Vector3(lx, y0, 0),
  ]);
  root.add(new THREE.Mesh(new THREE.TubeGeometry(loopCurve, 64, 0.045, 10), glowMat(COL.C, 0.95)));
  const box = new THREE.Mesh(new THREE.BoxGeometry(3.3, y1 - y0 + 0.35, 2.2), new THREE.MeshBasicMaterial({ color: COL.C, transparent: true, opacity: 0.07, depthWrite: false }));
  box.position.y = (y0 + y1) / 2; root.add(box);
  const boxEdges = new THREE.LineSegments(new THREE.EdgesGeometry(box.geometry), new THREE.LineBasicMaterial({ color: COL.C, transparent: true, opacity: 0.6 }));
  boxEdges.position.copy(box.position); root.add(boxEdges);
  const dot = new THREE.Mesh(new THREE.SphereGeometry(0.11, 16, 12), glowMat(0xffffff));
  dot.userData.curve = loopCurve; root.add(dot); parts.loopDot = dot;
  const ll = label('LOOP · L56–65', { sub: 'up to 3 passes on hard tokens', color: '#d7a6ff', height: 0.5 });
  ll.position.set(lx - 2.05, (y0 + y1) / 2, 0.3); ll.center.set(1, 0.5); root.add(ll); parts.labels.push(ll);

  // Verifier at L90: a gem on a short arm.
  const vy = yOf(SPEC.verifier);
  const varm = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 1.4, 10), glowMat(COL.D));
  varm.rotation.z = Math.PI / 2; varm.position.set(RAIL_X + 0.7, vy, 0); root.add(varm);
  const gem = new THREE.Mesh(new THREE.OctahedronGeometry(0.3), new THREE.MeshStandardMaterial({ color: 0x1d4a36, emissive: COL.D, emissiveIntensity: 0.9, metalness: 0.3, roughness: 0.2, flatShading: true }));
  gem.position.set(RAIL_X + 1.6, vy, 0); root.add(gem); parts.verifier = gem;
  const vl = label('VERIFIER · L90', { sub: '"am I probably wrong?" → rerun', color: '#4ef0a0', height: 0.5 });
  vl.position.set(RAIL_X + 2.05, vy, 0); vl.center.set(0, 0.5); root.add(vl); parts.labels.push(vl); parts.verLabel = vl;

  // Stage labels on the left, plus the ends of the stack.
  const stageNames = ['A · Perception', 'B · Composition', 'C · Reasoning', 'D · Expression'];
  const stageCss = ['#ffb547', '#3fd3ff', '#c77dff', '#4ef0a0'];
  stageNames.forEach((n, i) => {
    const s = label(`Stage ${n}`, { sub: `layers ${i * 25 + 1}–${i * 25 + 25}`, color: stageCss[i], height: 0.46 });
    const y = yOf(i * 25 + (i === 2 ? 20 : 13));
    s.position.set(-1.9, y, 0); s.center.set(1, 0.5); root.add(s); parts.labels.push(s);
  });
  const el = label('Token embedding', { color: '#8c93ad', height: 0.4 }); el.position.set(-1.9, 0.2, 0.8); el.center.set(1, 0.5); root.add(el);
  const hl = label('LM head + MTP (t+2, t+3)', { color: '#f5d48a', height: 0.42 }); hl.position.set(-1.9, TOP + 0.45, 0); hl.center.set(1, 0.5); root.add(hl);
  const rl = label('memory registers ×64', { color: '#3fd3ff', height: 0.34 }); rl.position.set(-2.55, 0.75, -0.55); rl.center.set(1, 0.5); root.add(rl);
  return parts;
}

function buildProgress(root) {
  const items = [];
  const n = MILESTONES.length, R = 8.5;
  const floor = new THREE.Mesh(new THREE.CircleGeometry(R + 1.5, 96), new THREE.MeshStandardMaterial({ color: 0x0d0f18, metalness: 0.2, roughness: 0.9 }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = 0.001; root.add(floor);
  const pathPts = [];
  MILESTONES.forEach((m, i) => {
    const x = -R + 2 * R * i / (n - 1), z = 2.4 - 0.035 * x * x; // a gentle front-facing arc, left → right
    pathPts.push(new THREE.Vector3(x, 0.05, z));
    const done = m.s === 'done', full = 1.1 + i * 0.09, h = done ? full : m.s === 'wait' ? full * 0.6 : 0.3;
    const col = new THREE.Color(STATUS_COL[m.s]);
    const mat = m.s === 'out' || m.s === 'todo'
      ? new THREE.MeshBasicMaterial({ color: col, wireframe: true, transparent: true, opacity: 0.7 })
      : new THREE.MeshStandardMaterial({ color: col.clone().multiplyScalar(0.45), emissive: col, emissiveIntensity: done ? 0.55 : 0.8, metalness: 0.3, roughness: 0.4 });
    const p = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.4, h, 6), mat);
    p.position.set(x, h / 2, z); root.add(p);
    if (m.s !== 'done') { // ghost of the full height still to build
      const g = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.4, full, 6), new THREE.MeshBasicMaterial({ color: col, wireframe: true, transparent: true, opacity: 0.18 }));
      g.position.set(x, full / 2, z); root.add(g);
    }
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.42, 0.06, 6), glowMat(col, m.s === 'out' ? 0.35 : 1));
    cap.position.set(x, h + 0.03, z); root.add(cap);
    const mark = { done: '✓', wait: '…', todo: '○', out: '—' }[m.s];
    const lb = label(`${mark} ${m.t}`, { sub: m.d, color: '#' + col.getHexString(), height: 0.33, bg: 'rgba(7,8,13,0.78)' });
    lb.position.set(x, full + 0.55 + (i % 2) * 0.95, z); root.add(lb);
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.45 + (i % 2) * 0.95, 4), glowMat(col, 0.5));
    stem.position.set(x, full + 0.1 + (0.45 + (i % 2) * 0.95) / 2, z); root.add(stem);
    items.push({ pillar: p, cap, m, h, i });
  });
  const path = new THREE.CatmullRomCurve3(pathPts);
  root.add(new THREE.Mesh(new THREE.TubeGeometry(path, 200, 0.03, 8), glowMat(0x3a4160)));
  const runner = new THREE.Mesh(new THREE.SphereGeometry(0.13, 16, 12), glowMat(0xffffff));
  runner.userData.curve = path; root.add(runner);
  const done = MILESTONES.filter((m) => m.s === 'done').length;
  const title = label(`Build progress · ${done} of ${MILESTONES.length} milestones done`, { sub: 'green = done · amber = waiting on one setting · wireframe = not started', height: 0.55 });
  title.position.set(0, 6.4, -2); root.add(title);
  return { items, runner, doneFrac: (done - 0.5) / (MILESTONES.length - 1) };
}

// ---------------------------------------------------------------- views
const VIEWS = {
  architecture: {
    front: { pos: [11, 10, 28], target: [1.0, 8.1, 0] },
    taps: { pos: [10, 9.5, 12.5], target: [2.6, 7.3, 0] },
    loop: { pos: [-8.5, 11, 12], target: [-1.0, 9.3, 0] },
    top: { pos: [8.5, 20.5, 12.5], target: [1.2, 13.6, 0] },
    base: { pos: [8, 1.5, 10], target: [0.5, 2.4, 0] },
    spin: { pos: [10, 11, 29], target: [0, 8.0, 0] },
    think: { pos: [14, 10.4, 36], target: [1.9, 7.4, 0] },
  },
  progress: {
    front: { pos: [0, 7.8, 19], target: [0, 2.5, 0] },
  },
};

// ---------------------------------------------------------------- controller
export function mount(container, opts = {}) {
  const o = Object.assign({ mode: 'architecture', view: 'front', autoRotate: true, bloom: true, labels: true, interactive: true, preserve: false, pixelRatio: Math.min(2, window.devicePixelRatio || 1) }, opts);
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: o.preserve, alpha: false });
  renderer.setPixelRatio(o.pixelRatio);
  renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
  renderer.setClearColor(COL.bg, 1);
  container.appendChild(renderer.domElement);
  renderer.domElement.style.display = 'block';

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x161926); // ACES darkens it to about the page's #07080d
  scene.fog = new THREE.Fog(COL.bg, 26, 60);
  scene.add(new THREE.HemisphereLight(0x9fb4ff, 0x10121c, 0.9));
  const key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(6, 18, 12); scene.add(key);
  const rim = new THREE.DirectionalLight(0x8a6cff, 1.0); rim.position.set(-10, 6, -8); scene.add(rim);

  const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 200);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true; controls.dampingFactor = 0.08; controls.enabled = o.interactive;
  controls.minDistance = 3; controls.maxDistance = 45; controls.autoRotateSpeed = 0.6;
  controls.enableZoom = o.zoom !== false;
  if (!o.interactive) renderer.domElement.style.touchAction = 'pan-y'; // let the page scroll on phones

  // Starfield for depth.
  const starGeo = new THREE.BufferGeometry(), sp = [];
  for (let i = 0; i < 900; i++) { const r = 30 + Math.random() * 25, t = Math.random() * Math.PI * 2, u = Math.random() * 2 - 1; sp.push(r * Math.sqrt(1 - u * u) * Math.cos(t), r * u + 8, r * Math.sqrt(1 - u * u) * Math.sin(t)); }
  starGeo.setAttribute('position', new THREE.Float32BufferAttribute(sp, 3));
  scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0x6b739a, size: 0.08, fog: false })));

  const archRoot = new THREE.Group(), progRoot = new THREE.Group();
  scene.add(archRoot, progRoot);
  const arch = buildTower(archRoot);
  const prog = buildProgress(progRoot);
  if (!o.labels) archRoot.traverse((c) => { if (c.isSprite) c.visible = false; });
  // In the progress view a ghost of the tower stands behind the pillars.
  const ghost = archRoot.clone(); ghost.scale.setScalar(0.3); ghost.position.set(0, 0, -3.5);
  ghost.traverse((c) => { if (c.isSprite) c.visible = false; });
  progRoot.add(ghost);

  let composer = null, bloom = null;
  if (o.bloom) {
    composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.5, 0.0, 0.92);
    composer.addPass(bloom);
    composer.addPass(new OutputPass());
  }

  let mode = o.mode, t = 0, playing = true, raf = 0, last = performance.now(), visible = true;
  const route = new Float32Array(arch.tileLayers.length * SPEC.experts);
  const cTile = new THREE.Color(), cOff = new THREE.Color(0x1b2034);

  function setView(name, instant = true) {
    const v = (VIEWS[mode] || VIEWS.architecture)[name] || VIEWS[mode].front;
    camera.position.set(...v.pos); controls.target.set(...v.target); controls.update();
  }
  function setMode(m, view = 'front') {
    mode = m; archRoot.visible = m === 'architecture'; progRoot.visible = m === 'progress';
    controls.autoRotate = o.autoRotate && m === 'architecture';
    setView(view);
  }

  // Deterministic pseudo-random so stills and GIF frames are reproducible.
  const hash = (a, b) => { const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return s - Math.floor(s); };

  // ---- live mode: replay one real token from the in-browser model
  let live = null;
  const relabel = (sprite, text, o) => {
    const n = label(text, o); sprite.material.map.dispose(); sprite.material.dispose();
    sprite.material = n.material; sprite.scale.copy(n.scale);
  };
  const answer = label(' ', { height: 0.9 }); answer.position.set(RAIL_X + 1.0, TOP + 0.25, 0); answer.center.set(0, 0.5); answer.visible = false; archRoot.add(answer);
  const gemBase = arch.verifier.material.emissive.clone();
  function playToken(st) {
    const F = SPEC.layers / st.nLayers;
    live = Object.assign({}, st, { t0: t, F, stop: st.source === 'FINAL' ? SPEC.layers : st.exitLayer * F });
    st.taps.forEach((tp, i) => {
      const used = st.source === `TAP-${i + 1}`;
      relabel(arch.tapLabels[i], `TAP-${i + 1} guesses “${tp.token}”`, { sub: `confidence ${(tp.conf * 100).toFixed(1)}%` + (used ? ' · ANSWERED' : ''), color: used ? '#ffffff' : '#f5d48a', height: 0.5 });
    });
    for (let i = st.taps.length; i < arch.tapLabels.length; i++) relabel(arch.tapLabels[i], `TAP-${i + 1} · skipped`, { sub: 'the model already answered', color: '#5d6480', height: 0.5 });
    if (st.risk == null) relabel(arch.verLabel, 'VERIFIER · skipped', { sub: 'exited before layer 90', color: '#5d6480', height: 0.5 });
    else relabel(arch.verLabel, `VERIFIER · risk ${(st.risk * 100).toFixed(0)}%`, { sub: st.rerun ? 'too risky → thought again' : st.risk > 0.5 ? 'flags this answer' : 'looks fine', color: st.risk > 0.5 ? '#ff5c7a' : '#4ef0a0', height: 0.5 });
    arch.verifier.material.emissive.setHex(st.risk == null ? 0x30354a : st.risk > 0.5 ? COL.red : COL.D);
    const tokenCol = { 'TAP-1': '#ffb547', 'TAP-2': '#3fd3ff', 'TAP-3': '#c77dff', FINAL: '#4ef0a0' }[st.source];
    relabel(answer, `next: “${st.token}”`, { sub: st.source === 'FINAL' ? `full model · ${st.passes} loop pass${st.passes > 1 ? 'es' : ''}` : `${st.source} · stopped at layer ${st.exitLayer * F} of 100`, color: tokenCol, height: 0.9 });
    answer.visible = true;
  }
  function clearLive() { live = null; answer.visible = false; arch.loopDot.visible = true; arch.verifier.material.emissive.copy(gemBase); }

  function animate(time) {
    if (live) return animateLive(time);
    // Tokens climb the residual stream.
    arch.particles.forEach((p) => { const f = (p.userData.phase + time * 0.06) % 1; p.position.set(RAIL_X, 0.4 + f * (TOP), 0); p.scale.setScalar(0.7 + 0.5 * Math.sin(f * Math.PI)); });
    // A wave of activity climbs the slabs.
    const wave = ((time * 0.06) % 1) * SPEC.layers;
    arch.slabs.forEach((s) => {
      const d = Math.abs(s.userData.layer - wave); const pulse = Math.max(0, 1 - d / 4);
      s.material.emissiveIntensity = s.userData.base + pulse * 0.9 + (s.userData.loop ? 0.12 + 0.1 * Math.sin(time * 3) : 0);
    });
    // Each MoE layer lights its top-4 of 16 experts; routing changes as the token passes.
    const tick = Math.floor(time * 4);
    arch.tileLayers.forEach((l, i) => {
      for (let e = 0; e < SPEC.experts; e++) route[i * SPEC.experts + e] = hash(l * 17 + e, tick + Math.floor(l / 7));
      const sorted = Array.from(route.slice(i * SPEC.experts, (i + 1) * SPEC.experts)).sort((a, b) => b - a), cut = sorted[3];
      const near = Math.max(0, 1 - Math.abs(l - wave) / 6);
      for (let e = 0; e < SPEC.experts; e++) {
        const on = route[i * SPEC.experts + e] >= cut;
        if (on) { cTile.setHex(COL[stageOf(l)]).multiplyScalar(0.55 + near * 1.6); } else cTile.copy(cOff);
        if (e === 0) cTile.setHex(0x9aa3c7).multiplyScalar(0.45 + near); // the shared expert is always on
        arch.tiles.setColorAt(i * SPEC.experts + e, cTile);
      }
    });
    arch.tiles.instanceColor.needsUpdate = true;
    // Tap heads pulse when the wave passes; the loop dot circles; the verifier turns.
    arch.tapHeads.forEach((h, i) => { const d = Math.abs(SPEC.taps[i] - wave); h.scale.setScalar(1 + Math.max(0, 1 - d / 3) * 0.5); });
    const lf = (time * 0.35) % 1; arch.loopDot.position.copy(arch.loopDot.userData.curve.getPointAt(lf));
    arch.verifier.rotation.y = time * 0.9; arch.verifier.rotation.x = 0.3;
    // Progress view: a runner walks the finished part of the path and waits at the first open milestone.
    const rf = Math.min(prog.doneFrac + 0.5 / (MILESTONES.length - 1), ((time * 0.08) % 1.25));
    prog.runner.position.copy(prog.runner.userData.curve.getPointAt(Math.min(1, rf))).setY(0.2);
    prog.items.forEach(({ cap, m, i }) => { if (m.s === 'wait') cap.scale.setScalar(1 + 0.12 * Math.sin(time * 4)); });
  }

  function animateLive(time) {
    const lp = Math.min(1, Math.max(0, (time - live.t0) / 1.4)), wave = lp * live.stop;
    arch.particles.forEach((p) => { const f = (p.userData.phase + time * 0.06) % 1, y = f * (yOf(live.stop) - 0.4); p.position.set(RAIL_X, 0.4 + y, 0); p.scale.setScalar(0.6 + 0.4 * Math.sin(f * Math.PI)); });
    arch.slabs.forEach((s) => {
      const L = s.userData.layer, d = Math.abs(L - wave);
      s.material.emissiveIntensity = L > live.stop ? 0.03 : L <= wave ? 0.3 + Math.max(0, 1 - d / 3) * 0.9 : 0.1;
    });
    arch.tileLayers.forEach((L, i) => {
      const tl = Math.ceil(L / live.F), picks = live.experts[tl] || [], E = live.nExperts, per = SPEC.experts / E;
      for (let e = 0; e < SPEC.experts; e++) {
        const pk = picks.find((x) => Math.floor(e / per) === x[0]);
        if (pk && L <= wave) cTile.setHex(COL[stageOf(L)]).multiplyScalar(0.5 + 1.6 * pk[1]); else cTile.copy(cOff);
        arch.tiles.setColorAt(i * SPEC.experts + e, cTile);
      }
    });
    arch.tiles.instanceColor.needsUpdate = true;
    arch.tapHeads.forEach((h, i) => {
      const tp = live.taps[i], reached = SPEC.taps[i] <= wave;
      h.scale.setScalar(!tp || !reached ? 0.7 : 0.8 + tp.conf * 0.7 + (live.source === `TAP-${i + 1}` ? 0.25 * Math.sin(time * 6) : 0));
    });
    const loopOn = wave >= SPEC.loop[1];
    const lf = (time * 0.35 * Math.max(1, live.passes || 1)) % 1; arch.loopDot.position.copy(arch.loopDot.userData.curve.getPointAt(lf));
    arch.loopDot.visible = loopOn;
    arch.verifier.rotation.y = time * 0.9; arch.verifier.rotation.x = 0.3;
    answer.material.opacity = lp;
  }

  function resize() {
    const w = container.clientWidth || 800, h = container.clientHeight || 500;
    renderer.setSize(w, h, false); renderer.domElement.style.width = w + 'px'; renderer.domElement.style.height = h + 'px';
    camera.aspect = w / h; camera.updateProjectionMatrix();
    if (composer) { composer.setSize(w, h); composer.setPixelRatio(renderer.getPixelRatio()); }
  }
  function draw() { if (composer) composer.render(); else renderer.render(scene, camera); }
  function loop(now) {
    raf = requestAnimationFrame(loop);
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000)); last = now; // rAF time can be older than mount time
    if (!visible) return;
    if (playing) t += dt;
    controls.update(); animate(t); draw();
  }
  const ro = new ResizeObserver(resize); ro.observe(container); resize();
  const io = new IntersectionObserver((es) => { visible = es[0].isIntersecting; }); io.observe(container);
  setMode(mode, o.view);
  if (o.loop !== false) raf = requestAnimationFrame(loop);

  return {
    setMode, setView, playToken, clearLive,
    play() { playing = true; }, pause() { playing = false; },
    get playing() { return playing; },
    setAutoRotate(v) { controls.autoRotate = v; },
    // For stills and GIF frames: draw one exact moment, optionally orbiting the camera by `orbit` radians.
    renderAt(time, orbit = 0) {
      cancelAnimationFrame(raf); t = time;
      if (orbit) {
        const off = camera.position.clone().sub(controls.target);
        off.applyAxisAngle(new THREE.Vector3(0, 1, 0), orbit); camera.position.copy(controls.target).add(off); camera.lookAt(controls.target);
      }
      animate(t); draw();
    },
    canvas: renderer.domElement, bloom, composer,
    dispose() { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); renderer.dispose(); },
  };
}
