/* Offline support for the website (GitHub Pages). Not used by the desktop app,
 * which already has every file locally.
 *   - pages: network first, so a new deploy shows up at once; the cached copy when offline
 *   - code, styles and small data: cached on install, refreshed in the background
 *   - the ~14 MB model weights: cached the first time the Live lab loads them, then served from cache
 * Bump VERSION when the list below changes. */
const VERSION = 'centurion-v1.3.0';
const SHELL = [
  './', 'index.html', '3d.html', 'learn.html', 'manifest.webmanifest',
  'assets/style.css', 'assets/app.js', 'assets/calc.js', 'assets/engine.js', 'assets/lab.js',
  'assets/timeline-ui.js', 'assets/heads-ui.js', 'assets/tower3d.js', 'assets/pwa.js',
  'assets/logo.svg', 'assets/icon-192.png', 'assets/icon-512.png',
  'data/traces.js', 'data/timeline.js', 'data/heads.js', 'data/arith.js', 'assets/arith-ui.js',
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(VERSION).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k.startsWith('centurion-') && k !== VERSION && k !== 'centurion-models').map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  const req = e.request, url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== location.origin) return;
  if (/\/data\/model-[\w-]+\.js$/.test(url.pathname)) {
    // weights: cache first, kept across versions (re-exported weights get a new deploy and a manual refresh)
    e.respondWith(caches.open('centurion-models').then(async (c) => {
      const hit = await c.match(req);
      if (hit) return hit;
      const res = await fetch(req);
      if (res.ok) c.put(req, res.clone());
      return res;
    }));
    return;
  }
  if (req.mode === 'navigate' || url.pathname.endsWith('.html') || url.pathname.endsWith('/')) {
    e.respondWith(fetch(req).then((res) => {
      const copy = res.clone(); caches.open(VERSION).then((c) => c.put(req, copy)); return res;
    }).catch(() => caches.match(req, { ignoreSearch: true }).then((r) => r || caches.match('index.html'))));
    return;
  }
  // everything else: stale-while-revalidate
  e.respondWith(caches.open(VERSION).then(async (c) => {
    const hit = await c.match(req, { ignoreSearch: true });
    const net = fetch(req).then((res) => { if (res.ok) c.put(req, res.clone()); return res; }).catch(() => hit);
    return hit || net;
  }));
});
