const CACHE = 'signly-v43';
const CORE = [
  './',
  './index.html',
  './app.js',
  './app.js?v=34',
  './lib/core.js?v=34',
  './lib/gpu.js?v=34',
  './lib/core.js',
  './lib/gpu.js',
  './lib/inference-worker.js',
  './lib/inference-worker.js?v=34',
  './lib/model.json',
  './lib/model.bin',
  './lib/signs.json',
  './manifest.webmanifest',
  './icons/signly-icon.svg',
  './icons/signly-192.png',
  './icons/signly-512.png',
  './icons/signly-apple-touch.png'
];
// Tracking assets. The page registers this worker only after it has loaded them, so these come from the
// HTTP cache (immutable on Cloudflare) instead of downloading a second time.
const VENDOR = [
  './vendor/mediapipe/vision_bundle.mjs',
  './vendor/mediapipe/wasm/vision_wasm_internal.js',
  './vendor/mediapipe/wasm/vision_wasm_internal.wasm',
  './vendor/hand_landmarker.task.gz',
  './vendor/pose_landmarker_lite.task.gz'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE)
      .then((cache) => Promise.allSettled([...CORE, ...VENDOR].map((item) => cache.add(item)))
        // Offline guide: every sign's animation file, listed by the cached guide index.
        .then(() => cache.match('./lib/signs.json'))
        .then((res) => res && res.json())
        .then((guide) => guide && Promise.allSettled(Object.keys(guide.signs).map((key) => cache.add(`./lib/signs/${key}.json`))))
        .catch(() => {}))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((key) => key !== CACHE).map((key) => caches.delete(key))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/api/')) return; // never cache the shared library

  // New deploys show up immediately; offline still gets the cached shell.
  if (event.request.mode === 'navigate') {
    event.respondWith(
      fetch(event.request)
        .then((response) => {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put('./index.html', copy));
          return response;
        })
        .catch(() => caches.match('./index.html'))
    );
    return;
  }

  // Vendor assets (hand + pose models and WASM) never change: cache first.
  if (url.pathname.includes('/vendor/')) {
    event.respondWith(
      caches.match(event.request).then((cached) => cached || fetch(event.request).then((response) => {
        if (response.ok) {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put(event.request, copy));
        }
        return response;
      }))
    );
    return;
  }

  // Everything else: serve the cache, refresh it in the background.
  event.respondWith(
    caches.match(event.request).then((cached) => {
      const network = fetch(event.request).then((response) => {
        if (response.ok) {
          const copy = response.clone();
          caches.open(CACHE).then((cache) => cache.put(event.request, copy));
        }
        return response;
      }).catch(() => cached);
      return cached || network;
    })
  );
});
