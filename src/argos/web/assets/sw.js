/* Argos service worker (ARG-140).
 *
 * App-shell cache for the read views (feed + portfolio) and the small set of
 * static assets they need. Stale-while-revalidate for navigations, cache-first
 * for versioned static assets.
 *
 * Bump CACHE_VERSION whenever any precached asset changes — its path list OR
 * its *contents* (e.g. an argos.css edit). Static assets are served cache-first
 * with no content hash in their filenames, so a same-URL content change is NOT
 * picked up until the cache name changes and `activate` evicts the old one.
 * The version is part of the cache name so multiple generations can coexist
 * briefly during activation.
 *
 * v2: ARG-171 magazine-grid CSS + /feed shell changes.
 * v3: observation-log redesign — editorial layout, light/dark theming, left
 *     rail nav (argos.css rewrite) + new img-fallback.js. Bumped so clients on
 *     the v2 cache actually receive the new CSS/JS instead of the stale shell.
 * v4: signal ticker + ultra-wide layout (argos.css). Bumped so v3 clients pick
 *     up the widened grid / ticker CSS instead of the cached v3 stylesheet.
 * v5: active (pressed) Keep/Pass button state (argos.css + _feed_card.html).
 * v6: toggle-off Keep/Pass + emerald/terracotta active colours (argos.css).
 * v7: equal-height cards — 3-line headline reservation + bottom-pinned action
 *     row (argos.css). Bumped so v6 clients pick up the aligned grid.
 * v8: drop the 3-line headline reservation (kept the clamp cap) so the summary
 *     hugs the title with no gap; bottom-pinned buttons still align (argos.css).
 * v9: toggle buttons carry their pressed state (?active=1) so a stale cached
 *     /feed card can't invert a Keep/Pass (_feed_card.html). Bumped so v8
 *     clients replace the cached shell whose buttons lack the param.
 * v10: detail-page action bar styles (argos.css). Bumped so v9 clients pick up
 *     the .detail-actions CSS instead of the cached stylesheet.
 * v11: pull-to-refresh + desktop refresh button (refresh.js, ARG-202). Adds
 *     the new script to the precache and a message listener that lets
 *     refresh.js push freshly fetched shell HTML back into this cache.
 * v12: new-items poll pill (feed-poll.js, ARG-203). Bumped so v11 clients
 *     precache the new polling script instead of missing it entirely.
 * v14: feed-card trust-score dial (argos.css + _feed_card.html, ARG-189).
 *     Bumped so v13 clients pick up the new .trust-dial--sm compact-dial
 *     styles instead of rendering the feed dial with the cached full-size
 *     detail-page styling.
 * v16: portfolio timeline accordion + succession handoff (argos.css +
 *     new portfolio-timeline.js, ARG-205/208/209). Bumped so v15 clients pick
 *     up the new .timeline / .handoff-banner CSS (otherwise the accordion and
 *     banner render unstyled) and precache the accordion's driving script.
 * v17: recommendation feed ranking (argos.css + refresh.js, ARG-201/213).
 *     Both are precached and served cache-first, so v16 clients would keep the
 *     old copies: refresh.js now dispatches argos:refreshed (without which the
 *     impression observer never re-attaches to refreshed cards) and argos.css
 *     wraps long similar-signal titles on mobile. Bumped so those reach
 *     already-installed clients.
 * v18: precache feed-events.js (ARG-201/207). It's loaded on every page
 *     (base.html) and records Impression/Dwell training events, but was missing
 *     from APP_SHELL — so a first/offline load of the cached /feed shell could
 *     silently fail to fetch it and lose that session's events. Added to the
 *     precache; bumped so already-installed clients pick it up.
 * v25: ARG-195 login gate. Before login every page answers 401 with an inline
 *     login form, so the shell routes are precached best-effort (a 401 must
 *     not abort install, and must never be stored as /feed) and nothing that
 *     arrived via a redirect is ever written into the cache.
 * v26: ARG-321 morning-briefing push — `push` / `notificationclick` handlers
 *     below. No precached asset changed; bumped so the new worker activates
 *     with a fresh cache generation alongside the new handlers.
 * v27: ARG-346 report menu on the tech page (argos.css + new report-menu.js).
 *     Bumped so v26 clients pick up the menu styles and precache its script.
 *     ARG-348 changes the same two assets (leaving a removed tech page).
 *     ARG-350 changes them too (event page report menu; app flash on history save).
 */
const CACHE_VERSION = 'argos-v27';
// Navigations we treat as the cacheable app shell. Everything else (e.g.
// /item/{id} detail pages) carries changing per-item state and must never be
// served from a stale cache, so it stays network-only.
const APP_SHELL_ROUTES = ['/feed', '/portfolio'];
// Static assets are reachable without login, so they're precached atomically.
const PRECACHE_ASSETS = [
  '/static/css/argos.css',
  '/static/img/logo.svg',
  '/static/img/icons/icon-192.png',
  '/static/img/icons/icon-512.png',
  '/static/js/htmx.min.js',
  '/static/js/img-fallback.js',
  '/static/js/refresh.js',
  '/static/js/feed-poll.js',
  '/static/js/feed-events.js',
  '/static/js/portfolio-timeline.js',
  '/static/js/view-transitions.js',
  '/static/js/instant-nav.js',
  '/static/js/report-menu.js',
];

// Only a real, final 200 may enter the cache — never an error page, a 401
// login form, or the target of a redirect (ARG-195).
function cacheable(res) {
  return Boolean(res && res.ok && !res.redirected);
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    // cache: 'reload' — bypass the HTTP cache, or a heuristically cached old
    // argos.css would be copied straight into the new version's precache.
    caches.open(CACHE_VERSION).then((cache) =>
      Promise.all([
        cache.addAll(
          PRECACHE_ASSETS.map((u) => new Request(u, { cache: 'reload' })),
        ),
        // Shell HTML needs a login session: fetch each one and keep it only
        // if it came back as a real page. Failure here never blocks install.
        ...APP_SHELL_ROUTES.map((u) =>
          fetch(new Request(u, { cache: 'reload' }))
            .then((res) => (cacheable(res) ? cache.put(u, res) : undefined))
            .catch(() => undefined),
        ),
      ]),
    ),
  );
  self.skipWaiting();
});

// refresh.js (ARG-202) posts freshly fetched shell HTML here after a
// cache-bypassing manual refresh, so a later revisit (served from this SW's
// cache) shows the updated page instead of the shell cached before the
// refresh happened.
self.addEventListener('message', (event) => {
  const data = event.data;
  if (!data || data.type !== 'argos-shell-refresh') return;
  if (!data.url || typeof data.html !== 'string') return;

  // Mirror the fetch handler's gate (defense-in-depth): only same-origin
  // app-shell routes may be written into the shell cache. Without this, a
  // posted url/html pair of arbitrary origin/path would be trusted blindly.
  const u = new URL(data.url, self.location.origin);
  if (u.origin !== self.location.origin) return;
  if (!APP_SHELL_ROUTES.includes(u.pathname)) return;

  event.waitUntil(
    caches.open(CACHE_VERSION).then((cache) =>
      cache.put(
        new Request(data.url),
        new Response(data.html, {
          headers: { 'Content-Type': 'text/html; charset=utf-8' },
        }),
      ),
    ),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((k) => k !== CACHE_VERSION).map((k) => caches.delete(k)),
      ),
    ),
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  // ARG-207: POST /events/batch (feed-events.js's Impression/Click/Dwell
  // beacon) must never be served from — or written into — any cache. It
  // already falls out here because this handler only intercepts GET, but the
  // early-return is made explicit (rather than relying solely on the method
  // check below) so a future GET-based events endpoint doesn't silently start
  // getting cached.
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.pathname.startsWith('/events')) return;

  if (url.origin !== self.location.origin) return;

  // Don't cache action POSTs, HTMX fragment endpoints, or item detail pages —
  // those are user-state-sensitive and stale shells would mislead. Action
  // routes are POSTs (skipped above); only the /feed and /portfolio entry HTML
  // is a navigable shell we serve from (and refresh into) cache. Any other
  // navigation (e.g. /item/{id}) falls through to a plain network fetch so it
  // is never cached and can't go stale.
  if (req.mode === 'navigate' && APP_SHELL_ROUTES.includes(url.pathname)) {
    // Stale-while-revalidate: serve cached shell instantly, refresh in bg.
    event.respondWith(
      caches.match(req).then((cached) => {
        const network = fetch(req)
          .then((res) => {
            if (cacheable(res)) {
              const copy = res.clone();
              caches.open(CACHE_VERSION).then((c) => c.put(req, copy));
            }
            return res;
          })
          .catch(() => cached);
        return cached || network;
      }),
    );
    return;
  }

  // Static assets — cache-first by exact URL. Pages reference CSS/JS as
  // /static/...?v=<content hash>, so a changed file is a cache miss; it is
  // fetched and kept for offline use. Offline, a versioned URL that was never
  // fetched falls back to any cached copy of the same file (the queryless
  // precache) — the exact-URL miss would otherwise strip the offline shell of
  // its CSS/JS. Online this fallback never runs, so invalidation holds.
  if (url.pathname.startsWith('/static/')) {
    event.respondWith(
      caches.match(req).then((cached) => {
        if (cached) return cached;
        return fetch(req)
          .then((res) => {
            if (cacheable(res)) {
              const copy = res.clone();
              caches.open(CACHE_VERSION).then((c) => c.put(req, copy));
            }
            return res;
          })
          .catch((err) =>
            caches.match(req, { ignoreSearch: true }).then((any) => {
              if (any) return any;
              throw err;
            }),
          );
      }),
    );
  }
});

// ARG-321: morning briefing. The Mac pushes one JSON payload per device —
// {title, body, url, tag} — composed from today's new events. Every push must
// show a notification (userVisibleOnly), so a payload that fails to parse
// still surfaces a generic one rather than nothing.
const BRIEFING_URL = '/feed';

self.addEventListener('push', (event) => {
  let data = {};
  try {
    data = event.data ? event.data.json() : {};
  } catch (_) {
    data = {};
  }
  const title = data.title || 'ARGOS';
  event.waitUntil(
    self.registration.showNotification(title, {
      body: data.body || '오늘의 관측이 도착했습니다.',
      tag: data.tag || 'argos-morning-briefing',
      icon: '/static/img/icons/icon-192.png',
      badge: '/static/img/icons/icon-192.png',
      data: { url: data.url || BRIEFING_URL },
    }),
  );
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  // Same-origin paths only — a payload can't send the tap anywhere else.
  const raw = (event.notification.data && event.notification.data.url) || BRIEFING_URL;
  const target = new URL(raw, self.location.origin);
  const url = target.origin === self.location.origin ? target.href : new URL(BRIEFING_URL, self.location.origin).href;
  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((wins) => {
      for (const win of wins) {
        if (new URL(win.url).origin === self.location.origin && 'focus' in win) {
          return win.focus().then((w) => (w && 'navigate' in w ? w.navigate(url) : w));
        }
      }
      return self.clients.openWindow(url);
    }),
  );
});
