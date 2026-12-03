/* noritetsu — sharing a view-only map by link.

   THE RIDES TRAVEL IN THE LINK ITSELF (Anita, 2026-10-07: "if long link is viable lets try
   that first"). The site is static, so there is nowhere to store a shared set; instead the
   rides, stars and list orders are packed as JSON, deflated (CompressionStream), and put in
   the URL's hash as base64url: index.html#s=<data>. The hash never reaches a server. A few
   hundred rides come to a few KB of link. A short link (?s=abc12) would need a small store
   (a Cloudflare Worker); this file keeps the packing so that can be added later.

   OPENING A LINK is view-only: the shared rides replace the reader's in memory only, every
   save is switched off (so the reader's own rides in this browser are untouched), and the
   controls that change rides are hidden (body.viewonly). Notes, dates and when rides were
   logged are left out of the link (pack1). Loaded after the main script, whose top-level
   names it uses. */
(function () {
  const HASH_KEY = 's';

  const toB64 = bytes => {
    let s = '';
    for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  };
  const fromB64 = s => {
    const b = atob(s.replace(/-/g, '+').replace(/_/g, '/'));
    const out = new Uint8Array(b.length);
    for (let i = 0; i < b.length; i++) out[i] = b.charCodeAt(i);
    return out;
  };
  async function through(stream, bytes) {
    const res = new Response(new Blob([bytes]).stream().pipeThrough(stream));
    return new Uint8Array(await res.arrayBuffer());
  }

  /* One ride, short keys, nothing the build can work out again, and nothing the server's
     short link leaves out either: no date, no note, no time it was logged (code review
     2026-12-02, S1). `n` numbers the trips instead, as the server's `trip` does, so the
     viewer still groups a trip's legs. Every field that decides the track ridden is here,
     `drawn` and `via` included (B9). Each long key is the ride field it stands for; a new
     field that changes what a ride credits needs a key here and in unpack1. */
  const KEYS = { line: 'l', from: 'f', to: 't', region: 'g', regions: 'gs', whole: 'w',
                 around: 'a', drawn: 'dr', via: 'vi', cuts: 'c', wholeOf: 'wo' };
  const FLAGS = new Set(['whole', 'around', 'drawn']);
  const pack1 = (r, n) => {
    const o = { n };
    for (const [k, s] of Object.entries(KEYS)) {
      if (FLAGS.has(k)) { if (r[k]) o[s] = 1; }
      else if (r[k]) o[s] = r[k];
    }
    return o;
  };
  /* Links made before 2026-12-02 (v 1) carry `d`, the date, and `ad`, when the ride was
     logged, to the minute. The date is not shown; `ad` still groups the trips. */
  const unpack1 = (o, i) => {
    const r = { id: 'x' + i, date: '', note: '',
                added: Number.isInteger(o.n) ? tripAdded(o.n)
                  : typeof o.ad === 'string' && o.ad.length <= 20 ? o.ad + ':00.000Z' : '' };
    for (const [k, s] of Object.entries(KEYS)) {
      if (FLAGS.has(k)) { if (o[s]) r[k] = true; }
      else if (o[s] !== undefined) r[k] = o[s];
    }
    return r;                                // checked by cleanRides on the way in
  };

  async function packAll() {
    // Trips numbered in the order the rides list shows them (tripJoins, as trips() does).
    let n = 0;
    const rides = RIDES.map((r, i) => pack1(r, i && tripJoins(RIDES[i - 1], r) ? n : ++n));
    /* A trip's star is keyed by its first ride's id, which is the time it was logged
       (newRide), so it goes in as that ride's place in the link: the viewer's id for it
       (unpack1's 'x' + i). Orders hold country, operator and line keys only. (S2) */
    const at = new Map(RIDES.map((r, i) => [r.id, i]));
    const stars = STARS.flatMap(k => {
      if (!k.startsWith('trip:')) return [k];
      const i = at.get(k.slice(5));
      return i === undefined ? [] : [`trip:x${i}`];
    });
    const json = JSON.stringify({ v: 2, r: rides, s: stars, o: ORDERS });
    const bytes = new TextEncoder().encode(json);
    return toB64(await through(new CompressionStream('deflate-raw'), bytes));
  }

  // The link for this browser's rides, copied, and shown so it can be copied by hand too.
  async function shareLink() {
    if (typeof CompressionStream === 'undefined') {
      alert(tt('share.noCompression'));
      return;
    }
    const data = await packAll();
    const url = `${location.origin}${location.pathname}#${HASH_KEY}=${data}`;
    let copied = false;
    try { await navigator.clipboard.writeText(url); copied = true; } catch (e) { }
    let box = document.getElementById('sharebox');
    if (!box) {
      box = document.createElement('div');
      box.id = 'sharebox';
      document.body.appendChild(box);
    }
    // data-i18n: worded again on a language switch with the page's own (i18nStatic).
    box.innerHTML = `<p data-i18n="${copied ? 'share.linkCopied' : 'share.copyThis'}">${th(copied ? 'share.linkCopied' : 'share.copyThis')}</p>`
      + `<textarea readonly rows="4"></textarea>`
      + `<div class="btnrow"><button class="act" data-i18n="common.close" onclick="document.getElementById('sharebox').remove()">${th('common.close')}</button></div>`;
    const ta = box.querySelector('textarea');
    ta.value = url;
    ta.focus();
    ta.select();
  }
  window.shareLink = shareLink;

  const style = document.createElement('style');
  style.textContent = `
    #sharebox { position: absolute; top: 60px; right: 354px; z-index: 6; width: 360px;
      background: var(--glass-strong); border: 1px solid var(--g2c); padding: 10px 12px;
      font-size: 12.5px; color: var(--gcc); }
    #sharebox p { margin: 0 0 8px; }
    #sharebox textarea { width: 100%; font: 11px monospace; background: var(--g14);
      color: var(--gdd); border: 1px solid var(--g2c); resize: none; }
    #viewbar { display: none; padding: 8px 14px; border-bottom: 1px solid var(--g1e);
      font-size: 12px; color: var(--g9a); }
    #viewbar a { color: var(--gee); }
    body.viewonly #viewbar { display: block; }
    body.viewonly button.star, body.viewonly #addbar, body.viewonly #undobar,
    body.viewonly button.act.del, body.viewonly .ride .edit,
    body.viewonly [onclick^="startTrace"],
    body.viewonly [onclick^="exportRides"], body.viewonly [onclick*="importfile"],
    body.viewonly [onclick^="shareLink"] { display: none !important; }
    @media (max-width: 720px) { #sharebox { right: 14px; left: 14px; width: auto; } }`;
  document.head.appendChild(style);

  // ---- opening a shared link
  const m = new RegExp(`[#&]${HASH_KEY}=([A-Za-z0-9_-]+)`).exec(location.hash);
  if (!m) return;
  window.VIEW_ONLY = true;
  document.body.classList.add('viewonly');
  // Nothing the reader does here is kept: their own rides in this browser stay as they were.
  saveRides = function () { };
  saveStars = function () { };
  saveOrders = function () { };
  RIDES = [];
  STARS = [];
  const bar = document.createElement('div');
  bar.id = 'viewbar';
  // The bar's words, again on a language switch (the hook): until the link fails to read, then that.
  let failed = false;
  const drawBar = () => {
    if (failed) bar.textContent = tt('share.badLink');
    else bar.innerHTML = `${th('share.sharedRides')} · <a href="${esc(location.pathname)}">${th('share.openOwn')}</a>`;
  };
  drawBar();
  I18N.hooks.push(drawBar);
  const head = document.getElementById('panel-head');
  head.parentNode.insertBefore(bar, head.nextSibling);
  render();

  // Resolves once the shared rides are in RIDES (account.js waits on it to compare).
  window.SHARE_READY = (async () => {
    try {
      const bytes = await through(new DecompressionStream('deflate-raw'), fromB64(m[1]));
      const d = JSON.parse(new TextDecoder().decode(bytes)) || {};
      // Every field checked as an imported file's are: a link can be made by hand (S14).
      RIDES = cleanRides((Array.isArray(d.r) ? d.r : []).filter(o => o && typeof o === 'object').map(unpack1));
      STARS = cleanStars(d.s);
      ORDERS = cleanOrders(d.o);
    } catch (e) {
      failed = true;
      drawBar();
      return false;
    }
    await REGIONS_READY;
    const ccs = [...new Set(RIDES.flatMap(rideRegions))].filter(cc => REGIONS[cc]);
    await Promise.all(ccs.map(cc => loadRegion(cc).catch(() => null)));
    for (const r of RIDES) migrateRide(r);
    // The camera goes to the shared rides: the box round every ride's two ends.
    let w = 180, s = 90, e = -180, n = -90;
    for (const r of RIDES) for (const id of [r.from, r.to]) {
      const st = STATIONS[id];
      if (!st) continue;
      w = Math.min(w, st.x); e = Math.max(e, st.x); s = Math.min(s, st.y); n = Math.max(n, st.y);
    }
    const go = () => { if (w < e) map.fitBounds([[w, s], [e, n]], { padding: 60, duration: 0, maxZoom: 12 }); };
    if (mapReady) go(); else map.once('load', go);
    HOME_TAB = 'country';
    afterChange();
    return true;
  })();
})();
