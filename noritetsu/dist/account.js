/* noritetsu — signing in, keeping rides on an account, short share links, compare, and
   leaderboards (Anita, 2026-10-19). Loaded after the main script and share.js, whose
   top-level names it uses. The server is shonei-server; every route and the rules this file
   follows are in its docs/noritetsu-api.md.

   SIGNING IN IS OPTIONAL. Signed out, the page is exactly as before: rides in localStorage,
   Export/Import, the long #s= share link. Signed in (Google, or a username and password),
   the rides in this browser stay the working copy and the account's copy is synced to them:
   pulled and merged on sign-in and on every load, pushed about 5 s after each change.

   THE MERGE is by ride id, as importRides is. A ride changed on two devices keeps the one
   with the later `edited || added`; `edited` is stamped here whenever an existing ride
   changes (saveRides is wrapped, and the rides are compared with what they were at the last
   save). A ride removed here, undo included, goes on a `deleted` list ({id, at}) that travels
   with the save, so a merge elsewhere does not bring it back; a ride that comes back through
   undo is stamped `edited` after that, so it outlives the deletion everywhere.

   STARS AND LIST ORDERS merge the same way (code review B18): each star key and each list
   carries the time it last changed, added or removed, in `changed` ({stars: {key: time},
   orders: {list: time}}), and the later change wins, so a removed star or a reset order stays
   gone. `data.stars` and `data.orders` keep their old shape and `changed` sits beside them,
   so an older page reads a new save as before. A key with no time (a save from before
   `changed`, or one an older page wrote) is older than any timed change; between two
   untimed sides stars are joined and this browser's order wins, as before.

   A SHORT LINK (?p=<id>) shows someone's rides view-only, the way share.js shows a #s= link:
   saves off, the reader's own rides untouched. The server leaves out dates, notes and when
   rides were logged. When the reader has rides of their own, a Compare tab draws theirs and
   the reader's in two colours (theirs / yours / both, side by side where both rode) with each
   one's km and per-country percentages.

   LEADERBOARDS: total km and % of each country, opt-in under a name the person picks. The
   numbers are the panel's own (stats(): the Countries tab's percentages), sent with every save. */
(function () {
  const LOCAL = /^(localhost|127\.0\.0\.1)$/.test(location.hostname);
  const API = LOCAL ? 'http://127.0.0.1:8083/noritetsu/' : 'https://market.anita.garden/noritetsu/';
  const AUTH_KEY = 'noritetsu.auth.v1';     // {token, account}
  const SYNC_KEY = 'noritetsu.sync.v1';     // {acct, rev, deleted: [{id, at}], changed, owner, dirty}
  const PUSH_DELAY_MS = 5000;
  const DELETED_KEEP_MS = 365 * 24 * 3600 * 1000;
  const DELETED_MAX = 20000;

  const lsGet = k => { try { return JSON.parse(localStorage.getItem(k) || 'null'); } catch (e) { return null; } };
  const lsSet = (k, v) => {
    try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, JSON.stringify(v)); }
    catch (e) { /* this page only */ }
  };

  let CFG = null;                           // GET config; null until it answers, or if it cannot
  const readAuth = () => { const a = lsGet(AUTH_KEY); return a && typeof a.token === 'string' && a.token ? a : null; };
  let AUTH = readAuth();
  /* What this browser knows about its last sync with an account:
     - acct, rev: the account signed in here and the server copy last merged with.
     - owner: the account the rides in this browser last synced with. Unlike acct it is kept
       through signing out and an expired sign-in, so when a different account signs in here
       it is asked about the rides first (code review 2026-12-02, B1/S5).
     - dirty: a change here has not reached the account yet. Only a save that went through
       clears it, so signing out does not clear rides that only this browser has (B2). */
  function readSync() {
    const s = lsGet(SYNC_KEY);
    const out = s && typeof s === 'object' && !Array.isArray(s) ? s : {};
    if (!Array.isArray(out.deleted)) out.deleted = [];
    out.changed = cleanChanged(out.changed);
    // Saved before `owner` existed: the account it was syncing with is the owner.
    if (out.owner === undefined && out.acct) out.owner = out.acct;
    return out;
  }
  let SYNC = readSync();
  const saveSync = () => lsSet(SYNC_KEY, SYNC);
  let EDITS = 0;            // changes made in this tab, so a save knows whether it sent the latest
  function markDirty() {
    EDITS++;
    if (!SYNC.dirty) { SYNC.dirty = true; saveSync(); }
  }
  // After a save (or a merge with nothing to send) that held every change up to edit n.
  function markSaved(n) {
    if (EDITS === n && SYNC.dirty) { SYNC.dirty = false; saveSync(); }
  }

  const signedIn = () => !!(AUTH && AUTH.token);
  const viewOnly = () => !!window.VIEW_ONLY;
  const syncOn = () => signedIn() && !viewOnly();
  const acct = () => (AUTH && AUTH.account) || {};
  const isPassword = () => (acct().logins || []).includes('password');

  // ------------------------------------------------------------------ the server

  async function api(method, path, body, opts = {}) {
    const headers = {};
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    const sent = opts.auth !== false && AUTH ? AUTH.token : null;
    const sentAcct = sent && AUTH.account ? AUTH.account.id : undefined;   // whose token it was
    if (sent) headers.Authorization = 'Bearer ' + sent;
    let r;
    try {
      r = await fetch(API + path, { method, headers,
                                    body: body === undefined ? undefined : JSON.stringify(body) });
    } catch (e) {
      const err = new Error(tt('account.unreachable'));
      err.status = 0;
      throw err;
    }
    let j = null;
    if (r.status !== 204) { try { j = await r.json(); } catch (e) { } }
    if (!r.ok) {
      // The server's own words as it wrote them (they are not translated).
      const err = new Error((j && j.error) || tt('account.serverError', { status: r.status }));
      err.status = r.status;
      err.body = j || {};
      // A dead token means signed out; a wrong current password (keep401) does not. A newer
      // sign-in stored meanwhile (another tab changed the password) is used instead, and the
      // request sent again once, only when it is the same account (tokenGone).
      if (r.status === 401 && sent && !opts.keep401 && tokenGone(sent, sentAcct) === 'same' && !opts.retried)
        return api(method, path, body, { ...opts, retried: true });
      throw err;
    }
    return j;
  }

  function storeSession(j) {
    AUTH = { token: j.token, account: j.account };
    lsSet(AUTH_KEY, AUTH);
  }
  /* Signed out from here, the rides staying as they are (owner and dirty kept). `refused`: the
     token the server turned down. The stored sign-in is shared with other tabs (and
     trainsworld); one that now holds a different token is newer than the refusal (a password
     changed in another tab), so it is taken up rather than deleted (code review B20).
     `acctId`: the account the refused token was for. Returns 'same' when the stored sign-in is
     that account's (the request may go again with it), 'other' when it is another account's:
     taken up, but nothing is resent under it (a save of this account's rides could overwrite
     the other's), and the sync starts over with pull(), which asks about the rides here before
     they go to an account they have not synced with. Else false: signed out. */
  function tokenGone(refused, acctId) {
    const stored = refused ? readAuth() : null;
    if (stored && stored.token !== refused) {
      const was = AUTH && AUTH.token;
      AUTH = stored;
      if (AUTH.token !== was) refreshUi();
      const same = acctId !== undefined && !!stored.account && stored.account.id === acctId;
      if (same) return 'same';
      clearTimeout(TIMER);
      TIMER = null;
      if (syncOn()) run(pull);
      return 'other';
    }
    AUTH = null;
    lsSet(AUTH_KEY, null);
    clearTimeout(TIMER);
    TIMER = null;
    SYNC.acct = null;
    SYNC.rev = 0;
    saveSync();
    setStatus('');
    refreshUi();
    return false;
  }

  // ------------------------------------------------------------------ noticing changes

  const sigOf = r => JSON.stringify(r, (k, v) => (k.startsWith('_') || k === 'edited' ? undefined : v));
  let SNAP = new Map(RIDES.map(r => [r.id, sigOf(r)]));
  const delIds = () => new Set(SYNC.deleted.map(d => (typeof d === 'string' ? d : d.id)));

  /* What changed since the last save: new edits get `edited`, gone rides go on `deleted`.
     `migrated`: the change is migrateRides moving old ids onto a rebuild's, which is no edit
     of the person's, so no `edited`: stamped, it was newer than a deletion made on another
     device and brought the ride back (code review B19). */
  function noteChanges(migrated) {
    const now = new Date().toISOString();
    const seen = new Set();
    let dels = null;
    for (const r of RIDES) {
      seen.add(r.id);
      const s = sigOf(r), was = SNAP.get(r.id);
      if (was === undefined) {
        dels = dels || delIds();
        if (dels.has(r.id)) {               // back through undo (or an import): it outlives that
          r.edited = now;
          SYNC.deleted = SYNC.deleted.filter(d => (typeof d === 'string' ? d : d.id) !== r.id);
        }
      } else if (was !== s && !migrated) {
        r.edited = now;
      }
      SNAP.set(r.id, s);
    }
    for (const id of [...SNAP.keys()]) {
      if (seen.has(id)) continue;
      SNAP.delete(id);
      SYNC.deleted.push({ id, at: now });
    }
    if (SYNC.deleted.length > DELETED_MAX) SYNC.deleted = SYNC.deleted.slice(-DELETED_MAX);
    saveSync();
  }

  /* When each star and each list order last changed, added or removed: {stars: {key: ISO
     time}, orders: {list: ISO time}}. Whether it is on now is whether STARS / ORDERS hold it;
     a time for a key they do not hold is a removal, kept a year like a deleted ride. */
  function cleanChanged(v) {
    const out = { stars: {}, orders: {} };
    if (!v || typeof v !== 'object') return out;
    for (const part of ['stars', 'orders']) {
      const m = v[part];
      if (!m || typeof m !== 'object' || Array.isArray(m)) continue;
      for (const k of Object.keys(m).sort()) {
        if (k === '__proto__' || k.length > 300 || typeof m[k] !== 'string' || !Date.parse(m[k])) continue;
        out[part][k] = m[k];
      }
    }
    return out;
  }
  const ordSig = o => new Map(Object.entries(o).map(([k, v]) => [k, JSON.stringify(v)]));
  let SNAP_STARS = new Set(STARS), SNAP_ORDERS = ordSig(ORDERS);
  // The stars and orders that differ from the last save get the time now (saveStars and
  // saveOrders are wrapped: toggling, dragging, a sort button, an import and its undo).
  function noteStarChanges() {
    const now = new Date().toISOString();
    const cs = SYNC.changed.stars, co = SYNC.changed.orders;
    const on = new Set(STARS);
    for (const k of on) if (!SNAP_STARS.has(k)) cs[k] = now;
    for (const k of SNAP_STARS) if (!on.has(k)) cs[k] = now;
    const ord = ordSig(ORDERS);
    for (const [k, s] of ord) if (SNAP_ORDERS.get(k) !== s) co[k] = now;
    for (const k of SNAP_ORDERS.keys()) if (!ord.has(k)) co[k] = now;
    SNAP_STARS = on;
    SNAP_ORDERS = ord;
    saveSync();
  }

  const clean = rides => JSON.parse(JSON.stringify(rides, dropCache));
  function localSet() {
    return { v: 1, rides: clean(RIDES), stars: [...STARS], orders: { ...ORDERS },
             deleted: SYNC.deleted.slice(), changed: cleanChanged(SYNC.changed) };
  }

  // ------------------------------------------------------------------ merging

  const rideTime = r => Date.parse(r.edited || r.added || '') || 0;
  function merge(L, S) {
    if (!S) return L;
    // Deleted: both lists; a plain string (no time) deletes whatever its ride's time.
    const del = new Map();
    for (const d of [...(L.deleted || []), ...(Array.isArray(S.deleted) ? S.deleted : [])]) {
      const id = typeof d === 'string' ? d : d && typeof d.id === 'string' ? d.id : null;
      if (!id || id.length > 200) continue;
      const at = typeof d === 'string' ? Infinity : Date.parse(d.at || '') || Infinity;
      if (!del.has(id) || at > del.get(id)) del.set(id, at);
    }
    const cutoff = Date.now() - DELETED_KEEP_MS;
    for (const [id, at] of del) if (at !== Infinity && at < cutoff) del.delete(id);
    const byId = new Map(L.rides.map(r => [r.id, r]));
    const fromServer = [];
    // The account's rides are cleaned as an imported file's are (index.html cleanRides).
    for (const r of cleanRides(S.rides)) {
      const here = byId.get(r.id);
      if (!here) { byId.set(r.id, r); fromServer.push(r); }
      else if (rideTime(r) > rideTime(here)) byId.set(r.id, r);
    }
    const alive = r => !del.has(r.id) || rideTime(r) > del.get(r.id);
    let rides = [...L.rides.map(r => byId.get(r.id)), ...fromServer].filter(alive);
    // Rides from elsewhere go in by when they were added; this browser's order otherwise stays.
    if (fromServer.length) {
      rides = rides.map((r, i) => [r, i])
        .sort((a, b) => ((Date.parse(a[0].added || '') || 0) - (Date.parse(b[0].added || '') || 0)) || a[1] - b[1])
        .map(x => x[0]);
    }
    const deleted = [...del].map(([id, at]) => (at === Infinity ? id : { id, at: new Date(at).toISOString() }))
      .slice(-DELETED_MAX);
    const { stars, orders, changed } = mergeMarks(L, S, cutoff);
    return { v: 1, rides, stars, orders, deleted, changed };
  }
  /* Stars and list orders: per key, the side that changed it later wins, whether that change
     added it or removed it. No time on either side (saves from before `changed`): stars are
     joined, and a list takes this browser's order where it has one, as before B18. */
  function mergeMarks(L, S, cutoff) {
    const Lc = cleanChanged(L.changed), Sc = cleanChanged(S.changed);
    const t = (m, k) => (Object.prototype.hasOwnProperty.call(m, k) && Date.parse(m[k])) || 0;
    const later = (a, b) => (a >= b ? a : b);
    const changed = { stars: {}, orders: {} };
    const keep = (part, k, time, on) => {
      if (time && (on || time >= cutoff)) changed[part][k] = new Date(time).toISOString();
    };

    const Ls = cleanStars(L.stars), Ss = cleanStars(S.stars);
    const onL = new Set(Ls), onS = new Set(Ss);
    const starOn = new Map();
    for (const k of new Set([...Ls, ...Ss, ...Object.keys(Lc.stars), ...Object.keys(Sc.stars)])) {
      const tL = t(Lc.stars, k), tS = t(Sc.stars, k);
      const on = tL > tS ? onL.has(k) : tS > tL ? onS.has(k) : onL.has(k) || onS.has(k);
      starOn.set(k, on);
      keep('stars', k, later(tL, tS), on);
    }
    const stars = [...Ls, ...Ss].filter(k => starOn.get(k)).filter((k, i, a) => a.indexOf(k) === i);

    const Lo = cleanOrders(L.orders), So = cleanOrders(S.orders);
    const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
    const orders = {};
    for (const k of new Set([...Object.keys(Lo), ...Object.keys(So),
                             ...Object.keys(Lc.orders), ...Object.keys(Sc.orders)])) {
      const tL = t(Lc.orders, k), tS = t(Sc.orders, k);
      const side = tL > tS ? Lo : tS > tL ? So : has(Lo, k) ? Lo : So;
      if (has(side, k)) orders[k] = side[k];
      keep('orders', k, later(tL, tS), has(side, k));
    }
    return { stars, orders, changed: cleanChanged(changed) };
  }
  const canon = d => JSON.stringify(d ? { r: d.rides || [], s: d.stars || [], o: d.orders || {},
                                          d: d.deleted || [], c: cleanChanged(d.changed) } : null, dropCache);

  // The merge (or the account's copy) becomes this browser's. Rides from elsewhere are
  // migrated as importRides migrates a file's.
  function applyLocal(D) {
    const before = canon(localSet());
    SYNC.deleted = (D.deleted || []).slice();
    SYNC.changed = cleanChanged(D.changed);
    saveSync();
    if (canon(D) === before) return;
    RIDES = cleanRides(clean(D.rides || []));
    STARS = cleanStars(D.stars);
    ORDERS = cleanOrders(D.orders);
    UNDO.length = 0;                       // an undo from before would put back the old list
    EDITING = null;
    // The ridden lines' geometry, beside their countries' data (index.html prefetchRidden).
    if (typeof prefetchRidden === 'function') prefetchRidden();
    for (const r of RIDES) {
      const ccs = rideRegions(r);
      if (ccs.every(cc => LOADED.has(cc))) migrateRide(r);
      else for (const cc of ccs) if (REGIONS[cc]) loadRegion(cc);
    }
    baseSaveRides();
    baseSaveStars();
    baseSaveOrders();
    SNAP = new Map(RIDES.map(r => [r.id, sigOf(r)]));
    SNAP_STARS = new Set(STARS);
    SNAP_ORDERS = ordSig(ORDERS);
    afterChange();
  }

  // ------------------------------------------------------------------ the stats blob

  const clampKm = v => Math.max(0, Math.min(1e7, Math.round(v * 10) / 10));
  // The percentage the Countries tab's ring shows (pctLabel), as a number.
  function pctValue(frac) {
    const lab = pctLabel(frac);
    if (lab !== '<0.1') return +lab;
    return Math.max(0.01, +(100 * frac).toFixed(2));
  }
  async function statsBlob() {
    await REGIONS_READY;
    const ccs = [...new Set(RIDES.flatMap(rideRegions))].filter(cc => REGIONS[cc]);
    await Promise.all(ccs.map(cc => loadRegion(cc).catch(() => null)));
    // A country that will not load would read 0: send nothing rather than a wrong number.
    if (!ccs.every(cc => LOADED.has(cc))) return undefined;
    const s = stats();
    let km = 0;
    const countries = {};
    for (const [cc, r] of s.byRegion) {
      if (!(r.done > 0.001) || !/^[a-z]{2}(-[a-z0-9]{1,3})?$/.test(cc)) continue;
      km += r.done;
      countries[cc] = { km: clampKm(r.done), pct: pctValue(Math.min(1, r.done / Math.max(r.total, 0.001))) };
    }
    return { totals: { km: clampKm(km) }, countries };
  }

  // ------------------------------------------------------------------ syncing

  // '', 'saving', 'saved', or a function giving the sentence saying what went wrong (worded
  // when shown, so it follows a language switch).
  let STATUS = '';
  let SHOWN_ERR = '';       // the 413/503/507 error said once, until a save goes through
  let TIMER = null;
  let QUEUE = Promise.resolve();

  // Text kept for later (a question, a line under the forms): a function words it when drawn.
  const txt = x => (typeof x === 'function' ? x() : x);
  // "Not saved to your account." and why: the server's own words, or ours.
  const notSaved = reason => () => tt('account.notSaved', { reason });

  function setStatus(s) {
    STATUS = s;
    if (VIEW.kind === 'home' && HOME_TAB === 'rides') render();
    if (BOX === 'account') drawBox();
  }
  // One sync at a time, in order.
  function run(fn) {
    QUEUE = QUEUE.then(fn).catch(e => {
      setStatus(e.status === 0 ? () => tt('account.notSavedOffline') : notSaved(e.message));
    });
    return QUEUE;
  }
  function changed() {
    if (!syncOn()) return;
    clearTimeout(TIMER);
    STATUS = 'saving';
    TIMER = setTimeout(() => { TIMER = null; run(push); }, PUSH_DELAY_MS);
  }

  const isEmpty = d => !(d.rides || []).length && !(d.stars || []).length
    && !Object.keys(d.orders || {}).length && !(d.deleted || []).length;

  // `n`: the edit count the data was taken at (markSaved).
  async function put(baseRev, data, n) {
    // An account never saved holds nothing worth an empty first copy (code review B1).
    if (!baseRev && isEmpty(data)) { markSaved(n); setStatus('saved'); return; }
    const stats = await statsBlob();
    const r = await api('PUT', 'rides', { baseRev, data, ...(stats ? { stats } : {}) });
    SYNC.rev = r.rev;
    saveSync();
    markSaved(n);
    BOARDS.at = 0;                         // the boards may have moved with these numbers
    SHOWN_ERR = '';
    setStatus('saved');
  }

  async function push() {
    if (!syncOn()) return;
    if (SYNC.acct !== acct().id) return pull();
    const n = EDITS;
    try {
      await put(SYNC.rev || 0, localSet(), n);
    } catch (e) {
      if (e.status === 409) return pull();
      if ([413, 503, 507].includes(e.status)) {
        // Said once; the rides stay here and the next change tries again.
        if (SHOWN_ERR !== e.message) { SHOWN_ERR = e.message; alert(notSaved(e.message)()); }
        setStatus(notSaved(e.message));
        return;
      }
      throw e;
    }
  }

  // Fetch the account's copy, merge, and save the merge back where it differs (doc: Sync).
  async function pull() {
    if (!syncOn()) return;
    await REGIONS_READY;
    for (let i = 0; i < 3; i++) {
      const s = await api('GET', 'rides');
      if (!syncOn()) return;
      const server = s.data && typeof s.data === 'object' ? s.data : null;
      const id = acct().id;
      /* RIDES HERE THAT THIS ACCOUNT HAS NOT SYNCED WITH (code review B1/S5): they may be
         someone else's on a shared computer, or this person's from before they signed in.
         Asked every time a different account (or one not known) signs in over rides here,
         whether or not the account has ever saved. */
      if (SYNC.owner !== id && RIDES.length) {
        const theirs = cleanRides(server && server.rides);
        const on = new Set(theirs.map(r => r.id));
        const extra = RIDES.filter(r => !on.has(r.id)).length;
        if (extra) {
          const choice = await askAboutHere(extra, theirs.length > 0);
          // Dropped unanswered: nothing changes, and the next sync asks again.
          if (choice === 'drop' || !syncOn() || acct().id !== id) return;
          if (choice === 'signout') { tokenGone(); closeBox(); return; }
          if (choice === 'replace') {
            // Only offered when the account has rides: an empty copy never replaces these.
            SYNC = { acct: id, rev: s.rev, deleted: [], changed: cleanChanged(null), owner: id, dirty: false };
            applyLocal({ v: 1, rides: theirs, stars: server.stars, orders: server.orders,
                         deleted: Array.isArray(server.deleted) ? server.deleted : [],
                         changed: server.changed });
            SYNC.dirty = false;
            saveSync();
            setStatus('saved');
            return;
          }
        }
      }
      /* Not yet synced with this account, and the sync goes ahead: the deleted rides and the
         times of stars and orders recorded here belong to another account, or to none, and
         mean nothing to this one. The stars and orders here join the account's as untimed
         ones, so they never take away what the account has (review of B18: a browser with
         stars but no rides carried one account's removals into the next). */
      if (SYNC.owner !== id) {
        SYNC.deleted = [];
        SYNC.changed = cleanChanged(null);
        // An undo from before (an import made signed out) would find none of its times left
        // and quietly do nothing, so the steps go with them.
        UNDO.length = 0;
        if (typeof showUndo === 'function') showUndo();
      }
      const n = EDITS;
      const merged = merge(localSet(), server);
      applyLocal(merged);
      SYNC.acct = id;
      SYNC.owner = id;
      SYNC.rev = s.rev;
      saveSync();
      if (canon(merged) === canon(server)) { markSaved(n); setStatus('saved'); return; }
      try {
        await put(s.rev, merged, n);
        return;
      } catch (e) {
        if (e.status !== 409) throw e;
      }
    }
    setStatus(() => tt('account.notSavedConflict'));
  }

  /* The question when an account signs in over rides it has not synced with. 'add' merges
     them in; 'replace' takes the account's rides instead, after saying plainly that these
     will be removed and offering an export; 'signout' leaves everything as it was. An
     account with no rides is never offered 'replace'. */
  async function askAboutHere(extra, accountHasRides) {
    const n = { n: extra };
    if (!accountHasRides) {
      const c = await askMany(() => tt('account.askEmptyAccount', n),
                              ['account.askEmptyAdd', 'account.askEmptySignOut']);
      return c === 0 ? 'add' : c === 1 ? 'signout' : 'drop';
    }
    for (;;) {
      const c = await askMany(() => tt('account.askAddHere', n),
                              ['account.askAddHereAdd', 'account.askAddHereSkip', 'account.askAddHereSignOut']);
      if (c === 0) return 'add';
      if (c === 2) return 'signout';
      if (c !== 1) return 'drop';
      for (;;) {
        const d = await askMany(() => tt('account.askRemoveHere', n),
                                ['account.askRemoveExport', 'account.askRemoveConfirm', 'account.askRemoveBack']);
        if (d === 0) { exportRides(); continue; }
        if (d === 1) return 'replace';
        if (d !== 2) return 'drop';
        break;
      }
    }
  }

  // ------------------------------------------------------------------ hooks into the page

  const baseSaveRides = saveRides, baseSaveStars = saveStars, baseSaveOrders = saveOrders;

  // ------------------------------------------------------------------ the account box

  let BOX = null;           // null, 'account' or 'share'
  let FORM = 'login';       // signed out: 'login', 'register' or 'forgot'
  let MSG = '';             // a line under the forms: what happened (the server's text, or a function: txt)
  let ASK = null;           // {q, opts, done}: a question (a function: txt) in the box, its buttons'
                            // message keys, answered by a button's index
  let PANEL = null;         // signed in: null (the account), 'password' or 'delete'
  let EMAIL_DRAFT = null;   // a recovery email the server refused, kept for the retry
  let GIS = null, GIS_INIT = false;

  function boxEl() {
    let b = document.getElementById('acctbox');
    if (!b) {
      b = document.createElement('div');
      b.id = 'acctbox';
      document.body.appendChild(b);
    }
    return b;
  }
  function closeBox() {
    if (ASK) return;                       // a question waits for its answer
    BOX = null;
    DRAWN = null;
    PANEL = null;
    MSG = '';
    const b = document.getElementById('acctbox');
    if (b) b.remove();
  }
  function openAccount() {
    const sb = document.getElementById('sharebox');
    if (sb) sb.remove();
    BOX = 'account';
    PANEL = null;
    MSG = '';
    drawBox();
  }
  // The person icon: opens the box, or closes it when it is open.
  function toggleAccount() {
    if (BOX) closeBox();
    else openAccount();
  }

  /* `q` is a function giving the question, `opts` the buttons' message keys, so both are worded
     when drawn. Resolves with the index of the button pressed; the first is the main one. A question
     still open when another is asked is dropped with -1, which every caller takes as "do
     nothing". */
  function askMany(q, opts) {
    return new Promise(done => {
      if (ASK) ASK.done(-1);
      ASK = { q, opts, done };
      if (!BOX) BOX = 'account';
      drawBox();
    });
  }
  const ask = (q, yes, no) => askMany(q, [yes, no]).then(i => (i < 0 ? null : i === 0));
  function answer(i) {
    const a = ASK;
    ASK = null;
    if (a) a.done(i);
    drawBox();
  }

  const val = id => { const el = document.getElementById(id); return el ? el.value.trim() : ''; };
  const pass = id => { const el = document.getElementById(id); return el ? el.value : ''; };
  const shortLink = id => `${location.origin}${location.pathname}?p=${id}`;

  /* WHAT IS TYPED SURVIVES A REDRAW (code review B23). The box is drawn again on every status
     change, every return to the tab and a language switch; rebuilt each time, it emptied a
     form half filled in (a recovery email typed, then a switch to the password manager). Now
     the save status has its own line (drawStatus), a box whose HTML has not changed is left
     alone, and one that has changed on the same panel keeps the fields' text and the cursor.
     `fresh`: drawn from scratch, after an action whose result the fields should show. */
  let DRAWN = null;         // {key, html} of the box as last drawn
  function typedIn(b) {
    const vals = [...b.querySelectorAll('input')].filter(el => el.id && !el.readOnly).map(el => [el.id, el.value]);
    const a = document.activeElement;
    let focus = null;
    if (a && a.id && b.contains(a)) {
      focus = { id: a.id, s: null, e: null };
      try { focus.s = a.selectionStart; focus.e = a.selectionEnd; } catch (e) { /* not a text field */ }
    }
    return { vals, focus };
  }
  function putBack(kept) {
    for (const [id, v] of kept.vals) {
      const el = document.getElementById(id);
      if (el && !el.readOnly) el.value = v;
    }
    const f = kept.focus && document.getElementById(kept.focus.id);
    if (!f) return;
    f.focus({ preventScroll: true });
    try { if (kept.focus.s != null) f.setSelectionRange(kept.focus.s, kept.focus.e); } catch (e) { /* not a text field */ }
  }
  function drawStatus() {
    const el = document.getElementById('nt-status');
    if (!el) return;
    const shown = statusShown();
    el.hidden = !shown;
    el.textContent = shown ? statusText() : '';
  }

  function drawBox(fresh) {
    if (!BOX) return;
    const b = boxEl();
    const key = ASK ? 'ask' : [BOX, PANEL, FORM, signedIn()].join('|');
    let h = '';
    if (ASK) {
      h = `<p>${esc(txt(ASK.q))}</p><div class="btnrow">`
        + ASK.opts.map((o, i) => `<button class="act${i ? '' : ' go'}" onclick="NT.answer(${i})">${th(o)}</button>`).join('')
        + `</div>`;
      return paintBox(b, key, h, fresh);
    }
    const title = BOX === 'share' ? th('account.titleShare') : PANEL === 'password' ? th('account.titlePassword')
      : PANEL === 'delete' ? th('account.titleDelete') : signedIn() ? th('account.titleAccount') : th('account.titleSignIn');
    h = `<div class="ahead"><span>${title}</span>`
      + `<button class="aclose" title="${th('common.closeTitle')}" onclick="NT.close()">&#10005;</button></div>`;
    if (BOX === 'share') h += shareHtml();
    else if (signedIn()) h += PANEL === 'password' ? passwordHtml() : PANEL === 'delete' ? deleteHtml() : accountHtml();
    else h += signInHtml();
    h += MSG ? `<p class="msg">${esc(txt(MSG))}</p>` : '';
    paintBox(b, key, h, fresh);
  }
  function paintBox(b, key, h, fresh) {
    const same = !fresh && !!DRAWN && DRAWN.key === key && !!b.firstChild;
    if (same && DRAWN.html === h) { drawStatus(); return; }
    const kept = same ? typedIn(b) : null;
    b.innerHTML = h;
    DRAWN = { key, html: h };
    if (kept) putBack(kept);
    drawStatus();
    const g = document.getElementById('gsi');
    if (g) drawGoogle(g);
  }

  function signInHtml() {
    if (!CFG || !CFG.signIn) return `<p>${th('account.signInOff')}</p>`;
    let h = '';
    if (CFG.googleClientId) h += `<div id="gsi" class="gsi"></div>`;
    if (CFG.dev) {
      // i18n-ignore: the local dev server's own field, never on the public page
      h += `<div class="row"><input class="fld" id="nt-dev" placeholder="made-up id (dev server)" />`
        + `<button class="act" onclick="NT.devSignIn()">${th('account.signIn')}</button></div>`;
    }
    if (CFG.password) {
      if (h) h += `<div class="sec"></div>`;
      if (FORM === 'forgot') {
        h += `<input class="fld" id="nt-email" type="email" placeholder="${th('account.recoveryEmail')}" autocomplete="email" />`
          + `<div class="btnrow"><button class="act go" onclick="NT.forgot()">${th('account.sendReset')}</button>`
          + `<button class="act" onclick="NT.form('login')">${th('account.back')}</button></div>`;
      } else {
        const reg = FORM === 'register';
        h += `<input class="fld" id="nt-user" placeholder="${th('account.username')}" autocomplete="username" `
          + `autocapitalize="none" spellcheck="false" />`
          + `<input class="fld" id="nt-pass" type="password" placeholder="${th('account.password')}" `
          + `autocomplete="${reg ? 'new-password' : 'current-password'}" `
          + `onkeydown="if(event.key==='Enter')NT.${reg ? 'register' : 'login'}()" />`;
        if (reg) {
          h += `<input class="fld" id="nt-email" type="email" placeholder="${th('account.recoveryEmailOptional')}" autocomplete="email" />`
            + `<div class="btnrow"><button class="act go" onclick="NT.register()">${th('account.createAccount')}</button>`
            + `<button class="act" onclick="NT.form('login')">${th('account.toSignIn')}</button></div>`;
        } else {
          h += `<div class="btnrow"><button class="act go" onclick="NT.login()">${th('account.signIn')}</button>`
            + `<button class="act" onclick="NT.form('register')">${th('account.toRegister')}</button>`
            + `<button class="act" onclick="NT.form('forgot')">${th('account.toForgot')}</button></div>`;
        }
      }
    }
    h += `<p class="legal"><a href="privacy.html" target="_blank">${th('common.privacy')}</a> &middot; `
      + `<a href="terms.html" target="_blank">${th('common.terms')}</a></p>`;
    return h;
  }

  function accountHtml() {
    const a = acct();
    const who = a.username ? th('account.signedInAs', { name: `<b>${esc(a.username)}</b>` })
      : (a.logins || []).includes('google') ? th('account.signedInGoogle') : th('account.signedIn');
    let h = `<p>${who}</p>`;
    h += `<p class="muted" id="nt-status" hidden></p>`;    // drawStatus fills it
    if (isPassword()) {
      h += `<div class="sec"><input class="fld" id="nt-email" type="email" autocomplete="email" `
        + `placeholder="${th('account.recoveryEmail')}" value="${esc(EMAIL_DRAFT ?? (a.pendingEmail || a.email || ''))}" />`
        + `<input class="fld" id="nt-email-pw" type="password" placeholder="${th('account.currentPassword')}" autocomplete="current-password" />`;
      if (a.pendingEmail) h += `<p class="muted">${th('account.confirmEmail', { email: esc(a.pendingEmail) })}</p>`;
      h += `<div class="btnrow"><button class="act" onclick="NT.setEmail()">${th('account.saveEmail')}</button>`
        + (a.email || a.pendingEmail ? `<button class="act" onclick="NT.setEmail('')">${th('account.removeEmail')}</button>` : '')
        + `<button class="act" onclick="NT.panel('password')">${th('account.toPassword')}</button></div></div>`;
    }
    h += `<div class="sec btnrow"><button class="act" onclick="NT.signOut()">${th('account.signOut')}</button>`
      + `<button class="act del" onclick="NT.panel('delete')">${th('account.toDelete')}</button></div>`;
    return h;
  }

  // Deleting asks for the password, or for a Google account a fresh check with Google's button
  // (drawGoogle draws it in #gsi; gisCredential sends what it gives).
  function deleteHtml() {
    const google = (acct().logins || []).includes('google');
    let h = `<p>${th('account.deleteQuestion')}</p>`;
    if (google) h += `<p>${th('account.deleteGoogle')}</p><div id="gsi" class="gsi"></div>`;
    else if (isPassword()) {
      h += `<input class="fld" id="nt-delete-pw" type="password" placeholder="${th('account.currentPassword')}" autocomplete="current-password" `
        + `onkeydown="if(event.key==='Enter')NT.deleteAccount()" />`;
    }
    h += `<div class="btnrow">`;
    if (!google) h += `<button class="act del" onclick="NT.deleteAccount()">${th('account.deleteConfirm')}</button>`;
    return h + `<button class="act" onclick="NT.panel(null)">${th('account.deleteKeep')}</button></div>`;
  }

  function passwordHtml() {
    return `<input class="fld" id="nt-old" type="password" placeholder="${th('account.currentPassword')}" autocomplete="current-password" />`
      + `<input class="fld" id="nt-new" type="password" placeholder="${th('account.newPassword')}" autocomplete="new-password" `
      + `onkeydown="if(event.key==='Enter')NT.setPassword()" />`
      + `<div class="btnrow"><button class="act go" onclick="NT.setPassword()">${th('account.savePassword')}</button>`
      + `<button class="act" onclick="NT.panel(null)">${th('account.back')}</button></div>`;
  }

  function shareHtml() {
    const a = acct();
    if (!a.share) {
      return `<p>${th('account.shareOff')}</p><div class="btnrow"><button class="act" onclick="NT.newShare()">${th('account.makeShare')}</button></div>`;
    }
    return `<input class="fld" readonly value="${esc(shortLink(a.share))}" onclick="this.select()" />`
      + `<div class="btnrow"><button class="act" onclick="NT.copyShare()">${th('account.copyLink')}</button>`
      + `<button class="act" onclick="NT.newShare()">${th('account.newLink')}</button>`
      + `<button class="act" onclick="NT.stopShare()">${th('account.stopShare')}</button></div>`;
  }

  // Only a save under way or one that went wrong is said; a saved state says nothing.
  const statusShown = () => !!STATUS && STATUS !== 'saved';
  function statusText() {
    if (STATUS === 'saving') return tt('account.saving');
    return txt(STATUS);
  }

  function loadGis() {
    if (!GIS) {
      GIS = new Promise((ok, fail) => {
        const s = document.createElement('script');
        s.src = 'https://accounts.google.com/gsi/client';
        s.async = true;
        s.onload = ok;
        s.onerror = fail;
        document.head.appendChild(s);
      });
      GIS.catch(() => { GIS = null; });
    }
    return GIS;
  }
  function gisCredential(credential) {
    if (PANEL === 'delete') NT.deleteAccount(credential);
    else signIn('signin', { provider: 'google', credential });
  }
  async function drawGoogle(el) {
    if (!CFG || !CFG.googleClientId) { el.textContent = tt('account.googleFailed'); return; }
    try { await loadGis(); } catch (e) { el.textContent = tt('account.googleFailed'); return; }
    if (!window.google || !google.accounts || !el.isConnected) return;
    if (!GIS_INIT) {
      // The credential goes straight to the server: it holds the person's email and name.
      google.accounts.id.initialize({ client_id: CFG.googleClientId, callback: r => gisCredential(r.credential) });
      GIS_INIT = true;
    }
    /* NOT SHOWN UNTIL IT IS GOOGLE'S OWN BUTTON (Anita, 2026-10-19: it drew in a plain
       style, then changed). renderButton puts a plain stand-in first and its styled iframe
       over it when that has loaded; the space is kept (min-height) and the box shows it
       only then, in one frame. A stand-in left after 4 s is shown rather than nothing. */
    el.style.visibility = 'hidden';
    const show = () => { el.style.visibility = ''; mo.disconnect(); };
    const mo = new MutationObserver(() => {
      const f = el.querySelector('iframe');
      if (f && !f.dataset.nt) {
        f.dataset.nt = '1';
        f.addEventListener('load', () => requestAnimationFrame(() => requestAnimationFrame(show)));
      }
    });
    mo.observe(el, { childList: true, subtree: true });
    setTimeout(show, 4000);
    google.accounts.id.renderButton(el, { type: 'standard', size: 'medium', text: PANEL === 'delete' ? 'continue_with' : 'signin_with',
                                          theme: THEME_NAME === 'dark' ? 'filled_black' : 'outline' });
  }

  async function signIn(path, body) {
    MSG = '';
    try {
      const j = await api('POST', path, body, { auth: false });
      storeSession(j);
      FORM = 'login';
      refreshUi();
      run(pull);
    } catch (e) {
      MSG = e.message;
      drawBox();
    }
  }

  // ------------------------------------------------------------------ actions

  async function newShare() {
    try {
      const j = await api('POST', 'share');
      AUTH.account.share = j.share;
      lsSet(AUTH_KEY, AUTH);
      copy(shortLink(j.share));
    } catch (e) { MSG = e.message; }
    drawBox();
  }
  async function stopShare() {
    try {
      await api('DELETE', 'share');
      AUTH.account.share = '';
      lsSet(AUTH_KEY, AUTH);
      MSG = '';
    } catch (e) { MSG = e.message; }
    drawBox();
  }
  async function copy(url) {
    try { await navigator.clipboard.writeText(url); MSG = () => tt('account.linkCopied'); }
    catch (e) { MSG = ''; }
  }

  async function signOut() {
    let keep = await ask(() => tt('account.askKeep'), 'account.askKeepYes', 'account.askKeepNo');
    if (keep === null || !signedIn()) return;
    // Anything not yet sent goes first: a change waiting, or a save that failed earlier.
    if (TIMER || SYNC.dirty) {
      clearTimeout(TIMER);
      TIMER = null;
      if (syncOn()) await run(push);
      if (!signedIn()) return;
    }
    /* Still not on the account (offline, server busy, out of room): clearing would delete
       rides that exist only here (code review B2), so not without the chance to export. */
    while (!keep && SYNC.dirty && (RIDES.length || STARS.length)) {
      const c = await askMany(() => tt('account.askUnsaved'),
                              ['account.askUnsavedExport', 'account.askUnsavedClear', 'account.askUnsavedKeep']);
      if (c < 0 || !signedIn()) return;
      if (c === 0) { exportRides(); continue; }
      if (c === 1) break;
      keep = true;
    }
    AUTH = null;
    lsSet(AUTH_KEY, null);
    SYNC = keep ? { acct: null, rev: 0, deleted: SYNC.deleted, changed: SYNC.changed, owner: SYNC.owner,
                    dirty: !!SYNC.dirty }
      : { acct: null, rev: 0, deleted: [], changed: cleanChanged(null), owner: null, dirty: false };
    saveSync();
    STATUS = '';
    if (!keep) {
      RIDES = [];
      STARS = [];
      ORDERS = {};
      UNDO.length = 0;
      EDITING = null;
      baseSaveRides();
      baseSaveStars();
      baseSaveOrders();
      SNAP = new Map();
      SNAP_STARS = new Set();
      SNAP_ORDERS = new Map();
      afterChange();
    }
    closeBox();
    refreshUi();
  }

  const NT = window.NT = {
    open: openAccount,
    close: closeBox,
    /* For an import's undo (index.html): the times the import gave its stars and lists, and
       taking them back. The undo's removal is dated just after the import, not now, so it
       cancels the import but loses to a change another device made since. */
    marks(stars, lists) {
      const cs = SYNC.changed.stars, co = SYNC.changed.orders;
      const pick = (m, ks) => Object.fromEntries(ks.filter(k => Object.prototype.hasOwnProperty.call(m, k)).map(k => [k, m[k]]));
      return { stars: pick(cs, stars || []), orders: pick(co, lists || []) };
    },
    unmark(saved) {
      if (!saved) return;
      for (const part of ['stars', 'orders']) {
        for (const [k, at] of Object.entries(saved[part] || {})) {
          const t = Date.parse(at);
          if (t && k !== '__proto__') SYNC.changed[part][k] = new Date(t + 1).toISOString();
        }
      }
      saveSync();
    },
    answer,
    form(f) { FORM = f; MSG = ''; drawBox(); },
    devSignIn() { const s = val('nt-dev'); if (s) signIn('signin', { provider: 'dev', sub: s }); },
    login() { signIn('login', { username: val('nt-user'), password: pass('nt-pass') }); },
    register() {
      const email = val('nt-email');
      signIn('register', { username: val('nt-user'), password: pass('nt-pass'), ...(email ? { email } : {}) });
    },
    async forgot() {
      try { const j = await api('POST', 'forgot', { email: val('nt-email') }, { auth: false }); MSG = j.message || (() => tt('account.resetSent')); }
      catch (e) { MSG = e.message; }
      drawBox();
    },
    async setEmail(v) {
      const email = v === undefined ? val('nt-email') : v;
      try {
        const j = await api('PUT', 'email', { email, password: pass('nt-email-pw') });
        AUTH.account = j.account;
        lsSet(AUTH_KEY, AUTH);
        MSG = '';
        EMAIL_DRAFT = null;
        return drawBox(true);               // the saved email, and the password field emptied
      } catch (e) { MSG = e.message; EMAIL_DRAFT = v === undefined ? email : null; } // what they typed stays for the retry
      drawBox();
    },
    async setPassword() {
      try {
        const j = await api('PUT', 'password', { old: pass('nt-old'), new: pass('nt-new') }, { keep401: true });
        storeSession(j);
        PANEL = null;
        MSG = () => tt('account.passwordChanged');
      } catch (e) { MSG = e.message; }
      drawBox();
    },
    panel(p) { PANEL = p; MSG = ''; EMAIL_DRAFT = null; drawBox(); },
    toggle: toggleAccount,
    newShare,
    stopShare,
    async copyShare() { await copy(shortLink(acct().share)); drawBox(); },
    signOut,
    async deleteAccount(credential) {
      try {
        await api('DELETE', 'account', credential ? { credential } : { password: pass('nt-delete-pw') });
        tokenGone();
        closeBox();
      } catch (e) { MSG = e.message; drawBox(); }
    },
    async optIn() {
      const name = val('nt-board-name');
      if (!name) return;
      try {
        const j = await api('PUT', 'optin', { on: true, name });
        AUTH.account.board = j.board;
        lsSet(AUTH_KEY, AUTH);
        BOARD_MSG = '';
        if (syncOn()) await run(push);      // the numbers on the boards are the latest
        BOARDS.at = 0;
      } catch (e) { BOARD_MSG = e.message; }
      render();
    },
    async optOut() {
      try {
        const j = await api('PUT', 'optin', { on: false });
        AUTH.account.board = j.board;
        lsSet(AUTH_KEY, AUTH);
        BOARDS.at = 0;
      } catch (e) { BOARD_MSG = e.message; }
      render();
    },
    board(k) { BOARDS.key = k; BOARDS.at = 0; render(); },
    compare(show) { setCompare(show); },
  };

  /* THE PERSON ICON beside the theme button in the title box (Anita, 2026-10-19: the
     account was hard to find under Trips). Hidden on someone else's map and when the server
     has no sign-in. */
  const ICON = '<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">'
    + '<circle cx="8" cy="5.2" r="2.9" fill="none" stroke="currentColor" stroke-width="1.4" />'
    + '<path d="M2.4 14.2c.6-3 2.9-4.6 5.6-4.6s5 1.6 5.6 4.6" fill="none" stroke="currentColor" '
    + 'stroke-width="1.4" stroke-linecap="round" /></svg>';
  function drawIcon() {
    let b = document.getElementById('acctbtn');
    const show = !viewOnly() && (signedIn() || !!(CFG && CFG.signIn));
    if (!show) { if (b) b.remove(); return; }
    if (!b) {
      b = document.createElement('button');
      b.id = 'acctbtn';
      b.innerHTML = ICON;
      b.onclick = toggleAccount;
      document.getElementById('title-icons').prepend(b);
    }
    b.title = signedIn() ? tt('account.titleAccount') : tt('account.titleSignIn');
  }
  /* THE TROPHY beside it opens the leaderboards, which used to be a tab and made the tab row
     too wide. Shown when that tab would have been (the tracker, with a sign-in server); lit
     while the leaderboards are open. render() calls it. */
  const TROPHY = '<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true" fill="none" '
    + 'stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">'
    + '<path d="M4.5 2.5h7v3.5a3.5 3.5 0 01-7 0zM4.5 3.8H2.5c0 2 .8 3.2 2.3 3.4M11.5 3.8h2c0 2-.8 '
    + '3.2-2.3 3.4M8 9.5v2.5M5.5 13.5h5" /></svg>';
  window.drawBoardBtn = function () {
    let b = document.getElementById('boardbtn');
    if (!(MODE === 'ridden' && !!CFG && !!CFG.signIn)) { if (b) b.remove(); return; }
    if (!b) {
      b = document.createElement('button');
      b.id = 'boardbtn';
      b.innerHTML = TROPHY;
      b.onclick = () => { goHome(); setHomeTab('board'); openPanel(true); };
      const acct = document.getElementById('acctbtn');
      if (acct) acct.after(b);
      else document.getElementById('title-icons').prepend(b);
    }
    b.title = tt('account.leaderboards');
    b.classList.toggle('on', VIEW.kind === 'home' && HOME_TAB === 'board');
  };
  // Under the trips: only a save that went wrong.
  window.accountFooter = () => (viewOnly() || !statusShown() || STATUS === 'saving' ? ''
    : `<p class="muted" style="margin-top:10px">${esc(statusText())}</p>`);

  // A click anywhere outside the box closes it, as the About panel's does.
  document.addEventListener('pointerdown', e => {
    const b = document.getElementById('acctbox'), icon = document.getElementById('acctbtn');
    if (!BOX || !b || ASK || b.contains(e.target) || (icon && icon.contains(e.target))) return;
    // The panel's own Share link button opens the share box: leave that click to it.
    if (e.target.closest && e.target.closest('[onclick^="shareLink"], [onclick^="NT.open"]')) return;
    closeBox();
  }, true);

  // Signed in, Share link makes the short link; signed out it is the long one, as before.
  const longShare = window.shareLink;
  window.shareLink = function () {
    if (!syncOn()) return longShare();
    BOX = 'share';
    MSG = '';
    if (!acct().share) return newShare();
    copy(shortLink(acct().share)).then(drawBox);
    drawBox();
  };

  function refreshUi() {
    drawIcon();
    drawBoardBtn();
    if (VIEW.kind === 'home') render();
    if (BOX) drawBox();
  }

  // ------------------------------------------------------------------ leaderboards

  const BOARDS = { key: 'total_km', list: null, data: null, at: 0, loading: false };
  let BOARD_MSG = '';
  async function fetchBoards() {
    if (BOARDS.loading) return;
    BOARDS.loading = true;
    try {
      const [list, data] = await Promise.all([api('GET', 'boards', undefined, { auth: false }),
                                              api('GET', `board?board=${encodeURIComponent(BOARDS.key)}`)]);
      BOARDS.list = list.boards || {};
      BOARDS.data = data;
      BOARD_MSG = '';
    } catch (e) {
      BOARD_MSG = e.message;
    }
    BOARDS.at = Date.now();
    BOARDS.loading = false;
    if (VIEW.kind === 'home' && HOME_TAB === 'board') render();
  }
  // The % as the Countries tab writes it (pctLabel's "21.5%", left as a figure).
  const boardValue = (key, v) => (key.startsWith('country_pct_')
    ? `${v < 0.1 ? '<0.1' : v >= 100 ? '100' : (+v).toFixed(1)}%`
    : th('common.km', { km: Math.round(v).toLocaleString() }));

  function boardHtml() {
    if (Date.now() - BOARDS.at > 60000 && !BOARDS.loading) setTimeout(fetchBoards, 0);
    const key = BOARDS.key;
    const ccs = Object.keys(BOARDS.list || {}).filter(k => k.startsWith('country_pct_'))
      .map(k => k.slice(12)).sort((a, b) => regionName(a).localeCompare(regionName(b)));
    let h = `<select class="fld board" onchange="NT.board(this.value)">`
      + `<option value="total_km"${key === 'total_km' ? ' selected' : ''}>${th('account.boardTotalKm')}</option>`
      + (ccs.length ? `<optgroup label="${th('account.boardByCountry')}">` + ccs.map(cc =>
        `<option value="country_pct_${esc(cc)}"${key === `country_pct_${cc}` ? ' selected' : ''}>${esc(regionName(cc))}</option>`
      ).join('') + `</optgroup>` : '')
      + `</select>`;
    const d = BOARDS.data;
    if (!d || d.board !== key) {
      h += `<p class="muted">${BOARD_MSG ? esc(BOARD_MSG) : th('common.loading')}</p>`;
    } else {
      if (!d.rows || !d.rows.length) h += `<p class="muted">${th('account.boardEmpty')}</p>`;
      const me = d.me;
      const row = (r, mine) => `<div class="brow${mine ? ' me' : ''}"><span class="rk">${r.rank}</span>`
        + `<span class="nm">${r.p ? `<a href="${esc(location.pathname)}?p=${esc(r.p)}" title="${th('account.boardOpenMap')}">${esc(r.name)}</a>` : esc(r.name)}</span>`
        + `<span class="v">${boardValue(key, r.value)}</span></div>`;
      const meIn = me && d.rows.some(r => r.rank === me.rank && r.name === me.name);
      for (const r of d.rows || []) h += row(r, meIn && r.rank === me.rank && r.name === me.name);
      if (me && !meIn) h += `<div class="brow gap"></div>` + row(me, true);
    }
    if (!viewOnly()) {
      const b = acct().board || {};
      h += `<div class="optin">`;
      if (!signedIn()) {
        h += `<div class="btnrow"><button class="act" onclick="NT.open()">${th('account.boardSignIn')}</button></div>`;
      } else if (b.on) {
        h += `<div class="btnrow"><button class="act" onclick="NT.optOut()">${th('account.boardLeave')}</button></div>`;
      } else if (RIDES.length) {               // nothing to list before a first ride
        h += `<div class="row"><input class="fld" id="nt-board-name" maxlength="24" placeholder="${th('account.boardName')}" `
          + `value="${esc(b.name || '')}" onkeydown="if(event.key==='Enter')NT.optIn()" />`
          + `<button class="act" onclick="NT.optIn()">${th('account.boardJoin')}</button></div>`;
      }
      if (BOARD_MSG && d && d.board === key) h += `<p class="warn">${esc(BOARD_MSG)}</p>`;
      h += `</div>`;
    }
    return h;
  }

  EXTRA_TABS.push({ key: 'board', label: () => th('account.leaderboards'), html: boardHtml, icon: true,
                    shown: () => MODE === 'ridden' && !!CFG && !!CFG.signIn });

  // ------------------------------------------------------------------ compare

  let CMP = null;           // {name, theirs, mine, show: 'theirs' | 'mine' | 'both', cache}
  let CMP_GEN = 0;
  const CMP_COLOURS = { dark: { theirs: '#ff8c42', mine: '#4a9eff' },
                        light: { theirs: '#d9480f', mine: '#1f6fd1' } };
  const cmpColour = who => (CMP_COLOURS[THEME_NAME] || CMP_COLOURS.dark)[who];
  // Side by side where both rode: each set a little to one side of the track.
  const OFFSET_STOPS = [[1, 0.7], [8, 1.3], [11, 1.7], [14, 2.3], [17, 3.3]];
  const offsetOf = sign => ['interpolate', ['linear'], ['zoom'],
    ...OFFSET_STOPS.flatMap(([z, v]) => [z, ['*', ['get', 'o'], sign * v]])];
  const OFFSET_THEIRS = offsetOf(-1);
  const OFFSET_MINE = offsetOf(1);

  function cmpLayers() {
    if (!mapReady || !map.getLayer('ridden')) return false;
    if (!map.getSource('cmp-mine')) {
      map.addSource('cmp-mine', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
      OWN_SOURCES.add('cmp-mine');           // kept over a theme switch (carryOver)
    }
    const before = map.getLayer('sel-done-casing') ? 'sel-done-casing' : undefined;
    if (!map.getLayer('cmp-mine-casing')) {
      map.addLayer({ id: 'cmp-mine-casing', type: 'line', source: 'cmp-mine',
                     layout: { 'line-cap': 'round', 'line-join': 'round' },
                     paint: { 'line-color': THEME.casing, 'line-width': RIDDEN_CASING, 'line-opacity': 0.85 } }, before);
      map.addLayer({ id: 'cmp-mine', type: 'line', source: 'cmp-mine',
                     layout: { 'line-cap': 'round', 'line-join': 'round' },
                     paint: { 'line-color': ['get', 'c'], 'line-width': RIDDEN_WIDTH, 'line-opacity': 1 } }, before);
    }
    return true;
  }

  /* line-offset is to the right of a feature's drawing direction, and a section's shape is stored in
     whatever direction it came in, so two colours offset along a line swapped sides section by
     section (zoomed out, hops between the tracks). Every piece is drawn the line's own way:
     each station ranked by distance from the line's first one, a section running from the lower
     rank to the higher. The same for theirs and yours, so the colours keep their sides. */
  function nodeRanks(line) {
    if (line._cmpRank && line._cmpRank.n === line.sections.length) return line._cmpRank.r;
    const adj = new Map();
    for (const [a, b, km] of line.sections) {
      if (!adj.has(a)) adj.set(a, []);
      if (!adj.has(b)) adj.set(b, []);
      adj.get(a).push([b, km || 0]);
      adj.get(b).push([a, km || 0]);
    }
    const rank = new Map();
    const run = src => {
      const dist = new Map([[src, 0]]), done = new Set();
      for (;;) {
        let u = null, best = Infinity;
        for (const [k, d] of dist) if (!done.has(k) && d < best) { best = d; u = k; }
        if (u === null) break;
        done.add(u);
        rank.set(u, best);
        for (const [v, k] of adj.get(u)) if (!done.has(v) && best + k < (dist.has(v) ? dist.get(v) : Infinity)) dist.set(v, best + k);
      }
    };
    // Starting from the first station of the display order; pieces it does not reach from the next one.
    for (const id of [...(line.display || []), ...adj.keys()]) if (adj.has(id) && !rank.has(id)) run(id);
    line._cmpRank = { n: line.sections.length, r: rank };
    return rank;
  }
  // The points of section a-b running from a to b (the stored shape may run either way).
  function fromA(pts, a, b) {
    const sa = STATIONS[a], sb = STATIONS[b];
    if (!sa || !sb || sa.x == null || sb.x == null) return pts;
    const d = (p, s) => Math.hypot(p[0] - s.x, p[1] - s.y);
    const p0 = pts[0], p1 = pts[pts.length - 1];
    return d(p0, sa) + d(p1, sb) <= d(p0, sb) + d(p1, sa) ? pts : pts.slice().reverse();
  }

  // The ridden overlay's features for a set of rides, all in one colour (paintRidden's way).
  // line id -> section gid -> merged spans ridden, for a set of rides.
  function wantedOf(rides) {
    const wanted = new Map();
    for (const ride of rides) {
      if (!LOADED.has(rideRegion(ride))) continue;
      const line = LINE_BY_ID.get(ride.line);
      if (!line) continue;
      if (!wanted.has(line.id)) wanted.set(line.id, new Map());
      const m = wanted.get(line.id);
      for (const vg of rideGids(ride)) {
        const [gid, lo, hi] = spanOf(vg);
        if (!m.has(gid)) m.set(gid, []);
        m.get(gid).push([lo, hi]);
      }
    }
    for (const m of wanted.values()) for (const [gid, sp] of m) m.set(gid, mergeSpans(sp, 0));
    return wanted;
  }
  // The parts of two sorted, merged span lists that overlap, and the parts of the first that do not.
  function splitSpans(mine, other) {
    const both = [], only = [];
    for (const [lo, hi] of mine) {
      let at = lo;
      for (const [a, b] of other) {
        if (b <= at || a >= hi) continue;
        if (a > at) only.push([at, a]);
        both.push([Math.max(a, lo), Math.min(b, hi)]);
        at = Math.min(b, hi);
      }
      if (at < hi) only.push([at, hi]);
    }
    return { both, only };
  }

  /* The ridden overlay's features for a set of rides, all in one colour (paintRidden's way).
     `o` is 1 on the parts the other set rode too (same line and section), which get the side
     offset; the rest are centred on the track. `other` is the other set of rides in "both"
     view, null otherwise (everything centred). */
  async function riddenFeatures(rides, colour, gen, other) {
    const wanted = wantedOf(rides), theirs = other ? wantedOf(other) : null;
    // Every line's geometry asked for at once, as paintRidden does: one after another, a long
    // record waited a round trip per line.
    const ids = [...wanted.keys()];
    const got = await Promise.all(ids.map(geomFor));
    if (gen !== CMP_GEN) return null;
    const features = [];
    for (const [i, lineId] of ids.entries()) {
      const gids = wanted.get(lineId);
      const line = LINE_BY_ID.get(lineId);
      const g = got[i];
      const ranks = nodeRanks(line);
      for (const [a, b, km, gid] of line.sections) {
        if (!gids.has(gid)) continue;
        const pts = g[`${a}|${b}`];
        if (!pts || pts.length < 2) continue;
        const flip = ((ranks.get(a) || 0) > (ranks.get(b) || 0)) !== (fromA(pts, a, b) !== pts);
        const spans = gids.get(gid);
        const sp = theirs ? splitSpans(spans, (theirs.get(lineId) || new Map()).get(gid) || []) : { both: [], only: spans };
        for (const [o, list] of [[1, sp.both], [0, sp.only]]) {
          for (const [lo, hi] of list) {
            let piece = hi > lo && sliceLine(pts, lo, hi);
            if (piece && flip) piece = piece.slice().reverse();
            if (piece) features.push({ type: 'Feature', properties: { c: colour, l: lineId, o },
                                       geometry: { type: 'LineString', coordinates: piece } });
          }
        }
      }
    }
    return features;
  }

  async function paintCompare() {
    if (!cmpLayers()) return;
    const gen = ++CMP_GEN, show = CMP.show;
    const a = show !== 'mine' ? await riddenFeatures(CMP.theirs, cmpColour('theirs'), gen, show === 'both' ? CMP.mine : null) : [];
    if (!a) return;
    const b = show !== 'theirs' ? await riddenFeatures(CMP.mine, cmpColour('mine'), gen, show === 'both' ? CMP.theirs : null) : [];
    if (!b || gen !== CMP_GEN) return;
    map.getSource('ridden').setData({ type: 'FeatureCollection', features: a });
    map.getSource('cmp-mine').setData({ type: 'FeatureCollection', features: b });
    const both = show === 'both';
    for (const id of ['ridden', 'ridden-casing']) map.setPaintProperty(id, 'line-offset', both ? OFFSET_THEIRS : 0);
    for (const id of ['cmp-mine', 'cmp-mine-casing']) map.setPaintProperty(id, 'line-offset', both ? OFFSET_MINE : 0);
    cmpShown();
  }
  // The second overlay follows the first one's muting and the mode (riddenShown).
  function cmpShown() {
    if (!mapReady || !map.getLayer('cmp-mine')) return;
    const off = MODE !== 'ridden';
    map.setPaintProperty('cmp-mine', 'line-opacity', off ? 0 : MUTED_NOW ? 0.25 : 1);
    map.setPaintProperty('cmp-mine-casing', 'line-opacity', off ? 0 : MUTED_NOW ? 0.2 : 0.85);
    map.setPaintProperty('cmp-mine-casing', 'line-color', THEME.casing);
  }

  const basePaintRidden = paintRidden;
  paintRidden = function () { return CMP ? paintCompare() : basePaintRidden(); };
  const baseRiddenShown = riddenShown;
  riddenShown = function () { baseRiddenShown(); cmpShown(); };
  const baseApplyTheme = applyTheme;
  applyTheme = function () { baseApplyTheme(); if (CMP) paintCompare(); };

  // stats() for another set of rides: the same crediting, swapped in for the moment.
  function statsFor(rides) {
    const keep = RIDES;
    RIDES = rides;
    try { return stats(); } finally { RIDES = keep; }
  }
  function cmpStats() {
    const sig = `${DATA_GEN}#${GAPS_GEN}#${OWN_GEN}`;
    if (!CMP.cache || CMP.cache.sig !== sig) {
      CMP.cache = { sig, t: statsFor(CMP.theirs), m: statsFor(CMP.mine) };
    }
    return CMP.cache;
  }

  function setCompare(show) {
    CMP.show = show;
    RIDES = show === 'mine' ? CMP.mine : CMP.theirs;
    EDITING = null;
    afterChange();
  }

  function cmpHtml() {
    const { t, m } = cmpStats();
    const them = CMP.name ? esc(CMP.name) : th('account.cmpTheirs');
    const you = th('account.cmpYou');
    const sw = who => `<i class="cmpsw" style="background:${cmpColour(who)}"></i>`;
    let h = `<div class="tabs cmptoggle">`
      + [['theirs', sw('theirs') + them], ['mine', sw('mine') + you], ['both', th('account.cmpBoth')]].map(([k, l]) =>
        `<button class="${CMP.show === k ? 'on' : ''}" onclick="NT.compare('${k}')">${l}</button>`).join('')
      + `</div>`;
    const total = s => [...s.byRegion.values()].reduce((x, r) => x + (r.done > 0.001 ? r.done : 0), 0);
    h += `<div class="cmprow head"><span></span><span>${them}</span><span>${you}</span></div>`
      + `<div class="cmprow"><span>${th('account.cmpTotal')}</span><span>${th('common.km', { km: Math.round(total(t)).toLocaleString() })}</span>`
      + `<span>${th('common.km', { km: Math.round(total(m)).toLocaleString() })}</span></div>`;
    const ccs = [...new Set([...t.byRegion.keys(), ...m.byRegion.keys()])]
      .map(cc => {
        const a = t.byRegion.get(cc) || { done: 0, total: 0 }, b = m.byRegion.get(cc) || { done: 0, total: 0 };
        return { cc, a, b, top: Math.max(a.done, b.done) };
      })
      .filter(x => x.top > 0.001)
      .sort((x, y) => y.top - x.top);
    const cell = r => {
      const f = Math.min(1, r.done / Math.max(r.total, 0.001));
      return `<span title="${th('common.km', { km: r.done.toFixed(1) })}">${r.done > 0.001 ? `${pctLabel(f)}%` : ''}</span>`;
    };
    for (const { cc, a, b } of ccs) {
      h += `<div class="cmprow"><span>${flagHtml(cc)}${esc(regionName(cc))}</span>${cell(a)}${cell(b)}</div>`;
    }
    return h;
  }

  EXTRA_TABS.push({ key: 'cmp', label: () => th('account.cmpTab'), html: cmpHtml, first: true, shown: () => !!CMP });

  // Their rides and the reader's, both loaded and migrated, then the Compare tab.
  async function startCompare(theirs, mine, name) {
    await REGIONS_READY;
    const ccs = [...new Set([...theirs, ...mine].flatMap(rideRegions))].filter(cc => REGIONS[cc]);
    await Promise.all(ccs.map(cc => loadRegion(cc).catch(() => null)));
    for (const r of [...theirs, ...mine]) { migrateRide(r); delete r._gids; }
    CMP = { name, theirs, mine, show: 'both', cache: null };
    RIDES = theirs;
    HOME_TAB = 'cmp';
    afterChange();
  }
  const ownRides = () => cleanRides((lsGet(STORE_KEY) || {}).rides);

  // ------------------------------------------------------------------ opening ?p=

  let VIEWBAR = null;       // words the view-only bar of a ?p= link, again on a language switch
  const P = new URLSearchParams(location.search).get('p');
  if (P && !viewOnly()) openPublic(P);
  else if (viewOnly() && window.SHARE_READY) {
    // A long #s= link (share.js): compare with the reader's own rides, if there are any.
    window.SHARE_READY.then(ok => {
      const mine = ownRides();
      if (ok && mine.length) startCompare(RIDES, mine, null);
    });
  }

  function openPublic(id) {
    window.VIEW_ONLY = true;
    document.body.classList.add('viewonly');
    const mine = RIDES.slice();
    // Nothing the reader does here is kept: their own rides in this browser stay as they were.
    saveRides = function () { };
    saveStars = function () { };
    saveOrders = function () { };
    RIDES = [];
    STARS = [];
    let bar = document.getElementById('viewbar');
    if (!bar) {
      bar = document.createElement('div');
      bar.id = 'viewbar';
      const head = document.getElementById('panel-head');
      head.parentNode.insertBefore(bar, head.nextSibling);
    }
    // `text` a function, so the bar is worded again on a language switch (VIEWBAR, the hook below).
    const setBar = text => {
      VIEWBAR = () => {
        bar.innerHTML = `${esc(text())} · <a href="${esc(location.pathname)}">${th('share.openOwn')}</a>`;
      };
      VIEWBAR();
    };
    setBar(() => tt('share.sharedRides'));
    render();
    (async () => {
      let j;
      try {
        j = await api('GET', `public?p=${encodeURIComponent(id)}`, undefined, { auth: false });
      } catch (e) {
        setBar(e.status === 404 ? () => tt('account.shareTurnedOff') : () => e.message);
        return;
      }
      if (j.name) setBar(() => tt('account.theirRides', { name: j.name }));
      const d = j.data || {};
      // `trip` stands in for `added` (tripAdded). Every field checked as an import's are.
      const theirs = cleanRides((Array.isArray(d.rides) ? d.rides : [])
        .filter(r => r && typeof r === 'object')
        .map((r, i) => ({ ...r, id: r.id || `p${i}`, date: '', note: '', edited: undefined,
                          added: tripAdded(r.trip) })));
      STARS = cleanStars(d.stars);
      ORDERS = cleanOrders(d.orders);
      await REGIONS_READY;
      const ccs = [...new Set(theirs.flatMap(rideRegions))].filter(cc => REGIONS[cc]);
      await Promise.all(ccs.map(cc => loadRegion(cc).catch(() => null)));
      for (const r of theirs) migrateRide(r);
      RIDES = theirs;
      // The camera goes to the shared rides: the box round every ride's two ends.
      let w = 180, s = 90, e = -180, n = -90;
      for (const r of theirs) for (const sid of [r.from, r.to]) {
        const st = STATIONS[sid];
        if (!st) continue;
        w = Math.min(w, st.x); e = Math.max(e, st.x); s = Math.min(s, st.y); n = Math.max(n, st.y);
      }
      const go = () => { if (w < e) map.fitBounds([[w, s], [e, n]], { padding: 60, duration: 0, maxZoom: 12 }); };
      if (mapReady) go(); else map.once('load', go);
      if (mine.length) return startCompare(theirs, mine, j.name || null);
      HOME_TAB = 'country';
      afterChange();
    })();
  }

  // ------------------------------------------------------------------ wiring

  if (!viewOnly()) {
    saveRides = function (o) { noteChanges(!!(o && o.migrated)); markDirty(); baseSaveRides(); changed(); };
    saveStars = function () { noteStarChanges(); markDirty(); baseSaveStars(); changed(); };
    saveOrders = function () { noteStarChanges(); markDirty(); baseSaveOrders(); changed(); };
  }

  /* Another tab wrote (code review B3). index.html has already taken its rides, stars and
     orders; here the record of the last save follows: what was saved is now what is stored,
     and the sync record and the sign-in are that tab's. */
  window.addEventListener('storage', e => {
    if (viewOnly() || (e.storageArea && e.storageArea !== localStorage)) return;
    const all = e.key === null;
    if (all || e.key === STORE_KEY) SNAP = new Map(RIDES.map(r => [r.id, sigOf(r)]));
    if (all || e.key === STAR_KEY) SNAP_STARS = new Set(STARS);
    if (all || e.key === ORDERS_KEY) SNAP_ORDERS = ordSig(ORDERS);
    if (all || e.key === SYNC_KEY) SYNC = readSync();
    if (all || e.key === AUTH_KEY) {
      const was = AUTH && AUTH.token;
      AUTH = readAuth();
      if ((AUTH && AUTH.token) !== was) {
        if (!AUTH) { clearTimeout(TIMER); TIMER = null; STATUS = ''; }
        refreshUi();
      }
    }
  });

  // Back on the page: another device may have saved since.
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible' || !syncOn() || TIMER) return;
    run(async () => {
      const me = await api('GET', 'me');
      if (me.account) { AUTH.account = me.account; lsSet(AUTH_KEY, AUTH); }
      if (me.save && me.save.rev !== SYNC.rev) await pull();
      if (BOX) drawBox();
    });
  });

  const style = document.createElement('style');
  style.textContent = `
    #acctbox { position: absolute; top: 60px; right: 354px; z-index: 6; width: 330px;
      max-height: calc(100% - 80px); overflow-y: auto; background: var(--g0d);
      border: 1px solid var(--g2c); padding: 10px 12px; font-size: 12.5px; color: var(--gcc); }
    #acctbox p { margin: 0 0 8px; }
    #acctbox p.muted { font-size: 12px; }
    #acctbox .warn, .optin .warn { color: var(--warn); font-size: 12px; margin: 0 0 8px; }
    #acctbox .msg { margin: 8px 0 0; color: var(--gdd); }
    #acctbox input.fld { display: block; width: 100%; margin: 0 0 6px; font-size: 12.5px; padding: 5px 7px; }
    #acctbox .row, .optin .row { display: flex; gap: 6px; }
    #acctbox .row input.fld { margin: 0; flex: 1; }
    #acctbox .btnrow { margin: 0 0 6px; }
    #acctbox .ahead { display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 8px; color: var(--g8a); }
    #acctbox .aclose { background: none; border: none; color: var(--g8a); font-size: 16px;
      cursor: pointer; padding: 0; line-height: 1; }
    #acctbox .aclose:hover { color: var(--gff); }
    /* The icons sit in #title-icons beside the name (index.html styles them). */
    #modes button { white-space: nowrap; }
    @media (min-width: 721px) { #title { max-width: none; } }
    #acctbox .sec { border-top: 1px solid var(--g1e); margin-top: 10px; padding-top: 10px; }
    #acctbox .gsi { min-height: 32px; margin-bottom: 4px; }
    #acctbox .legal { margin: 10px 0 0; font-size: 11.5px; color: var(--g7a); }
    #acctbox .legal a { color: inherit; }
    select.fld.board { width: 100%; margin: 0 0 8px; }
    .brow { display: flex; gap: 10px; padding: 5px 0; border-bottom: 1px solid var(--g17);
      font-variant-numeric: tabular-nums; }
    .brow .rk { width: 26px; text-align: right; color: var(--g7a); flex: none; }
    .brow .nm { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
      color: var(--gdd); }
    .brow .nm a { color: inherit; }
    .brow .nm a:hover { color: var(--gff); }
    .brow .v { color: var(--g9a); flex: none; }
    .brow.me .nm { font-weight: 600; color: var(--gff); }
    .brow.gap { border-bottom: 1px dashed var(--g26); padding: 0; height: 6px; }
    .optin { margin-top: 12px; }
    .optin .row input.fld { flex: 1; min-width: 0; }
    .cmptoggle button { display: inline-flex; align-items: center; gap: 6px; }
    .cmpsw { display: inline-block; width: 10px; height: 4px; border-radius: 2px; }
    .cmprow { display: grid; grid-template-columns: minmax(0, 1fr) 76px 76px; gap: 8px; padding: 5px 0;
      border-bottom: 1px solid var(--g17); font-variant-numeric: tabular-nums; }
    .cmprow span:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--gdd); }
    .cmprow span + span { text-align: right; color: var(--gc8); }
    .cmprow.head span { color: var(--g7a); font-size: 12px; overflow: hidden; text-overflow: ellipsis;
      white-space: nowrap; }
    body.viewonly #acctbtn { display: none !important; }
    @media (max-width: 720px) { #acctbox { right: 14px; left: 14px; width: auto; } }`;
  document.head.appendChild(style);

  // ------------------------------------------------------------------ start

  /* A language switch (index.html i18nApplyAll) words again what this file drew: the icons'
     titles, the box, the bar of a ?p= link. The leaderboards and Compare tab are the panel's,
     which render() draws after the hooks. */
  I18N.hooks.push(() => {
    drawIcon();
    drawBoardBtn();
    if (BOX) drawBox();
    if (VIEWBAR) VIEWBAR();
  });
  drawIcon();
  (async () => {
    try { CFG = await api('GET', 'config', undefined, { auth: false }); } catch (e) { CFG = null; }
    // Google's script ahead of the first open, so its button is there sooner.
    if (!signedIn() && CFG && CFG.googleClientId) loadGis().catch(() => { });
    if (signedIn()) {
      try { storeSession(await api('POST', 'refresh')); }
      catch (e) { /* 401 has signed out; offline keeps the token for next time */ }
    }
    refreshUi();
    if (syncOn()) run(pull);
  })();
})();
