// Nightly skips restore, share, second pick, Tokyo, panel and account variants of load gaps.
// T-3734 stage 1: the gap while another game loads into the page (T-3687, T-3722). Normal game A is played in a
// slot; a sandbox game SB is kept in another. From A, SB is opened three ways the player can: Open a file, a
// backup's restore and Community's Open (a copy of a share, viewed in no slot).
//   1. A score send in the gap (T-3687): during each load the page's real `sendScores` is called on every change of
//      the money, the slot list or the account state. No sandbox mark may go out under A's game id (the server
//      would latch A as a sandbox for good). The account server is a stand-in (?acct=local answered by a route);
//      A's figures are on it as the page remembers them.
//   2. Save and quit in the gap (T-3722): Open a file, and a backup's restore, then Save and quit to main menu
//      pressed while the page is fetching the clock script. Hold that download until just after the press so
//      the worker does not yet exist at leave. The start menu must list the incoming game in a slot of its own.
//      T-6540: pick a second file while that quit waits. Both files must get slots and the second must open.
//   3. Try again after a load that stops (T-6180): Community's Open, and Open a file, with the world water the open
//      waits for held after the worker has read the picked game (a stand-in for her Asahikawa hang), so the failure
//      screen comes up (`?quietMs`); its Try again must go to the same pending (`p`) and open that game, never A; a
//      file's pending is gone once its slot is written, a viewed network's is kept while it is viewed.
//      Then the saves panel's empty new game in Tokyo (no slot written) must end its open too.
//   4. A save the browser cannot read (T-6420): every read of SB's record is aborted. Signed out, its
//      backup opens from the start menu and from the saves panel, and an address naming SB ends on the start menu.
//      Signed in with the game on the account, the card is the account's copy and opens in a new slot tied to it; the
//      broken record gives that tie up, is never written, and no delete but the whole card's reaches the account's game.
// The share's own sandbox mark (account.ts `gameForShare`) is not covered here.
//   node trainworld/checks/t3734-load-gap.mjs [url] [nightly]     (from the maps root; default localhost:6177; ONLY=score, leave, retry or broken)
// Prints PASS / FAIL lines and exits 1 on a FAIL. About five minutes (each part one or two): some twenty page loads.
// Part 4's signed-in card: artifacts/trainworld/t3734-broken.png.
import { join } from 'node:path';
import { GAME_NAVIGATION, ARTIFACTS, launchChrome, collectErrors, ANGLE, acrossLine } from './lib.mjs';

const BASE = process.argv[2] ?? 'http://localhost:6177/';
const ACCT = 'acct-t3734';
/** ONLY=score, leave, retry or broken runs one part */
const nightly = process.argv[3] === 'nightly';
const ONLY = nightly ? '' : process.env.ONLY ?? '';
const runs = (part) => !ONLY || ONLY === part;
const opens = (part, kinds) => runs(part) ? (nightly ? ['file'] : kinds) : [];
let failed = false;
const report = (name, ok, detail) => { failed ||= !ok; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`); };
const pause = (ms) => new Promise((r) => setTimeout(r, ms));

const { ctx, close } = await launchChrome({ prefix: 'tw-t3734-gap-', size: [1300, 900], args: ANGLE });
const errors = [];
let stall = null, water = null;
try {
  // ---- the account server, answered here: config on, a session, every score PUT recorded
  const puts = [];
  /** part 4: the games the account keeps (none, and no such server, for the other parts), and the deletes it was sent */
  const cloud = { on: false, games: new Map(), deletes: [] };
  const CORS = { 'access-control-allow-origin': '*', 'access-control-allow-headers': '*', 'access-control-allow-methods': 'GET, POST, PUT, DELETE, OPTIONS' };
  await ctx.route(/^http:\/\/127\.0\.0\.1:8083\//, async (route) => {
    const req = route.request(), path = new URL(req.url()).pathname.slice(1), method = req.method();
    const json = (body, status = 200) => route.fulfill({ status, headers: { ...CORS, 'content-type': 'application/json' }, body: JSON.stringify(body) });
    if (method === 'OPTIONS') return route.fulfill({ status: 204, headers: CORS });
    if (path === 'noritetsu/config') return json({ signIn: true, trainworld: true, ...(cloud.on ? { trainworldGames: true } : {}) });
    if (path === 'noritetsu/refresh') return json({ token: 'tok-t3734', account: { id: ACCT, logins: ['dev'], email: '', pendingEmail: '' } });
    if (path.startsWith('trainworld/score/') && method === 'PUT') { puts.push({ id: path.slice(17), body: req.postData() }); return json({ listed: true }); }
    const [, id, sub] = /^trainworld\/games(?:\/([^/]+))?(?:\/(.+))?$/.exec(path) ?? [];
    if (cloud.on && path.startsWith('trainworld/games')) {
      const g = cloud.games.get(id);
      if (!id) return json({ games: [...cloud.games.values()].map((x) => x.row), tombstones: [], used: 0, limit: 1e9, maxGames: 100 });
      if (method === 'DELETE') { cloud.deletes.push(id); cloud.games.delete(id); return route.fulfill({ status: 204, headers: CORS }); }
      if (method === 'PUT') {
        const row = { id, name: 'sent', writer: '', writerAt: 0, savedAt: Math.floor(Date.now() / 1000), saveBytes: 1, ...g?.row, rev: (g?.row.rev ?? 0) + 1 };
        cloud.games.set(id, { row, bytes: g?.bytes });
        return json({ rev: row.rev, savedAt: row.savedAt });
      }
      if (!g || (sub && sub !== 'claim')) return json({}, 404);
      if (sub === 'claim') return json({});
      return route.fulfill({ status: 200, headers: { ...CORS, 'access-control-expose-headers': 'X-Rev, X-Saved-At', 'x-rev': String(g.row.rev), 'x-saved-at': String(g.row.savedAt), 'content-type': 'application/octet-stream' }, body: g.bytes });
    }
    return json({});
  });
  // Only workerWarm's fetch blocks startup here. Holding Vite's URL module would block the buttons too.
  await ctx.route(/\/clock\.worker\.ts(\?|$)/, async (route) => {
    if (stall && route.request().resourceType() === 'fetch') { stall.n++; await stall.held; }
    await route.continue().catch(() => {});
  });
  const stallNow = () => { let go; stall = { n: 0, held: new Promise((r) => { go = r; }) }; stall.go = () => { go(); stall = null; }; };
  // ---- the world water, held while `water` is set: the clock worker asks for it before it reads the picked game
  // without waiting, and the open waits for it after (`?maskWaitMs` as long as the hold). The worker gives up on a
  // download with no answer in 45 s (patientFetch) and the open then goes on, so a hold that ended so is reported.
  await ctx.route(/\/world\.water(\?|$)/, async (route) => {
    if (water) { water.n++; await water.held; }
    await route.continue().catch(() => {});
  });
  const holdWater = () => { let go; water = { n: 0, gaveUp: false, held: new Promise((r) => { go = r; }) }; water.go = () => { go(); water = null; }; };
  ctx.on('requestfailed', (r) => { if (water && /\/world\.water(\?|$)/.test(r.url())) water.gaveUp = true; });

  // ---- part 4: the save the browser cannot read, while `broken` is its key: every read of it ends its transaction, as
  // Chrome's does when a record's file is gone. Put before the storage module, which the page and the clock worker share.
  let broken = null;
  await ctx.route(/\/src\/workers\/saveFile\.ts/, async (route) => {
    if (!broken) return route.continue().catch(() => {});
    const r = await route.fetch();
    await route.fulfill({ response: r, body: `{ const get = IDBObjectStore.prototype.get; IDBObjectStore.prototype.get = function (k) { const r = get.call(this, k); if (k === ${JSON.stringify(broken)}) this.transaction.abort(); return r; }; }\n` + await r.text() });
  });

  await ctx.addInitScript(([acct]) => {
    try {
      if (localStorage.getItem('t3734-out')) localStorage.removeItem('noritetsu.auth.v1');
      else if (!localStorage.getItem('noritetsu.auth.v1')) localStorage.setItem('noritetsu.auth.v1', JSON.stringify({ token: 'tok-t3734', account: { id: acct, logins: ['dev'], email: '', pendingEmail: '' } }));
    } catch {}
    // during a load from the slot named in 't3734-old': the real sendScores on every change it reads
    window.__gap = { calls: 0, unrankedWhileOld: 0 };
    const old = localStorage.getItem('t3734-old');
    if (!old) return;
    (async () => {
      while (!window.tw?.client || !window.tw?.moneyState) await new Promise((r) => setTimeout(r, 10));
      const acc = await import('/src/game/account.ts'), cc = await import('/src/workers/clockClient.ts');
      const fire = () => {
        const m = window.tw.moneyState.peek(), s = cc.saveSlotsState.peek();
        window.__gap.calls++;
        if (m && (m.mode === 'sandbox' || m.copy) && s.active === old && acc.accountState.peek() === 'on') window.__gap.unrankedWhileOld++;
        void acc.sendScores(true);
      };
      window.tw.moneyState.subscribe(fire); cc.saveSlotsState.subscribe(fire); acc.accountState.subscribe(fire);
    })();
  }, [ACCT]);

  const page = await ctx.newPage();
  collectErrors(page, errors);
  /** games that did not open (`openFailed`, which sends the page to the start menu), and world water given up on */
  const seen = [];
  page.on('console', (m) => { if (/a game did not open|world water/.test(m.text())) seen.push(m.text().slice(0, 160)); });
  /** the page's addresses, as it goes to them: a reload's target */
  const went = [];
  page.on('framenavigated', (f) => { if (f === page.mainFrame()) went.push(f.url()); });
  const idOf = (url) => (url ? new URL(url).searchParams.get('p') : null);
  const q = 'debug=1&paused=1&lang=en&acct=local';
  /** one of the page's own calls by name (the page's CSP refuses code sent as text) */
  const call = (what, a) => page.evaluate(async ([what, a]) => {
    const cc = await import('/src/workers/clockClient.ts'), sf = await import('/src/workers/saveFile.ts'), ss = await import('/src/game/sharedSave.ts');
    const s = cc.saveSlotsState.peek();
    if (what === 'slots') return { active: s.active, writable: s.writable, viewing: !!s.viewing, keys: s.slots.map((x) => x.key) };
    if (what === 'create') return cc.manageSaveSlot('create', undefined, a);
    if (what === 'open') return void cc.manageSaveSlot('open', a);
    if (what === 'restore') { const of = s.slots.find((x) => x.key === sf.backupSlot(a)); const ready = await cc.backupPending(a, of.name, of.origin); if (typeof ready === 'string') throw new Error(ready); return cc.switchGame({ load: 'restore' }, ready.pending); }
    if (what === 'file' || what === 'second') return cc.importGame(new File([(await sf.readStored(a)).bytes], what === 'file' ? 'gap check.save' : 'second.save'));
    if (what === 'new') return void cc.newGame({ mode: 'normal', start: a });
    if (what === 'view') return void cc.openView(await ss.copyFromShare((await sf.readStored(a)).bytes, { share: 'abcdefgh' }), 'viewed');
    throw new Error('no call ' + what);
  }, [what, a]);
  const slotsNow = () => call('slots');
  // the slot list's module kept on the page, for the waits below (a wait's test cannot await)
  const up = async () => {
    await page.waitForFunction(() => window.tw?.world?.value && window.tw?.moneyState?.value && window.twDemand?.client, undefined, { timeout: 180000 });
    await page.evaluate(async () => { window.__cc = await import('/src/workers/clockClient.ts'); });
  };
  /** Make a copy of the game in hand named `name`; its slot */
  const keep = async (name) => {
    await call('create', name);
    await page.waitForFunction((name) => { const s = window.__cc.saveSlotsState.peek(); return s.slots.some((x) => x.key === s.active && x.name === name); }, name, { timeout: 60000 });
    return (await slotsNow()).active;
  };
  const reloadedBy = async (what, a) => {
    const t = await page.evaluate(() => performance.timeOrigin);
    await call(what, a).catch(() => {}); // the page may go before it answers
    await page.waitForFunction((t) => performance.timeOrigin !== t, t, { timeout: 60000 }).catch(async () => { throw new Error(`no reload after ${what}: ` + JSON.stringify(await page.evaluate(() => ({ notice: window.tw?.notice?.value ?? null, slots: window.__cc?.saveSlotsState.peek().error, url: location.href }))) + ' ' + errors.slice(-3).join(' | ')); });
  };
  /** back in slot A, playing, with A's figures on the account as sent */
  const intoA = async (A, id) => {
    const was = await slotsNow().catch((e) => ({ e: String(e) }));
    // the slot a plain page opens is the last one opened (a viewed copy would ask before Open could leave it)
    if (was.active !== A) {
      await page.evaluate((A) => localStorage.setItem('anitabuilder-save-slot', A), A);
      await page.goto(`${BASE}?${q}&v=${Date.now()}`, GAME_NAVIGATION);
      await up();
    }
    await page.waitForFunction((A) => { const s = window.__cc.saveSlotsState.peek(); return s.active === A && s.writable; }, A, { timeout: 60000 }).catch(async (e) => { throw new Error('not back in A: ' + JSON.stringify(await slotsNow())); });
    await page.evaluate(([A, id, acct]) => {
      const all = JSON.parse(localStorage.getItem('trainworld.score-games.v1') || '{}');
      all[A] = { id, acct, sent: JSON.stringify([5000, { nyc: 5000 }]), at: Date.now() };
      localStorage.setItem('trainworld.score-games.v1', JSON.stringify(all));
      localStorage.setItem('t3734-old', A);
    }, [A, id, ACCT]);
  };

  // ---- set-up: SB (a sandbox with a line) and A (a normal game), each in a slot
  await page.goto(`${BASE}?new=1&city=nyc&mode=sandbox&${q}&v=${Date.now()}`, GAME_NAVIGATION);
  await up();
  if (await acrossLine(page, [-73.985, 40.758], 2) === null) throw new Error('set-up: no line in SB');
  const SB = await keep('SB');
  await page.goto(`${BASE}?new=1&city=nyc&${q}&v=${Date.now()}`, GAME_NAVIGATION);
  await up();
  const A = await keep('A');
  // a backup of SB to restore (written as autosave writes one)
  const SBB = await page.evaluate(async (k) => { const sf = await import('/src/workers/saveFile.ts'); const r = await sf.readStored(k); await sf.writeBackup(k, { ...r, at: r.at - 60000 }); return (await sf.listBackups(k))[0]?.key; }, SB);
  if (!SBB) throw new Error('set-up: no backup of SB');

  const arg = { file: SB, restore: SBB, view: SB };

  // ---- 1. score sends in the gap
  for (const kind of opens('score', ['file', 'restore', 'view'])) {
    const id = `game${kind}t3734`;
    await intoA(A, id);
    puts.length = 0;
    await reloadedBy(kind, arg[kind]);
    await up();
    await page.waitForFunction((A) => { const s = window.__cc.saveSlotsState.peek(); return s.active !== A || !!s.viewing; }, A, { timeout: 60000 }).catch(() => {});
    await pause(1500);
    const gap = await page.evaluate(() => window.__gap);
    const marked = puts.filter((p) => p.id === id && /"mode":"sandbox"|"copy":true/.test(p.body ?? ''));
    const entry = await page.evaluate(([A]) => JSON.parse(localStorage.getItem('trainworld.score-games.v1') || '{}')[A], [A]);
    report(`${kind}: no sandbox mark sent for the game left`, marked.length === 0 && !entry?.sandbox,
      `(PUTs ${JSON.stringify(puts.map((p) => [p.id, (p.body ?? '').slice(0, 40)]))}; sends tried ${gap.calls}, with the incoming unranked money and A still listed ${gap.unrankedWhileOld}; A's entry ${JSON.stringify(entry)}; now ${JSON.stringify(await slotsNow())})`);
  }
  await page.evaluate(() => localStorage.removeItem('t3734-old'));

  // ---- 2. Save and quit to main menu while the incoming game opens
  for (const kind of opens('leave', ['file', 'restore', 'switch'])) {
    await intoA(A, 'unused');
    await page.evaluate(() => localStorage.removeItem('t3734-old'));
    const before = (await slotsNow()).keys;
    stallNow();
    const first = kind === 'switch' ? 'file' : kind;
    await reloadedBy(first, arg[first]);
    let pressed = false;
    for (let i = 0; i < 40 && !pressed; i++) {
      try {
        await page.locator('button.tab.save').first().click({ timeout: 1500 });
        await page.locator('.save-main-menu').click({ timeout: 1500 });
        pressed = true;
      } catch { await pause(250); }
    }
    await pause(500);
    const stalled = stall?.n ?? 0;
    if (kind === 'switch') {
      const t = await page.evaluate(() => performance.timeOrigin);
      await call('second', SB);
      stall?.go();
      await page.waitForFunction((t) => performance.timeOrigin !== t, t, { timeout: 90000 });
      await up();
      await page.waitForFunction(() => {
        const s = window.__cc.saveSlotsState.peek();
        return s.game && s.slots.some((x) => x.key === s.active);
      }, undefined, { timeout: 60000 });
      const added = await page.evaluate((before) => {
        const s = window.__cc.saveSlotsState.peek();
        return s.slots.filter((x) => !before.includes(x.key)).map((x) => ({ name: x.name, active: x.key === s.active }));
      }, before);
      report('a switch during Save and quit keeps the first file and opens the second', pressed && stalled > 0 && added.length === 2 &&
        added.some((x) => x.name === 'gap check' && !x.active) && added.some((x) => x.name === 'second' && x.active),
        `(pressed ${pressed}; clock script loads held ${stalled}; new ${JSON.stringify(added)})`);
      continue;
    }
    stall?.go();
    const menu = await page.locator('.start-menu').waitFor({ timeout: 90000 }).then(() => true, () => false);
    const now = await page.evaluate(async () => (await (await import('/src/workers/saveFile.ts')).listSlots()).map((s) => ({ key: s.key, name: s.name })));
    const added = now.filter((s) => !before.includes(s.key));
    report(`${kind}: Save and quit while it opens keeps the incoming game`, pressed && stalled > 0 && menu && added.length === 1 && now.length === before.length + 1,
      `(pressed ${pressed}; clock script loads held ${stalled}; menu up ${menu}; slots ${before.length} -> ${now.length}, new ${JSON.stringify(added)})`);
  }

  // ---- 3. Try again on the failure screen of a load that stops after the picked game is read
  for (const kind of opens('retry', ['view', 'file'])) {
    await page.evaluate((A) => { localStorage.removeItem('t3734-old'); localStorage.setItem('anitabuilder-save-slot', A); }, A);
    // the switch keeps the address's other switches, so the incoming open fails quietly in 10 s
    const errorsFrom = errors.length;
    await page.goto(`${BASE}?${q}&quietMs=10000&maskWaitMs=600000&v=${Date.now()}`, GAME_NAVIGATION);
    await up();
    await page.waitForFunction((A) => window.__cc.saveSlotsState.peek().active === A, A, { timeout: 60000 });
    const before = (await slotsNow()).keys;
    holdWater();
    await reloadedBy(kind, arg[kind]);
    const opened = went.findLast((u) => /[?&]p=/.test(u));
    const tryAgain = page.locator('.loading-screen .loading-actions button').first();
    const shown = await tryAgain.waitFor({ timeout: 90000 }).then(() => true, () => false);
    const held = water?.n ?? 0;
    const t = await page.evaluate(() => performance.timeOrigin);
    const wentFrom = went.length;
    if (shown) await tryAgain.click();
    // held through Try again's wait for the save, as a load that hangs would be
    const reloaded = await page.waitForFunction((t) => performance.timeOrigin !== t, t, { timeout: 60000 }).then(() => true, () => false);
    const gaveUp = water?.gaveUp ?? null;
    water?.go();
    // where Try again went: the first address after the click (the new page then clears its game switches)
    const target = went[wentFrom] ?? null;
    let now = null, pendingLeft = null;
    // (the start menu, where a retry of an address stripped of its game lands, never comes up)
    if (reloaded && await up().then(() => true, async () => { now = { url: page.url(), menu: await page.locator('.start-menu').count() > 0 }; return false; })) {
      await page.waitForFunction(() => { const s = window.__cc.saveSlotsState.peek(); return s.game > 0 && (!!s.viewing || s.slots.some((x) => x.key === s.active)); }, undefined, { timeout: 60000 }).catch(() => {});
      now = await page.evaluate(() => { const s = window.__cc.saveSlotsState.peek(); return { active: s.active, viewing: s.viewing?.name ?? null, name: s.slots.find((x) => x.key === s.active)?.name ?? null, keys: s.slots.map((x) => x.key) }; });
      // a viewed network keeps its pending while it is in hand; a file's goes once its slot is written
      pendingLeft = await page.evaluate(async ([id, kept]) => {
        const sf = await import('/src/workers/saveFile.ts');
        for (let i = 0; i < 20; i++) { if (!!await sf.readPending(id) === kept) break; await new Promise((r) => setTimeout(r, 250)); }
        return !!await sf.readPending(id);
      }, [idOf(opened), kind === 'view']);
    }
    // the stopped load's own failure, which this part brings about (a quiet page start under `?quietMs` is reported
    // the same way, and a retry that did not open fails below)
    errors.splice(errorsFrom, Infinity, ...errors.slice(errorsFrom).filter((e) => !/did not answer after \d+ seconds/.test(e)));
    const added = (now?.keys ?? []).filter((k) => !before.includes(k));
    const right = kind === 'view' ? now?.viewing === 'viewed' && added.length === 0 : now?.name === 'gap check' && added.length === 1;
    report(`${kind}: Try again after a stopped load opens the same game`, shown && held > 0 && gaveUp === false && reloaded && idOf(target) === idOf(opened) && right && now.active !== A && pendingLeft === (kind === 'view'),
      `(failure screen ${shown}; world water asks held ${held}, given up by the worker ${gaveUp}; Try again to ${target?.replace(/^[^?]*/, '')}; reloaded ${reloaded}; now ${JSON.stringify(now && { ...now, keys: undefined })}, isA ${now?.active === A}, new slots ${added.length}; pending left ${pendingLeft}; seen ${JSON.stringify(seen.splice(0))})`);
  }
  // the saves panel's empty new game on another clock than New York's: an open that writes no slot is answered too
  if (!nightly && runs('retry')) {
    const errorsFrom = errors.length, wentFrom = went.length;
    await reloadedBy('new', 'tyo');
    await up();
    const id = idOf(went.slice(wentFrom).find((u) => /[?&]next=new/.test(u)));
    const after = await page.evaluate(async (id) => {
      const sf = await import('/src/workers/saveFile.ts'), cc = await import('/src/workers/clockClient.ts');
      let left = true;
      for (let i = 0; i < 40 && left; i++) { left = !!await sf.readPending(id); if (left) await new Promise((r) => setTimeout(r, 250)); }
      return { left, retry: cc.reloadTarget(), at: cc.saveSlotsState.peek().at };
    }, id);
    errors.splice(errorsFrom, Infinity, ...errors.slice(errorsFrom).filter((e) => !/did not answer after \d+ seconds/.test(e)));
    report('new: an empty new game in Tokyo ends its open', !!id && !after.left && !/[?&]next=new/.test(after.retry) && after.at === 0,
      `(pending ${id} left ${after.left}; Try again would open ${after.retry.replace(/^[^?]*/, '')}; slot written at ${after.at})`);
  }

  // ---- 4. a save the browser cannot read never blocks its copies
  if (runs('broken')) {
    const errorsFrom = errors.length;
    const G = 'gamet6420acct';
    /** the start menu (no `paused`, which opens the last game) */
    const menu = async () => {
      await page.goto(`${BASE}?debug=1&lang=en&acct=local&v=${Date.now()}`, GAME_NAVIGATION);
      await page.locator('.start-menu .start-saves').waitFor({ timeout: 60000 });
    };
    /** what opening came to: the game with SB's line, the failure screen, or the start menu's line */
    const outcome = async () => {
      const how = await page.waitForFunction(() => {
        if (document.querySelector('.loading-screen .loading-actions button')) return 'failure screen';
        const no = document.querySelector('.start-menu .start-refused');
        if (no) return 'start menu: ' + no.textContent.trim();
        return window.tw?.world?.value?.save.lines.length > 0 && 'open';
      }, undefined, { timeout: 180000 }).then((h) => h.jsonValue(), () => 'nothing after 3 minutes');
      if (how !== 'open') return { how };
      await up();
      await page.waitForFunction(() => { const s = window.__cc.saveSlotsState.peek(); return s.slots.some((x) => x.key === s.active); }, undefined, { timeout: 60000 }).catch(() => {});
      return page.evaluate(() => { const s = window.__cc.saveSlotsState.peek(), x = s.slots.find((y) => y.key === s.active); return { how: 'open', active: s.active, writable: s.writable, name: x?.name, game: x?.cloud?.id, origin: x?.origin }; });
    };
    /** SB's record and tie, and the slots here */
    const stored = () => page.evaluate(async ([SB, G]) => {
      const sf = await import('/src/workers/saveFile.ts');
      const r = await sf.readStored(SB).catch(() => null), keys = (await sf.listSlots()).map((s) => s.key);
      const hash = r && [...new Uint8Array(await crypto.subtle.digest('SHA-256', r.bytes))].join();
      return { record: r && JSON.stringify({ ...r, bytes: hash }), tie: await sf.readSync(SB), tied: (await Promise.all(keys.map(async (k) => [k, (await sf.readSync(k))?.id]))).filter(([, id]) => id === G).map(([k]) => k), keys };
    }, [SB, G]);

    // the account's game: SB, changed once more after the browser's backup; the other parts' slots go
    await menu();
    const made = await page.evaluate(async ([SB, A, G, acct]) => {
      const sf = await import('/src/workers/saveFile.ts');
      for (const s of await sf.listSlots()) if (s.key !== SB && s.key !== A) await sf.deleteSlot(s.key);
      const r = await sf.readStored(SB), edit = Date.now(), { bytes, thumb, panels, name, ...facts } = r;
      await sf.writeSync(SB, { id: G, acct, rev: 3, syncedAt: r.at, edit });
      await sf.writeSync(A, { id: 'gamet6420a', rev: 0, syncedAt: 0, local: true });
      return { bytes: [...bytes], facts: { ...facts, at: edit, edit, level: sf.SAVE_LEVEL }, origin: r.origin };
    }, [SB, A, G, ACCT]);
    cloud.games.set(G, { row: { id: G, name: 'SB', rev: 3, writer: 'elsewhere', writerAt: 0, savedAt: Math.floor(made.facts.at / 1000), facts: made.facts, saveBytes: made.bytes.length }, bytes: Buffer.from(made.bytes) });
    const was = await stored();

    // signed out
    await page.evaluate(() => localStorage.setItem('t3734-out', '1'));
    broken = SB;
    const isNew = (o) => o.how === 'open' && !was.keys.includes(o.active) && o.writable;
    await menu();
    await page.locator(`.start-saves li:has([data-slot="${SB}"]) [data-kind="backup"] .save-version-open`).first().click({ timeout: 30000 });
    const fromMenu = await outcome();
    report('broken, signed out: its backup opens from the start menu', isNew(fromMenu), JSON.stringify(fromMenu));
    if (!nightly) {
      await page.evaluate((A) => localStorage.setItem('anitabuilder-save-slot', A), A);
      await page.goto(`${BASE}?${q}&v=${Date.now()}`, GAME_NAVIGATION);
      await up();
      await page.locator('button.tab.save').first().click();
      const t0 = await page.evaluate(() => performance.timeOrigin);
      await page.locator(`.save-slots li[data-slot="${SB}"] [data-kind="backup"] .save-version-open`).first().click({ timeout: 30000 });
      await page.waitForFunction((t) => performance.timeOrigin !== t, t0, { timeout: 60000 });
      const fromPanel = await outcome();
      report('broken, signed out: its backup opens from the saves panel', isNew(fromPanel), JSON.stringify(fromPanel));
      await page.goto(`${BASE}?${q}&slot=${SB}&v=${Date.now()}`, GAME_NAVIGATION);
      const named = await outcome();
      report('broken: an address naming it ends on the start menu', named.how === 'start menu: Saved game could not be opened.', JSON.stringify(named));

      // signed in, the copies opened above gone again
      await page.evaluate(async (keep) => {
        const sf = await import('/src/workers/saveFile.ts');
        for (const s of await sf.listSlots()) if (!keep.includes(s.key)) await sf.deleteSlot(s.key);
        localStorage.removeItem('t3734-out');
      }, was.keys);
      cloud.on = true;
      await menu();
      const card = page.locator(`.start-saves li[data-origin="${made.origin}"]`), top = card.locator(`.start-save[data-slot="account:${G}"]`);
      const listed = await top.waitFor({ timeout: 30000 }).then(() => true, () => false);
      const line = card.locator('.save-versions-line');
      if (listed && await line.getAttribute('aria-expanded') !== 'true') await line.click();
      const row = card.locator(`[data-version="${SB}"]`);
      const rowText = await row.textContent({ timeout: 5000 }).catch(() => null), rowButtons = await row.locator('button').count();
      await page.screenshot({ path: join(ARTIFACTS, 't3734-broken.png') });
      const tie = (await stored()).tie;
      report('broken, signed in: the card is the account\'s copy', listed && rowText === 'This save is damaged.' && rowButtons === 0 && tie?.id !== G && tie?.acct === ACCT && tie?.origin === made.origin,
        JSON.stringify({ listed, rowText, rowButtons, tie, cards: await page.locator('.start-saves > li').count() }));
      await top.click();
      const copy = await outcome();
      report('broken, signed in: the account\'s copy opens in a new slot tied to it', isNew(copy) && copy.game === G && copy.name === 'SB', JSON.stringify(copy));
      await menu();
      await card.locator(`.start-save[data-slot="${copy.active}"]`).waitFor({ timeout: 30000 });
      if (await line.getAttribute('aria-expanded') !== 'true') await line.click();
      await card.locator('[data-kind="backup"] .save-version-open').first().click();
      const second = await outcome();
      report('broken, signed in: its backup opens as a version of the game', isNew(second) && second.active !== copy.active && second.game !== G && second.name === 'SB' && second.origin === made.origin, JSON.stringify(second));

      // deleting that version, then the record readable again, then the whole card
      await menu();
      await card.locator(`.start-save[data-slot="${copy.active}"]`).waitFor({ timeout: 30000 });
      if (await line.getAttribute('aria-expanded') !== 'true') await line.click();
      const extra = card.locator(`[data-version="${second.active}"]`);
      await extra.locator('.save-delete').click();
      await extra.locator('.callout .danger').click();
      await extra.waitFor({ state: 'detached', timeout: 30000 });
      await pause(1500);
      const after = await stored();
      report('broken, signed in: deleting another version leaves the account\'s game', !cloud.deletes.includes(G) && cloud.games.has(G) && after.tied.join() === copy.active && !after.keys.includes(second.active), JSON.stringify({ deletes: cloud.deletes, ...after, record: undefined }));
      broken = null;
      await menu();
      const readable = await stored();
      report('broken: the record was never written', !!was.record && readable.record === was.record, `(${was.record?.length} characters, same ${readable.record === was.record})`);
      broken = SB;
      await menu();
      await card.locator(`.start-save[data-slot="${copy.active}"]`).waitFor({ timeout: 30000 });
      await card.locator('.start-delete').click();
      await card.locator('.start-delete-yes').click();
      await card.waitFor({ state: 'detached', timeout: 30000 });
      await pause(1500);
      const gone = await stored();
      report('broken, signed in: deleting the card deletes every version', cloud.deletes.includes(G) && gone.keys.join() === A, JSON.stringify({ deletes: cloud.deletes, keys: gone.keys, A }));
    }
    // this part's own unreadable record
    errors.splice(errorsFrom, Infinity, ...errors.slice(errorsFrom).filter((e) => !/T-2703: slot .* could not be read after/.test(e)));
  }

  const real = errors.filter((e) => !/WebGL|GPU|127\.0\.0\.1:8083/i.test(e));
  report('no page errors', real.length === 0, real.slice(0, 3).join(' | '));
} finally {
  stall?.go?.();
  water?.go?.();
  await close();
}
process.exit(failed ? 1 : 0);
