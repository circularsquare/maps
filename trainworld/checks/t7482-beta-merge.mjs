// T-7482: the released beta's saves (database "anitabuilder-beta") move once into the main game's list. Each case seeds
// both databases, breaks the move in the page by routing saveFile.ts, then loads the start menu whole: cut off between the
// main commit and the beta's delete (each game once, same bytes, backups and account; two copies with the mark taken out),
// the same with a newer beta save after it (a second version on the card), cut off before the commit, storage full for one
// game, a game open in a beta tab, and a slot the browser cannot read (its backup comes in, the beta's records stay). Signed
// in to an account answered here, a game deleted in the beta while offline is deleted there and never listed.
//   node trainworld/checks/t7482-beta-merge.mjs [url] [save]     (from the maps root; default localhost:6189)
// With a .save file made in the beta, it is also seeded as a beta game, and opened from the menu.
// Prints PASS or FAIL lines and exits 1 on a failure. About two minutes.
import { readFile } from 'node:fs/promises';
import { GAME_NAVIGATION, launchChrome, collectErrors, dismissLoadDialogs, ANGLE, NOISE } from './lib.mjs';

const BASE = process.argv[2] ?? 'http://localhost:6189/', REAL = process.argv[3];
const MAIN = 'anitabuilder', BETA = 'anitabuilder-beta';
const T = Date.now() - 86400_000;

let failed = false;
const report = (name, ok, detail = '') => { failed ||= !ok; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`); };

const { ctx, close } = await launchChrome({ prefix: 'tw-t7482-', size: [1300, 900], args: ANGLE });
const errors = [];

/** Broken in the page only; each leaves storage as the failure it stands for would. */
const FAULTS = {
  cutAfter: `const tx = IDBDatabase.prototype.transaction;
    IDBDatabase.prototype.transaction = function (s, mode) { if (this.name === '${BETA}' && mode === 'readwrite') throw new Error('t7482'); return tx.call(this, s, mode); };`,
  noMark: `const get = IDBObjectStore.prototype.get;
    IDBObjectStore.prototype.get = function (key) { return get.call(this, String(key).startsWith('from-beta:') ? 'none' : key); };`,
  cutBefore: `const put = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (v, key) { const r = put.call(this, v, key); if (String(key).startsWith('from-beta:')) this.transaction.abort(); return r; };`,
  full: `const put = IDBObjectStore.prototype.put;
    IDBObjectStore.prototype.put = function (v, key) { if (v?.name === 'Beta two') throw new DOMException('t7482', 'QuotaExceededError'); return put.call(this, v, key); };`,
  slow: `const ask = navigator.locks.request.bind(navigator.locks);
    navigator.locks.request = async (name, ...rest) => { if (name === '${MAIN}-merge') await new Promise((r) => setTimeout(r, 4000)); return ask(name, ...rest); };`,
  unreadable: `const get = IDBObjectStore.prototype.get;
    IDBObjectStore.prototype.get = function (key) { if (key === 'slot-b' && this.transaction.db.name === '${BETA}') throw new DOMException('t7482', 'NotFoundError'); return get.call(this, key); };`,
};

/** The account's games, by id, and the deletions it was sent. */
const account = { games: new Map(), deletes: [] };
let query = '';

try {
  const CORS = { 'access-control-allow-origin': '*', 'access-control-allow-headers': '*', 'access-control-allow-methods': 'GET, POST, PUT, DELETE, OPTIONS' };
  await ctx.route(/^http:\/\/127\.0\.0\.1:8083\//, (route) => {
    const path = new URL(route.request().url()).pathname.slice(1), method = route.request().method();
    const json = (body) => route.fulfill({ status: 200, headers: { ...CORS, 'content-type': 'application/json' }, body: JSON.stringify(body) });
    if (method === 'OPTIONS') return route.fulfill({ status: 204, headers: CORS });
    if (path === 'noritetsu/config') return json({ signIn: true, trainworld: true, trainworldGames: true });
    if (path === 'noritetsu/refresh') return json({ token: 'tok', account: { id: 'a', logins: ['dev'], email: '', pendingEmail: '' } });
    if (path === 'trainworld/games') return json({ games: [...account.games.values()], tombstones: [], used: 0, limit: 1e9, maxGames: 100 });
    if (method === 'DELETE') { const id = path.split('/')[2]; account.deletes.push(id); account.games.delete(id); return route.fulfill({ status: 204, headers: CORS }); }
    return json({});
  });
  // a page of the site without the app, for the databases
  const desk = await ctx.newPage();
  await ctx.route('**/t7482-desk', (r) => r.fulfill({ contentType: 'text/html', body: '<p>desk' }));
  await desk.goto(BASE + 't7482-desk', GAME_NAVIGATION);
  const write = (db, records) => desk.evaluate(async ([db, records]) => {
    const d = await new Promise((ok, no) => { const r = indexedDB.open(db, 1); r.onupgradeneeded = () => r.result.createObjectStore('saves'); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
    const tx = d.transaction('saves', 'readwrite'), s = tx.objectStore('saves');
    for (const [k, v] of Object.entries(records)) s.put(v.bytes ? { ...v, bytes: Uint8Array.from(v.bytes) } : v, k);
    await new Promise((ok, no) => { tx.oncomplete = ok; tx.onabort = () => no(tx.error); });
    d.close();
  }, [db, records]);
  /** every record of `db`, a save's bytes as a joined string */
  const read = (db) => desk.evaluate(async (db) => {
    const d = await new Promise((ok, no) => { const r = indexedDB.open(db, 1); r.onupgradeneeded = () => r.result.createObjectStore('saves'); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
    const s = d.transaction('saves').objectStore('saves'), all = (r) => new Promise((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
    const [keys, values] = await Promise.all([all(s.getAllKeys()), all(s.getAll())]);
    d.close();
    return Object.fromEntries(keys.map((k, i) => [k, values[i].bytes ? { ...values[i], bytes: values[i].bytes.length > 99 ? values[i].bytes.length : values[i].bytes.join() } : values[i]]));
  }, db);
  const drop = (db) => desk.evaluate((db) => new Promise((ok, no) => { const r = indexedDB.deleteDatabase(db); r.onsuccess = ok; r.onerror = r.onblocked = () => no(new Error('delete ' + db)); }), db);
  const slots = (records) => Object.entries(records).filter(([k]) => k === 'autosave' || k.startsWith('slot-'));
  const named = (records, name) => slots(records).filter(([, v]) => v.name === name);

  const seed = async () => {
    await drop(MAIN); await drop(BETA);
    await write(MAIN, { autosave: { bytes: [1, 1], at: T, day: 3, name: 'Main one' } });
    await write(BETA, {
      autosave: { bytes: [2, 1], at: T + 1000, edit: T + 1000, day: 4, name: 'Beta one' },
      'sync:autosave': { id: 'g1', acct: 'a', rev: 7, syncedAt: T + 1000, error: 'old note' },
      'backup:autosave:t0': { bytes: [2, 0], at: T - 5000, edit: T - 5000, day: 2, name: 'Beta one' },
      'demand:autosave:x': { bytes: [9], at: T, day: 0 },
      'slot-b': { bytes: [3, 1], at: T + 2000, edit: T + 2000, day: 5, name: 'Beta two' },
      'backup:slot-b:t0': { bytes: [3, 0], at: T - 6000, edit: T - 6000, day: 4, name: 'Beta two' },
      'cloud-deletes': [{ id: 'gone', acct: 'a' }],
    });
  };
  /** The start menu loaded with `faults`, once the list is in: its cards and the lines about beta games. */
  const visit = async (...faults) => {
    const page = await ctx.newPage();
    collectErrors(page, errors, faults.length ? new RegExp(NOISE.source + '|T-7482: .*(did not fit|owed deletions)') : NOISE);
    if (faults.length) await page.route(/\/src\/workers\/saveFile\.ts/, async (route) => {
      const res = await route.fetch();
      const fault = `if (typeof window !== 'undefined' && !window.t7482) { window.t7482 = true; ${faults.map((f) => `{ ${FAULTS[f]} }`).join('\n')} }\n`;
      await route.fulfill({ response: res, headers: { ...res.headers(), 'cache-control': 'no-store' }, body: fault + await res.text() });
    });
    await page.goto(`${BASE}?debug=1&lang=en${query}&v=${Date.now()}`, GAME_NAVIGATION);
    await page.waitForSelector('.start-saves .start-save', { timeout: 120000 });
    const menu = await page.evaluate(() => ({
      cards: [...document.querySelectorAll('.start-saves > li')].map((li) => li.innerText.replace(/\s+/g, ' ')),
      left: [...document.querySelectorAll('.start-beta-left')].map((p) => p.innerText),
    }));
    return { page, ...menu, main: await read(MAIN), beta: await read(BETA) };
  };
  const once = async (...faults) => { const v = await visit(...faults); await v.page.close(); return v; };
  /** all three games in the main list once each, the beta's records whole beside them, and no slot left in the beta */
  const whole = ({ main, beta, cards, left }) => {
    const [one] = named(main, 'Beta one'), [two] = named(main, 'Beta two');
    const sync = one && main['sync:' + one[0]];
    return slots(main).length === 3 && cards.length === 3 && !left.length && main.autosave.bytes === '1,1'
      && one?.[1].bytes === '2,1' && main[`backup:${one[0]}:t0`]?.bytes === '2,0' && sync?.id === 'g1' && sync.rev === 7 && !sync.error
      && two?.[1].bytes === '3,1' && main[`backup:${two[0]}:t0`]?.bytes === '3,0' && main['cloud-deletes']?.[0]?.id === 'gone'
      && Object.keys(beta).length === 0;
  };
  const say = ({ cards, left, main, beta }) => JSON.stringify({ cards, left, main: Object.keys(main), beta: Object.keys(beta) });

  await drop(MAIN); await drop(BETA);
  await write(MAIN, { autosave: { bytes: [1, 1], at: T, day: 3, name: 'Main one' } });
  await write(BETA, { 'cloud-deletes': [{ id: 'gone', acct: 'a' }] });
  for (const [id, name] of [['gone', 'Deleted in the beta'], ['kept', 'Kept game']])
    account.games.set(id, { id, name, rev: 1, writer: '', writerAt: 0, savedAt: Math.floor(T / 1000), saveBytes: 1, facts: { at: T, day: 2, channel: 'beta' } });
  await desk.evaluate((s) => localStorage.setItem('noritetsu.auth.v1', s), JSON.stringify({ token: 'tok', account: { id: 'a', logins: ['dev'] } }));
  query = '&acct=local';
  const { page: signed } = await visit('slow');
  await signed.waitForFunction(() => document.querySelector('.start-saves')?.innerText.includes('Kept game'), undefined, { timeout: 60000 });
  const menu = await signed.evaluate(() => ({ list: document.querySelector('.start-saves').innerText.replace(/\s+/g, ' '), alert: document.querySelector('.start-refused')?.innerText ?? '' }));
  await signed.close();
  const owed = [(await read(MAIN))['cloud-deletes'], (await read(BETA))['cloud-deletes']];
  report('a game deleted in the beta while offline is deleted on the account, not listed', !menu.list.includes('Deleted in the beta') && !menu.alert
    && account.deletes.join() === 'gone' && !owed[0] && !owed[1], JSON.stringify({ ...menu, sent: account.deletes, owed }));
  query = '';
  await desk.evaluate(() => { localStorage.removeItem('noritetsu.auth.v1'); localStorage.removeItem('trainworld.acct-api'); });

  await seed();
  const cut = await once('cutAfter');
  report('cut off after the commit: in both', slots(cut.main).length === 3 && slots(cut.beta).length === 2, say(cut));
  const after = await once();
  report('  then each game once, whole, the beta empty', whole(after), say(after));

  await seed();
  await once('cutAfter');
  const twice = await once('noMark');
  report('  without the mark the games come in twice (this check can fail)', slots(twice.main).length === 5 && !whole(twice), say(twice));

  await seed();
  await once('cutAfter');
  await write(BETA, { autosave: { bytes: [2, 2], at: T + 9000, edit: T + 9000, day: 6, name: 'Beta one' }, 'slot-b': { bytes: [3, 2], at: T + 9500, edit: T + 9500, day: 7, name: 'Beta two' } });
  const newer = await once();
  const ids = named(newer.main, 'Beta one').map(([k]) => newer.main['sync:' + k]?.id);
  report('a newer beta save after the cut is a second version', slots(newer.main).length === 5 && newer.cards.length === 3 && slots(newer.beta).length === 0
    && ['Beta one', 'Beta two'].every((n) => named(newer.main, n).length === 2 && newer.cards.some((c) => c.includes(n) && /other version/.test(c)))
    && ids.includes('g1') && new Set(ids).size === 2, say(newer) + JSON.stringify(ids));

  await seed();
  const before = await once('cutBefore');
  report('cut off before the commit: nothing lost', slots(before.main).length === 1 && slots(before.beta).length === 2 && before.beta['backup:autosave:t0']?.bytes === '2,0', say(before));
  const later = await once();
  report('  then all arrive', whole(later), say(later));

  await seed();
  const full = await once('full');
  report('storage full for one game: it stays, the rest arrive, the menu says so', named(full.main, 'Beta one').length === 1 && !named(full.main, 'Beta two').length
    && slots(full.beta).map(([k]) => k).join() === 'slot-b' && full.beta['backup:slot-b:t0']?.bytes === '3,0'
    && full.left.join() === 'No room to copy "Beta two" from the beta. Delete saved games you don\'t need, then reload.', say(full));

  await seed();
  await desk.evaluate((name) => new Promise((held) => { void navigator.locks.request(name, () => { held(); return new Promise((free) => { window.free = free; }); }); }), `${BETA}-save-slot-b`);
  const open = await once();
  report('a game open in a beta tab waits, the menu says so', named(open.main, 'Beta one').length === 1 && !named(open.main, 'Beta two').length
    && open.beta['slot-b']?.bytes === '3,1' && open.left.join() === '"Beta two" is open in the beta. Close that tab, then reload.', say(open));
  await desk.evaluate(() => window.free());
  const closed = await once();
  report('  then arrives', whole(closed), say(closed));

  await seed();
  const torn = await once('unreadable');
  report('a slot that cannot be read: its backup comes in, the beta keeps its records', named(torn.main, 'Beta two')[0]?.[1].bytes === '3,0' && !torn.left.length
    && torn.beta['slot-b']?.bytes === '3,1' && torn.beta['backup:slot-b:t0']?.bytes === '3,0', say(torn));
  const still = await once('unreadable');
  report('  once', named(still.main, 'Beta two').length === 1, say(still));

  if (REAL) {
    await drop(MAIN); await drop(BETA);
    await write(BETA, { 'slot-real': { bytes: [...await readFile(REAL)], at: T, edit: T, day: 1, name: 'Real beta game' } });
    const { page, main, cards } = await visit();
    report('a real beta save is in the list', main['slot-real']?.name === 'Real beta game' && cards.length === 1, JSON.stringify(cards));
    await page.click('.start-saves .start-save');
    await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client && !document.querySelector('.start-menu'), undefined, { timeout: 240000 });
    await dismissLoadDialogs(page);
    const state = await page.evaluate(async () => { const s = (await import('/src/workers/clockClient.ts')).saveSlotsState.value; return { active: s.active, writable: s.writable, reason: s.reason ?? '' }; });
    report('  and opens in its slot', state.active === 'slot-real' && state.writable, JSON.stringify(state));
  }
  report('no page errors', errors.length === 0, errors.slice(0, 3).join(' | '));
} catch (err) {
  report('check ran', false, String(err?.stack ?? err));
} finally {
  await close();
}
process.exit(failed ? 1 : 0);
