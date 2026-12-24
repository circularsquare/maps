// T-1826: save safety. (1) A slot's backups reach back in four tiers (`planBackups` over two weeks of
// simulated play, then live with `?backupMs=50`, which scales 10 min to 50 ms), and a slot replaced
// from the account keeps its old version as a `pull` backup. (2) T-4014: a save from a newer build (the
// level one above this build's, an extra block after the known ones, an unknown header field) does not
// open: the import answers the newer line, the game in hand plays on in its slot and no slot is added;
// a save without a level opens as before. (3) Closing a normal tab does not ask.
// (4) A 0.4 slot keeps its original through quota failures, a second tab and account replacements.
// (5) T-7593: that original is listed among the game's other versions and opens again as a new one.
//   node trainworld/checks/t1826-saves.mjs [url] [picture of its row, .png]     (from the maps root; default localhost:6189)
// Prints PASS or FAIL lines and exits 1 on a failure. About six minutes.
import { readFile } from 'node:fs/promises';
import { GAME_NAVIGATION, launchChrome, collectErrors, importSave, dismissLoadDialogs, acrossLine, buildLine, ANGLE, NOISE } from './lib.mjs';

const BASE = process.argv[2] ?? 'http://localhost:6189/';
const NEWER = 'This game was saved on a newer game version. Reload the page to update.';

let failed = false;
const report = (name, ok, detail) => { failed ||= !ok; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`); };
const pause = (ms) => new Promise((r) => setTimeout(r, ms));

const { ctx, close } = await launchChrome({ prefix: 'tw-t1826-', size: [1300, 900], args: ANGLE, acceptDownloads: true });
const errors = [];
try {
  const open = async (extra = '', quota = '') => {
    const page = await ctx.newPage();
    collectErrors(page, errors, quota ? new RegExp(NOISE.source + '|the game could not be saved:.*t7333') : NOISE);
    if (quota) await page.route(/\/src\/workers\/saveFile\.ts/, async (route) => {
      const res = await route.fetch();
      const fault = `
        if (typeof window === 'undefined') {
          const store = IDBObjectStore.prototype, put = store.put, remove = store.delete;
          let full = true;
          store.delete = function(key) {
            if (key === 'demand:t7333') full = false;
            return remove.call(this, key);
          };
          store.put = function(value, key) {
            if ('${quota}' === 'full' ? full : String(key).startsWith('old-model-'))
              throw new DOMException('t7333', 'QuotaExceededError');
            return put.call(this, value, key);
          };
        }
      `;
      await route.fulfill({ response: res, headers: { ...res.headers(), 'cache-control': 'no-store' }, body: fault + await res.text() });
    });
    await page.goto(`${BASE}?debug=1&paused=1&backupMs=50${extra}&v=${Date.now()}`, GAME_NAVIGATION);
    await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
    // Keep waitForFunction predicates synchronous. A promise is truthy even before the slot list changes.
    await page.evaluate(async () => { window.__slots = (await import('/src/workers/clockClient.ts')).saveSlotsState; });
    await page.waitForTimeout(1500);
    return page;
  };
  const state = (page) => page.evaluate(async () => {
    const s = (await import('/src/workers/clockClient.ts')).saveSlotsState.value;
    return { active: s.active, writable: s.writable, reason: s.reason ?? '', slots: s.slots.length };
  });
  const hashOf = (page, key) => page.evaluate(async (key) => {
    const r = await (await import('/src/workers/saveFile.ts')).readStored(key);
    if (!r) return null;
    const d = await crypto.subtle.digest('SHA-256', r.bytes);
    return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
  }, key);
  const backups = (page, key) => page.evaluate(async (key) => (await import('/src/workers/saveFile.ts')).listBackups(key), key);
  const asking = (page) => page.evaluate(async () => (await import('/src/game/saveSafety.ts')).askingBeforeLeaving.peek());
  const saveNow = (page) => page.evaluate(async () => (await import('/src/workers/clockClient.ts')).manageSaveSlot('save'));
  const fares = async (page, base) => {
    await page.evaluate((base) => window.tw.client.post({ kind: 'edit', seq: 990000 + Math.round(base * 100), op: { op: 'fares', base, perKm: 0.1 } }), base);
    await page.waitForTimeout(1500);
  };
  /** the active slot's save rewritten: `block` adds an unknown block after the network, `level` the
   * level one above this build's, `field` a header field this build does not know, `old` drops the level
   * as saves before T-1826 had none */
  const craft = (page, key, kind) => page.evaluate(async ([key, kind]) => {
    const sf = await import('/src/workers/saveFile.ts');
    const { header, track } = await sf.decodeSave((await sf.readStored(key)).bytes);
    let t = track;
    if (kind === 'block') { t = new Uint8Array(track.length + 8); t.set(track); t.set([90, 90, 90, 49, 3, 1, 2, 3], track.length); }
    const h = { ...header };
    if (kind === 'level') h.level = sf.SAVE_LEVEL + 1;
    if (kind === 'field') h.futureField = 1;
    if (kind === 'old') delete h.level;
    return Array.from(await sf.encodeSave(h, t));
  }, [key, kind]);
  // The worker sends loaded before the imported slot's first autosave publishes it.
  const importInto = async (page, bytes) => {
    const was = (await state(page)).active;
    const started = await importSave(page, bytes);
    const answer = await page.waitForFunction(({ was, started, newer }) => {
      const { active } = window.__slots.value;
      // The preceding refusal can still be on screen when the next file is posted.
      const refused = window.tw.noticeLog.some(n => n.at >= started && n.text === newer);
      const said = document.body.innerText.includes(newer);
      return active !== was || (refused && said) ? { said } : null;
    }, { was, started, newer: NEWER }, { timeout: 120000, polling: 300 });
    return { was, ...await state(page), ...await answer.jsonValue() };
  };
  /** close the page as a person would; the beforeunload dialog's type if one came */
  const closeAsked = async (page) => {
    let type = null;
    page.on('dialog', async (d) => { type = d.type(); await d.accept(); });
    await page.click('#topbar', { position: { x: 4, y: 4 } }).catch(() => {}); // a user gesture, which Chrome needs to ask
    await page.close({ runBeforeUnload: true });
    for (let i = 0; i < 30 && !page.isClosed(); i++) await pause(200);
    return { type, closed: page.isClosed() };
  };

  // ---- 1. backups
  const a = await open();
  const sim = await a.evaluate(async () => {
    const { planBackups, BACKUP_STEPS } = await import('/src/workers/saveFile.ts');
    const M = 60_000;
    // two hours of play a day for 14 days, an autosave a minute, then the tiers' ages at the last save
    let tiers = [null, null, null, null], now = 0;
    for (let d = 0; d < 14; d++) for (let m = 0; m < 120; m++) {
      now = d * 1440 * M + 18 * 60 * M + m * M;
      tiers = planBackups(tiers, { at: now }, BACKUP_STEPS) ?? tiers;
    }
    return tiers.map((t) => t ? (now - t.at) / M : null);
  });
  const [s0, s1, s2, s3] = sim;
  report('tiers reach about 10 min, 1 h, 1 day and 1 week', s0 !== null && s0 <= 10 && s1 >= 10 && s1 <= 70 && s2 >= 60 && s2 <= 1440 + 120 && s3 >= 1440 && s3 <= 8 * 1440,
    `(ages in minutes after 14 days of 2 h a day: ${sim.map((x) => x?.toFixed(0)).join(', ')})`);

  const line = await acrossLine(a, [-73.985, 40.758], 2);
  await saveNow(a);
  await a.waitForTimeout(1500);
  const home = (await state(a)).active;
  for (const end = Date.now() + 25000; Date.now() < end;) { await saveNow(a); await a.waitForTimeout(250); }
  // the version list drops a backup with no player change since the slot's save (workers/versions.ts, T-2037: the clock
  // alone moving on is the same version), so a real edit goes in before the last save, after the backups exist
  // twice: a save also backs up the state it writes, so the second edit leaves every backup older than the slot
  for (const at of [[-73.95, 40.78], [-73.92, 40.8]]) { await acrossLine(a, at, 2); await saveNow(a); await a.waitForTimeout(1500); }
  const live = await backups(a, home);
  const tierKeys = live.filter((b) => /:t\d$/.test(b.key)).map((b) => b.key.slice(-2)).sort();
  // a tier saved a moment after the same player change holds the slot's own version, which the list leaves out
  // (workers/versions.ts, T-2037); so the rows are the tiers whose time and edit both differ from the slot's
  const slot = await a.evaluate(async (k) => { const x = (await (await import('/src/workers/saveFile.ts')).listSlots()).find((x) => x.key === k); return { at: x?.at, edit: x?.edit ?? x?.at }; }, home);
  const listed = live.filter((b) => /:t\d$/.test(b.key) && b.at !== slot.at && (b.edit ?? b.at) !== slot.edit).length;
  await a.evaluate(async () => { (await import('/src/ui/SavesPanel.tsx')).savesOpen.value = true; });
  // T-2037: listed under the card's "other versions" line
  await a.waitForSelector('.save-slots li.on .save-versions-line');
  await a.click('.save-slots li.on .save-versions-line');
  await a.waitForTimeout(800);
  const rows = await a.locator('.save-slots li.on .save-version-list li[data-kind="backup"] .save-version > span').allTextContents();
  report('live backups fill four tiers, listed with their age', line !== null && tierKeys.join() === 't0,t1,t2,t3' && rows.length === listed && listed >= 2 && rows.every((r) => /^Saved .* · Day \d+/.test(r)),
    `(line ${line}; tiers ${tierKeys.join()}; ages ${live.map((b) => ((Date.now() - b.at) / 1000).toFixed(1) + ' s').join(', ')}; rows ${JSON.stringify(rows)})`);
  await a.evaluate(async () => { (await import('/src/ui/SavesPanel.tsx')).savesOpen.value = false; });

  // a slot replaced from the account keeps what it held as its `pull` backup
  const pulled = await a.evaluate(async (home) => {
    const sf = await import('/src/workers/saveFile.ts'), cloud = await import('/src/workers/cloud.ts');
    const bytes = (await sf.readStored(home)).bytes, key = 'slot-t1826-pull';
    await sf.writeSlot(key, { bytes, at: 1000, day: 1, name: 'Pull check' });
    await cloud.writeFetched({ base: '', token: '', acct: 'check', device: 'd', on: false }, key, { stored: { bytes, at: 2000, day: 2, name: 'Pull check' }, id: 'g', rev: 1, savedAt: 2 });
    const list = await sf.listBackups(key), now = await sf.readStored(key);
    await sf.deleteSlot(key);
    return { list, at: now.at };
  }, home);
  // T-3395: a whole pull newer than the slot's good copy (none here) is its good copy too
  const pulls = pulled.list.filter((b) => !b.good);
  report('a pull from the account leaves a backup', pulled.at === 2000 && pulls.length === 1 && pulls[0].pull && pulls[0].at === 1000 && pulled.list.some((b) => b.good && b.at === 1000), `(${JSON.stringify(pulled)})`);

  // ---- 3a. a change autosave will write: no question on close
  await fares(a, 3.1);
  const askA = await asking(a);
  const c1 = await closeAsked(a);
  report('closing a normal tab does not ask', !askA && c1.type === null && c1.closed, `(asking ${askA}, dialog ${c1.type}, closed ${c1.closed})`);

  // ---- 2. newer saves (T-4014): refused, the game in hand kept in its slot, nothing written
  const b = await open();
  const old = await importInto(b, await craft(b, (await state(b)).active, 'old'));
  report('a save without a level opens in a new slot', old.active !== old.was && !old.said && old.writable, `(${JSON.stringify(old)})`);
  await dismissLoadDialogs(b);
  const base = old.active;
  // the game in hand still autosaves; what matters is that its slot holds this build's game, not the newer file
  const own = (key) => b.evaluate(async (key) => {
    const sf = await import('/src/workers/saveFile.ts');
    const { header } = await sf.decodeSave((await sf.readStored(key)).bytes);
    return header.level === sf.SAVE_LEVEL && !('futureField' in header);
  }, key);
  for (const kind of ['level', 'block', 'field']) {
    const file = await craft(b, base, kind);
    const r = await importInto(b, file);
    const ownGame = await own(base), notFile = await hashOf(b, base) !== await b.evaluate(async (bytes) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', Uint8Array.from(bytes)))].map((x) => x.toString(16).padStart(2, '0')).join(''), file);
    report(`a newer save (${kind}) does not open`, r.said && r.active === base && r.slots === old.slots && r.writable && ownGame && notFile,
      `(${JSON.stringify(r)}; slot still this build's ${ownGame}, not the file ${notFile})`);
  }
  // the save check calls such a save "other" (never damaged, never a good copy)
  const checks = await b.evaluate(async (bytes) => (await import('/src/workers/saveFile.ts')).checkSave(Uint8Array.from(bytes)), await craft(b, base, 'level'));
  report('the save check calls a newer level "other"', checks === 'other', `(${checks})`);

  // T-7333: a tab still on 0.4 can hold the lease without converting its slot.
  const tokyo = await readFile(new URL('./fixtures/t3302-tokyo-day60.save', import.meta.url));
  const seed = async (key, mode, facts = { at: 1000 }) => {
    await b.evaluate(async ({ key, mode, facts, bytes }) => {
      const sf = await import('/src/workers/saveFile.ts');
      const original = { bytes: Uint8Array.from(bytes), day: 60, ...facts };
      if (!sf.isOldTrackModel((await sf.decodeSave(original.bytes)).track)) throw Error('expected old model');
      await sf.writeSlot(key, original);
      if (mode === 'full') await sf.writeStored('demand:t7333', original);
      if (mode === 'held' && !await sf.leaseSlot(key)) throw Error('lease unavailable');
    }, { key, mode, facts, bytes: Array.from(tokyo) });
    return hashOf(b, key);
  };
  const converted = (key) => b.evaluate(async key => {
    const sf = await import('/src/workers/saveFile.ts');
    const record = await sf.readStored(key);
    return !!record.release && new TextDecoder().decode((await sf.decodeSave(record.bytes)).track.slice(0, 4)) === 'TWT7';
  }, key);
  const waitWritten = (page, key, seededAt = 1000) => page.waitForFunction(([key, seededAt]) => {
    const s = window.__slots.value;
    return s.active === key && s.at > seededAt;
  }, [key, seededAt], { timeout: 60000 });
  for (const mode of ['full', 'copy', 'held']) {
    const key = 'slot-t7333-' + mode, url = '&lang=en&slot=' + key;
    const original = await seed(key, mode);
    const page = await open(url, mode === 'held' ? '' : mode);
    const before = await state(page);
    let ok = before.active === key;
    if (mode === 'full') {
      await waitWritten(page, key);
      ok &&= await hashOf(b, 'demand:t7333') === null;
    }
    if (mode === 'held') {
      ok &&= !before.writable;
      await saveNow(page);
      await waitWritten(page, key);
    }
    if (mode === 'copy') {
      const outcome = await page.waitForFunction(() => {
        const warning = window.tw.noticeLog.some(n => n.text.includes('The browser could not save this game.'));
        return warning || window.__slots.value.at > 1000 ? { warning } : null;
      });
      const { warning } = await outcome.jsonValue();
      const intact = await hashOf(b, key) === original;
      console.log('copy refused', { warning, intact });
      ok &&= warning && intact;
    }
    await page.close();
    if (mode === 'copy') {
      const reopened = await open(url);
      console.log('reopened', await state(reopened));
      await waitWritten(reopened, key);
      ok &&= (await state(reopened)).active === key;
      await reopened.close();
    }
    const current = await converted(key), kept = await hashOf(b, 'old-model-' + key) === original;
    report('0.4 conversion ' + mode, ok && current && kept, JSON.stringify({ before, current, kept }));
  }
  await seed('slot-t7333-damaged');
  const damaged = await b.evaluate(async base => {
    const sf = await import('/src/workers/saveFile.ts'), cloud = await import('/src/workers/cloud.ts');
    const key = 'slot-t7333-damaged', kept = 'old-model-' + key;
    const old = await sf.readStored(key);
    const current = await sf.readStored(base);
    await sf.writeStored(kept, { ...old, at: 1 });
    const copies = [];
    for (const at of [2, 3]) {
      await sf.writeSlot(key, { ...old, at, damaged: at === 3 });
      await cloud.writeFetched({ base: '', token: '', acct: 'check', device: 'd', on: false }, key,
        { stored: current, id: 'g', rev: at, savedAt: at });
      copies.push((await sf.readStored(kept)).at);
    }
    return copies;
  }, base);
  report('each good 0.4 original replaces the previous one, a damaged one never does', damaged.join() === '2,2', JSON.stringify(damaged));

  // ---- 5. T-7593: the 0.4 original is listed, and opens again as a new version
  {
    const key = 'slot-t7593', kept = 'old-model-' + key, at = Date.parse('2026-12-12T12:00:00Z');
    const original = await seed(key, 'listed', { at, stations: 12 });
    const page = await open('&lang=en&slot=' + key);
    await waitWritten(page, key, at);
    const loaded = { timeout: 180000 }; // the dialogs come with the first trip estimate, up to a minute in
    await dismissLoadDialogs(page, loaded);
    // another backup of the very same save, as an account copy replacing the slot leaves
    await page.evaluate(async ([from, to]) => { const sf = await import('/src/workers/saveFile.ts'); await sf.writeStored(to, await sf.readStored(from)); }, [kept, `backup:${key}:pull`]);
    const row = `.save-slots li.on li[data-version="${kept}"]`;
    /** the playing card's other versions opened: the original's row, and how many rows are of its save */
    const listed = async () => {
      await page.evaluate(async () => { (await import('/src/ui/SavesPanel.tsx')).savesOpen.value = true; });
      // the list stays open from an earlier look, its rows still being read
      const line = page.locator('.save-slots li.on .save-versions-line');
      if (await line.getAttribute('aria-expanded') === 'false') await line.click();
      await page.waitForSelector(row);
      const texts = await page.locator('.save-slots li.on .save-version-list .save-version > span').allTextContents();
      return { text: await page.locator(row + ' .save-version > span').textContent(), same: texts.filter((x) => /^Saved Dec 12 /.test(x)).length };
    };
    const good = (r) => /^Saved Dec 12 at .+ · Day 60 · 12 stations · v0\.4\.7\.4$/.test(r.text) && r.same === 1;
    const slotNow = (k) => page.evaluate(async (k) => {
      const x = (await (await import('/src/workers/saveFile.ts')).listSlots()).find((x) => x.key === k);
      return x && { lines: x.lines, stations: x.stations, edit: x.edit, origin: x.origin ?? x.key };
    }, k);
    const unbuilt = await listed(), first = await slotNow(key);
    if (process.argv[3]) await page.locator('.save-slots li.on').screenshot({ path: process.argv[3] });
    report('the 0.4 original is listed before anything is built', good(unbuilt), JSON.stringify(unbuilt));

    await page.evaluate(async () => { (await import('/src/ui/SavesPanel.tsx')).savesOpen.value = false; });
    // all this needs is a line the original lacks, so an answer's other issues (a train count, blueprint elsewhere) are only shown
    const line = await buildLine(page, [139.278, 139.3, 139.322].map((lng) => [lng, 36.05]));
    await saveNow(page);
    await page.waitForTimeout(1500);
    const built = await slotNow(key);
    report('a line is added to the converted game', line?.line !== undefined && built.lines === first.lines + 1, JSON.stringify({ line: line?.line, issues: line?.issues, first, built }));

    await listed();
    await Promise.all([page.waitForEvent('load', { timeout: 120000 }), page.click(row + ' .save-version-open')]);
    await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
    await page.evaluate(async () => { window.__slots = (await import('/src/workers/clockClient.ts')).saveSlotsState; });
    await page.waitForFunction((key) => { const s = window.__slots.value; return s.active && s.active !== key && s.at > 0; }, key, { timeout: 60000 });
    await dismissLoadDialogs(page, loaded);
    const active = (await state(page)).active, again = await slotNow(active), after = await slotNow(key);
    report('opening it converts it into a new version of the same game',
      await converted(active) && again.origin === built.origin && again.lines === first.lines, JSON.stringify({ active, again }));
    report('the game built since keeps its line and latest change', JSON.stringify(after) === JSON.stringify(built), JSON.stringify(after));
    const still = await listed();
    report('the original is unchanged and still listed once', await hashOf(page, kept) === original && good(still), JSON.stringify(still));
    await page.close();
  }
  report('no page errors', errors.length === 0, errors.slice(0, 3).join(' | '));
} finally {
  await close();
}
process.exit(failed ? 1 : 0);
