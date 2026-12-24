// T-1007: forced panics in the clock worker (dev server only), recovery and state: a panicking edit
// is undone, an idle or read panic keeps the state, the fourth non-preview panic in a minute leaves the model down,
// and so does the first failed allocation.
//   node trainworld/checks/t1007-panic.mjs [url]   (about 2 minutes)
import { readFile } from 'node:fs/promises';
import { GAME_NAVIGATION, launchChrome, importSave, demandFinal } from './lib.mjs';
import { playerSave } from './lib/player-saves.mjs';
const BASE = process.argv[2] ?? 'http://localhost:6132/';
const { ctx, close } = await launchChrome({ prefix: 'tw-t1007-' });
const page = await ctx.newPage();
const consoleErrors = [], pageErrors = [];
page.on('pageerror', (e) => pageErrors.push(e.message));
page.on('console', (m) => { if (m.type() === 'error' && !/openfreemap|AJAXError|favicon|Failed to load resource/.test(m.text())) consoleErrors.push(m.text()); });
let fails = 0;
const check = (name, ok, detail = '') => { if (!ok) fails++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`); };
const noticeText = () => page.evaluate(async () => (await import('/src/game/world.ts')).notice.peek()?.text ?? null);
const fp = () => page.evaluate(() => {
  const w = window.tw.world.value;
  return JSON.stringify({ edges: w.edges.length, nodes: w.nodes.size, stations: w.save.stations.length, lines: w.save.lines.map((l) => `${l.name}:${l.stops.join('.')}`).join('|'), km: Math.round(w.edges.reduce((s, e) => s + e.lengthM, 0)), cash: Math.round(w.save.cash / 1000) });
});
const edit = (op) => page.evaluate((op) => window.tw.client.edit(op), op);
const settle = (ms = 2500) => page.waitForTimeout(ms);
try {
  await page.goto(`${BASE}?debug=1&new=1&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
  await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
  await settle(1500);
  // ---- phase A: a new game, track placed by edits
  const route = (lng, lat, lng2, lat2) => page.evaluate(([a, b, c, d]) => {
    const p = window.tw.lngLatToPack(a, b), q = window.tw.lngLatToPack(c, d);
    return window.tw.client.edit({ op: 'route', from: { kind: 'free', x: p.x, y: p.y, level: 0 }, to: { kind: 'free', x: q.x, y: q.y, level: 0 }, pis: [], tracks: 2 });
  }, [lng, lat, lng2, lat2]);
  const f0 = await fp();
  const a1 = await route(-74.30, 40.65, -74.24, 40.65);
  check('A1 track placed before any panic', a1.ok, JSON.stringify(a1.issues));
  const f1 = await fp();
  check('A1 changed the state', f1 !== f0);
  // a panic during an edit, after it was applied in the model: the edit is undone
  await page.evaluate(() => window.tw.client.debugPanic('afterEdit'));
  const a2 = await route(-74.22, 40.62, -74.16, 40.62);
  check('A2 panicking edit answers not ok', !a2.ok && a2.issues.includes('Internal'), JSON.stringify(a2));
  await settle();
  check('A2 notice says the edit was undone', (await noticeText()) === 'That edit failed and was undone.', String(await noticeText()));
  check('A2 state equals the state before the edit', (await fp()) === f1, await fp());
  check('A2 panic logged to the console', consoleErrors.some((t) => /Rust panic in edit/.test(t)), consoleErrors.at(-1)?.slice(0, 200));
  // track can be placed again
  const a3 = await route(-74.22, 40.62, -74.16, 40.62);
  check('A3 track placed after the panic', a3.ok, JSON.stringify(a3.issues));
  const f3 = await fp();
  check('A3 changed the state', f3 !== f1);
  const preview = () => page.evaluate(() => new Promise((res) => {
    const p = window.tw.lngLatToPack(-74.40, 40.60), q = window.tw.lngLatToPack(-74.35, 40.60);
    window.tw.client.preview({ from: { kind: 'free', x: p.x, y: p.y, level: 0 }, to: { kind: 'free', x: q.x, y: q.y, level: 0 }, pis: [], tracks: 2 }, (a) => res({ ok: a.ok, pts: a.pts.length, issues: a.issues }));
  }));
  const pv = await preview();
  check('A4 ghost preview works', pv.ok && pv.pts > 0, JSON.stringify(pv));
  // a panic with nothing in flight (the model's borrow held): the state stays
  await page.evaluate(() => window.tw.client.debugPanic('now'));
  await settle();
  check('A5 idle panic keeps the state', (await fp()) === f3, await fp());
  check('A5 notice about the restore', /restored to your last edit/.test(String(await noticeText())), String(await noticeText()));
  // a panic in a read-only call: the live network is used
  await page.evaluate(() => window.tw.client.debugPanic('read'));
  await settle();
  check('A6 read panic keeps the state', (await fp()) === f3);
  // a query still answers
  const q = await page.evaluate(() => window.tw.client.query({ what: 'lineMarks', line: 0 }).then((d) => d.length >= 0));
  check('A7 queries answer', q === true);
  // A2, A5 and A6 have already used all three counted repairs.
  const panics = () => consoleErrors.filter(t => t.includes('Rust panic in')).length;
  const start = Date.now();
  for (let i = 0; i < 4; i++) {
    const before = panics();
    await page.evaluate(() => window.tw.client.debugPanic('preview'));
    const failed = await preview();
    check('D1 preview panic recovered', !failed.ok && panics() === before + 1, JSON.stringify(failed));
    const refused = await preview();
    check('D2 same network refuses another preview without a panic', !refused.ok && !refused.issues.length && panics() === before + 1, JSON.stringify(refused));
    const lat = 40.66 + i * 0.01;
    const placed = await route(-74.30, lat, -74.24, lat);
    check('D1 track placed without a stopped banner', placed.ok && await page.locator('.demand-stopped-note').count() === 0, JSON.stringify(placed.issues));
    const resumed = await preview();
    check('D3 edit restores previews', resumed.ok && resumed.pts > 0, JSON.stringify(resumed));
  }
  check('D1 four preview panics within a minute', Date.now() - start < 60_000);
  // ---- the fourth counted panic in a minute leaves the model down, with a reload notice
  await page.evaluate(() => window.tw.client.debugPanic('read'));
  await settle();
  // T-4109: the stopped notice is a banner with Reload, not a toast, and an edit after it adds no toast
  const banner = await page.locator('.demand-stopped-note').allInnerTexts();
  check('B1 down notice', banner.length === 1 && /Reload the page/.test(banner[0]), JSON.stringify(banner));
  const a4 = await route(-74.0, 40.58, -73.95, 40.58);
  check('B2 edits are refused cleanly when down', !a4.ok && a4.issues.length === 0, JSON.stringify(a4));
  const report = await page.evaluate(async () => {
    const { stateReport } = await import('/src/game/diagnostics.ts');
    const { clockSection, noteClockTrouble } = await import('/src/game/diagnosticsExport.ts');
    for (let i = 0; i < 12; i++) {
      await window.tw.client.query({ what: 'lineMarks', line: 0 });
      noteClockTrouble('error', 'late error');
    }
    const { clock } = await clockSection({ dead: () => 'stopped', diagnosis: stateReport, save: async () => null });
    return [clock.diagnosis, clock.troubles.at(-1)?.message];
  });
  check('B3 feedback and download keep the terminal read panic and repair limit', report.every(s =>
    s?.includes('Rust panic in debugPanic, last edit route') && !s.includes('Rust panic in edit route') && s.includes('repairs attempted: 3') && s.includes('too many panics') &&
    /\n\s+at /.test(s) && !s.includes('recursive use')), JSON.stringify(report));
  // ---- phase M: the model out of memory stops at once, never rebuilt in the full memory; Reload opens the game
  await page.goto(`${BASE}?debug=1&new=1&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
  await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
  await settle(1500);
  const m1 = await route(-74.30, 40.65, -74.24, 40.65);
  check('M1 track placed before the memory runs out', m1.ok, JSON.stringify(m1.issues));
  const gameNumber = () => page.evaluate(async () => (await import('/src/workers/clockClient.ts')).gameStamp.peek());
  const numberBefore = await gameNumber(), errorsBefore = consoleErrors.length;
  await page.evaluate(() => window.tw.client.debugPanic('memory'));
  await page.locator('.demand-stopped-note').waitFor({ timeout: 30000 });
  await settle();
  const told = consoleErrors.slice(errorsBefore);
  check('M2 one failure, named with its size, no repair tried', told.length === 1 &&
    /Rust panic in debugPanic.*: out of memory: [1-9]\d* bytes could not be allocated, [1-9]\d* MB held/.test(told[0]) && told[0].includes('repairs attempted: 0'), JSON.stringify(told).slice(0, 600));
  check('M2 one notice, nothing rebuilt', await page.locator('.demand-stopped-note').count() === 1 && await gameNumber() === numberBefore);
  const m3 = await route(-74.0, 40.58, -73.95, 40.58);
  check('M3 edits are refused cleanly', !m3.ok && m3.issues.length === 0, JSON.stringify(m3));
  await page.evaluate(() => { window.__t1007BeforeReload = true; });
  await page.locator('.demand-stopped-note button').click();
  await page.waitForFunction(() => !window.__t1007BeforeReload && window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
  await settle(1500);
  const m4 = await route(-74.30, 40.65, -74.24, 40.65);
  check('M4 Reload opens the game and track can be placed', m4.ok && await page.locator('.demand-stopped-note').count() === 0, JSON.stringify(m4.issues));
  // ---- phase C: the real save, in the reloaded page
  const bytes = await readFile(playerSave('typical'));
  await importSave(page, bytes);
  await page.waitForFunction(() => window.tw.client.lastLoad?.from === 'file' && window.tw.world.value.save.lines.length > 0, undefined, { timeout: 120000 });
  await settle(3000);
  // An edit sent before the rebuilt game's stamp arrives is dropped as belonging to the old game.
  const forcePanic = (when) => page.evaluate(async when => {
    if (!window.__t1007Stamp) {
      const { gameStamp } = await import('/src/workers/clockClient.ts');
      window.__t1007Stamp = () => gameStamp.peek();
    }
    const before = window.__t1007Stamp();
    window.tw.client.debugPanic(when);
    return before;
  }, when);
  const waitForRebuild = before => page.waitForFunction(stamp =>
    window.__t1007Stamp() > stamp, before, { timeout: 120000 });
  const c0 = await fp();
  await waitForRebuild(await forcePanic('now'));
  const c1 = await fp();
  check('C1 typical save: state after an idle panic equals before', c1 === c0, c0 === c1 ? '' : c0 + '\n' + c1);
  const platform = 320;
  const at = await page.evaluate(async platform => {
    const tw = window.tw, net = tw.renderer.net;
    for (const e of tw.world.value.edges) {
      if (e.lines.length !== 1 || e.lengthM <= 800) continue;
      const pts = net.edgePts.get(e.id);
      if (!pts || pts.length < 6) continue;
      const [lng, lat] = tw.toLngLat(...tw.pointAlong(pts, 0.5), net.anchor ?? tw.anchor());
      const { x, y } = tw.lngLatToPack(lng, lat);
      const at = { kind: 'edge', edge: e.id, x, y };
      if (await new Promise(resolve => tw.client.checkStation(at, platform, resolve))) return at;
    }
    throw new Error(`No single-line edge midpoint fits a ${platform} m station`);
  }, platform);
  const st = await edit({ op: 'addStation', at, platform, name: '' });
  check('C2 station added on the typical save', st.ok, JSON.stringify(st.issues));
  const c2 = await fp();
  const beforeEdit = await forcePanic('afterEdit');
  const st2 = await edit({ op: 'constructAll' });
  check('C3 panicking constructAll answers not ok', !st2.ok);
  await waitForRebuild(beforeEdit);
  check('C3 typical save: state equals the one before the panicking edit', (await fp()) === c2);
  const st3 = await page.evaluate(() => window.tw.client.edit({ op: 'constructAll' }));
  check('C4 constructAll works after the panic', st3.ok, JSON.stringify(st3.issues));
  check('C4 cash fell', JSON.parse(await fp()).cash < JSON.parse(c2).cash);
  const und = await page.evaluate(() => window.tw.client.edit({ op: 'undo' }));
  check('C5 undo after a rebuild is a refusal or fine (no crash)', typeof und.ok === 'boolean');
  // the clock runs on after a rebuild
  await demandFinal(page, { timeout: 240000 });
  const t0 = await page.evaluate(() => { window.tw.clock.setRunning(true); return window.tw.clock.now(); });
  await settle(4000);
  check('C6 demand final again and the game clock advances', (await page.evaluate(() => window.tw.clock.now())) > t0);
  check('no page errors', pageErrors.length === 0, pageErrors.slice(0, 3).join(' | '));
  const unexpected = consoleErrors.filter((t) => !/Rust panic in/.test(t));
  check('no other console errors', unexpected.length === 0, unexpected.slice(0, 3).join(' | '));
} finally {
  await close();
}
console.log(fails ? `${fails} FAILED` : 'ALL PASS');
process.exit(fails ? 1 : 0);
