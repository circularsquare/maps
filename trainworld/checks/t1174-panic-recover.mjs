// T-1174: a demand worker whose WASM panics is replaced, reopens what it held, and the solve is sent
// again; the figures come out as before. On the typical save: a panic in an idle solving worker (the
// pair of errors T-1174 saw: a swallowed panic, then "recursive use of an object"), one in a solving
// worker in the whole solve after a train count edit is undone (an edit's local solve never reaches the test
// panic), and one in the aux worker; after each, the weekday's rail trips a day must match the first result
// to the trip, a station click must still be answered, and no console error (one is "periods with
// different corridor tables").
// Usage (maps root): node trainworld/checks/t1174-panic-recover.mjs [dev server url]. About 3 minutes.
// Dev server only: `debugPanic` is compiled out of a production build.
import { readFile } from 'node:fs/promises';
import { GAME_NAVIGATION, NOISE, launchChrome, collectErrors, importSave, demandFinal, finalInPage } from './lib.mjs';
import { playerSave } from './lib/player-saves.mjs';
import { progress } from './lib/progress.mjs';

const BASE = process.argv[2] ?? 'http://localhost:6174/';
let failed = 0;
const report = (name, ok, detail = '') => { if (!ok) failed++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`); };
const count = (n) => n.toLocaleString('en-US');

// two solving workers, so a replaced one solves beside one that kept its results
process.env.TW_CORES_MIN ??= '3';
const { ctx, close } = await launchChrome({ prefix: 'tw-t1174-' });
const errors = [], warnings = [];
try {
  const page = await ctx.newPage();
  await page.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', display: { dayShown: 'weekday' }, v: 2 })); } catch {} });
  collectErrors(page, errors, NOISE, /glyphs/);
  page.on('console', (m) => { if (m.type() === 'warning' && /panicked/.test(m.text())) warnings.push(m.text()); });
  // (every zone fine: one opened coarse goes fine when edited, which moves its figures with no panic)
  await page.goto(`${BASE}${BASE.includes('?') ? '&' : '?'}debug=1&new=1&city=nyc&paused=1&lod=fine&v=${Date.now()}`, GAME_NAVIGATION);
  await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
  await importSave(page, await readFile(playerSave('typical')));
  await page.waitForFunction(() => window.tw.client.lastLoad?.from === 'file' && window.tw.world.value.save.lines.length > 0, undefined, { timeout: 120000 });

  // Whole results only: an edit's own are local until the idle refresh, which a replaced worker's solve can bring forward.
  // So the refresh is asked for as soon as it is owed. A final can precede the workers' `done`, which says whether it is.
  const settle = async (after, replacements = 0) => {
    const status = progress('waiting for whole trips', { sample: () => page.evaluate(finalInPage, { describe: true }) });
    try {
      await page.waitForFunction(([after, replacements]) => {
        const { client } = window.twDemand, v = window.twDemand.view();
        if (String(client.status).startsWith('failed')) return true;
        if (!v?.final || v.version !== client.cur?.version || v.version <= after || client.waiting ||
          client.memCtrl.respawn.size || client.memCtrl.solving()) return false;
        if (!client.pub.refreshOwed()) return client.memCtrl.respawns >= replacements;
        client.pub.refreshNow();
        return false;
      }, [after, replacements], { timeout: 300000, polling: 250 });
    } finally { status.done(); }
    return state();
  };
  let station = null;
  const state = async () => {
    const now = await page.evaluate(async (known) => {
      const d = window.twDemand, v = d.view();
      // a save with several cities holds stations the viewed city's solve does not have: the first that answers is kept
      let station = null;
      for (const id of known ? [known] : window.tw.world.value.save.stations.map((s) => s.id)) if (await d.stationRiders(id)) { station = id; break; }
      return { version: v.version, rail: Math.round(v.railTripsPerDay), status: String(d.client.status), workers: d.client.computeN, station };
    }, station);
    station ??= now.station;
    return now;
  };

  await demandFinal(page, { polling: 250, lines: 0 });
  const first = await settle(0);
  report('station answered before any panic', !!first.station);
  if (first.workers < 2) throw new Error(`${first.workers} solving worker, and the check needs 2: give it 3 cores`);
  console.log(`      first result: ${count(first.rail)} rail trips a day, version ${first.version}, ${first.workers} solving workers`);

  // the busiest line's train count, and two more trains at each level: an edit whose solve steps
  // (a solve of an unchanged network keeps every cluster and steps nothing)
  const line = await page.evaluate(() => {
    const w = window.tw.world.value;
    const ls = w.save.lines.filter((l) => w.lineStats[l.id]?.status === 'running' && !w.lineStats[l.id].autoS);
    ls.sort((a, b) => w.lineStats[b.id].trainsNeeded[1] - w.lineStats[a.id].trainsNeeded[1]);
    return { id: ls[0].num, trains: w.lineStats[ls[0].id].trainsNeeded };
  });
  const edit = async (op) => {
    if (!await page.evaluate((op) => window.tw.client.edit(op).then((r) => r.ok), op)) throw new Error(`refused: ${JSON.stringify(op)}`);
  };

  let last = first;
  const recovers = async (name, worker, when, act) => {
    const t = Date.now(), seen = warnings.length;
    const replacements = await page.evaluate(() => window.twDemand.client.memCtrl.respawns + 1);
    await page.evaluate(([i, when]) => window.twDemand.client.debugPanic(i, when), [worker, when]);
    await act?.();
    const now = await settle(last.version, replacements);
    const same = now.rail === first.rail, warned = warnings.slice(seen).join(' | ');
    report(name, same && !now.status.startsWith('failed') && !!now.station && /test panic \(T-1174\)/.test(warned),
      `(${count(now.rail)} rail trips a day, want ${count(first.rail)}, version ${now.version}, station answered ${!!now.station}, ${((Date.now() - t) / 1000).toFixed(1)} s; ${warned.slice(0, 220)})`);
    if (!same) console.log(await page.evaluate(() => {
      const { log, client } = window.twDemand;
      return `      zones ${JSON.stringify(client.levels.lodState())}\n` + log.map((s) => `      version ${s.version}: refresh ${!!s.refresh}, ended local ${!!s.endLocal}, local periods held by worker ${JSON.stringify(s.localHeld)}, periods kept and solved ${JSON.stringify(s.periods)}`).join('\n');
    }));
    last = now;
  };

  await recovers('idle worker 0, swallowed panic then recursive use', 0, 'now');

  await edit({ op: 'setTrainCount', line: line.id, trains: line.trains.map((n) => n + 2) });
  last = await settle(last.version);
  console.log(`      line ${line.id} with two more trains: ${count(last.rail)} rail trips a day`);
  // the edited line's own city: the solve after the undo steps no other, so another's worker might never panic
  const held = await page.evaluate((num) => {
    const { client } = window.twDemand, { lines, stations } = client.cur.svc;
    const id = window.tw.world.value.save.lines.find((l) => l.num === num).id, stops = new Set(lines.find((l) => l.id === id).stops);
    for (const { zone } of stations.filter((s) => stops.has(s.id))) if (client.placedHolders(zone).length) return { city: zone, worker: client.placedHolders(zone)[0] };
    return null;
  }, line.id);
  if (!held) throw new Error(`no worker holds a city on line ${line.id}`);
  // (undone, not set back: three counts set on a line of four or five rows overwrite its midday and afternoon ones)
  await recovers(`${held.city} worker ${held.worker} mid-solve`, held.worker,'solve', () => edit({ op: 'undo' }));

  // the aux worker may hold no zone on this save, and the test panic needs one: the viewed city's bubble copy
  const [viewed, copied] = await page.evaluate(async () => { const city = window.twDemand.activeCity.peek(); return [city, await window.twDemand.client.packs.bubbleCopy(city)]; });
  if (!copied) throw new Error(`the aux worker could not open ${viewed}, the viewed city`);
  await recovers('aux worker', first.workers, 'now');

  report('no console errors', errors.length === 0, errors.slice(0, 5).join(' | '));
} catch (e) {
  report('ran to its end', false, `${e.message.split('\n')[0]}; ${errors.slice(0, 5).join(' | ')}`);
} finally {
  await close();
}
console.log(failed ? `T1174 FAILED: ${failed}` : 'T1174 PASSED');
process.exit(failed ? 1 : 0);
