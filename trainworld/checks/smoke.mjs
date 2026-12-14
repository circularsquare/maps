// The standing smoke check (T-329): run on master after a batch lands and before a publish, not in agent trees. Prints one PASS or FAIL line per check
// and exits 1 if any failed. A few minutes.
//   node trainworld/checks/smoke.mjs [url]       (from the maps root)
// With no url it starts its own Vite (checks/dev-nowatch.mjs, port SMOKE_PORT or 6190) and stops it
// at the end; or pass a running one, e.g. http://localhost:8800/trainworld/ for the served build.
// Headless Chrome with a throwaway profile (deleted afterwards; a WARN line when over 20 tw-* folders
// older than a day sit in the temp folder); Playwright from PLAYWRIGHT_MODULE,
// else `playwright`, else the npx cache.
//
// Browser: a plain load with no saved game shows the new game sheet, which starts a game with Homes on in a fresh profile, whose tutorial asks for Destinations next (T-677, T-1441, T-2685); a ?new=1 game
// (no menu) loads; in another ?new=1 game a line over dead space and one in Tokyo reach a final (T-845); the real save (T-007-real-nyc.save) imported into it has 109 lines,
// 1,756 stations and about 4,510.3 km of track; demand reaches a final result; Homes draws local
// bubbles in the bare new game and on the real save (T-994); a click on a station
// and on a train picks them; with phone settings (intercity trips off, one worker) two long lines in a sandbox game leave demand running (T-4372); no console or page error, no GL error. Node: picking-stacking, station-geometry, preview-strokes, station-complexes, removed-zone-ids (no zone ever shipped is lost), t5495-clock-msg-table, and the others in the list
// below; loan-schedule runs with --experimental-strip-types (it imports app .ts).
import { spawn, spawnSync } from 'node:child_process';
import { readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { GAME_NAVIGATION, HERE, MAPS, REAL_SAVE, NOISE, SMOKE_FIGURES, staleTempProfiles, launchChrome, collectErrors, importSave, keepLegacyButton, demandFinal, acrossLine, buildLine, startVite } from './lib.mjs';
import { PROFILES_PER_LINE } from './lib/profiles.mjs';

const EXPECT = { lines: 109, stations: 1756, trackKm: 4510.3, kmTolerance: 1 };
// a glyph range glyphs.py leaves out on purpose: its 404 makes MapLibre draw the codepoints locally
const GLYPH_404 = /\/fonts\/[^/]+\/\d+-\d+\.pbf$/;

const results = [];
const report = (name, ok, detail = '') => {
  results.push(ok);
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`);
};
const t0 = Date.now();
const secs = () => ((Date.now() - t0) / 1000).toFixed(0) + ' s';

function runNode(file, flags = [], args = []) {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [...flags, join(HERE, file), ...args], { cwd: MAPS, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    let out = '';
    child.stdout.on('data', (d) => { out += d; });
    child.stderr.on('data', (d) => { out += d; });
    child.on('close', (code) => resolve({ code, out }));
  });
}

/** the last meaningful line of a failed check's output (bundled code comes out as huge data: urls) */
const tail = (out) => out.split('\n').filter((l) => l.trim() && !l.startsWith('data:') && l.length < 400).slice(-3).join(' | ');

/** T-1135: figures of this run by url, for checks that compare against the data as it is now
 * (t883's default-fare rail trips) */
async function saveFigure(base, figures) {
  let all = {};
  try { all = JSON.parse(await readFile(SMOKE_FIGURES, 'utf8')); } catch { /* none yet */ }
  all[base.replace(/\/?$/, '/')] = { ...figures, at: new Date().toISOString() };
  await writeFile(SMOKE_FIGURES, JSON.stringify(all, null, 1) + '\n');
}

const NYC = [-73.985, 40.758];
/** T-994: Homes turned on at city zoom draws the local bubbles; Homes off again after. The discs
 * drawn, or 0 when none came within 60 s. */
async function homesDrawn(page, at) {
  const before = await page.evaluate((c) => {
    window.tw.selection.value = null;
    window.tw.map.jumpTo({ center: c, zoom: 12 });
    window.tw.display.value = { ...window.tw.display.peek(), commuters: true, commuterEnd: 'home' };
    return window.twViews.overlay.draws;
  }, at);
  try {
    await page.waitForFunction((before) => {
      const o = window.twViews.overlay, p = window.twViews.stats.commuters.probe?.();
      return o.draws > before && o.discsDrawn > 0 && !!p && p.levels.some((l) => l.discs.length > 0);
    }, before, { timeout: 60000, polling: 250 });
    return await page.evaluate(() => window.twViews.overlay.discsDrawn);
  } catch {
    return 0;
  } finally {
    await page.evaluate(() => { window.tw.display.value = { ...window.tw.display.peek(), commuters: false }; });
  }
}

/** T-4372: phone settings (intercity trips off, one solving worker), long lines in a sandbox New York game. With no market
 * part every edit that reaches a window (a run of 20+ minutes beside a kept city) once threw in the demand worker (T-4367,
 * 'o.beside'), which the computer defaults never reach. Two lines far apart, the second 33 minutes long, fail it the way the
 * game does: the worker's error, then 'Demand stopped' and no figures. About 25 s. */
async function phoneLongLines(ctx, BASE, sep, errors) {
    const phone = await ctx.newPage();
    collectErrors(phone, errors, NOISE, GLYPH_404);
    try {
      const t = Date.now();
      await phone.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', display: { dayShown: 'weekday', intercityTrips: false, cores: 1 }, v: 2 })); } catch {} });
      await phone.goto(`${BASE}${sep}debug=1&new=1&city=nyc&mode=sandbox&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
      await phone.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
      const set = await phone.evaluate(() => ({ off: !window.tw.display.value.intercityTrips, cores: window.tw.display.value.cores }));
      if (!set.off || set.cores !== 1) throw new Error(`phone settings not applied (${JSON.stringify(set)})`);
      const failedOrFinal = (want) => phone.waitForFunction((want) => {
        const d = window.twDemand, v = d.view();
        return String(d.client.status).startsWith('failed') || !!document.querySelector('.demand-stopped-note') || (v && v.final && v.lines.size === want && !d.client.waiting);
      }, want, { timeout: 120000, polling: 250 });
      const wait = { route: 300, station: 150, settle: 300 };
      for (const [k, pts] of [[[-73.90, 40.93], [-73.95, 41.30], [-73.93, 41.70], [-73.80, 42.10], [-73.76, 42.65]], [[-73.69, 42.64], [-73.72, 42.85], [-73.77, 43.08], [-73.78, 43.35]]].entries()) {
        const r = await buildLine(phone, pts, { name: 'Phone ' + (k + 1), trains: [6, 4, 3], wait });
        if (!r?.ok) throw new Error(`line ${k + 1} not built (${(r?.issues ?? []).join(', ')})`);
        await failedOrFinal(k + 1);
        const s = await phone.evaluate(() => ({ status: String(window.twDemand.client.status), stopped: !!document.querySelector('.demand-stopped-note'), lines: window.twDemand.view()?.lines.size ?? 0 }));
        if (s.status.startsWith('failed') || s.stopped) throw new Error(`Demand stopped after line ${k + 1}: ${s.status}`);
      }
      report('phone settings, long lines', true, `(intercity trips off, 1 worker, 2 lines, ${((Date.now() - t) / 1000).toFixed(0)} s)`);
    } catch (e) {
      report('phone settings, long lines', false, e.message.split('\n')[0]);
    } finally {
      await phone.close();
    }
}

async function browserChecks(BASE) {
  const { ctx, close } = await launchChrome({ prefix: 'tw-smoke-' });
  const errors = [];
  try {
    if (process.env.SMOKE_ONLY === 'phone') { await phoneLongLines(ctx, BASE, BASE.includes('?') ? '&' : '?', errors); report('no console errors', errors.length === 0, errors.length ? `(${errors.length}: ${errors.slice(0, 3).join(' | ').slice(0, 400)})` : ''); return; }
    const page = await ctx.newPage();
    // dayShown weekday: the demand final is a weekday's, so figures compare across runs (the default view is the average day)
    await page.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', display: { dayShown: 'weekday' }, v: 2 })); } catch {} });
    collectErrors(page, errors, NOISE, GLYPH_404);
    // T-2631: a market pack the workers refuse is only a console warning, so a page whose registry.json and
    // market-rows.json are out of step with data/packs would run with no regional market and pass
    const refused = [];
    page.on('console', (m) => { if (m.type() === 'warning' && /^demand: .*pack \S+ would not open/.test(m.text())) refused.push(m.text().replace(/^demand: /, '')); });
    // SMOKE_BREAK_MARKET=<zone> serves a copy of market-rows.json whose zone has one zone, to prove the check
    // fails (nothing on disk changes)
    if (process.env.SMOKE_BREAK_MARKET) {
      const zone = process.env.SMOKE_BREAK_MARKET;
      const rows = JSON.parse(await readFile(join(MAPS, 'trainworld/app/src/game/market-rows.json'), 'utf8'));
      rows[zone].zones = 1;
      const body = JSON.stringify(rows);
      await page.route('**/market-rows.json*', (route) => route.fulfill({ contentType: 'application/json', body }));
    }
    const sep = BASE.includes('?') ? '&' : '?';

    // 0. the start menu (T-677): a plain load waits on it with no worker started; New game starts one
    try {
      await page.goto(`${BASE}${sep}debug=1&v=${Date.now()}`, GAME_NAVIGATION);
      await page.waitForSelector('.start-menu .new-game', { timeout: 60000 });
      // The menu preloads both worker scripts into the browser cache.
      const before = page.workers().filter((w) => /(?:clock|demand)\.worker/.test(w.url())).length;
      // T-1441: with no saved game the menu opens on the new game sheet; a normal game in New York
      await page.click('.start-menu .new-game-cities [data-city="nyc"]');
      await page.click('.start-menu .new-game .start-new');
      await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client && !document.querySelector('.start-menu'), undefined, { timeout: 180000 });
      const n = await page.evaluate(() => window.tw.world.value.save.stations.length);
      const bubbles = await page.evaluate(() => window.tw.display.value.commuters && window.tw.display.value.commuterEnd === 'home');
      report('start menu', before === 0 && n === 0 && bubbles, `(${before} workers before the pick, ${n} stations after New game, Homes ${bubbles ? 'on' : 'off'})`);
    } catch (e) {
      report('start menu', false, e.message.split('\n')[0]);
    }

    // 1. a new game
    try {
      await page.goto(`${BASE}${sep}debug=1&new=1&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
      await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
      await page.waitForTimeout(2000);
      const n = await page.evaluate(() => ({ lines: window.tw.world.value.save.lines.length, stations: window.tw.world.value.save.stations.length }));
      report('new game loads', n.lines === 0 && n.stations === 0, `(${n.lines} lines, ${n.stations} stations, ${secs()})`);
    } catch (e) {
      report('new game loads', false, e.message.split('\n')[0]);
      return;
    }
    // 1a. T-994: Homes draws the local bubbles in a city no station reaches
    const bare = await homesDrawn(page, NYC);
    report('homes bubbles, bare city', bare > 0, `(${bare.toLocaleString('en-US')} discs)`);

    // 1b. T-845: new games away from New York reach a final: a line over dead space (no zone reaches
    // it, the view there too), then one in Tokyo; on a page of their own, so the real save's solve
    // below opens only what it did before
    const far = await ctx.newPage();
    collectErrors(far, errors, NOISE, GLYPH_404);
    try {
      await far.goto(`${BASE}${sep}debug=1&new=1&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
      await far.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 180000 });
      const got = [];
      for (const [name, at] of [['dead space', [-98.0, 38.5]], ['Tokyo', [139.70, 35.69]]]) {
        const t = Date.now();
        await far.evaluate((c) => void window.tw.map.jumpTo({ center: c, zoom: 12 }), at);
        if ((await acrossLine(far, at)) === null) throw new Error(`no line built in ${name}`);
        const want = got.length + 1;
        await far.waitForFunction((want) => {
          const d = window.twDemand, s = d.log.findLast((x) => !d.client.fversions?.has(x.version)), v = d.view();
          return String(d.client.status).startsWith('failed') || (s && v && v.version === s.version && v.final && v.lines.size === want);
        }, want, { timeout: 90000, polling: 250 });
        const v = await far.evaluate(() => { const d = window.twDemand, v = d.view(); return { status: String(d.client.status), riders: [...v.lines.values()].map((l) => Math.round(l.ridersPerDay)) }; });
        if (v.status.startsWith('failed')) throw new Error(`${name}: ${v.status}`);
        got.push(`${name} ${((Date.now() - t) / 1000).toFixed(1)} s, riders ${v.riders.at(-1).toLocaleString('en-US')}`);
      }
      const riders = await far.evaluate(() => [...window.twDemand.view().lines.values()].map((l) => l.ridersPerDay));
      report('far new game final', riders.length === 2 && riders.some((r) => r === 0) && riders.some((r) => r > 0), `(${got.join('; ')})`);
    } catch (e) {
      report('far new game final', false, e.message.split('\n')[0]);
    } finally {
      await far.close();
    }

    // 2. the real save, imported into that game
    try {
      await importSave(page, await readFile(REAL_SAVE));
      await page.waitForFunction(() => window.tw.client.lastLoad?.from === 'file' && window.tw.world.value.save.lines.length > 0, undefined, { timeout: 120000 });
      await page.waitForTimeout(1000);
      const m = await page.evaluate(() => {
        const w = window.tw.world.value;
        return { lines: w.save.lines.length, stations: w.save.stations.length, trackKm: w.edges.reduce((s, e) => s + e.lengthM, 0) / 1000 };
      });
      const ok = m.lines === EXPECT.lines && m.stations === EXPECT.stations && Math.abs(m.trackKm - EXPECT.trackKm) < EXPECT.kmTolerance;
      report('real save counts', ok, `(${m.lines} lines, ${m.stations.toLocaleString('en')} stations, ${m.trackKm.toFixed(1)} km; want ${EXPECT.lines}, ${EXPECT.stations}, ${EXPECT.trackKm})`);
    } catch (e) {
      report('real save counts', false, e.message.split('\n')[0]);
      return;
    }

    // 3. demand reaches a final result for that network
    try {
      await demandFinal(page, { polling: 250, lines: 100 });
      const v = await page.evaluate(() => {
        const v = window.twDemand.view();
        // boardings by purpose (T-389): the commute's share of all boardings
        const by = {};
        for (const [k, p] of v.purposes ?? []) by[k] = [...p.lines.values()].reduce((s, l) => s + l.ridersPerDay, 0);
        const all = Object.values(by).reduce((s, x) => s + x, 0);
        return { lines: v.lines.size, rail: v.railTripsPerDay, round: v.round, work: all > 0 ? (by.work ?? 0) / all : NaN, longer: all > 0 ? (by.longer ?? 0) / all : NaN };
      });
      report('demand final', v.rail > 0, `(round ${v.round}, ${v.lines} lines, ${Math.round(v.rail).toLocaleString('en-US')} rail trips a day, ${(100 * v.work).toFixed(0)}% of boardings commutes, ${(100 * v.longer).toFixed(2)}% regional, the rest everyday, ${secs()})`);
      await saveFigure(BASE, { realRail: Math.round(v.rail) }).catch((e) => console.log(`  smoke-figures.json not written: ${e.message}`));
    } catch (e) {
      report('demand final', false, e.message.split('\n')[0]);
    }
    // 3b. T-994: and in a city with lines
    const built = await homesDrawn(page, NYC);
    report('homes bubbles, real save', built > 0, `(${built.toLocaleString('en-US')} discs)`);

    await phoneLongLines(ctx, BASE, sep, errors);

    // The save update can cover both click targets. The served build exposes no /src modules.
    await page.waitForFunction(() => document.querySelector('dialog.confirmation[open]') ||
      (!window.tw.clock.held.peek() && !document.querySelector('.loading-card')));
    const keep = keepLegacyButton(page);
    if (await keep.isVisible()) await keep.click();

    // 4. a click on a station picks it: stations with no other station within 400 m, at zoom 16
    try {
      const cands = await page.evaluate(() => {
        const st = window.tw.world.value.save.stations, out = [];
        const m = (a, b) => Math.hypot((a.lng - b.lng) * 84000, (a.lat - b.lat) * 111000);
        for (let i = 0; i < st.length && out.length < 6; i += 37) {
          if (!st.some((o) => o !== st[i] && m(o, st[i]) < 400)) out.push({ id: st[i].id, lng: st[i].lng, lat: st[i].lat });
        }
        return out;
      });
      let got = null;
      for (const c of cands) {
        await page.evaluate((c) => { window.tw.selection.value = null; window.tw.map.jumpTo({ center: [c.lng, c.lat], zoom: 16 }); }, c);
        await page.waitForTimeout(800);
        const box = await page.evaluate((c) => { const r = window.tw.map.getContainer().getBoundingClientRect(), p = window.tw.map.project([c.lng, c.lat]); return [r.left + p.x, r.top + p.y]; }, c);
        await page.mouse.click(box[0], box[1]);
        await page.waitForTimeout(300);
        const sel = await page.evaluate(() => window.tw.selection.value);
        if (sel?.kind === 'station' && sel.station === c.id) { got = c.id; break; }
      }
      report('station click', !!got, got ? `(station ${got})` : `(none of ${cands.length} picked)`);
    } catch (e) {
      report('station click', false, e.message.split('\n')[0]);
    }

    // 5. a click on a train picks it: the clock paused at 08:30, trains from the GPU's own positions
    try {
      await page.evaluate(() => {
        const tw = window.tw;
        tw.clock.setRunning(false);
        tw.clock.set(Math.floor(tw.clock.now() / 86400) * 86400 + 8.5 * 3600);
        tw.selection.value = null;
        tw.overlay.invalidate();
      });
      await page.waitForFunction(() => window.tw.renderer.tripCount > 0, undefined, { timeout: 60000 });
      let got = null, tried = 0;
      for (let k = 0; k < 8 && !got; k++) {
        const target = await page.evaluate(({ k, perLine }) => {
          const tw = window.tw, r = tw.renderer, gpu = r.probe(tw.clock.now()), a = r.net?.anchor ?? tw.anchor();
          const live = [];
          for (let i = 0; i < r.tripCount; i++) if (gpu[i * 2] < 1e8) live.push(i);
          const i = live[Math.floor((live.length * (k + 0.5)) / 8)];
          if (i === undefined) return null;
          const [lng, lat] = tw.toLngLat(gpu[i * 2], gpu[i * 2 + 1], a);
          return { lng, lat, line: Math.floor(r.trips[i * 2] / perLine) };
        }, { k, perLine: PROFILES_PER_LINE });
        if (!target) break;
        tried++;
        await page.evaluate((t) => { window.tw.selection.value = null; window.tw.map.jumpTo({ center: [t.lng, t.lat], zoom: 16 }); window.tw.overlay.invalidate(); }, target);
        await page.waitForTimeout(800);
        // the train where it is now (the clock is paused, so it has not moved)
        const xy = await page.evaluate((t) => { const r = window.tw.map.getContainer().getBoundingClientRect(), p = window.tw.map.project([t.lng, t.lat]); return [r.left + p.x, r.top + p.y]; }, target);
        await page.mouse.click(xy[0], xy[1]);
        await page.waitForTimeout(300);
        const sel = await page.evaluate(() => window.tw.selection.value);
        // A station beneath the train can win the pick. Keep trying until a train wins.
        if (sel?.kind === 'train') got = sel.line;
      }
      report('train click', !!got, got ? `(a train of line ${got})` : `(none of ${tried} picked)`);
    } catch (e) {
      report('train click', false, e.message.split('\n')[0]);
    }

    // 6. GL and console
    const gl = await page.evaluate(() => window.tw.renderer.gl?.getError?.() ?? -1).catch(() => -2);
    report('no GL error', gl === 0, gl === 0 ? '' : `(getError ${gl})`);
    report('market and city packs open', refused.length === 0, refused.length ? `(${[...new Set(refused)].slice(0, 3).join(' | ').slice(0, 400)}; registry.json and market-rows.json may be out of step with data/packs)` : '');
    report('no console errors', errors.length === 0, errors.length ? `(${errors.length}: ${errors.slice(0, 3).join(' | ').slice(0, 400)})` : '');
  } finally {
    await close();
  }
}

const given = process.argv[2];
let vite = null;
try {
  // T-1213: Chrome profiles an older check left in the temp folder (23.9 GB once filled the disk)
  const stale = await staleTempProfiles();
  if (stale > 20) console.log(`WARN  ${stale} tw-* folders over a day old in ${tmpdir()}: old check profiles, safe to delete`);
  // T-2831: the Node checks read the working tree, not the build under test, so on 8800 they only repeat the dev pass
  const only = process.env.SMOKE_ONLY === 'phone';
  const served = only || /:8800\b/.test(given ?? '');
  if (served && !only) console.log('      Node checks skipped: they read the working tree, not the build on 8800');
  for (const f of served ? [] : ['picking-stacking.mjs', 'station-geometry.mjs', 'preview-strokes.mjs', 'station-complexes.mjs', 'removed-zone-ids.mjs', ['incremental-complexes.mjs', 'args:5'], 'incremental-labels.mjs', 'incremental-strokes.mjs', 'incremental-state-rows.mjs', 'recent-builds-lod.mjs', 'fare-multiplier.mjs', ['loan-schedule.mjs', '--experimental-strip-types'], ['load-bar-model.mjs', '--experimental-strip-types'], ['demand-local-steps.mjs', '--experimental-strip-types'], ['i18n.mjs', '--experimental-strip-types'], 'shader-varyings.mjs', 't5495-clock-msg-table.mjs']) {
    // 'args:x' entries go after the file (incremental-complexes gets 5 seeds here; its default is 30)
    const [file, ...rest] = [f].flat();
    const r = await runNode(file, rest.filter((x) => !x.startsWith('args:')), rest.filter((x) => x.startsWith('args:')).map((x) => x.slice(5)));
    report(file.replace('.mjs', ''), r.code === 0, r.code === 0 ? '' : tail(r.out));
  }
  if (!served) {
    // T-2854: a wiki figure whose constant changed or went
    const w = spawnSync('python', [join(HERE, '..', 'tools', 'wiki_build.py'), '--check'], { cwd: MAPS, encoding: 'utf8', windowsHide: true });
    report('wiki figures', w.status === 0, w.status === 0 ? '' : (w.stderr || w.error?.message || '').slice(0, 400));
  }
  if (!given) vite = await startVite(Number(process.env.SMOKE_PORT ?? 6190));
  const base = given ?? vite.url;
  console.log(`      browser checks on ${base}`);
  // T-2399: the world run's browser check (city-browser.mjs, through pack_gate) on one small shipped zone, so an app
  // change that breaks it shows here and not as a gate that waits 300 s a zone and parks them
  if (!served && !only && !process.env.SMOKE_NO_ZONE) {
    const zone = process.env.SMOKE_ZONE ?? 'mcu';
    const z = spawnSync(join(MAPS, 'venv', 'Scripts', 'python.exe'), ['-I', join(HERE, 'pack_gate.py'), zone, '--browser-only', '--out', join(tmpdir(), 'tw-smoke-zone')],
      { cwd: MAPS, encoding: 'utf8', windowsHide: true, env: { ...process.env, BASE: base.replace(/\/$/, ''), WORKERS: '1' } });
    report('gate browser check on ' + zone, z.status === 0, z.status === 0 ? '' : tail((z.stdout || '') + (z.stderr || '')));
  }
  await browserChecks(base);
} catch (e) {
  report('smoke check ran', false, e.message.split('\n')[0]);
} finally {
  if (vite) vite.child.kill();
}
const failed = results.filter((ok) => !ok).length;
console.log(failed ? `SMOKE FAILED: ${failed} of ${results.length} checks, ${secs()}` : `SMOKE PASSED: ${results.length} checks, ${secs()}`);
process.exit(failed ? 1 : 0);
