// T-2233: passing tracks on the map. A new sandbox game with T-2228's test line (180 km of high-speed
// track, 7 stations 30 km apart, a local at all of them and an express at A, D and G, both every 10
// minutes) with passing tracks at B to F, run 2 game hours at 60x with the whole line in view. Every
// frame each train is placed as drawn (its lag included). An express may pass a local only where the
// local stands on a passing station's outer track (one it stops at and the express runs through or,
// faster, stops at on the running track beside it, T-2248, as the guard's rule), and two trains on one
// run are never drawn overlapping anywhere else. A spur 280 m past E shortens E's outer track's lead
// there (T-2248): every outer track ends back on the running track. Then zoom 15
// shots of E, light and dark, with an express passing a local standing there, in
// artifacts/trainworld/t2233/. T-3346 stage 2: each local leaves a passing station at least 60 s
// (`PASS_CLEAR_S`) after the express that passed it, in the timetable (positions with no lag) and as
// drawn; other headways (local, express, s) for its 30/10 and 10/30. T-3929, T-3931: with `--count`
// the two numbers are train counts (lines set by count, which drift against each other). From the
// maps root:
//   node trainworld/checks/t2233-passing-map.mjs [url] [hours] [local s] [express s] [--count]
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { GAME_NAVIGATION, ARTIFACTS, launchChrome, collectErrors } from './lib.mjs';

const OUT = join(ARTIFACTS, 't2233');
await mkdir(OUT, { recursive: true });
const COUNT = process.argv.includes('--count');
const argv = process.argv.filter((a) => a !== '--count');
const url = argv[2] ?? 'http://localhost:6187/';
const HOURS = Number(argv[3] ?? 2);
const HW = [Number(argv[4] ?? 600), Number(argv[5] ?? 600)];
const TAG = COUNT ? `-count-${HW[0]}-${HW[1]}` : HW[0] === 600 && HW[1] === 600 ? '' : `-${HW[0] / 60}-${HW[1] / 60}`;
/** as overtake.rs: a local leaves this long after the express passing it; frames are a few game
 * seconds apart at 60x, and the express's middle passes the local's a little before the station */
const PASS_CLEAR_S = 60, CLEAR_SLACK_S = 8;
let fail = 0;
const check = (ok, what) => { console.log(`${ok ? 'PASS' : 'FAIL'} ${what}`); if (!ok) fail++; };

const LAT = 40.3, LNG0 = -79.6, N = 7, STEP_KM = 30, KM = 1 / (111.32 * Math.cos((LAT * Math.PI) / 180));
const PTS = Array.from({ length: N }, (_, k) => [LNG0 + k * STEP_KM * KM, LAT]);
/** a passing station's 4-track zone reaches ~250 m each side of the station centre */
const PASS_ZONE_M = 400;

const chrome = await launchChrome({ prefix: 'tw-t2233-', size: [3700, 700] });
const errors = [];
try {
  const page = await chrome.ctx.newPage();
  await page.addInitScript(() => { try { localStorage.setItem('trainworld-ui', JSON.stringify({ shade: 'light', v: 2 })); } catch {} });
  collectErrors(page, errors);
  await page.goto(`${url}?debug=1&new=1&paused=1&demandWorkers=1`, GAME_NAVIGATION);
  await page.waitForFunction(() => window.tw?.world?.value && window.tw?.client, undefined, { timeout: 180000 });
  await page.evaluate(() => window.tw.client.post({ kind: 'sandbox' }));
  await page.waitForTimeout(1000);
  const built = await page.evaluate(async ([PTS, HW, COUNT]) => {
    const { TRACK_SPECS } = await import('/src/game/trackSpecs.ts');
    const tw = window.tw, c = tw.client;
    const pause = (ms) => new Promise((d) => setTimeout(d, ms));
    const xy = PTS.map(([lng, lat]) => { const p = tw.lngLatToPack(lng, lat); return [p.x, p.y]; });
    const near = (p) => { let best = null, bd = 1e12; for (const n of tw.world.value.nodes.values()) { const d = Math.hypot(n.x - p[0], n.y - p[1]); if (d < bd) { bd = d; best = n.id; } } return best; };
    const log = [];
    log.push((await c.edit({ op: 'route', from: { kind: 'free', x: xy[0][0], y: xy[0][1], level: 0 }, to: { kind: 'free', x: xy[1][0], y: xy[1][1], level: 0 }, pis: [], tracks: 2, track: TRACK_SPECS.highSpeed.id, design: 320 }))?.ok);
    for (let k = 2; k < xy.length; k++) {
      await pause(250);
      log.push((await c.edit({ op: 'route', from: { kind: 'node', node: near(xy[k - 1]) }, to: { kind: 'free', x: xy[k][0], y: xy[k][1], level: 0 }, pis: [], tracks: 2, track: TRACK_SPECS.highSpeed.id, design: 320 }))?.ok);
    }
    await pause(500);
    for (const [k, p] of xy.entries()) { log.push((await c.edit({ op: 'addStation', at: { kind: 'node', node: near(p) }, platform: 400, name: 'ABCDEFG'[k] }))?.ok); await pause(150); }
    const stops = xy.map(near);
    // T-2248: a spur leaving 280 m past E towards F, so E's outer track there has 80 m past its
    // 400 m platform to join the running track, short of the 100 m lead
    const ef = tw.world.value.edges.find((e) => (e.a === stops[4] && e.b === stops[5]) || (e.a === stops[5] && e.b === stops[4]));
    const perM = 1 / Math.cos((PTS[4][1] * Math.PI) / 180), E = tw.world.value.nodes.get(stops[4]);
    log.push(!!ef && (await c.edit({ op: 'route', from: { kind: 'edge', edge: ef.id, x: E.x + 280 * perM, y: E.y }, to: { kind: 'free', x: E.x + 280 * perM, y: E.y - 3000 * perM, level: 0 }, pis: [], tracks: 2, track: TRACK_SPECS.regular.id, design: 160 }))?.ok);
    await pause(300);
    log.push((await c.edit({ op: 'constructAll' }))?.ok);
    await pause(600);
    const local = (await c.edit({ op: 'addLine', stops, name: 'Local', colour: '#0a7d3b', autoFast: true })).line;
    await c.edit({ op: 'lineFast', line: local, fast: true });
    const express = (await c.edit({ op: 'copyLine', line: local })).line;
    await c.edit({ op: 'setStops', line: express, stops: [stops[0], stops[3], stops[6]] });
    await c.edit({ op: 'lineFast', line: express, fast: true });
    await c.edit({ op: 'lineLook', line: express, name: 'Express', colour: '#d9467a', letter: 'X' });
    for (const [line, x] of [[local, HW[0]], [express, HW[1]]])
      await c.edit(COUNT ? { op: 'setTrainCount', line, trains: [x, x, 0] } : { op: 'setHeadway', line, seconds: [x, x, 0] });
    log.push((await c.edit({ op: 'stationUpgrade', nodes: stops.slice(1, 6), bit: 8, on: true }))?.ok);
    log.push((await c.edit({ op: 'constructAll' }))?.ok);
    await pause(2500);
    const n = tw.renderer.net, w = tw.world.value;
    const trackCounts = stops.map((s) => Math.max(0, ...w.edges.filter((e) => e.a === s || e.b === s).map((e) => e.tracks ?? 2)));
    const stationS = stops.map((_, k) => k * STEP_KM * 1000);
    return { log, stops, local, express, trackCounts, stationS, cars: [n.lineCars?.[local] ?? 8, n.lineCars?.[express] ?? 8] };
  }, [PTS, HW, COUNT]);
  console.log('built', JSON.stringify(built));
  // the game as built, for a Rust probe of the same timetable (`SAVE_TO=<file>`)
  if (process.env.SAVE_TO) {
    const dl = page.waitForEvent('download', { timeout: 60000 });
    await page.evaluate(() => window.tw.client.post({ kind: 'export' }));
    await writeFile(process.env.SAVE_TO, await readFile(await (await dl).path()));
  }
  check(built.log.every(Boolean), 'the test line was built, a spur 280 m past E, passing tracks at B to F');
  check(built.trackCounts.join(',') === '2,4,4,4,4,4,2', `four tracks at the five middle stations (${built.trackCounts.join(',')})`);

  await page.evaluate(([lng, lat]) => window.tw.map.jumpTo({ center: [lng, lat], zoom: 10.0 }), PTS[3]);
  // (the whole line in the guard's view: it holds only trains in or near it)
  check(await page.evaluate(([a, b]) => { const m = window.tw.map, w = m.getContainer().clientWidth, pa = m.project(a), pb = m.project(b); return [pa.x, pb.x, w, window.innerWidth]; }, [PTS[0], PTS[6]]).then((v) => (console.log('view', JSON.stringify(v)), v[0] > 0 && v[1] < v[2])), 'the whole line is in view');
  await page.waitForTimeout(1500);
  const run = await page.evaluate(async ([HOURS, LINES]) => {
    const tw = window.tw, r = tw.renderer, c = tw.clock;
    const day = Math.floor(c.now() / 86400);
    c.setRunning(false);
    c.set((day + 1 + ((day + 1) % 7 >= 5 ? 2 : 0)) * 86400 + 7 * 3600);
    c.setSpeed(0);
    c.setRunning(true);
    r.guard.resetCounts();
    const t0 = c.now(), w0 = performance.now();
    // per frame: time, then per drawn train [trip, line, run, s, profile, run length, lag]
    const frames = [];
    let error = null;
    await new Promise((done) => {
      const step = () => {
        const t = r.guard.lastTime;
        if (c.now() - t0 > HOURS * 3600 || performance.now() - w0 > 400000) return done();
        if (!(t >= t0) || (frames.length && frames[frames.length - 1][0] === t)) return requestAnimationFrame(step);
        try {
          const n = r.net, trains = [];
          for (let i = 0; i < r.tripCount; i++) {
            const prof = r.trips[i * 2];
            const at = tw.tripAt(n, prof, r.trips[i * 2 + 1] + r.tripsEpoch + r.tripLag(i), t, r.tripEnds ? r.tripEnds[i] + r.tripsEpoch : -Infinity);
            if (!at || !LINES.includes(at.line)) continue;
            // (and where the timetable has it, with no lag)
            const tt = tw.tripAt(n, prof, r.trips[i * 2 + 1] + r.tripsEpoch, t, r.tripEnds ? r.tripEnds[i] + r.tripsEpoch : -Infinity);
            trains.push([i, at.line, at.run, +at.s.toFixed(1), prof, n.meta[prof * 4 + 3], +r.tripLag(i).toFixed(1), tt ? +tt.s.toFixed(1) : null, r.tripBays ? Array.from(r.tripBays.slice(i * 4, i * 4 + 4)) : null, +(r.trips[i * 2 + 1] + r.tripsEpoch).toFixed(1)]);
          }
          frames.push([t, trains]);
        } catch (e) { error = String(e); return done(); }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
    c.setRunning(false);
    return { frames, error, wall: performance.now() - w0, pv: tw.profiles.PROFILE_VARS };
  }, [HOURS, [built.local, built.express]]);
  check(!run.error, `the sampling ran${run.error ? ': ' + run.error : ''}`);
  const f = run.frames;
  const halfOf = (line) => Math.min(Math.max(1, line === built.local ? built.cars[0] : built.cars[1]) * 20) / 2;
  // the passing station (B..F) whose 4-track zone a train is in, or null
  const outer = (x) => {
    const [, , rn, s, , L] = x;
    const d0 = rn === 0 ? s : L - s;
    for (let k = 1; k <= 5; k++) {
      if (Math.abs(d0 - built.stationS[k]) <= PASS_ZONE_M) return built.stops[k];
    }
    return null;
  };
  const besides = (a, b) => { const oa = outer(a), ob = outer(b); return oa !== null && oa === ob && a[1] !== b[1]; };
  // away from the run's ends, where trains turn (they stand there for their next trip)
  const midRun = (x) => x[3] > 1000 && x[3] < x[5] - 1000;
  let overlaps = 0, besideFrames = 0, passes = 0, passesBad = 0, lagMax = 0;
  const bad = [], where = {}, lags = {};
  const nodeName = new Map(built.stops.map((s, k) => [s, 'ABCDEFG'[k]]));
  for (let k = 0; k < f.length; k++) {
    const tr = f[k][1].filter(midRun);
    for (const x of tr) {
      lagMax = Math.max(lagMax, x[6]);
      // where the guard holds a train back from its timetable (s along its run, m), the longest per place
      if (x[6] > 20) { const key = `${x[1] === built.local ? 'local' : 'express'} run ${x[2]} at ${Math.round(x[3] / 1000)} km`; lags[key] = Math.max(lags[key] ?? 0, Math.round(x[6])); }
    }
    for (let a = 0; a < tr.length; a++) for (let b = a + 1; b < tr.length; b++) {
      const x = tr[a], y = tr[b];
      if (x[2] !== y[2]) continue;
      if (Math.abs(x[3] - y[3]) >= halfOf(x[1]) + halfOf(y[1])) continue;
      if (besides(x, y)) { besideFrames++; continue; }
      overlaps++;
      if (bad.length < 10) bad.push({ t: f[k][0], x, y });
    }
    if (!k) continue;
    // an express that was behind a local last frame and is ahead now: where the local is
    const prev = new Map(f[k - 1][1].map((x) => [x[0], x]));
    for (const x of tr) {
      if (x[1] !== built.express) continue;
      const px = prev.get(x[0]);
      if (!px || px[2] !== x[2]) continue;
      for (const y of tr) {
        if (y[1] !== built.local || y[2] !== x[2]) continue;
        const py = prev.get(y[0]);
        if (!py || py[2] !== y[2] || !(px[3] < py[3] && x[3] > y[3])) continue;
        passes++;
        const o = outer(y);
        const name = o === null ? 'none' : nodeName.get(o);
        where[name] = (where[name] ?? 0) + 1;
        if (o === null) { passesBad++; if (bad.length < 10) bad.push({ pass: true, t: f[k][0], x, y }); }
      }
    }
  }
  // T-3346 stage 2: per pass at a passing station, how long after it the local starts on, in the
  // timetable (S = 7) and as drawn (S = 3): the express passing its middle, the local moving 5 m on
  const leaves = (S) => {
    const out = [];
    for (let k = 1; k < f.length; k++) {
      const prev = new Map(f[k - 1][1].map((x) => [x[0], x]));
      for (const x of f[k][1]) {
        const px = prev.get(x[0]);
        if (x[1] !== built.express || !px || px[2] !== x[2] || x[S] === null || px[S] === null) continue;
        for (const y of f[k][1]) {
          const py = prev.get(y[0]);
          if (y[1] !== built.local || y[2] !== x[2] || !py || py[2] !== y[2] || y[S] === null || py[S] === null || !(px[S] < py[S] && x[S] >= y[S])) continue;
          if (!midRun(y)) continue;
          let moved = null;
          for (let j = k; j < f.length && moved === null; j++) {
            const z = f[j][1].find((q) => q[0] === y[0]);
            if (!z || z[S] === null) break;
            if (z[S] > y[S] + 5) moved = f[j][0];
          }
          if (moved !== null) out.push(+(moved - f[k][0]).toFixed(0));
        }
      }
    }
    return out;
  };
  const leaveT = leaves(7), leaveM = leaves(3);
  // which of its timetables (0: the slot's, k: its kth train-by-train version) each run's trips ran
  const vars = {};
  for (const [, tr] of f) for (const x of tr) { const k = `${x[1] === built.local ? 'local' : 'express'} run ${x[2]}`; (vars[k] ??= new Set()).add(x[4] % run.pv); }
  const res = { headways: HW, count: COUNT, vars: Object.fromEntries(Object.entries(vars).map(([k, v]) => [k, [...v].sort((a, b) => a - b)])), leaveTimetable: leaveT, leaveMap: leaveM, frames: f.length, gameHours: f.length ? +((f[f.length - 1][0] - f[0][0]) / 3600).toFixed(2) : 0, wallS: +(run.wall / 1000).toFixed(0), passes, where, passesBad, overlaps, besideFrames, lagMax, lags, bad };
  console.log(JSON.stringify(res));
  await writeFile(join(OUT, `passing-map${TAG}.json`), JSON.stringify(res));
  if (process.env.DUMP) await writeFile(process.env.DUMP, JSON.stringify(f));
  check(res.gameHours >= HOURS * 0.95, `${res.gameHours} game hours sampled over ${f.length} frames`);
  check(passes > 0, `expresses passed locals ${passes} times (${Object.entries(where).map(([k, v]) => `${k} ${v}`).join(', ')})`);
  check(passesBad === 0, `every pass was at a passing station where the local stands on the outer track and the express is on the running track (${passesBad} elsewhere)`);
  check(overlaps === 0, `no two trains on a run drawn through each other (${overlaps} frame pairs; ${besideFrames} beside each other at passing stations)`);
  for (const [what, v] of [['timetable', leaveT], ['map', leaveM]])
    check(v.length > 0 && Math.min(...v) >= PASS_CLEAR_S - CLEAR_SLACK_S, `T-3346: in the ${what} every local leaves ${PASS_CLEAR_S} s after the express passing it (${v.length} passes, soonest ${v.length ? Math.min(...v) : '-'} s)`);

  // zoom 15 at E (or, where no express passes there, the station with the most passes) with an
  // express passing a local standing there: run on until one is
  const shotK = where.E ? 4 : 'ABCDEFG'.indexOf(Object.entries(where).filter(([k]) => k !== 'none').sort((a, b) => b[1] - a[1])[0]?.[0] ?? 'E');
  const E = built.stops[shotK], EN = 'ABCDEFG'[shotK];
  const shotAt = await page.evaluate(async ([LOCAL, EXPRESS, eD]) => {
    const tw = window.tw, r = tw.renderer, c = tw.clock;
    c.setSpeed(0);
    c.setRunning(true);
    const w0 = performance.now();
    const found = await new Promise((done) => {
      const step = () => {
        if (performance.now() - w0 > 150000) return done(null);
        const n = r.net, t = r.guard.lastTime, at = [];
        for (let i = 0; i < r.tripCount; i++) {
          const prof = r.trips[i * 2];
          const a = tw.tripAt(n, prof, r.trips[i * 2 + 1] + r.tripsEpoch + r.tripLag(i), t, r.tripEnds ? r.tripEnds[i] + r.tripsEpoch : -Infinity);
          if (a && (a.line === LOCAL || a.line === EXPRESS)) at.push(a);
        }
        const L = n.meta[0 * 4 + 3];
        const dOf = (a) => (a.run === 0 ? a.s : n.meta[window.tw.profiles.profileOf(a.line, a.run, 0) * 4 + 3] - a.s);
        const loc = at.find((a) => a.line === LOCAL && Math.abs(dOf(a) - eD) < 30);
        const ex = loc && at.find((a) => a.line === EXPRESS && a.run === loc.run && Math.abs(dOf(a) - eD) < 250);
        if (loc && ex) { c.setRunning(false); return done({ x: loc.x, y: loc.y, t, L }); }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
    return found;
  }, [built.local, built.express, built.stationS[shotK] ?? 0]);
  check(!!shotAt, `an express caught passing a local standing at ${EN}${shotAt ? ' at ' + new Date(shotAt.t * 1000).toISOString().slice(11, 19) : ''}`);
  await page.setViewportSize({ width: 1400, height: 900 });
  await page.evaluate(([lng, lat]) => window.tw.map.jumpTo({ center: [lng, lat], zoom: 15 }), PTS[shotK]);
  await page.waitForTimeout(1500);
  for (const sh of ['light', 'dark']) {
    await page.evaluate((x) => { document.documentElement.dataset.shade = x; window.tw.shade.value = x; }, sh);
    await page.waitForTimeout(1200);
    await page.screenshot({ path: join(OUT, `passing-z15${TAG}-${sh}.png`), clip: { x: 300, y: 250, width: 1100, height: 400 } });
  }
  // D close in (T-2248, T-2249): the express stops on the running track, riders on the islands
  // between it and the outer tracks
  await page.evaluate((x) => { document.documentElement.dataset.shade = x; window.tw.shade.value = x; }, 'light');
  await page.evaluate(([lng, lat]) => window.tw.map.jumpTo({ center: [lng, lat], zoom: 16 }), PTS[3]);
  await page.waitForTimeout(1500);
  await page.screenshot({ path: join(OUT, `passing-d-z16${TAG}-light.png`), clip: { x: 200, y: 250, width: 1000, height: 400 } });
  check(errors.length === 0, `no console errors${errors.length ? ': ' + errors.slice(0, 3).join(' | ') : ''}`);
} finally {
  await chrome.close();
}
process.exit(fail ? 1 : 0);
