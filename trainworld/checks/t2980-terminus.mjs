// T-2980: trains at a line's ends take a place there (notes/T-2974.md 5). A new sandbox game with
// T-2960's Y: a 3 km trunk from a dead end T to a junction J, line A on to Br, line B on to M, a
// through station 3 km past J with track running 1 km on and a terminal (sidings) there. Both lines
// run 3 trains (COUNT=n), then a 5 minute headway; each for an hour of game time at 60x with T in view. Every
// frame each train is placed as drawn (`tw.tripAt` with its lag and places). Counted: trains standing
// at T at once and how many of those pairs are on one platform; arrivals at T held on the way in
// (their lag grew in the last 600 m); trains drawn in M's sidings. With `?perfOff=bays` (the second
// argument `before`) the old drawing: every train at the end of its arrival track. Then zoom 18 shots
// of T with two trains standing and of M with one in a siding, light and dark, in
// artifacts/trainworld/t2980-*.png.
// T-2986: a dead end turns on both platforms only with a terminal. First, T without one: the count
// lines for an hour, no two trains standing at T at once, T's terminus dot of kind 14 (one platform)
// and its trains an hour; a shot of T with one train standing and the next waiting
// (t2986-one-platform-*.png). Then T gets a terminal and the T-2980 runs follow (shots also as
// t2986-both-platforms-*.png and t2986-terminal-*.png; `ONLY_ONE=1` stops after T without one). From the maps root:
//   node trainworld/checks/t2980-terminus.mjs [url] [before] [output directory]
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import assert from 'node:assert/strict';
import { ARTIFACTS } from './lib.mjs';
import { openGame } from './lib/play.mjs';
import { progress } from './lib/progress.mjs';

const url = process.argv[2] ?? 'http://localhost:6410/';
const BEFORE = process.argv[3] === 'before';
/** trains each line runs first (`COUNT`); 4 each fills the flat junction, so trains also stand at T
 * for a path out, holding a platform */
const COUNT = Number(process.env.COUNT ?? 3);
const output = process.argv[BEFORE ? 4 : 3] ?? ARTIFACTS;
await mkdir(output, { recursive: true });
let fail = 0;
const check = (ok, what) => { console.log(`${ok ? 'PASS' : 'FAIL'} ${what}`); if (!ok) fail++; };

const LAT = 40.3, LNG0 = -79.6, KM = 1 / (111.32 * Math.cos((LAT * Math.PI) / 180)), KMLAT = 1 / 110.57;
const T = [LNG0, LAT], J = [LNG0 + 3 * KM, LAT], M = [LNG0 + 6 * KM, LAT], X = [LNG0 + 7 * KM, LAT], BR = [LNG0 + 5 * KM, LAT + 1.5 * KMLAT];

const game = await openGame({
  url, mode: 'sandbox', prefix: 'tw-t2980-', size: [1400, 900], ui: { shade: 'light', v: 2 },
  query: BEFORE ? 'demandWorkers=1&perfOff=bays' : 'demandWorkers=1',
});
const { act, page, errors } = game;
const status = progress('terminus');
try {
  status.note('building the Y');
  await act.camera(J, 13);
  await act.tool('track', { type: 'regular', tracks: 2, snap: { real: false, roads: false, beside: false } });
  for (const points of [[T, J, X], [J, BR]]) {
    const run = await act.drawTrack(points);
    assert.ok(run.ok, JSON.stringify(run.segments.at(-1)?.notes));
  }
  const station = async (p) => {
    await act.camera(p, 15);
    const s = await act.placeStation(p);
    assert.ok(s.ok, JSON.stringify(s.notes));
    return [s.lng, s.lat];
  };
  const t = await station(T), m = await station(M), br = await station(BR);
  await act.construct();
  const terminal = async (p) => {
    await act.camera(p, 16);
    // The capacity marker can cover the middle of either east-west platform.
    await act.selectAt([p[0] + 0.05 * KM, p[1]]);
    const { upgrades } = await act.stationUpgrade('Terminal', true);
    assert.ok(upgrades.some((u) => u.name === 'Terminal' && u.on), JSON.stringify(upgrades));
    await act.key('Escape');
  };
  await terminal(m);
  const lines = [
    await act.newLine([t, br], { name: 'A', zoom: 15 }),
    await act.newLine([t, m], { name: 'B', zoom: 15 }),
  ];
  await act.key('Escape');
  // The panel caps individual rows. Keep the same service inputs across the two terminal layouts.
  const schedule = async (edit) => {
    for (const { num } of lines) {
      const result = await page.evaluate((op) => window.tw.client.edit(op), { ...edit, line: num });
      assert.ok(result?.ok, JSON.stringify(result));
    }
    await page.waitForTimeout(2500);
  };
  await schedule({ op: 'setTrainCount', trains: [COUNT, COUNT, COUNT] });
  const ids = lines.map((l) => l.id);
  const built = await game.state.lines();
  assert.equal(built.filter((l) => ids.includes(l.id) && l.status === 'running').length, 2, JSON.stringify(built));
  console.log('PASS the Y was built, with a terminal at M', built);

  /** an hour of game time from 07:00 on a weekday: per frame, each train of A and B as drawn */
  const sample = (hours, from) => page.evaluate(async ([LINES, hours, from]) => {
    const tw = window.tw, r = tw.renderer, c = tw.clock;
    c.setRunning(false);
    const day = Math.floor(c.now() / 86400) + 1;
    c.set((day + (day % 7 >= 5 ? 2 : 0)) * 86400 + from * 3600);
    c.setSpeed(0);
    c.setRunning(true);
    // when a trip reaches its last stop: its last phase's stop (network.ts arriveS)
    const arrive = (n, p) => { const k = (n.meta[p * 4] + n.meta[p * 4 + 1] - 1) * 4; return n.phases[k + 3] < 0 ? n.phases[k] + n.phases[k + 2] / -n.phases[k + 3] : n.phases[k]; };
    const t0 = c.now(), w0 = performance.now(), frames = [];
    r.guard.placeLog = [];
    let error = null;
    await new Promise((done) => {
      const step = () => {
        const t = r.guard.lastTime;
        if (c.now() - t0 > hours * 3600 || performance.now() - w0 > 200000) return done();
        if (!(t >= t0) || (frames.length && frames[frames.length - 1][0] === t)) return requestAnimationFrame(step);
        try {
          const n = r.net, out = [];
          for (let i = 0; i < r.tripCount; i++) {
            const prof = r.trips[i * 2], lag = r.tripLag(i), dep = r.trips[i * 2 + 1] + r.tripsEpoch + lag;
            const at = tw.tripAt(n, prof, dep, t, r.tripEnds ? r.tripEnds[i] + r.tripsEpoch : -Infinity, 0, undefined, 0, 0, r.tripBays ?? undefined, i * 4);
            if (!at || !LINES.includes(n.lineIds[at.line])) continue;
            const L = n.meta[prof * 4 + 3], d = at.gr === 0 ? at.s : L - at.s;
            // id, run, m to its run's end, standing (past its run), -1 on partner way / 1 own row, m into a siding, lag
            out.push([`${prof}|${(r.trips[i * 2 + 1] + r.tripsEpoch).toFixed(1)}`, at.run, +(L - at.s).toFixed(1), t - dep > arrive(n, prof) ? 1 : 0, at.point(d + at.ex).way ? -1 : 1, +Math.abs(at.ex).toFixed(1), +lag.toFixed(1)]);
          }
          frames.push([t, out]);
        } catch (e) { error = String(e.stack ?? e); return done(); }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
    c.setRunning(false);
    return { frames, error, placeLog: r.guard.placeLog, tripCount: r.tripCount, bays: r.tripBays?.length ?? -1, ends: r.tripEnds?.length ?? -1, epoch: r.tripsEpoch, now: c.now() };
  }, [ids, hours, from]);

  const measure = (run, tag) => {
    check(!run.error, `${tag}: the sampling ran${run.error ? ': ' + run.error : ''}`);
    const f = run.frames;
    let pairs = 0, onePlace = 0, sidingFrames = 0;
    const lag600 = new Map(), arrivedLag = new Map();
    const heldAt = new Map();
    for (const [, tr] of f) {
      // run 1 ends at T on both lines
      const atT = tr.filter((x) => x[1] === 1 && x[3]);
      for (let a = 0; a < atT.length; a++) for (let b = a + 1; b < atT.length; b++) {
        pairs++;
        if (Math.sign(atT[a][4]) === Math.sign(atT[b][4])) onePlace++;
      }
      for (const x of tr) {
        if (x[1] === 0 && x[5] > 1) sidingFrames++;
        if (x[1] !== 1) continue;
        if (!x[3] && x[2] <= 600 && !lag600.has(x[0])) lag600.set(x[0], x[6]);
        if (x[3] && !arrivedLag.has(x[0])) arrivedLag.set(x[0], x[6]);
        if (!x[3] && lag600.has(x[0]) && x[6] > lag600.get(x[0]) + 5 && !heldAt.has(x[0])) heldAt.set(x[0], x[2]);
      }
    }
    let arrivals = 0, held = 0, heldS = 0;
    for (const [id, l1] of arrivedLag) {
      const l0 = lag600.get(id);
      if (l0 === undefined) continue;
      arrivals++;
      if (l1 - l0 > 5) { held++; heldS += l1 - l0; }
    }
    const res = { tag, trains: f.reduce((a, x) => a + x[1].length, 0), tripCount: run.tripCount, bays: run.bays, ends: run.ends, epoch: run.epoch, now: run.now, frames: f.length, gameH: f.length ? +((f[f.length - 1][0] - f[0][0]) / 3600).toFixed(2) : 0, pairsAtT: pairs, onOnePlace: onePlace, arrivals, held, heldMeanS: held ? +(heldS / held).toFixed(0) : 0, sidingFrames };
    console.log(JSON.stringify(res));
    if (process.env.PLACE_LOG) console.log(JSON.stringify(run.placeLog?.slice(0, 12)));
    if (process.env.PLACE_LOG) console.log('held at m to the end', JSON.stringify([...heldAt.values()]));
    return res;
  };
  // T in view, close enough for the guard to hold trains there
  await page.evaluate(([lng, lat]) => window.tw.map.jumpTo({ center: [lng, lat], zoom: 14 }), [T[0] + 1 * KM, T[1]]);
  await page.waitForTimeout(1500);
  /** the termini by T (within 300 m) at high demand: kind, utilisation, trains an hour */
  const terminiAtT = () => page.evaluate(([lng, lat]) => {
    const tw = window.tw, w = tw.world.value;
    return (w.capacity[0] ?? []).filter((m) => m.kind === 3 || m.kind === 14).map((m) => {
      const [x, y] = tw.toLngLat(m.x, m.y);
      return { kind: m.kind, rho: +m.rho.toFixed(3), tph: +m.tph.toFixed(1), m: Math.round(Math.hypot((x - lng) * 111320 * Math.cos((lat * Math.PI) / 180), (y - lat) * 110570)) };
    }).filter((m) => m.m < 300);
  }, T);
  let one = null;
  if (!BEFORE) {
    // T-2986: T without a terminal turns on one platform
    status.note('one platform');
    one = measure(await sample(1, 9), `no terminal at T, count ${COUNT}+${COUNT}`);
    const dots = await terminiAtT();
    console.log('termini at T without a terminal', JSON.stringify(dots));
    check(one.gameH >= 0.95, `${one.tag}: ${one.gameH} game hours`);
    check(one.pairsAtT === 0, `${one.tag}: one train at a time stands at T (${one.pairsAtT} frame pairs with two)`);
    check(one.arrivals > 0 && one.held > 0, `${one.tag}: arrivals wait for the platform: ${one.held} of ${one.arrivals} held (mean ${one.heldMeanS} s)`);
    check(dots.some((d) => d.kind === 14) && !dots.some((d) => d.kind === 3), `${one.tag}: T's terminus is the one-platform kind (${JSON.stringify(dots)})`);
    // a shot of T with one train standing and the next held short of the crossover
    const found = await page.evaluate(async ([LINES]) => {
      const tw = window.tw, r = tw.renderer, c = tw.clock;
      c.setSpeed(0);
      c.setRunning(true);
      const w0 = performance.now();
      const arrive = (n, p) => { const k = (n.meta[p * 4] + n.meta[p * 4 + 1] - 1) * 4; return n.phases[k + 3] < 0 ? n.phases[k] + n.phases[k + 2] / -n.phases[k + 3] : n.phases[k]; };
      return await new Promise((done) => {
        const step = () => {
          if (performance.now() - w0 > 120000) { c.setRunning(false); return done(false); }
          const n = r.net, t = r.guard.lastTime;
          let stand = 0, waiting = 0;
          for (let i = 0; i < r.tripCount; i++) {
            const prof = r.trips[i * 2], lag = r.tripLag(i), dep = r.trips[i * 2 + 1] + r.tripsEpoch + lag;
            const at = tw.tripAt(n, prof, dep, t, r.tripEnds ? r.tripEnds[i] + r.tripsEpoch : -Infinity, 0, undefined, 0, 0, r.tripBays ?? undefined, i * 4);
            if (!at || !LINES.includes(n.lineIds[at.line]) || at.run !== 1) continue;
            const L = n.meta[prof * 4 + 3];
            if (t - dep > arrive(n, prof)) stand++;
            else if (L - at.s < 450 && lag > 10) waiting++;
          }
          if (stand >= 1 && waiting >= 1) { c.setRunning(false); return done(true); }
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
    }, [ids]);
    check(found, 'one-platform: the moment came (one standing at T, the next waiting)');
    await page.evaluate(([lng, lat]) => window.tw.map.jumpTo({ center: [lng, lat], zoom: 16.5 }), [T[0] + 0.27 * KM, T[1]]);
    await page.waitForTimeout(1500);
    for (const sh of ['light', 'dark']) {
      await page.evaluate((x) => { document.documentElement.dataset.shade = x; window.tw.shade.value = x; }, sh);
      await page.waitForTimeout(1200);
      await page.screenshot({ path: join(output, `t2986-one-platform-${sh}.png`), clip: { x: 200, y: 250, width: 1000, height: 400 } });
    }
    await page.evaluate((x) => { document.documentElement.dataset.shade = x; window.tw.shade.value = x; }, 'light');
    await page.evaluate(([lng, lat]) => window.tw.map.jumpTo({ center: [lng, lat], zoom: 14 }), [T[0] + 1 * KM, T[1]]);
  }
  // ONLY_ONE=1: the one-platform part alone
  if (process.env.ONLY_ONE && !BEFORE) {
    check(errors.length === 0, `no console errors${errors.length ? ": " + errors.slice(0, 3).join(" | ") : ""}`);
    await game.close();
    process.exit(fail ? 1 : 0);
  }
  // T-2986: the T-2980 runs below are of T with a terminal
  await terminal(t);
  await act.camera([T[0] + KM, T[1]], 14);
  await page.waitForTimeout(1500);
  if (!BEFORE) {
    const dots = await terminiAtT();
    console.log('termini at T with a terminal', JSON.stringify(dots));
    check(!dots.some((d) => d.kind === 14), `with a terminal T's terminus is no longer the one-platform kind (${JSON.stringify(dots)})`);
  }
  status.note('two platforms');
  const count = measure(await sample(Number(process.env.SAMPLE_H ?? 1), 9), `count ${COUNT}+${COUNT}`);
  await schedule({ op: 'setHeadway', seconds: [300, 300, 300] });
  status.note('five-minute headway');
  const hw = measure(await sample(1, 13), 'headway 5 min');
  await writeFile(join(output, `t2980-terminus${BEFORE ? '-before' : ''}.json`), JSON.stringify({ one, count, hw }));
  for (const r of [count, hw]) {
    check(r.gameH >= 0.95, `${r.tag}: ${r.gameH} game hours over ${r.frames} frames`);
    if (!BEFORE) {
      check(r.pairsAtT > 0, `${r.tag}: two trains stood at T at once in ${r.pairsAtT} frame pairs`);
      check(r.onOnePlace === 0, `${r.tag}: none of them on one platform (${r.onOnePlace})`);
      // (a few seconds where a train leaving holds its platform a little past the timetable's pick)
      check(r.held <= Math.ceil(0.25 * r.arrivals) || r.heldMeanS <= 20, `${r.tag}: arrivals at T held on the way in: ${r.held} of ${r.arrivals} (mean ${r.heldMeanS} s)`);
      check(r.sidingFrames > 0, `${r.tag}: trains drawn in M's sidings (${r.sidingFrames} frames)`);
    } else console.log(`(before) ${r.tag}: ${r.onOnePlace} pairs on one place, ${r.held} of ${r.arrivals} arrivals held, mean ${r.heldMeanS} s`);
  }

  // shots: T with two trains standing, M with a train in a siding
  const shoot = async (want, lngLat, name) => {
    status.note(name);
    const found = await page.evaluate(async ([LINES, want]) => {
      const tw = window.tw, r = tw.renderer, c = tw.clock;
      c.setSpeed(0);
      c.setRunning(true);
      const w0 = performance.now();
      const arrive = (n, p) => { const k = (n.meta[p * 4] + n.meta[p * 4 + 1] - 1) * 4; return n.phases[k + 3] < 0 ? n.phases[k] + n.phases[k + 2] / -n.phases[k + 3] : n.phases[k]; };
      return await new Promise((done) => {
        const step = () => {
          if (performance.now() - w0 > 120000) { c.setRunning(false); return done(false); }
          const n = r.net, t = r.guard.lastTime;
          let standT = 0, siding = 0;
          for (let i = 0; i < r.tripCount; i++) {
            const prof = r.trips[i * 2], dep = r.trips[i * 2 + 1] + r.tripsEpoch + r.tripLag(i);
            const at = tw.tripAt(n, prof, dep, t, r.tripEnds ? r.tripEnds[i] + r.tripsEpoch : -Infinity, 0, undefined, 0, 0, r.tripBays ?? undefined, i * 4);
            if (!at || !LINES.includes(n.lineIds[at.line])) continue;
            if (at.run === 1 && t - dep > arrive(n, prof)) standT++;
            if (Math.abs(at.ex) > 150) siding++;
          }
          if (want === 'T' ? standT >= 2 : siding >= 1) { c.setRunning(false); return done(true); }
          requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
      });
    }, [ids, want]);
    check(found, `${name}: the moment came`);
    await page.evaluate(([lng, lat]) => window.tw.map.jumpTo({ center: [lng, lat], zoom: 18 }), lngLat);
    await page.waitForTimeout(1500);
    for (const sh of ['light', 'dark']) {
      await page.evaluate((x) => { document.documentElement.dataset.shade = x; window.tw.shade.value = x; }, sh);
      await page.waitForTimeout(1200);
      await page.screenshot({ path: join(output, `t2980-${name}${BEFORE ? '-before' : ''}-${sh}.png`), clip: { x: 200, y: 250, width: 1000, height: 400 } });
      if (!BEFORE) await page.screenshot({ path: join(output, `t2986-${name === 'dead-end' ? 'both-platforms' : name}-${sh}.png`), clip: { x: 200, y: 250, width: 1000, height: 400 } });
    }
    await page.evaluate((x) => { document.documentElement.dataset.shade = x; window.tw.shade.value = x; }, 'light');
    await page.evaluate(([lng, lat]) => window.tw.map.jumpTo({ center: [lng, lat], zoom: 14 }), [T[0] + 1 * KM, T[1]]);
  };
  // T's platform runs 200 m back from its end; M's sidings 100-260 m past its middle towards X
  if (!BEFORE) {
    await shoot('T', [T[0] + 0.15 * KM, T[1]], 'dead-end');
    await shoot('M', [M[0] + 0.15 * KM, M[1]], 'terminal');
  }
  check(errors.length === 0, `no console errors${errors.length ? ': ' + errors.slice(0, 3).join(' | ') : ''}`);
} finally {
  status.done();
  await game.close();
}
process.exit(fail ? 1 : 0);
