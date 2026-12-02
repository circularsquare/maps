// T-3264: fast Node unit tests (no browser, no WASM) for TrainGuard two-way single-track rules:
//   1. Head-on meet + SINGLE_AFTER_S clearance margin
//   2. Multi-edge stretch orientation for sub-stretch lines (not touching ref[s]) & mid-stretch reversal split
//   3. No-passing intermediate stop inside (a, b) vs split station
//   4. FIFO queue order (singleWaitFrom) preventing starvation / line-cutting + remap preservation
//   5. Passing-loop release without double-waiting on timetabled capacity hold when next stretch is free
//   6. Short passing loop (tIn_next <= tOut_cur) guarding next stretch before train crosses hold point
//   7. Drop-past-20-min (LAG_MAX) valve: dropped train does not block opposing train; full carried chain cleared
//   8. Lone active candidate still carries lag to its next trip
//   9. Incremental setNetwork patch matches fresh guard (checkWhole() === null)
// Run: node trainworld/checks/t3264-single-guard.mjs

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire, registerHooks, stripTypeScriptTypes } from "node:module";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_SRC = path.resolve(HERE, "../app/src");
const APP_PKG = path.resolve(HERE, "../app/package.json");
const appRequire = createRequire(APP_PKG);

Object.assign(globalThis, {
  __TW_SAVE_LEVEL__: 59,
  __TW_BUILD__: "test",
  __TW_VERSION__: "0.0.0-test",
  __TW_UNOFFICIAL__: true,
  __TW_TRACK__: false,
  __TW_DEMAND__: "test",
  location: { hash: "", search: "", href: "http://localhost/" },
  document: { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {}, removeEventListener() {}, hidden: false },
  window: { addEventListener() {}, removeEventListener() {}, matchMedia: () => ({ matches: false, addEventListener() {} }) },
});

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith(".") || specifier.startsWith("/")) {
      const parentDir = context.parentURL ? path.dirname(fileURLToPath(context.parentURL)) : APP_SRC;
      const base = path.resolve(parentDir, specifier);
      for (const cand of [base, `${base}.ts`, `${base}.tsx`, `${base}.js`, path.join(base, "index.ts")]) {
        if (fs.existsSync(cand) && fs.statSync(cand).isFile()) {
          return { url: pathToFileURL(cand).href, shortCircuit: true };
        }
      }
    }
    if (!specifier.startsWith("node:") && !specifier.startsWith("file:")) {
      try {
        return nextResolve(specifier, context);
      } catch {
        const resolved = appRequire.resolve(specifier);
        return { url: pathToFileURL(resolved).href, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url.endsWith(".json")) {
      const text = fs.readFileSync(fileURLToPath(url), "utf8");
      return { format: "module", source: `export default ${text};`, shortCircuit: true };
    }
    if (url.endsWith(".ts") && !url.endsWith(".d.ts")) {
      const file = fileURLToPath(url);
      const raw = fs.readFileSync(file, "utf8");
      const source = stripTypeScriptTypes(raw, { mode: "transform", sourceUrl: file })
        .replaceAll("import.meta.glob(", "(() => ({}))(")
        .replaceAll("import.meta.env", '({ DEV: false, PROD: true, MODE: "test" })');
      return { format: "module", source, shortCircuit: true };
    }
    return nextLoad(url, context);
  },
});

const { TrainGuard, LAG_DROPPED } = await import(pathToFileURL(path.join(APP_SRC, "map/trainGuard.ts")).href);
const { profileS } = await import(pathToFileURL(path.join(APP_SRC, "map/networkEval.ts")).href);
const { META_PER_LINE, profileOf } = await import(pathToFileURL(path.join(APP_SRC, "map/profiles.ts")).href);

let passed = 0;
let failed = 0;
function ok(cond, name, detail = "") {
  if (cond) passed++;
  else {
    failed++;
    console.log(`FAIL  ${name}${detail ? `  (${detail})` : ""}`);
  }
}

/** Build a constant-speed profile with optional standstills: stops = [[s, holdS], ...], speed v m/s. */
function makeProfile(L, v, stands = []) {
  const sorted = stands.slice().sort((a, b) => a[0] - b[0]);
  const ph = [];
  let t = 0, s = 0;
  for (const [at, hold] of sorted) {
    if (at > s) {
      ph.push(t, s, v, 0);
      t += (at - s) / v;
      s = at;
    }
    if (hold > 0) {
      ph.push(t, s, 0, 0);
      t += hold;
    }
  }
  if (s < L) {
    ph.push(t, s, v, 0);
    t += (L - s) / v;
  }
  ph.push(t, L, 0, 0);
  return { phases: ph, dur: t, L };
}

/**
 * Build a minimal NetworkBuffers for unit-testing TrainGuard.
 * lines: array of { path: [edge<<1|dir, ...], lens: [m, ...], tracks?: [u8, ...], cars?: number,
 *   prof0: {phases, dur, L}, prof1?: {phases, dur, L}, laneFn?: (d) => 0..1 }
 * singles: Float64Array in guard_singles format: [count, m, e0, ..., em-1, ...]
 */
function makeNet(lines, singles, extra = {}) {
  const nLines = lines.length;
  const meta = new Float32Array(nLines * META_PER_LINE * 4);
  const phasesArr = [];
  const lineTable = new Float32Array(nLines * 4);
  const samplesArr = [];
  const laneArr = [];
  const pathTable = new Int32Array(nLines * 2);
  const pathEntryArr = [];
  const pathTrackArr = [];
  const pathFromArr = [];
  const pathLenArr = [];
  const lineCars = new Float32Array(nLines);

  for (let l = 0; l < nLines; l++) {
    const ln = lines[l];
    lineCars[l] = ln.cars ?? 8;
    const p0 = ln.prof0, p1 = ln.prof1 ?? ln.prof0;
    for (const [run, prof] of [[0, p0], [1, p1]]) {
      const pid = profileOf(l, run, 0);
      const first = phasesArr.length / 4;
      for (const x of prof.phases) phasesArr.push(x);
      meta[pid * 4] = first;
      meta[pid * 4 + 1] = prof.phases.length / 4;
      meta[pid * 4 + 2] = prof.dur;
      meta[pid * 4 + 3] = prof.L;
    }
    const step = 20;
    const count = Math.max(2, Math.ceil(p0.L / step) + 1);
    const firstS = samplesArr.length / 2;
    lineTable[l * 4] = firstS;
    lineTable[l * 4 + 1] = count;
    lineTable[l * 4 + 2] = p0.L;
    lineTable[l * 4 + 3] = step;
    for (let k = 0; k < count; k++) {
      const d = Math.min(p0.L, k * step);
      samplesArr.push(d, l * 100);
      laneArr.push(ln.laneFn ? ln.laneFn(d) : 0);
    }
    pathTable[l * 2] = pathEntryArr.length;
    pathTable[l * 2 + 1] = ln.path.length;
    let off = 0;
    for (let k = 0; k < ln.path.length; k++) {
      pathEntryArr.push(ln.path[k]);
      pathTrackArr.push(ln.tracks ? ln.tracks[k] : 0);
      pathFromArr.push(off);
      pathLenArr.push(ln.lens[k]);
      off += ln.lens[k];
    }
  }
  return {
    lineTable,
    samples: new Float32Array(samplesArr),
    sampleLane: new Float32Array(laneArr),
    meta,
    phases: new Float32Array(phasesArr),
    pathTable,
    pathEntry: new Int32Array(pathEntryArr),
    pathTrack: new Uint8Array(pathTrackArr),
    pathFrom: new Float32Array(pathFromArr),
    pathLen: new Float32Array(pathLenArr),
    lineCars,
    singles,
    ...extra,
  };
}

function posOf(net, guard, trips, idx, uTime) {
  const p = trips[idx * 2], dep = trips[idx * 2 + 1];
  const lag = guard.lag[idx];
  if (lag >= LAG_DROPPED) return NaN;
  const tau = uTime - dep - lag;
  if (tau < 0) return NaN;
  return profileS(net, p, tau);
}

// ---------------------------------------------------------------------------
// 1. Head-on meet on two-way single track + SINGLE_AFTER_S (5 s) margin
// ---------------------------------------------------------------------------
{
  const prof = makeProfile(2000, 20); // 100 s run
  const net = makeNet(
    [{ path: [10 << 1], lens: [2000], prof0: prof, laneFn: (d) => (d <= 100 || d >= 1900 ? 1 : 0) }],
    new Float64Array([1, 1, 10]),
  );
  const g = new TrainGuard();
  g.singles = true;
  g.setNetwork(net);
  // trip 0: run 0 departs at 0; trip 1: run 1 departs at 10 (opposing)
  const trips = new Float32Array([profileOf(0, 0, 0), 0, profileOf(0, 1, 0), 10]);
  const ends = new Float32Array([160, 170]);
  let bothOn = 0;
  let releasedAt = -1;
  for (let t = 0; t <= 220; t += 1) {
    g.update({ time: t, epoch: 0, trips, ends, nexts: null, project: null, w: 1000, h: 800, close: true });
    const s0 = posOf(net, g, trips, 0, t);
    const s1 = posOf(net, g, trips, 1, t);
    if (s0 > 10 && s0 < 1990 && s1 > 10 && s1 < 1990) bothOn++;
    if (releasedAt < 0 && s1 > 5) releasedAt = t;
  }
  ok(bothOn === 0, "1. head-on meet: never both trains on single track at once", `bothOn=${bothOn}`);
  ok(releasedAt >= 105 && releasedAt <= 107, "1. head-on meet: opposing train waits full SINGLE_AFTER_S (5 s) after arrival at t=100", `releasedAt=${releasedAt}`);
}

// ---------------------------------------------------------------------------
// 2. Multi-edge stretch orientation: sub-stretch line not touching ref[s] & reversal split
// ---------------------------------------------------------------------------
{
  // Stretch 0 has edges [10, 11, 12], ref = 10.
  // Line 0 runs e10(dir 0, 1000m) -> e11(dir 1, 1000m) -> e12(dir 0, 1000m).
  // Line 1 only runs e11(dir 1, 1000m) -> e12(dir 0, 1000m) (never touches ref edge 10!).
  const p0 = makeProfile(3000, 20); // 150 s
  const p1 = makeProfile(2000, 20); // 100 s
  const net = makeNet(
    [
      { path: [(10 << 1) | 0, (11 << 1) | 1, (12 << 1) | 0], lens: [1000, 1000, 1000], prof0: p0 },
      { path: [(11 << 1) | 1, (12 << 1) | 0], lens: [1000, 1000], prof0: p1 },
    ],
    new Float64Array([1, 3, 10, 11, 12]),
  );
  const g = new TrainGuard();
  g.singles = true;
  g.setNetwork(net);
  // Line 0 run 0 (way 0) departs at 0; Line 1 run 1 (way 1, opposite) departs at 20
  const trips = new Float32Array([profileOf(0, 0, 0), 0, profileOf(1, 1, 0), 20]);
  const ends = new Float32Array([210, 180]);
  let bothOn = 0;
  for (let t = 0; t <= 280; t += 1) {
    g.update({ time: t, epoch: 0, trips, ends, nexts: null, project: null, w: 1000, h: 800, close: true });
    const s0 = posOf(net, g, trips, 0, t);
    const s1 = posOf(net, g, trips, 1, t);
    if (s0 > 10 && s0 < 2990 && s1 > 10 && s1 < 1990) bothOn++;
  }
  ok(bothOn === 0, "2a. sub-stretch line not touching ref[s] still waits for opposing train", `bothOn=${bothOn}`);

  // 2b. Mid-stretch reversal: Line 0 goes out on e20(0) (1000m), reverses at 1000m, back on e20(1) (1000m).
  // Line 1 runs e20(1) (opposite to Line 0's first leg!).
  const pr = makeProfile(2000, 20, [[1000, 20]]); // 0..50 out, 50..70 stand at 1000, 70..120 back
  const po = makeProfile(1000, 20);
  const netRev = makeNet(
    [
      { path: [(20 << 1) | 0, (20 << 1) | 1], lens: [1000, 1000], prof0: pr, laneFn: (d) => (d >= 950 && d <= 1050 ? 1 : 0) },
      { path: [(20 << 1) | 1], lens: [1000], prof0: po },
    ],
    new Float64Array([1, 1, 20]),
  );
  const gr = new TrainGuard();
  gr.singles = true;
  gr.setNetwork(netRev);
  const tripsRev = new Float32Array([profileOf(0, 0, 0), 0, profileOf(1, 0, 0), 10]);
  const endsRev = new Float32Array([150, 150]);
  let conflictOut = 0;
  for (let t = 0; t <= 120; t += 1) {
    gr.update({ time: t, epoch: 0, trips: tripsRev, ends: endsRev, nexts: null, project: null, w: 1000, h: 800, close: true });
    const s0 = posOf(netRev, gr, tripsRev, 0, t);
    const s1 = posOf(netRev, gr, tripsRev, 1, t);
    // While Line 0 is on its outbound leg (0 < s0 < 990, going dir 0), Line 1 (dir 1) must not enter e20
    if (s0 > 10 && s0 < 990 && s1 > 10 && s1 < 990) conflictOut++;
  }
  ok(conflictOut === 0, "2b. mid-stretch reversal splits passes so outbound leg guards against opposing train", `conflictOut=${conflictOut}`);
}

// ---------------------------------------------------------------------------
// 3. No-passing intermediate stop inside (a, b) within 300 m of stretch end
// ---------------------------------------------------------------------------
{
  // 2000 m single track with a no-passing (lane = 0) stop at s = 200 (20 s dwell) and s = 1800 (20 s dwell).
  const p0 = makeProfile(2000, 20, [[200, 20], [1800, 20]]); // 0..10 run, 10..30 stop@200, 30..110 run, 110..130 stop@1800, 130..140 run
  const net = makeNet(
    [{ path: [30 << 1], lens: [2000], prof0: p0, laneFn: () => 0 }],
    new Float64Array([1, 1, 30]),
  );
  const g = new TrainGuard();
  g.singles = true;
  g.setNetwork(net);
  // Train 0 leaves at t=0; Train 1 (opposing) tries to leave at t=15 (while Train 0 is at no-passing stop s=200)
  // and must NOT be released at t=110 (when Train 0 reaches no-passing stop s=1800), only after t=140+5=145!
  const trips = new Float32Array([profileOf(0, 0, 0), 0, profileOf(0, 1, 0), 15]);
  const ends = new Float32Array([200, 200]);
  let bothOn = 0;
  let releasedAt = -1;
  for (let t = 0; t <= 200; t += 1) {
    g.update({ time: t, epoch: 0, trips, ends, nexts: null, project: null, w: 1000, h: 800, close: true });
    const s0 = posOf(net, g, trips, 0, t);
    const s1 = posOf(net, g, trips, 1, t);
    if (s0 > 10 && s0 < 1990 && s1 > 10 && s1 < 1990) bothOn++;
    if (releasedAt < 0 && s1 > 5) releasedAt = t;
  }
  ok(bothOn === 0, "3. no-passing stop within 300 m of stretch end never allows opposing train onto stretch", `bothOn=${bothOn}`);
  ok(releasedAt >= 145, "3. opposing train waits until first clears whole stretch past s=1800 stop (t>=145)", `releasedAt=${releasedAt}`);
}

// ---------------------------------------------------------------------------
// 4. FIFO queue fairness (no starvation by smaller-index or faster same-way train) + remap
// ---------------------------------------------------------------------------
{
  // Single track 2000 m: Line 0 local (20 m/s, 100 s), Line 1 express (40 m/s, 50 s) sharing the same edge 40.
  const pLocal = makeProfile(2000, 20);
  const pExp = makeProfile(2000, 40);
  const net = makeNet(
    [
      { path: [40 << 1], lens: [2000], prof0: pLocal },
      { path: [40 << 1], lens: [2000], prof0: pExp },
    ],
    new Float64Array([1, 1, 40]),
  );
  const g = new TrainGuard();
  g.singles = true;
  g.setNetwork(net);
  // Trip 0: Local way 0 departs at t=0 (clears at t=100)
  // Trip 1: Express way 0 (smaller index than Trip 2, AND faster!) departs at t=40
  // Trip 2: Local way 1 (opposing, larger index!) departs at t=20 — ARRIVED FIRST (20 < 40)!
  let trips = new Float32Array([
    profileOf(0, 0, 0), 0,
    profileOf(1, 0, 0), 40,
    profileOf(0, 1, 0), 20,
  ]);
  const ends = new Float32Array([200, 240, 240]);
  let t1Start = -1, t2Start = -1, t2Done = -1, overlap = 0;
  for (let t = 0; t <= 260; t += 1) {
    // At t=60 simulate an hour-slice trip-buffer remap with shifted epoch
    const epoch = t >= 60 ? 50 : 0;
    if (t === 60) {
      trips = new Float32Array([
        profileOf(0, 0, 0), 0 - epoch,
        profileOf(1, 0, 0), 40 - epoch,
        profileOf(0, 1, 0), 20 - epoch,
      ]);
    }
    const uTime = t - epoch;
    g.update({ time: t, epoch, trips, ends: ends.map((e) => e - epoch), nexts: null, project: null, w: 1000, h: 800, close: true });
    const s0 = posOf(net, g, trips, 0, uTime);
    const s1 = posOf(net, g, trips, 1, uTime);
    const s2 = posOf(net, g, trips, 2, uTime);
    if ((s0 > 10 && s0 < 1990 || s1 > 10 && s1 < 1990) && s2 > 10 && s2 < 1990) overlap++;
    if (t1Start < 0 && s1 > 5) t1Start = t;
    if (t2Start < 0 && s2 > 5) t2Start = t;
    if (t2Done < 0 && s2 >= 1995) t2Done = t;
  }
  ok(overlap === 0, "4. FIFO queue: never opposing trains on stretch together", `overlap=${overlap}`);
  ok(t2Start >= 105 && t2Start <= 108, "4. FIFO queue: earlier-arriving opposing train (dep 20) goes right after trip 0 clears", `t2Start=${t2Start}`);
  ok(t2Done > 0 && t1Start >= t2Done + 3, "4. FIFO queue: later same-way express (dep 40, smaller index) waits until opposing train clears even across remap", `t1Start=${t1Start}, t2Start=${t2Start}, t2Done=${t2Done}`);
}

// ---------------------------------------------------------------------------
// 5. Passing-loop release: no double-wait on timetabled capacity hold when next stretch is free
// ---------------------------------------------------------------------------
{
  // S1 [0, 2000] (edge 50), 500 m double-track passing loop [2000, 2500] (edge 51), S2 [2500, 4500] (edge 52).
  // Profile has a 60 s timetabled capacity hold in the passing loop at s = 2400 (free time 120..180, total dur 285).
  const p = makeProfile(4500, 20, [[2400, 60]]);
  const pS1 = makeProfile(2000, 20); // 100 s
  const net2 = makeNet(
    [
      { path: [50 << 1, 51 << 1, 52 << 1], lens: [2000, 500, 2000], prof0: p, laneFn: (d) => (d >= 2000 && d <= 2500 ? 1 : 0) },
      { path: [50 << 1], lens: [2000], prof0: pS1 },
    ],
    new Float64Array([2, 1, 50, 1, 52]),
  );
  const g = new TrainGuard();
  g.singles = true;
  g.setNetwork(net2);
  // Trip 0: Line 1 run 1 (way 1 on S1) departs at 0 -> clears S1 at t=100.
  // Trip 1: Line 0 run 0 (way 0 on S1, then loop with 60 s hold at s=2400, then free S2) departs at 20 -> held at S1 until t=105!
  const trips = new Float32Array([profileOf(1, 1, 0), 0, profileOf(0, 0, 0), 20]);
  const ends = new Float32Array([150, 500]);
  let enterLoop = -1, enterS2 = -1;
  for (let t = 0; t <= 420; t += 1) {
    g.update({ time: t, epoch: 0, trips, ends, nexts: null, project: null, w: 1000, h: 800, close: true });
    const s1 = posOf(net2, g, trips, 1, t);
    if (enterLoop < 0 && s1 >= 2395) enterLoop = t;
    if (enterS2 < 0 && s1 >= 2510) enterS2 = t;
  }
  const waitInLoop = enterS2 - enterLoop;
  // Without gapped set by holdOnSingles, Trip 1 stood ~46 s in the empty loop; with the fix, <= 10 s (just crossing 115 m at 20 m/s = ~6 s)!
  ok(enterLoop > 0 && waitInLoop <= 12, "5. passing-loop release: late train absorbs timetabled capacity hold when next single stretch is free", `enterLoop=${enterLoop}, enterS2=${enterS2}, waitInLoop=${waitInLoop}s`);
}

// ---------------------------------------------------------------------------
// 6. Short passing loop (tIn_next <= tOut_cur): no head-on entry onto S2
// ---------------------------------------------------------------------------
{
  // S1 [0, 2000] (edge 60), short 160 m double-track loop [2000, 2160] (edge 61), S2 [2160, 4160] (edge 62).
  // 8-car train (160 m, h=80): sOut_S1 = 2000+80+10 = 2090, sIn_S2 = 2160-80-19 = 2061 < sOut_S1!
  const p = makeProfile(4160, 20);
  const net = makeNet(
    [{ path: [60 << 1, 61 << 1, 62 << 1], lens: [2000, 160, 2000], prof0: p, laneFn: (d) => (d >= 2000 && d <= 2160 ? 1 : 0) }],
    new Float64Array([2, 1, 60, 1, 62]),
  );
  const g = new TrainGuard();
  g.singles = true;
  g.setNetwork(net);
  // Trip 0 (run 0) leaves A at t=0 -> reaches loop ~t=100; Trip 1 (run 1) leaves B at t=30 -> on S2 until ~t=135
  const trips = new Float32Array([profileOf(0, 0, 0), 0, profileOf(0, 1, 0), 30]);
  const ends = new Float32Array([400, 400]);
  let headOnS2 = 0;
  for (let t = 0; t <= 260; t += 1) {
    g.update({ time: t, epoch: 0, trips, ends, nexts: null, project: null, w: 1000, h: 800, close: true });
    const s0 = posOf(net, g, trips, 0, t);
    const s1Run0 = 4160 - posOf(net, g, trips, 1, t);
    // Both strictly inside S2 [2160, 4160]
    if (s0 > 2170 && s0 < 4150 && s1Run0 > 2170 && s1Run0 < 4150) headOnS2++;
  }
  ok(headOnS2 === 0, "6. short passing loop (tIn_S2 < tOut_S1): never head-on on S2", `headOnS2=${headOnS2}`);
}

// ---------------------------------------------------------------------------
// 7. Drop-past-20-min (LAG_MAX) valve: dropped train doesn't block opposing train; full carried chain cleared
// ---------------------------------------------------------------------------
{
  const pSlow = makeProfile(2000, 1.5); // 1333 s run
  const pFast = makeProfile(2000, 10); // 200 s run
  const netDrop = makeNet(
    [
      { path: [70 << 1], lens: [2000], prof0: pFast },
      { path: [70 << 1], lens: [2000], prof0: pSlow },
    ],
    new Float64Array([1, 1, 70]),
  );
  const gd = new TrainGuard();
  gd.singles = true;
  gd.setNetwork(netDrop);
  const dTrips = new Float32Array([
    profileOf(1, 0, 0), 0,     // 0: slow way-0 train on stretch t=0..1333
    profileOf(0, 1, 0), 10,    // 1: way-1 train held from t=10 -> hits LAG_MAX at t=1211!
    profileOf(0, 0, 0), 300,   // 2: trip 1's next (already due at t=1211 -> drops too)
    profileOf(0, 1, 0), 1300,  // 3: first not-yet-due trip (carried lag before drop -> must reset to 0!)
    profileOf(0, 0, 0), 1600,  // 4: second not-yet-due trip (carried lag before drop -> must ALSO reset to 0!)
    profileOf(0, 0, 0), 1211,  // 5: another way-0 train departing on the exact drop frame (must not be blocked by dropped trip 1!)
  ]);
  const dEnds = new Float32Array([1400, 260, 550, 1550, 1850, 1460]);
  const dNexts = new Float32Array([NaN, 300, 1300, 1600, NaN, NaN]);
  let carriedBeforeDrop = false;
  for (let t = 0; t <= 1220; t += 1) {
    gd.update({ time: t, epoch: 0, trips: dTrips, ends: dEnds, nexts: dNexts, project: null, w: 1000, h: 800, close: true });
    if (t === 1200 && gd.lag[3] > 0 && gd.lag[4] > 0) carriedBeforeDrop = true;
  }
  ok(carriedBeforeDrop, "7. drop valve setup: carried lag reached both later trips before drop");
  ok(gd.lag[1] >= LAG_DROPPED && gd.lag[2] >= LAG_DROPPED, "7. drop valve: trip 1 and due next trip 2 dropped past LAG_MAX", `lag1=${gd.lag[1]}, lag2=${gd.lag[2]}`);
  ok(gd.lag[3] === 0 && gd.lag[4] === 0, "7. drop valve: ALL carried future trips (3 and 4) reset to 0 lag", `lag3=${gd.lag[3]}, lag4=${gd.lag[4]}`);
  ok(gd.lag[5] === 0, "7. drop valve: opposing train on drop frame not held by dropped ghost train", `lag5=${gd.lag[5]}`);
  ok(gd.singleLetOn === 1 && gd.droppedCount === 1, "7. drop valve: counters recorded single drop", `singleLetOn=${gd.singleLetOn}, droppedCount=${gd.droppedCount}`);
}

// ---------------------------------------------------------------------------
// 8. Lone active candidate (cand.length === 1) still carries lag to its own next trip
// ---------------------------------------------------------------------------
{
  const p = makeProfile(2000, 20); // 100 s run
  const net = makeNet(
    [{ path: [80 << 1], lens: [2000], prof0: p }],
    new Float64Array([1, 1, 80]),
  );
  const g = new TrainGuard();
  g.singles = true;
  g.setNetwork(net);
  // Trip 0 (run 0) starts at t=0, ends at t=110, next is Trip 1 (run 1) at dep=110.
  // Trip 2 (run 1, opposing) starts at t=-20, ends at t=81 (so at t=86..109 ONLY Trip 0 is active: cand.length === 1!).
  // Trip 0 gets ~85 s lag from Trip 2, still ~78 s late at t=110, and MUST carry lag to Trip 1 even while alone!
  const trips = new Float32Array([
    profileOf(0, 0, 0), 0,
    profileOf(0, 1, 0), 110,
    profileOf(0, 1, 0), -20,
  ]);
  const ends = new Float32Array([110, 220, 81]);
  const nexts = new Float32Array([110, NaN, NaN]);
  let aloneSeen = false, carriedWhileAlone = false;
  for (let t = 0; t <= 115; t += 1) {
    g.update({ time: t, epoch: 0, trips, ends, nexts, project: null, w: 1000, h: 800, close: true });
    if (t >= 86 && t <= 109 && g.guardedCount === 1) aloneSeen = true;
    if (t === 110 && g.lag[1] > 50) carriedWhileAlone = true;
  }
  ok(aloneSeen, "8. lone candidate: verified cand.length === 1 window");
  ok(carriedWhileAlone, "8. lone candidate: late train still carries lag to its next trip so it does not spawn head-on against itself", `lag0=${g.lag[0].toFixed(1)}, lag1=${g.lag[1].toFixed(1)}`);
}

// ---------------------------------------------------------------------------
// 9. Incremental setNetwork patch on single-track line matches fresh guard
// ---------------------------------------------------------------------------
{
  const p = makeProfile(2000, 20);
  const net1 = makeNet(
    [
      { path: [(90 << 1) | 0, (91 << 1) | 1], lens: [1000, 1000], prof0: p },
      { path: [(92 << 1) | 0], lens: [2000], prof0: p },
    ],
    new Float64Array([1, 2, 90, 91]),
    { serial: 1 },
  );
  const net2 = makeNet(
    [
      { path: [(90 << 1) | 0, (91 << 1) | 1], lens: [1000, 1000], prof0: p },
      { path: [(91 << 1) | 1], lens: [2000], prof0: p }, // Line 1 edited onto sub-stretch e91!
    ],
    new Float64Array([1, 2, 90, 91]),
    { serial: 2, patch: { base: 1 } },
  );
  const g = new TrainGuard();
  g.singles = true;
  g.setNetwork(net1);
  g.setNetwork(net2, { all: false, paths: [1], edges: [], nodes: [] });
  ok(g.lastPatched, "9. incremental setNetwork used patch path");
  ok(g.checkWhole() === null, "9. incremental setNetwork patch matches fresh guard", `diff=${g.checkWhole()}`);
}

console.log(`t3264-single-guard: ${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
