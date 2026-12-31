// T-7086, T-6477: partner-platform ways and past-stop platform walks packed into `lineTail`.
// Verifies `trainRowAt` past each end on the right walk for each place, continuous across the stop,
// clamped past a walk's end, and that the GLSL `wayAt` matches the TS one.
// Run with: npm run test:ts --prefix trainworld/app src/map/curvedTerminus.test.ts
import { rowWays, throatAt, WAY_ENTRY, WAY_HDR, wayAt, wayHeader, waysGlsl } from "./lineTails";
import { lineAt } from "./networkEval";
import { LineKind } from "../workers/lineKind";
import type { NetworkBuffers } from "./networkTypes";
import { packMeta, profileOf } from "./profiles";
import draw from "./rendererDraw.ts?raw";
import { TEX_W, TRAIN_VS } from "./rendererShaders";
import { assignBays, BAY_SLOTS, bayCode, endClear, terminalEnds, trainRowAt } from "./terminalBays";
import { kAtY, anchor } from "./geo";
import { tripAt } from "./networkEval";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

let checked = 0;

// Line 0: 100 m run from (0, 0) to (100, 0); partner ways at y = 4;
// own walks curve to y = -2 past both ends (20 m each); other walks curve to y = 6 past both ends (20 m each).
const wayPtsOut = new Float64Array([0, 4, 10, 4, 20, 4]);
const wayPtsIn = new Float64Array([70, 4, 85, 4, 100, 4]);
const walkOwnStart = new Float64Array([-20, -2, -10, -1, 0, 0]);
const walkOwnEnd = new Float64Array([100, 0, 110, -1, 120, -2]);
const walkOtherStart = new Float64Array([-20, 6, -10, 5, 0, 4]);
const walkOtherEnd = new Float64Array([100, 4, 110, 5, 120, 6]);
const waySamplesWorld = new Float64Array([0, 0, 50, 0, 100, 0, 200, 0, 300, 0]);
const wayTable = new Float32Array([0, 3, 100, 50, 3, 2, 100, 100, 0, 0, 0, 0, 0, 0, 0, 0]);
const wayTail = new Float32Array((2 * WAY_HDR + 6 * WAY_ENTRY + 18) * 2);
let cur = 2 * WAY_HDR;
cur = rowWays(
  wayTail, 0, -1, wayTable, waySamplesWorld,
  [45, 30],
  [
    { run: 0, end: 0, place: 3, s0: 0, s1: 20, pts: [] },
    { run: 0, end: 1, place: 3, s0: 70, s1: 100, pts: [] },
  ],
  [
    { run: 0, end: 0, place: 2, s0: -20, s1: 0, pts: [] },
    { run: 0, end: 1, place: 2, s0: 100, s1: 120, pts: [] },
    { run: 0, end: 0, place: 3, s0: -20, s1: 0, pts: [] },
    { run: 0, end: 1, place: 3, s0: 100, s1: 120, pts: [] },
  ],
  [wayPtsOut, wayPtsIn, walkOwnStart, walkOwnEnd, walkOtherStart, walkOtherEnd],
  cur,
);
assert(throatAt(wayTail, 0, 0) === 45 && throatAt(wayTail, 0, 1) === 30, "throatAt reads line 0's throats");
assert(throatAt(wayTail, 1, 0) === 0, "throatAt returns 0 for line with no throat");
checked += 2;

// Simulate an anchor shift on samples: offsets in wayTail still reconstruct the shifted world points.
const shiftX = -1234.5, shiftY = 567.25;
const waySamplesLocal = Float32Array.from(waySamplesWorld, (v, i) => v + (i % 2 ? shiftY : shiftX));
const wn = { samples: waySamplesLocal, lineTable: wayTable, lineTail: wayTail } as unknown as NetworkBuffers;
const evalRow = (r: number, x: number) => lineAt(wn, r, x);
const bayBothOther = [3 + BAY_SLOTS, 0, 3 + BAY_SLOTS, 0];
const bayOwn = [2 + BAY_SLOTS, 0, 2 + BAY_SLOTS, 0];

// Partner ways inside their windows
const wOut = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, 10, evalRow);
assert(wOut.way && Math.abs(wOut.pos[0] - (10 + shiftX)) < 1e-3 && Math.abs(wOut.pos[1] - (4 + shiftY)) < 1e-3 && wOut.pos[2] === 0, "trainRowAt gives way point inside start window");
const wIn = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, 85, evalRow);
assert(wIn.way && Math.abs(wIn.pos[0] - (85 + shiftX)) < 1e-3 && Math.abs(wIn.pos[1] - (4 + shiftY)) < 1e-3 && wIn.pos[2] === 0, "trainRowAt gives way point inside end window");
const wMid = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, 50, evalRow);
assert(!wMid.way && Math.abs(wMid.pos[0] - (50 + shiftX)) < 1e-3 && Math.abs(wMid.pos[1] - shiftY) < 1e-3, "trainRowAt gives own row outside way windows");
const wOwn = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayOwn, 0, 85, evalRow);
assert(!wOwn.way && Math.abs(wOwn.pos[1] - shiftY) < 1e-3, "trainRowAt gives own row for BAY_OWN");
const wNone = trainRowAt(wayTable, wayTail, 1, 0, 1, 0, 100, -1, bayBothOther, 0, 85, evalRow);
assert(!wNone.way && Math.abs(wNone.pos[0] - (285 + shiftX)) < 1e-3 && Math.abs(wNone.pos[1] - shiftY) < 1e-3, "trainRowAt gives own row where no way was sent");
checked += 5;

// Past each end: own walk for BAY_OWN, other walk for BAY_OTHER
const ownEnd = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayOwn, 0, 110, evalRow);
assert(ownEnd.way && Math.abs(ownEnd.pos[0] - (110 + shiftX)) < 1e-3 && Math.abs(ownEnd.pos[1] - (-1 + shiftY)) < 1e-3, "own walk past end 1");
const ownStart = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayOwn, 0, -10, evalRow);
assert(ownStart.way && Math.abs(ownStart.pos[0] - (-10 + shiftX)) < 1e-3 && Math.abs(ownStart.pos[1] - (-1 + shiftY)) < 1e-3, "own walk past end 0");
const otherEnd = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, 110, evalRow);
assert(otherEnd.way && Math.abs(otherEnd.pos[0] - (110 + shiftX)) < 1e-3 && Math.abs(otherEnd.pos[1] - (5 + shiftY)) < 1e-3, "other walk past end 1");
const otherStart = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, -10, evalRow);
assert(otherStart.way && Math.abs(otherStart.pos[0] - (-10 + shiftX)) < 1e-3 && Math.abs(otherStart.pos[1] - (5 + shiftY)) < 1e-3, "other walk past end 0");
checked += 4;

// Continuous across both stops (for both own and other places)
for (const [bay, label] of [[bayOwn, "own"], [bayBothOther, "other"]] as const) {
  for (const [d0, d1] of [[100 - 1e-3, 100 + 1e-3], [1e-3, -1e-3]]) {
    const a = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bay, 0, d0, evalRow).pos;
    const b = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bay, 0, d1, evalRow).pos;
    assert(Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.01, `${label} continuous across stop at ${d0.toFixed(1)}`);
    checked++;
  }
}

// Clamped past a walk's far end (never extrapolates straight on)
const clampEnd = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayOwn, 0, 150, evalRow);
assert(clampEnd.way && Math.abs(clampEnd.pos[0] - (120 + shiftX)) < 1e-3 && Math.abs(clampEnd.pos[1] - (-2 + shiftY)) < 1e-3, "clamped past end 1 walk");
const clampStart = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, -50, evalRow);
assert(clampStart.way && Math.abs(clampStart.pos[0] - (-20 + shiftX)) < 1e-3 && Math.abs(clampStart.pos[1] - (6 + shiftY)) < 1e-3, "clamped past end 0 walk");
// Where no walk was sent (line 1), clamps to the row's end
const clampDead = trainRowAt(wayTable, wayTail, 1, 0, 1, 0, 100, -1, bayOwn, 0, 130, evalRow);
assert(!clampDead.way && Math.abs(clampDead.pos[0] - (300 + shiftX)) < 1e-3 && Math.abs(clampDead.pos[1] - shiftY) < 1e-3, "dead end clamps to row end");
checked += 3;

// The shader's `wayAt`, run from its source, matches `lineTails.ts` `wayAt` inside and past both ends
const glsl = waysGlsl(TEX_W);
const body = glsl.slice(glsl.indexOf("{") + 1, glsl.lastIndexOf("}"))
  .replace(/texelFetch\(u_tail, tc\((.+?), \d+\), 0\)\.xy/g, "fetch($1)")
  .replace(/^\s*(float|int|vec2)\s+/gm, "let ")
  .replace(/\bmax\(/g, "Math.max(")
  .replace(/\bmin\(/g, "Math.min(")
  .replace(/\bfloor\(/g, "Math.floor(")
  .replace(/\bint\(/g, "Math.trunc(")
  .replace(/\bfloat\(/g, "(");
const mix = (a: number[], b: number[], f: number) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
const gpuWay = new Function("first", "count", "span", "into", "fetch", "mix", "clamp", body) as (
  first: number, count: number, span: number, into: number, f: (i: number) => number[], m: typeof mix, cl: typeof clamp,
) => number[];
for (const end of [0, 1]) {
  const hdr = wayHeader(0) + 1 + end;
  const at = Math.round(wayTail[hdr * 2]), n = Math.round(wayTail[hdr * 2 + 1]);
  assert(n === 3, `expected 3 tail entries for run 0 end ${end}, got ${n}`);
  for (let i = 0; i < n; i++) {
    const e = at + i * WAY_ENTRY;
    const s0 = wayTail[(e + 1) * 2], s1 = wayTail[(e + 1) * 2 + 1];
    const first = Math.round(wayTail[(e + 2) * 2]), count = Math.round(wayTail[(e + 2) * 2 + 1]);
    for (const s of [s0 - 15, s0, (s0 + s1) / 2, s1, s1 + 15]) {
      const g = gpuWay(first, count, s1 - s0, s - s0, (j) => [wayTail[j * 2], wayTail[j * 2 + 1]], mix, clamp);
      const c = wayAt(wayTail, first, count, s0, s1, s);
      assert(Math.abs(g[0] - c[0]) < 1e-9 && Math.abs(g[1] - c[1]) < 1e-9, `shader wayAt matches TS at entry ${i} end ${end} s=${s}`);
      checked++;
    }
  }
}

// TRAIN_VS holds waysGlsl, calls trainRowAt for car and chord ends, and has no lineAtX
assert(TRAIN_VS.includes(glsl), "TRAIN_VS holds waysGlsl");
assert(!TRAIN_VS.includes("lineAtX"), "TRAIN_VS has no lineAtX");
for (const call of [
  "trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD, Rc, rc, dc)",
  "trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD - vec2(0.0, h), Rb, rb, db)",
  "trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD + vec2(0.0, h), Rf, rf, df)",
]) assert(TRAIN_VS.includes(call), `TRAIN_VS has ${call}`);
checked += 5;

// u_tail's texture unit stays a vertex-sampler one (WebGL2 guarantees 16: units 0-15), bound in bindTrainTextures
const unit = draw.match(/bind\((\d+),\s*rnd\.tex\.tail,\s*u\.u_tail\)/);
assert(unit && +unit[1] < 16, "u_tail's texture unit is below 16");
checked++;

// Overhang `endClear` comes from `runRows.walks` per (run, end, place), 0 where no walk was sent
{
  const edges = [{ id: 1, a: 10, b: 20, tracks: 6 }] as unknown as Parameters<typeof terminalEnds>[0];
  const nodes = [
    { id: 10, platform: 200 },
    { id: 20, platform: 200 },
  ] as unknown as Parameters<typeof terminalEnds>[1];
  const lines = [{
    id: 0, ok: true, stops: [10, 20], path: [1 << 1], loopKind: 0,
    runRows: {
      mirror: false, runsOn: [false, false], places: [[2, 3, 5], [2]], own: [], back: [], throat: [50, 0], alt: [],
      walks: [
        { run: 0, end: 1, place: 2, s0: 1000, s1: 1060, pts: [] }, // own walk at stop 20: 60 m
        { run: 0, end: 1, place: 3, s0: 1000, s1: 1035, pts: [] }, // alt platform 3 walk at stop 20: 35 m
        { run: 0, end: 1, place: 5, s0: 1000, s1: 1020, pts: [] }, // alt platform 5 walk at stop 20: 20 m
        { run: 1, end: 0, place: 2, s0: -60, s1: 0, pts: [] },
        { run: 1, end: 0, place: 3, s0: -35, s1: 0, pts: [] },
        { run: 1, end: 0, place: 5, s0: -20, s1: 0, pts: [] },
        // stop 10 (run 1 end 1 / run 0 end 0): no walk sent -> 0 overhang
      ],
    },
  }, {
    id: 1, ok: true, stops: [10, 20], path: [1 << 1], loopKind: 0,
    runRows: {
      mirror: false, runsOn: [false, false], places: [[0, 1], [0]], own: [], back: [], throat: [50, 0], alt: [], walks: [],
    },
  }] as unknown as Parameters<typeof terminalEnds>[2];
  const ends = terminalEnds(edges, nodes, lines);
  const [e0, e1] = ends.get(0)!;
  assert(e0 && e0.thru && e0.walkIn?.[2] === 60 && e0.walkIn?.[3] === 35 && e0.walkIn?.[5] === 20, "terminalEnds reads walk lengths by platform key at stop 20");
  assert(e1 && !e1.thru && Object.keys(e1.walkIn ?? {}).length === 0 && Object.keys(e1.walkOut ?? {}).length === 0, "terminalEnds marks end with no walk as thru=false");
  // Three arriving trips on line 0 take platforms 2, 3, 5; line 1 on disjoint [0, 1] takes 0 without colliding.
  const p1 = profileOf(1, 0, 0);
  const cur = new Float32Array([
    0, 0, 120, NaN,    // line 0 trip 0 -> key 2
    0, 10, 130, NaN,   // line 0 trip 1 -> key 3
    0, 20, 140, NaN,   // line 0 trip 2 -> key 5
    p1, 5, 125, NaN,   // line 1 trip 0 -> key 0 (independent of line 0)
  ]);
  const bays = assignBays(cur, 0, null, ends, () => ({ arrive: 60, at: () => 20 }));
  assert(bayCode(bays[2]) === 2 && bayCode(bays[6]) === 3 && bayCode(bays[10]) === 5 && bayCode(bays[14]) === 0, "assignBays assigns real track keys across 3+ platforms and disjoint lines");
  assert(Math.abs(endClear(bays[3], 160) - (80 - 60)) < 1e-6, "own bay overhang capped at 60 m walk");
  assert(Math.abs(endClear(bays[7], 160) - (80 - 35)) < 1e-6, "alt platform 3 overhang capped at 35 m walk");
  assert(Math.abs(endClear(bays[11], 160) - (80 - 20)) < 1e-6, "alt platform 5 overhang capped at 20 m walk");
  checked += 6;
}

// `pointAt` tangent near a stop shifts chord ends by their own `sampleSide` (matching GPU `shiftAt`, no heading skew)
{
  const kM = kAtY(0, anchor());
  const sideM = 2.0; // rail lies 2 m left of row centreline (local y points south -> y = -2 * kM)
  const railY = -sideM * kM;
  const sSamples = new Float32Array([0, 0, 50 * kM, 0, 100 * kM, 0]);
  const sSide = new Float32Array([sideM, sideM, sideM]);
  const sTable = new Float32Array([0, 3, 100, 50, 0, 0, 0, 0]);
  const sTail = new Float32Array((WAY_HDR + WAY_ENTRY + 3) * 2);
  const walkWorld = new Float64Array([100 * kM, railY, 110 * kM, railY, 120 * kM, railY]);
  rowWays(
    sTail, 0, -1, sTable, sSamples, [0, 0], [],
    [{ run: 0, end: 1, place: 0, s0: 100, s1: 120, pts: [] }],
    [walkWorld], WAY_HDR,
  );
  const sn = {
    vehicles: Float32Array.of(160, 8, 8, LineKind.Train),
    samples: sSamples, sampleSide: sSide, lineTable: sTable, lineTail: sTail,
    meta: packMeta(1, [[0, 0, 2, 100, 100]]),
    phases: new Float32Array([0, 0, 1, 0, 100, 100, 0, 0]),
  } as unknown as NetworkBuffers;
  const at = tripAt(sn, 0, 0, 99, 200, undefined, [0, -21, 0, -21], 0);
  assert(at !== null, "tripAt near stop");
  // d = 99 m -> d-5 = 94 (on row, side = 2 m), d+5 = 104 (on walk, side = 0, already at railY):
  // single-step chord-end shift (matching GPU `shiftAt`) reduces the 11.3° raw skew (|dy/dx|=0.2) to < 0.3°.
  assert(Math.abs(at.dy / at.dx) < 0.005 && at.dx > 0, `pointAt tangent near stop must not skew: dx=${at.dx}, dy=${at.dy}`);
  assert(Math.abs(at.y - railY) < 0.01, `pointAt y near stop must stay on rail: y=${at.y} vs ${railY}`);
  checked += 3;
}

console.log(`curvedTerminus: ${checked} checks passed`);
