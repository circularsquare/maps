// T-5459: a train overhanging a curved through terminus follows the track carrying on past it (the rest of the piece past
// a station placed mid-piece; the piece carrying on through a node) rather than the straight tangent; an end with no
// track past it still runs straight on. The train shader's `tailAt` is run from its own source against networkEval's.
// Run with: npx vite-node src/map/curvedTerminus.test.ts
import { anchor, anchorShift, kAtY, WORLD_ANCHOR } from "./geo";
import { rowTails, rowWays, TAIL_N, TAIL_ROW, tailAt, tailBase, tailGlsl, throatAt, WAY_HDR, type TailLook } from "./lineTails";
import { lineAt, lineAtX } from "./networkEval";
import type { NetworkBuffers } from "./networkTypes";
import draw from "./rendererDraw.ts?raw";
import { TEX_W, TRAIN_VS } from "./rendererShaders";
import { BAY_OTHER, BAY_OWN, trainRowAt } from "./terminalBays";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const R = 400, k = kAtY(0, anchor()), STEP = 25;
/** x, y, z triples round the circle of radius R about (0, -R) from angle `a0` to `a1` (rad; 0 at the origin) */
const arc = (a0: number, a1: number, n = 200) => {
  const out: number[] = [];
  for (let i = 0; i <= n; i++) {
    const a = a0 + ((a1 - a0) * i) / n;
    out.push(R * Math.sin(a), -R + R * Math.cos(a), 0);
  }
  return new Float32Array(out);
};
const offCircle = ([x, y]: readonly number[]) => Math.abs(Math.hypot(x, y + R) - R);

// piece 10 runs round from -0.6 to 0.5 rad: a station placed mid-piece at 0.3 of it starts the line; node 2 at its b end
// is a through station, where piece 11 carries on round the circle and piece 12 branches off square to it. Piece 13
// (row 1) ends at nodes with nothing beyond.
const A0 = -0.6, A1 = 0.5, CUT = 0.3, aCut = A0 + CUT * (A1 - A0);
const pts = new Map<number, Float32Array>([
  [10, arc(A0, A1)],
  [11, arc(A1, A1 + 0.8)],
  [12, new Float32Array([R * Math.sin(A1), -R + R * Math.cos(A1), 0, R * Math.sin(A1) + 300 * Math.sin(A1 - Math.PI / 2), -R + R * Math.cos(A1) + 300 * Math.cos(A1 - Math.PI / 2), 0])],
  [13, new Float32Array([2000, 0, 0, 2100, 0, 0])],
]);
const ends = new Map([[10, { a: 1, b: 2 }], [11, { a: 2, b: 3 }], [12, { a: 2, b: 4 }], [13, { a: 5, b: 6 }]]);
const offset = [...anchorShift(anchor(), WORLD_ANCHOR), 0];
const look: TailLook = {
  pts: (id) => {
    const p = pts.get(id);
    return p && Float64Array.from(p, (v, i) => v + offset[i % 3]);
  },
  ends: (id) => ends.get(id),
  // (networkLines.ts `continuingEdge`'s pick at these nodes: the way most nearly straight on)
  onward: (node, from) => (node === 2 && from === 10 ? 11 : -1),
};

// row 0: the line from the cut round to node 2; row 1: piece 13 run b to a
const samples: number[] = [], table: number[] = [];
const lenM = (R * (A1 - aCut)) / k, count = Math.ceil(lenM / STEP) + 1;
for (let i = 0; i < count; i++) {
  const a = aCut + (Math.min(i * STEP, lenM) * k) / R;
  samples.push(R * Math.sin(a), -R + R * Math.cos(a));
}
table.push(0, count, lenM, STEP);
samples.push(2100, 0, 2000, 0);
table.push(count, 2, 100 / k, 100 / k);

const lineTail = new Float32Array(2 * TAIL_ROW * 2);
rowTails(lineTail, 0, [10 << 1], [CUT, 1], look);
rowTails(lineTail, 1, [(13 << 1) | 1], [], look);
const n = { samples: new Float32Array(samples), lineTable: new Float32Array(table), lineTail } as unknown as NetworkBuffers;
const bare = { ...n, lineTail: undefined } as NetworkBuffers;

assert(lineTail[tailBase(0, 0) * 2] === 1 && lineTail[tailBase(0, 1) * 2] === 1, "row 0 has a tail at both ends");
assert(lineTail[tailBase(1, 0) * 2] === 0 && lineTail[tailBase(1, 1) * 2] === 0, "a row with no track past its ends has no tail");

let checked = 0;
// (between two tail points it cuts the curve's chord: off it by at most the sagitta)
const tol = (10 * k) ** 2 / (8 * R) + 0.01;
// overhang up to 80 m (half a 8-car train) past either end of row 0
for (const e of [5, 20, 47, 80]) {
  for (const [d, what] of [[lenM + e, "past the through node"], [-e, "back past the mid-piece cut"]] as const) {
    const p = lineAtX(n, 0, d), straight = lineAtX(bare, 0, d);
    assert(p.every(Number.isFinite), `${what} ${e} m: finite`);
    assert(offCircle(p) < tol, `${what} ${e} m: on the track carrying on (off it by ${offCircle(p).toFixed(3)})`);
    // (the tangent drifts off the curve as e^2 / 2R)
    if (e >= 20) assert(offCircle(straight) > 10 * offCircle(p) + 0.2, `${what} ${e} m: closer than straight on (${offCircle(straight).toFixed(3)})`);
    // and as far along it as it is past the end
    const along = (Math.abs(Math.atan2(p[0], p[1] + R) - (d > 0 ? A1 : aCut)) * R) / k;
    assert(Math.abs(along - e) < 0.05, `${what} ${e} m: ${along.toFixed(3)} m along the track`);
    checked++;
  }
}
// carried on and drawn as before at the very end, and continuous across it
for (const [d0, d1] of [[lenM - 1e-3, lenM + 1e-3], [1e-3, -1e-3]]) {
  const a = lineAtX(n, 0, d0), b = lineAtX(n, 0, d1);
  assert(Math.hypot(a[0] - b[0], a[1] - b[1]) < 0.01, `continuous across the end at ${d0.toFixed(1)}`);
}
// past the tail's last point it runs straight on, still finite
const far = lineAtX(n, 0, lenM + TAIL_N * 10 + 50);
assert(far.every(Number.isFinite), "past the tail: finite");
// row 1, no track past either end: straight on, as before
for (const d of [-30, 100 / k + 30]) {
  const p = lineAtX(n, 1, d), q = lineAtX(bare, 1, d);
  assert(p.every(Number.isFinite) && p[0] === q[0] && p[1] === q[1], `no tail at ${d}: straight on`);
  assert(Math.abs(p[1]) < 1e-6, `no tail at ${d}: on the piece's line`);
  checked++;
}

// the shader's `tailAt`, run from its source, against networkEval's
const glsl = tailGlsl(TEX_W);
const body = glsl.slice(glsl.indexOf("{") + 1, glsl.lastIndexOf("}"))
  .replace(/texelFetch\(u_tail, tc\((.+?), \d+\), 0\)\.xy/g, "fetch($1)")
  .replace(/vec2\(0\.0\)/g, "[0, 0]")
  .replace(/^\s*(float|int|vec2)\s+/gm, "let ")
  .replace(/\bmin\(/g, "Math.min(")
  .replace(/\bfloor\(/g, "Math.floor(")
  .replace(/\bint\(/g, "Math.trunc(")
  .replace(/\bfloat\(/g, "(");
const mix = (a: number[], b: number[], f: number) => [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
const gpuTail = new Function("o", "e", "fetch", "mix", body) as (o: number, e: number, f: (i: number) => number[], m: typeof mix) => number[];
for (const end of [0, 1]) {
  const o = tailBase(0, end);
  for (let e = 0; e < TAIL_N * 10 + 40; e += 3.7) {
    const g = gpuTail(o, e, (i) => [lineTail[i * 2], lineTail[i * 2 + 1]], mix), c = tailAt(lineTail, o, e);
    assert(Math.abs(g[0] - c[0]) < 1e-9 && Math.abs(g[1] - c[1]) < 1e-9, `shader tailAt matches networkEval's at end ${end}, ${e} m`);
    checked++;
  }
}
// the train shader reads it via trainRowAt for every car and both ends of its chord, on the row each is on
assert(TRAIN_VS.includes(glsl), "TRAIN_VS holds tailGlsl");
for (const call of ["trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD, Rc, rc, dc)", "trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD - h, Rb, rb, db)", "trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD + h, Rf, rf, df)", `row * ${TAIL_ROW} + (past ? ${TAIL_N + 1} : 0)`])
  assert(TRAIN_VS.includes(call), `TRAIN_VS has ${call}`);

// T-7086: partner-platform ways and throats packed into lineTail after the rows' tails
const wayPtsOut = new Float64Array([10, 4, 20, 4, 30, 4]);
const wayPtsIn = new Float64Array([70, 4, 85, 4, 100, 4]);
const waySamplesWorld = new Float64Array([0, 0, 50, 0, 100, 0, 200, 0, 300, 0]);
const wayTable = new Float32Array([0, 3, 100, 50, 3, 2, 100, 100]);
const wayTail = new Float32Array((2 * TAIL_ROW + 2 * WAY_HDR + 6) * 2);
let cur = 2 * TAIL_ROW + 2 * WAY_HDR;
cur = rowWays(
  wayTail, 2, 0, -1, wayTable, waySamplesWorld,
  [45, 30],
  [
    { run: 0, end: 0, s0: 0, s1: 20, pts: [] },
    { run: 0, end: 1, s0: 70, s1: 100, pts: [] },
  ],
  [wayPtsOut, wayPtsIn],
  cur,
);
assert(throatAt(wayTail, 2, 0, 0) === 45 && throatAt(wayTail, 2, 0, 1) === 30, "throatAt reads line 0's throats");
assert(throatAt(wayTail, 2, 1, 0) === 0, "throatAt returns 0 for line with no throat");
// Simulate an anchor shift on samples: offsets in wayTail still reconstruct the shifted world points.
const shiftX = -1234.5, shiftY = 567.25;
const waySamplesLocal = Float32Array.from(waySamplesWorld, (v, i) => v + (i % 2 ? shiftY : shiftX));
const wn = { samples: waySamplesLocal, lineTable: wayTable, lineTail: wayTail } as unknown as NetworkBuffers;
const evalRow = (r: number, x: number) => lineAtX(wn, r, x);
const evalEnd = (r: number, x: number) => lineAt(wn, r, x);
const bayBothOther = [BAY_OTHER + 4, 0, BAY_OTHER + 4, 0];
const bayOwn = [BAY_OWN + 4, 0, BAY_OWN + 4, 0];
// Inside start window (s = 10 -> midpoint of wayPtsOut = (20, 4))
const wOut = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, 10, evalRow, evalEnd);
assert(wOut.way && Math.abs(wOut.pos[0] - (20 + shiftX)) < 1e-3 && Math.abs(wOut.pos[1] - (4 + shiftY)) < 1e-3 && wOut.pos[2] === 0, "trainRowAt gives way point inside start window");
// Inside end window (s = 85 -> midpoint of wayPtsIn = (85, 4))
const wIn = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, 85, evalRow, evalEnd);
assert(wIn.way && Math.abs(wIn.pos[0] - (85 + shiftX)) < 1e-3 && Math.abs(wIn.pos[1] - (4 + shiftY)) < 1e-3 && wIn.pos[2] === 0, "trainRowAt gives way point inside end window");
// Outside both windows (s = 50 -> own row at (50, 0))
const wMid = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, 50, evalRow, evalEnd);
assert(!wMid.way && Math.abs(wMid.pos[0] - (50 + shiftX)) < 1e-3 && Math.abs(wMid.pos[1] - shiftY) < 1e-3, "trainRowAt gives own row outside way windows");
// Own platform bay -> own row even inside way window
const wOwn = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayOwn, 0, 85, evalRow, evalEnd);
assert(!wOwn.way && Math.abs(wOwn.pos[1] - shiftY) < 1e-3, "trainRowAt gives own row for BAY_OWN");
// Line 1 has no way slots -> own row even with BAY_OTHER
const wNone = trainRowAt(wayTable, wayTail, 1, 0, 1, 0, 100, -1, bayBothOther, 0, 85, evalRow, evalEnd);
assert(!wNone.way && Math.abs(wNone.pos[0] - (285 + shiftX)) < 1e-3 && Math.abs(wNone.pos[1] - shiftY) < 1e-3, "trainRowAt gives own row where no way was sent");
// Past stop ends at a through Terminal: straight on from the way's end segment
const wPastEnd = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, 115, evalRow, evalEnd);
assert(wPastEnd.way && Math.abs(wPastEnd.pos[0] - (115 + shiftX)) < 1e-3 && Math.abs(wPastEnd.pos[1] - (4 + shiftY)) < 1e-3, "trainRowAt runs straight on past way end stop");
const wPastStart = trainRowAt(wayTable, wayTail, 0, 0, 0, 0, 100, -1, bayBothOther, 0, -10, evalRow, evalEnd);
assert(wPastStart.way && Math.abs(wPastStart.pos[0] - (0 + shiftX)) < 1e-3 && Math.abs(wPastStart.pos[1] - (4 + shiftY)) < 1e-3, "trainRowAt runs straight on past way start stop");
checked += 9;

// a continuation split over short pieces (a joint at 0.3 rad out of 0.8, node 7) curves like the unsplit one
pts.set(14, arc(A1, A1 + 0.3, 75));
pts.set(15, arc(A1 + 0.3, A1 + 0.8, 125));
ends.set(14, { a: 2, b: 7 });
ends.set(15, { a: 7, b: 3 });
const splitLook: TailLook = {
  ...look,
  onward: (node, from) => (node === 2 && from === 10 ? 14 : node === 7 && from === 14 ? 15 : -1),
};
const splitTail = new Float32Array(lineTail.length);
rowTails(splitTail, 0, [10 << 1], [CUT, 1], splitLook);
const sTol = (10 * k) ** 2 / (8 * R) + 0.01;
const o1 = tailBase(0, 1);
for (let j = 1; j <= TAIL_N; j++)
  for (const c of [0, 1])
    assert(Math.abs(splitTail[(o1 + j) * 2 + c] - lineTail[(o1 + j) * 2 + c]) < sTol, `split continuation tail point ${j} matches the unsplit one`);
assert(splitTail[o1 * 2] === 1, "split continuation has a tail");
// a loop of onward pieces ends rather than hanging
rowTails(new Float32Array(lineTail.length), 0, [10 << 1], [CUT, 1], { ...look, onward: (node, from) => (node === 2 ? 10 : from === 10 ? 10 : -1) });

// u_tail's texture unit stays a vertex-sampler one (WebGL2 guarantees 16: units 0-15), bound in bindTrainTextures
const unit = draw.match(/bind\((\d+),\s*rnd\.tex\.tail,\s*u\.u_tail\)/);
assert(unit && +unit[1] < 16, "u_tail's texture unit is below 16");

console.log(`curvedTerminus: ${checked} checks passed`);
