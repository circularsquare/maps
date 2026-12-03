// T-5265: a built rail stroke's width basis (`core` in STROKE_VS) is the same on every shape of piece (single,
// double, 3+ track bundle member, crossover) in every coloring view, so no view steps at a junction.
// The rule is run from the shader's own source, not a copy. Run with: npx vite-node src/map/strokeWidth.test.ts
import { STROKE_VS } from "./rendererShaders";
import { F_MEMBER } from "./strokeSlots";
import { kAtY } from "./geo";
import { linePoints, trackShift } from "./networkLines";
import { HALF_GAP_M, NO_TRACKS, offsetsOf, trackLane, trackPoints } from "./trackStrokes";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// from `bool bpLine` to `float core`, GLSL declarations read as JS
const from = STROKE_VS.indexOf("  bool bpLine"), to = STROKE_VS.indexOf("\n", STROKE_VS.indexOf("  float core ="));
assert(from > 0 && to > from, "STROKE_VS no longer has the bpLine..core slice");
const body = STROKE_VS.slice(from, to)
  .replace(/^\s*(bool|float|int)\s+/gm, "let ")
  .replace(/\{ gl_Position = [^;]*; return; \}/g, "return NaN;");
const coreOf = new Function("env", `with (env) {\n${body}\nreturn core;\n}`) as (env: object) => number;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const env = (o: { kind: number; traffic: number; z: number; flags: number; lane: number; blueprint?: boolean }) => ({
  mix, max: Math.max,
  u_kind: o.kind, u_band_traffic: o.traffic, u_lane_mode: 2, u_casing: 0,
  u_lanes: { x: 4, y: 0, z: o.z, w: 1 }, u_width: { x: 8.58, y: 0, z: 1 }, u_bp: { x: 6, y: 1 },
  flags: o.flags, a_lane: { x: o.lane, y: o.lane },
  blueprint: !!o.blueprint, placement: false, ghost: false, tram: false, busway: false, hsr: false,
  bpTrack: !!o.blueprint && o.kind === 0,
});

// every shape a piece's stroke takes: [flags, lane] for single, double, a 3+ bundle's member track, a crossover
const shapes: [string, number, number][] = [["single", 0, 0], ["double", F_MEMBER, 1], ["bundle member", F_MEMBER, 0], ["crossover", F_MEMBER, 0], ["double, no member flag", 0, 1]];
// Line view's lines and bare track, Traffic view's lines, Level/Speed/Profit's track
const views: [string, number, number][] = [["Line: lines", 1, 0], ["Line: track", 0, 0], ["Traffic: lines", 1, 1], ["Level/Speed/Profit: track", 0, 0]];
let n = 0;
for (const [view, kind, traffic] of views) {
  for (const z of [0, 0.25, 0.5, 1]) {
    const cores = shapes.map(([shape, flags, lane]) => [shape, coreOf(env({ kind, traffic, z, flags, lane }))] as const);
    for (const [shape, c] of cores) {
      assert(Number.isFinite(c) && Math.abs(c - cores[0][1]) < 1e-9, `${view}, growth ${z}: ${shape} core ${c} != single ${cores[0][1]}`);
      n++;
    }
  }
}
// a blueprint's double still reads apart from its single far out (T-3136), so the check above is not vacuous
const bp = (flags: number, lane: number) => coreOf(env({ kind: 0, traffic: 0, z: 0, flags, lane, blueprint: true }));
assert(bp(0, 1) > bp(0, 0), "blueprint double track no longer wider than single far out");
console.log(`strokeWidth: ${n} built shape/view/zoom cases share single track's width; ok`);

// One core wide is not enough if a line's strokes on a piece sit apart: until double track's tracks part (zoom 16 and
// out, where the Line view's bands are fully on) a plain double's line is one stroke on its centre line, so a line's
// stroke on any one track of any piece must be moved back onto that line by its metres to it (`linePoints`), banded or
// not, or a bundle or crossover section draws as wide as its tracks' spacing plus a stroke.
const L = 200, k0 = kAtY(0), centre = Float32Array.from({ length: 9 }, (_, i) => (i % 3 === 0 ? (i / 3) * L * k0 / 2 : 0));
const piece = (offs: number[], apart = false) => ({ ec: { pts: centre, offs, spread: NO_TRACKS, eases: NO_TRACKS, held: "" }, tp: trackPoints(centre, offs, undefined, apart) });
// [shape, piece, own track (undefined: the piece's one track or its middle)]
const tracks: [string, ReturnType<typeof piece>, number | undefined][] = [];
const bundle = piece(offsetsOf({ tracks: 4 }));
const narrowing = piece([-6, -6, -2, -2, -2, -2, 2, 2, 2, 6, 6, 2]);
const rails = piece([-HALF_GAP_M, -HALF_GAP_M, -HALF_GAP_M, HALF_GAP_M, HALF_GAP_M, HALF_GAP_M], true);
const wide = piece([-3, -3, -3, 3, 3, 3], true);
for (let t = 0; t < 4; t++) tracks.push(["4-track bundle", bundle, t], ["4-track narrowing to 2", narrowing, t]);
for (let t = 0; t < 2; t++) tracks.push(["one rail of a double", rails, t], ["wide double", wide, t]);
tracks.push(["crossover section's left track", piece([2, 2, 2]), undefined], ["crossover section's right track", piece([-2, -2, -2]), undefined], ["crossover's S", piece([0, 2, -2]), undefined]);
let m = 0;
for (const [shape, { ec, tp }, t] of tracks) {
  const dr = t === undefined ? tp : trackLane(tp, t)!;
  assert(dr && dr.lpts !== centre, `${shape} ${t}: not drawn off its centre line, so not a case`);
  for (const reverse of [false, true]) {
    const lp = linePoints(dr, reverse, null, 0, trackShift(ec, L, t !== undefined, t));
    assert(lp, `${shape} ${t}: a line with no band keeps its own track's offset, ${HALF_GAP_M * 2} m or more of extra width at zoom 16`);
    let off = 0;
    for (let q = 0; q < lp.pts.length / 3; q++) {
      const drawnM = -lp.pts[q * 3 + 1] / kAtY(lp.pts[q * 3 + 1]), toMidM = (reverse ? -1 : 1) * lp.band[q * 3 + 2];
      off = Math.max(off, Math.abs(drawnM + toMidM));
      assert(lp.band[q * 3 + 1] === 0, `${shape} ${t}: narrower than a line`);
    }
    assert(off < 0.05, `${shape} ${t}${reverse ? " (b to a)" : ""}: folded ${off.toFixed(2)} m off its piece's centre line`);
    m++;
  }
}
console.log(`strokeWidth: ${m} line strokes on one track of a bundle, crossover or double fold onto the centre line; ok`);
