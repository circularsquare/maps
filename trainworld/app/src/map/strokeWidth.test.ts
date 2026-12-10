// T-5265, T-5750: a built rail stroke's width basis (`core` in STROKE_VS) is the same on every multi-track shape of
// piece (double, 3+ track bundle member, crossover), thinner on single track, at every zoom and in every coloring
// view, so no view steps at a junction between multi-track pieces and no line narrows as you zoom in.
// The rule is run from the shader's own source, not a copy. Run with: npx vite-node src/map/strokeWidth.test.ts
import { STROKE_VS } from "./rendererShaders";
import { F_MEMBER } from "./strokeSlots";
import { kAtY } from "./geo";
import { linePoints } from "./networkLines";
import { HALF_GAP_M } from "./trackStrokes";
import { LINE_VIEW_WIDTH, bandWidth } from "./bandConstants";
import demandSrc from "./demandLayers.ts?raw";
import { interp } from "./gl";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
// (rendererParts' imports read the page's address when loaded)
(globalThis as Record<string, unknown>).location ??= { search: "" };
const { BP_NARROW, BP_RAIL_SHARE, LINE_PX, laneState } = await import("./rendererParts");
// the Traffic view's thinnest line, read from demandLayers.ts's source (importing it starts the game's UI)
const W_MIN = Number(/export const W_MIN = ([\d.]+)/.exec(demandSrc)?.[1]);
const TRAFFIC_WIDTH = Number(/export const TRAFFIC_WIDTH = ([\d.]+) \/ LINE_VIEW_WIDTH;/.exec(demandSrc)?.[1]) / LINE_VIEW_WIDTH;
assert(W_MIN > 0 && TRAFFIC_WIDTH > 0, "demandLayers.ts no longer has W_MIN and TRAFFIC_WIDTH in the form read here");

// from `bool bpLine` to the pixel floor (`w = max(w, floorPx);`), GLSL declarations read as JS; a stroke the shader
// moves off screen gives null
const from = STROKE_VS.indexOf("  bool bpLine"), floorAt = STROKE_VS.indexOf("  w = max(w, floorPx);"), to = STROKE_VS.indexOf("\n", floorAt);
assert(from > 0 && floorAt > STROKE_VS.indexOf("  float core =") && to > from, "STROKE_VS no longer has the bpLine..floorPx slice");
const body = STROKE_VS.slice(from, to)
  .replace(/^\s*(bool|float|int)\s+/gm, "let ")
  .replace(/\{ gl_Position = [^;]*; return; \}/g, "return null;");
type Drawn = { core: number; w: number; lane_off: number } | null;
const drawnOf = new Function("env", `with (env) {\n${body}\nreturn { core, w, lane_off };\n}`) as (env: object) => Drawn;
const coreOf = (e: object) => drawnOf(e)?.core ?? NaN;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const glsl = { mix, clamp, max: Math.max, min: Math.min, float: Number, bandWidth, gl_VertexID: 0, v_dash: 0 };
// everything the slice reads that this test does not vary: no selection, band, cap, crowding, overlay or ghost
const quiet = {
  sel: false, u_sel_edge_n: 0, u_mute: { x: 0, y: 0 }, u_only_sel: 0, u_full_pass: 0, u_full_px: 0, u_full_out: 0, u_full_dash: 0,
  u_band: 0, a_band: { x: 0, y: 0, z: 0, w: 0 }, a_band_m: { x: 0, y: 0 }, a_full: { x: 0, y: 0 }, u_cap: 0, u_band_gap: 0,
  u_by_level: 0, u_by_speed: 0, u_by_profit: 0, u_hsr: { x: 1, y: 0, z: 0 }, u_ghost_layer: -1, u_ghost_min: { x: 0, y: 0 }, u_lane_off: 0,
  striped: false, busway: false, hsr: false, ghost: false, placement: false,
};
const env = (o: { kind: number; traffic: number; z: number; flags: number; lane: number; blueprint?: boolean }) => ({
  ...glsl, ...quiet,
  u_kind: o.kind, u_band_traffic: o.traffic, u_lane_mode: 2, u_casing: 0,
  u_lanes: { x: 4, y: 0, z: o.z, w: 1 }, u_width: { x: 8.58, y: 0, z: 1 }, u_bp: { x: 6, y: 1 },
  flags: o.flags, a_lane: { x: o.lane, y: o.lane }, a_wmul: { x: 1, y: 0, z: 0 },
  blueprint: !!o.blueprint, tram: false, bpTrack: !!o.blueprint && o.kind === 0,
});

// every multi-track shape a piece's stroke takes: [flags, lane] for double, a 3+ bundle's member track, a crossover
const multi: [string, number, number][] = [["double", F_MEMBER, 1], ["bundle member", F_MEMBER, 0], ["crossover", F_MEMBER, 0], ["double, no member flag", 0, 1]];
// Line view's lines and bare track, Level/Speed/Profit's track (Traffic view's lines are their riders' width, below)
const views: [string, number][] = [["Line: lines", 1], ["Line: track", 0], ["Level/Speed/Profit: track", 0]];
let n = 0;
for (const [view, kind] of views) {
  const single0 = coreOf(env({ kind, traffic: 0, z: 0, flags: 0, lane: 0 }));
  const double0 = coreOf(env({ kind, traffic: 0, z: 0, flags: F_MEMBER, lane: 1 }));
  assert(single0 < double0, `${view}: single track's core ${single0} not thinner than double's ${double0}`);
  for (const z of [0, 0.25, 0.5, 1]) {
    const single = coreOf(env({ kind, traffic: 0, z, flags: 0, lane: 0 }));
    assert(Math.abs(single - single0) < 1e-9, `${view}, growth ${z}: single core ${single} != far out ${single0}`);
    for (const [shape, flags, lane] of multi) {
      const c = coreOf(env({ kind, traffic: 0, z, flags, lane }));
      assert(Number.isFinite(c) && Math.abs(c - double0) < 1e-9, `${view}, growth ${z}: ${shape} core ${c} != double far out ${double0}`);
      n++;
    }
  }
}
// a line's Traffic view width is its riders' alone, the same on every shape (T-3580)
for (const z of [0, 1]) for (const [shape, flags, lane] of [["single", 0, 0] as const, ...multi]) {
  const c = coreOf(env({ kind: 1, traffic: 1, z, flags, lane })), s = coreOf(env({ kind: 1, traffic: 1, z, flags: 0, lane: 0 }));
  assert(Math.abs(c - s) < 1e-9, `Traffic: lines, growth ${z}: ${shape} core ${c} != single ${s}`);
  n++;
}
// a blueprint's double still reads apart from its single far out (T-3136), so the check above is not vacuous
const bp = (flags: number, lane: number) => coreOf(env({ kind: 0, traffic: 0, z: 0, flags, lane, blueprint: true }));
assert(bp(0, 1) > bp(0, 0), "blueprint double track no longer wider than single far out");
console.log(`strokeWidth: ${n} built shape/view/zoom cases keep their single or multi-track width; ok`);

// One core wide is not enough if a line's strokes on a piece sit apart: until double track's tracks part (zoom 16 and
// out, where the Line view's bands are fully on) a plain double's line is one stroke on its centre line, so a line's
// stroke on any one track of any piece must be moved back onto that line by its metres to it (`linePoints`), banded or
// not, or a bundle or crossover section draws as wide as its tracks' spacing plus a stroke.
const L = 200, k0 = kAtY(0), centre = Float32Array.from({ length: 9 }, (_, i) => (i % 3 === 0 ? (i / 3) * L * k0 / 2 : 0));
// a piece's tracks as the sim lays them (`rail_polylines`): track t at offs[3t + i] m to the left of centre point i (the
// centre line runs east, local y south)
const piece = (offs: number[]) => Array.from({ length: offs.length / 3 }, (_, t) => Float32Array.from(centre, (v, k) => (k % 3 === 1 ? -offs[t * 3 + Math.floor(k / 3)] * k0 : v)));
const tracks: [string, Float32Array, number][] = [];
const bundle = piece([-6, -6, -6, -2, -2, -2, 2, 2, 2, 6, 6, 6]);
const narrowing = piece([-6, -6, -2, -2, -2, -2, 2, 2, 2, 6, 6, 2]);
const rails = piece([-HALF_GAP_M, -HALF_GAP_M, -HALF_GAP_M, HALF_GAP_M, HALF_GAP_M, HALF_GAP_M]);
const wide = piece([-3, -3, -3, 3, 3, 3]);
for (let t = 0; t < 4; t++) tracks.push(["4-track bundle", bundle[t], t], ["4-track narrowing to 2", narrowing[t], t]);
for (let t = 0; t < 2; t++) tracks.push(["one rail of a double", rails[t], t], ["wide double", wide[t], t]);
tracks.push(["crossover section's left track", piece([2, 2, 2])[0], 0], ["crossover section's right track", piece([-2, -2, -2])[0], 0], ["crossover's S", piece([0, 2, -2])[0], 0]);
let m = 0;
for (const [shape, lpts, t] of tracks) {
  const dr = { lpts, lane: 0, src: null };
  assert(lpts !== centre, `${shape} ${t}: not drawn off its centre line, so not a case`);
  for (const reverse of [false, true]) {
    const lp = linePoints(dr, reverse, null, 0, { centre, len: L });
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

// T-5878: a line run both ways over a plain double is sent as one row on the middle of its two rails (sim
// `line_polylines_in`, track-rules E19), which I5 lets lie up to half the pitch from either rail. That is only sound if
// the stroke the shader draws on that middle covers both rails at every zoom, in every view a line is drawn in: one
// stroke (mode 0) while the tracks are closed, the band and the two lanes (modes 1-3) once they part (rendererDraw.ts
// `strokeUniforms`). Each rail (+-G/2 CSS px) must lie inside a drawn stroke, half a pixel of antialiased edge allowed.
const pairViews: [string, { traffic: number; wmul: number; blueprint: boolean; tram: boolean }][] = [
  ["Line view line", { traffic: 0, wmul: 1, blueprint: false, tram: false }],
  ["Traffic view line, thinnest", { traffic: 1, wmul: TRAFFIC_WIDTH * W_MIN, blueprint: false, tram: false }],
  ["blueprint line", { traffic: 0, wmul: 1, blueprint: true, tram: false }],
  ["tram line", { traffic: 0, wmul: 1, blueprint: false, tram: true }],
];
const misses: string[] = [];
for (const [view, v] of pairViews) {
  let worst = Infinity, worstZ = 0, missFrom = NaN, missTo = NaN;
  for (let i = 0; i <= 100; i++) {
    const z = 10 + i / 10, lanes = laneState(z), wLine = interp(z, LINE_PX), G = lanes.gap;
    const bpRail = Math.max(1, BP_NARROW * Math.max(1, BP_RAIL_SHARE * wLine));
    const bpMid = Math.max(0, BP_NARROW * (wLine + 2 * Math.max(1, BP_RAIL_SHARE * wLine)) - 2 * bpRail);
    const drawn: [number, number][] = [];
    for (const mode of lanes.t > 0 ? [1, 2, 3] : [0]) {
      const d = drawnOf({
        ...env({ kind: 1, traffic: v.traffic, z: lanes.grow, flags: 0, lane: 1, blueprint: v.blueprint }),
        u_lane_mode: mode, tram: v.tram, a_wmul: { x: v.wmul, y: 0, z: 0 },
        u_lanes: { x: G, y: lanes.t, z: lanes.grow, w: lanes.share * G }, u_width: { x: wLine, y: 0, z: lanes.share * G }, u_bp: { x: bpMid, y: bpRail },
      });
      if (d) drawn.push([mode === 2 ? -d.lane_off : mode === 3 ? d.lane_off : 0, d.w]);
    }
    assert(drawn.length > 0, `${view}, zoom ${z.toFixed(1)}: no stroke drawn`);
    for (const rail of [-G / 2, G / 2]) {
      const margin = Math.max(...drawn.map(([c, w]) => w / 2 - Math.abs(rail - c)));
      if (margin < worst) [worst, worstZ] = [margin, z];
      if (margin < -0.5) [missFrom, missTo] = [Number.isNaN(missFrom) ? z : missFrom, z];
    }
  }
  console.log(`strokeWidth: pair row, ${view}: worst rail margin ${worst.toFixed(2)} px at zoom ${worstZ.toFixed(1)}`);
  if (worst < -0.5) misses.push(`${view}: misses its rail by ${(-worst).toFixed(2)} px at zoom ${worstZ.toFixed(1)} (zoom ${missFrom.toFixed(1)} to ${missTo.toFixed(1)} past the 0.5 px edge)`);
}
assert(misses.length === 0, `a pair row's stroke does not cover its two rails:\n${misses.join("\n")}`);
console.log(`strokeWidth: a pair row's stroke covers both rails of its double in ${pairViews.length} views, zoom 10 to 20; ok`);
