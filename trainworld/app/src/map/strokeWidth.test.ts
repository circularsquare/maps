// T-6066, T-6112 (docs/track-rules.md R38): a stroke's width is decided by its kind (bare track or line, its look, the
// view) and the zoom, never by how many tracks its piece has: each track of a single, double, bundle, crossover or
// station split is drawn one width in every lane mode the renderer draws, built, blueprint or the ghost, a line one
// width on every piece, and a double drawn as one stroke covers its two tracks where they are drawn. T-6116: every track
// is drawn at `spread` (`u_spread`) of its true offset from its piece's centre line, so far out (spread 0) every piece is
// one track wide. The rule is run from the shader's own source, not a copy.
// Run with: npx vite-node src/map/strokeWidth.test.ts
import { STROKE_VS, TRAM_WIDTH } from "./rendererShaders";
import { bpRailsPx, bpTrackPx, linePx, lineRampPx, pieceOuterPx, trackPx, trackRampPx } from "./strokeWidth";
import { kAtY } from "./geo";
import { linePoints } from "./networkLines";
import { HALF_GAP_M } from "./trackStrokes";
import { BAND_M_RANGE, LINE_VIEW_WIDTH, bandWidth } from "./bandConstants";
import demandSrc from "./demandLayers.ts?raw";
import { interp } from "./gl";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
// (rendererParts' imports read the page's address when loaded)
(globalThis as Record<string, unknown>).location ??= { search: "" };
const { GHOST_MIN_PX, GHOST_OUTLINE_PX, HSR_WIDTH, LANE_M, LANE_PART_PX, LINE_PX, TRACK_SPREAD_PX, laneModes, laneOffPx, laneState } = await import("./rendererParts");
// the Traffic view's thinnest line, read from demandLayers.ts's source (importing it starts the game's UI)
const W_MIN = Number(/export const W_MIN = ([\d.]+)/.exec(demandSrc)?.[1]);
const TRAFFIC_WIDTH = Number(/export const TRAFFIC_WIDTH = ([\d.]+) \/ LINE_VIEW_WIDTH;/.exec(demandSrc)?.[1]) / LINE_VIEW_WIDTH;
assert(W_MIN > 0 && TRAFFIC_WIDTH > 0, "demandLayers.ts no longer has W_MIN and TRAFFIC_WIDTH in the form read here");

// from `bool bpLine` to the pixel floor (`w = max(w, 1.0);`), GLSL declarations read as JS; a stroke the shader
// moves off screen gives null
const from = STROKE_VS.indexOf("  bool bpLine"), floorAt = STROKE_VS.indexOf("  w = max(w, 1.0);"), to = STROKE_VS.indexOf("\n", floorAt);
assert(from > 0 && floorAt > STROKE_VS.indexOf("  if (ghost) {") && to > from, "STROKE_VS no longer has the bpLine..pixel floor slice");
const body = STROKE_VS.slice(from, to)
  .replace(/^\s*(bool|float|int)\s+/gm, "let ")
  .replace(/\{ gl_Position = [^;]*; return; \}/g, "return null;");
// (`toCentre`: px a track of a piece drawn track by track is moved left toward the centre line, T-6116)
type Drawn = { core: number; w: number; lane_off: number; toCentre: number } | null;
const drawnOf = new Function("env", `with (env) {\n${body}\nreturn { core, w, lane_off, toCentre };\n}`) as (env: object) => Drawn;
const coreOf = (e: object) => drawnOf(e)?.core ?? NaN;

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const glsl = { mix, clamp, max: Math.max, min: Math.min, float: Number, bandWidth, gl_VertexID: 0, v_dash: 0 };
// everything the slice reads that this test does not vary: no selection, band, cap, crowding or overlay
const quiet = {
  sel: false, u_sel_edge_n: 0, u_mute: { x: 0, y: 0 }, u_only_sel: 0, u_full_pass: 0, u_full_px: 0, u_full_out: 0, u_full_dash: 0,
  u_band: 0, a_band: { x: 0, y: 0, z: 0, w: 0 }, a_band_m: { x: 0, y: 0 }, a_full: { x: 0, y: 0 }, u_cap: 0, u_band_gap: 0,
  u_by_level: 0, u_by_speed: 0, u_by_profit: 0, u_hsr: { x: 1, y: 0, z: 0 }, u_lane_off: 0, u_band_m: 0, u_spread: 1,
  striped: false, busway: false, road: false, hsr: false,
};
// the ghost's least width across its rails and its outline (rendererDraw `strokeUniforms`, dpr 1)
const ghostMin = { x: GHOST_MIN_PX, y: 2 * GHOST_OUTLINE_PX };
type Bp = { mid: number; rail: number };
// the zoom the later checks read widths at (every ramp is flat past zoom 15), a line's width and blueprint's `u_bp` there
const Z = 16, wLine = lineRampPx(Z, 1, 1), bpU = bpRailsPx(wLine, 1);
// (`spread`: u_spread, with the lanes off a one-stroke double's middle as rendererDraw sets them once apart; `m`: a track of
// a piece drawn track by track, its metres left of the piece's centre line, which its strokes carry negated)
const env = (o: { kind: number; traffic: number; z: number; flags: number; lane: number; blueprint?: boolean; ghost?: boolean; casing?: number; mode?: number; t?: number; G?: number; width?: number; lt?: number; overlay?: boolean; bp?: Bp; tram?: boolean; hsr?: number; spread?: number; m?: number }) => ({
  ...glsl, ...quiet,
  u_by_level: o.overlay ? 1 : 0,
  u_kind: o.kind, u_band_traffic: o.traffic, u_lane_mode: o.mode ?? 2, u_casing: o.casing ?? 0,
  u_lanes: { x: o.G ?? 4, y: o.t ?? 0, z: o.z, w: 0.6 * (o.G ?? 4) }, u_width: { x: o.width ?? 8.58, y: 0, z: o.lt ?? 1 }, u_bp: { x: (o.bp ?? bpU).mid, y: (o.bp ?? bpU).rail },
  u_spread: o.spread ?? 1, u_lane_off: laneOffPx({ gap: o.G ?? 4, t: o.t ?? 0, spread: o.spread ?? 1 }, true),
  u_band_m: (o.G ?? 4) / LANE_M, a_band_m: { x: -(o.m ?? 0) / BAND_M_RANGE, y: -(o.m ?? 0) / BAND_M_RANGE },
  flags: o.flags, a_lane: { x: o.lane, y: o.lane }, a_wmul: { x: 1, y: 0, z: 0 },
  blueprint: !!o.blueprint || !!o.ghost, tram: !!o.tram, bpTrack: !!o.blueprint && o.kind === 0,
  // (high speed: `o.hsr` is its one-stroke multiple, u_hsr.x)
  hsr: o.hsr !== undefined, striped: o.hsr !== undefined, u_hsr: { x: o.hsr ?? 1, y: 0, z: 0 },
  ghost: !!o.ghost, placement: !!o.ghost, u_ghost_layer: o.ghost ? 1 : -1, u_ghost_min: ghostMin,
});

// every shape a piece's stroke takes: [flags, lane] for single, double and a station's split on single track (T-3212).
// A 3+ bundle's or crossover's track is drawn as a single (lane 0, no flag): nothing else tells the shader its piece.
const F_SPLIT = 8192;
const shapes: [string, number, number][] = [["single, or a bundle's or crossover's track", 0, 0], ["double", 0, 1], ["split", F_SPLIT, 1]];
const isDouble = (lane: number, flags: number) => lane > 0 && (flags & F_SPLIT) === 0;
// each look's stroke at zoom `zoom` on its kind of track: its kind, ramp (u_width.x) and overlay; for rails, one track's
// width at growth z (`rail`), its one-stroke multiple (`hsr`, built high-speed track only) and what the pass draws of a
// width (`layer`, the 1 px floor included)
type Kind = { name: string; tram?: boolean; hsr?: boolean };
type Look = { kind: number; width: number; overlay?: boolean; blueprint?: boolean; ghost?: boolean; casing?: number; bp: Bp; tram?: boolean; hsr?: number; rail?: (z: number) => number; oneHsr?: number; layer?: (w: number) => number };
const kinds: Kind[] = [{ name: "rail" }, { name: "tram", tram: true }, { name: "high speed", hsr: true }];
const viewsAt = (zoom: number, k: Kind): [string, Look][] => {
  const wl = lineRampPx(zoom, 1, 1), bp = bpRailsPx(wl, 1), tw = k.tram ? TRAM_WIDTH : 1, h = k.hsr ? interp(zoom, HSR_WIDTH) : undefined;
  const floor = (w: number) => Math.max(w, 1), common = { bp, tram: k.tram, hsr: h };
  // (a tram's scale is its own, never TRACK_K: built tram track is TRAM_WIDTH of its ramp, blueprint's middle as much)
  const built = (overlay: boolean) => () => (k.tram ? trackRampPx(zoom, 1, 1, overlay) * tw : trackPx(zoom, 1, 1, overlay));
  const bpRail = (z: number) => (k.tram ? bp.mid * tw + 2 * bp.rail : bpTrackPx(wl, 1, z));
  return [
    ["Line view track", { ...common, kind: 0, width: trackRampPx(zoom, 1, 1, false), rail: built(false), oneHsr: h, layer: floor }],
    ["Level/Speed/Profit track", { ...common, kind: 0, width: trackRampPx(zoom, 1, 1, true), overlay: true, rail: built(true), oneHsr: h, layer: floor }],
    ["blueprint's rails (casing pass)", { ...common, kind: 0, width: trackRampPx(zoom, 1, 1, false), blueprint: true, casing: 2, rail: bpRail, layer: floor }],
    ["blueprint's middle (colour pass)", { ...common, kind: 0, width: trackRampPx(zoom, 1, 1, false), blueprint: true, rail: bpRail, layer: (w) => floor(w - 2 * bp.rail) }],
    ["the ghost's rails", { ...common, kind: 2, width: wl, ghost: true, rail: bpRail, layer: (w) => floor(Math.max(w, GHOST_MIN_PX)) }],
    ["Line view line", { ...common, kind: 1, width: wl }],
  ];
};
const views = viewsAt(Z, kinds[0]);
// 4 m on screen as it grows (4 to 7 px) and as the tracks part (7 to 10 px), rendererParts' LANE_*_PX
const gapAt = (z: number, t: number) => (t > 0 ? 7 + 3 * t : 4 + 3 * z);
const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;
// rails draw their band (only high-speed track's centre line) after their tracks, lines theirs under them
assert(JSON.stringify(laneModes({ gap: 4, t: 0, spread: 1 }, true, true)) === "[2,3,1]" && JSON.stringify(laneModes({ gap: 4, t: 0.5, spread: 1 }, true, false)) === "[1,2,3]", "laneModes' order");
// far out a piece's tracks are drawn on its centre line, one stroke
assert(JSON.stringify(laneModes({ gap: 4, t: 0, spread: 0 }, true, true)) === "[0]", "far out, one stroke");
let n = 0;
// far out (zoom 10: the 1 px floor and the ghost's least) and close in (zoom 16)
for (const zoom of [10, Z]) for (const k of kinds) for (const [view0, look] of viewsAt(zoom, k)) {
  const { kind, width, rail, layer } = look, line = kind === 1, view = `zoom ${zoom}, ${k.name}: ${view0}`;
  // each track's width once apart: a line's share of the gap, built track as much thinner (rendererDraw `stroke`; the
  // shader scales built tram's), blueprint and the ghost the share itself (`u_lanes.w`)
  const uz = (G: number) => 0.6 * G * width / lineRampPx(zoom, 1, 1);
  const ltOf = (G: number) => (look.blueprint || look.ghost ? 0.6 * G : uz(G) * (k.tram ? TRAM_WIDTH : 1));
  const core0 = coreOf(env({ ...look, traffic: 0, z: 0, flags: 0, lane: 0, lt: uz(4) }));
  for (const z of [0, 0.25, 0.5, 1]) for (const t of [0, 0.5, 1]) {
    const G = gapAt(z, t), lt = ltOf(G);
    // the lane modes the renderer draws, with built track's tracks touching or not (`bareApart`); mode 1 is the band
    const modes = [...new Set([false, true].flatMap((apart) => laneModes({ gap: G, t, spread: 1 }, apart, !line)))].filter((m) => m !== 1);
    for (const mode of modes) {
      const drawn: [string, number][] = [];
      for (const [shape, flags, lane] of shapes) {
        // (lane mode 3 is a double's second track: one-track shapes draw nothing there)
        const d = drawnOf(env({ ...look, traffic: 0, z, flags, lane, mode, t, G, lt: uz(G) }));
        if (!d) continue;
        const what = `${view}, growth ${z}, parting ${t}, lane mode ${mode}: ${shape}`;
        // a rail's one width is its look's at this growth; a line's never moves
        const core = rail ? rail(z) : core0;
        assert(near(d.core, core), `${what}: core ${d.core} != its one width ${core}`);
        const one = rail ? rail(z) * (mode === 0 ? look.oneHsr ?? 1 : 1) : 0;
        if (mode === 0 && isDouble(lane, flags) && rail && layer) {
          // a double drawn as one stroke covers its two tracks at their true spacing
          const want = layer(pieceOuterPx(one, G, 2));
          assert(near(d.w, want), `${what} is ${d.w} px, not its two tracks ${G} px apart, ${want}`);
          n++;
          continue;
        }
        // a line on a double keeps T-658's lanes (the gap opens from the middle) and the pair stroke's grow
        // (T-5878) while its tracks part or grow, so it is compared only with the tracks closed or fully apart
        if (line && isDouble(lane, flags) && !(t === 0 ? z === 0 : t === 1)) continue;
        // each rail one track's width, narrowing to its lane as the tracks part
        const want = rail && layer ? layer(mix(one, lt, mode === 0 ? 0 : t)) : NaN;
        if (rail && layer) assert(near(d.w, want), `${what} is ${d.w} px, not one track's ${want}`);
        drawn.push([shape, d.w]);
      }
      assert(drawn.length > 0, `${view}, growth ${z}, parting ${t}, lane mode ${mode}: nothing drawn`);
      for (const [shape, w] of drawn) {
        assert(near(w, drawn[0][1]), `${view}, growth ${z}, parting ${t}, lane mode ${mode}: ${shape} drawn ${w} px, ${drawn[0][0]} ${drawn[0][1]} px`);
        assert(w >= 1 && (!look.ghost || w >= GHOST_MIN_PX), `${view}, growth ${z}, parting ${t}, lane mode ${mode}: ${shape} ${w} px, under its least`);
        n++;
      }
    }
  }
}
// where built track's tracks start being drawn apart (`bareApart`: `spread` x 4 m as wide as one built track, the lanes
// closed), no piece of rails changes its outer width: one stroke before, its tracks at their lane offsets after
for (const spread of [1, 0.5]) for (const k of kinds) for (const [view0, look] of viewsAt(Z, k)) {
  const { rail } = look;
  if (!rail) continue;
  const G = trackPx(Z, 1, 1, !!look.overlay) / spread, uz = 0.6 * G * look.width / wLine;
  for (const [shape, flags, lane] of shapes) {
    const what = `${k.name}: ${view0}, ${shape}, at 4 m = ${G.toFixed(2)} px, spread ${spread}`;
    const one = drawnOf(env({ ...look, traffic: 0, z: 0, flags, lane, mode: 0, t: 0, G, lt: uz, spread }));
    const apart = [2, 3].map((mode) => drawnOf(env({ ...look, traffic: 0, z: 0, flags, lane, mode, t: 0, G, lt: uz, spread }))).filter((d) => d !== null);
    assert(one && apart.length > 0, `${what}: drawn`);
    const outer = Math.max(...apart.map((d) => 2 * d!.lane_off * lane + d!.w));
    assert(near(one!.w, outer), `${what}: ${one!.w} px as one stroke, ${outer} px with its tracks apart`);
    n++;
  }
}
// T-6116: far out (spread 0) a double drawn as one stroke and each track of a four-track piece (drawn track by track, 2
// and 6 m either side) are one track wide on the piece's centre line; halfway (spread 0.5) a double as one stroke covers
// exactly its two tracks drawn one by one, and once apart its lanes are where those tracks are
const centreOff = (d: NonNullable<Drawn>, m: number, G: number) => (m * G) / LANE_M + d.toCentre;
let s0 = 0;
for (const zoom of [10, Z]) for (const k of kinds) for (const [view0, look] of viewsAt(zoom, k)) {
  const { rail, layer } = look;
  if (!rail || !layer) continue;
  const G = gapAt(0, 0), lt = 0.6 * G * look.width / lineRampPx(zoom, 1, 1), base = { ...look, traffic: 0, z: 0, t: 0, G, lt };
  const one = layer(rail(0) * (look.oneHsr ?? 1)), view = `zoom ${zoom}, ${k.name}: ${view0}`;
  const pair = drawnOf(env({ ...base, flags: 0, lane: 1, mode: 0, spread: 0 }));
  assert(pair && near(pair.w, one) && near(pair.toCentre, 0), `${view}, spread 0: a double as one stroke ${pair?.w} px, not one track's ${one}`);
  for (const m of [-6, -2, 2, 6]) {
    const d = drawnOf(env({ ...base, flags: 0, lane: 0, mode: 0, spread: 0, m }));
    assert(d && near(d.w, one) && Math.abs(centreOff(d, m, G)) < 1e-9, `${view}, spread 0: a four-track piece's track ${m} m off is ${d?.w} px at ${d && centreOff(d, m, G)} px, not ${one} px on its centre line`);
    s0++;
  }
  // (halfway compared where no track is held at the 1 px floor or the ghost's least, which no piece's sum keeps)
  if (zoom !== Z) continue;
  const half = drawnOf(env({ ...base, flags: 0, lane: 1, mode: 0, spread: 0.5 }));
  const members = [-2, 2].map((m) => [m, drawnOf(env({ ...base, flags: 0, lane: 0, mode: 0, spread: 0.5, m }))] as const);
  const outer = Math.max(...members.map(([m, d]) => Math.abs(centreOff(d!, m, G)) + d!.w / 2));
  assert(half && near(half.w / 2, outer), `${view}, spread 0.5: a double as one stroke ${half?.w} px, its two tracks one by one ${2 * outer} px`);
  // (a track drawn on its own is a one-track piece's, in lane mode 2)
  const member = drawnOf(env({ ...base, flags: 0, lane: 0, mode: 2, spread: 0.5, m: 2 }));
  for (const mode of [2, 3]) {
    const lanes = drawnOf(env({ ...base, flags: 0, lane: 1, mode, spread: 0.5 }));
    assert(lanes && member && near(lanes.lane_off, centreOff(member, 2, G)) && near(lanes.w, member.w), `${view}, spread 0.5, lane mode ${mode}: a double's lane ${lanes?.lane_off} px off, ${lanes?.w} px; its track drawn on its own ${member && centreOff(member, 2, G)} px, ${member?.w} px`);
  }
  s0++;
}
console.log(`strokeWidth: ${s0} pieces far out and halfway draw their tracks at spread x their offsets; ok`);
assert(TRACK_SPREAD_PX[1] <= LANE_PART_PX, `tracks reach their true spacing at ${TRACK_SPREAD_PX[1]} px, after the lines unfold at ${LANE_PART_PX}`);
// a line planned along a blueprint double, as one stroke, fills the blueprint's middle under it (T-331)
for (const spread of [0, 0.5, 1]) for (const z of [0, 0.25, 0.5, 1]) {
  const G = gapAt(z, 0), planned = drawnOf(env({ kind: 1, traffic: 0, z, flags: 0, lane: 1, mode: 0, G, width: wLine, blueprint: true, spread }))?.w;
  const middle = drawnOf(env({ kind: 0, traffic: 0, z, flags: 0, lane: 1, mode: 0, G, width: trackRampPx(Z, 1, 1, false), blueprint: true, spread }))?.w;
  assert(planned !== undefined && middle !== undefined && near(planned, middle), `growth ${z}, spread ${spread}: a planned line on a blueprint double ${planned} px, the double's middle ${middle} px`);
  n++;
}
// each kind's one width, as the CPU readers take it from strokeWidth.ts: built track trackPx and a Line view line
// linePx in every view; a tram's TRAM_WIDTH of its ramp, a turn-back crossover its ramp, a preview a line's scale
for (const [view, kind, width, overlay] of views.filter(([, l]) => !l.blueprint && !l.ghost).map(([v, l]) => [v, l.kind, l.width, !!l.overlay] as const)) {
  const c = coreOf(env({ kind, traffic: 0, z: 0, flags: 0, lane: 0, width, overlay }));
  const want = kind === 0 ? trackPx(Z, 1, 1, overlay) : linePx(Z, 1, 1);
  assert(near(c, want), `${view}: the shader's width ${c} px != strokeWidth.ts's ${want}`);
  const tram = coreOf({ ...env({ kind, traffic: 0, z: 0, flags: 0, lane: 0, width, overlay }), tram: true });
  assert(near(tram, width * TRAM_WIDTH), `${view}, tram: ${tram} px != its ramp ${width} x ${TRAM_WIDTH}`);
}
const ramp = trackRampPx(Z, 1, 1, false), turnback = coreOf(env({ kind: 0, traffic: 0, z: 0, flags: 128, lane: 1, width: ramp }));
assert(near(turnback, ramp), `a turn-back crossover ${turnback} px != its ramp ${ramp}`);
const preview = coreOf(env({ kind: 2, traffic: 0, z: 0, flags: 0, lane: 0, width: lineRampPx(Z, 1, 1) }));
assert(near(preview, linePx(Z, 1, 1)), `a preview stroke ${preview} px != a line's ${linePx(Z, 1, 1)}`);
// a line's Traffic view width is its riders' alone, the same on every shape (T-3580)
for (const z of [0, 1]) for (const [shape, flags, lane] of shapes) {
  const c = coreOf(env({ kind: 1, traffic: 1, z, flags, lane }));
  assert(near(c, 8.58), `Traffic: lines, growth ${z}: ${shape} core ${c} != its riders' width 8.58`);
  n++;
}
console.log(`strokeWidth: ${n} shape/look/lane mode cases draw one track and one line width; ok`);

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
// `strokeUniforms`). Each rail (+-spread x G/2 CSS px, T-6116) must lie inside a drawn stroke, half a pixel of antialiased
// edge allowed.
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
    const bp = bpRailsPx(wLine, 1);
    const drawn: [number, number][] = [];
    for (const mode of lanes.t > 0 ? [1, 2, 3] : [0]) {
      const d = drawnOf({
        ...env({ kind: 1, traffic: v.traffic, z: lanes.grow, flags: 0, lane: 1, blueprint: v.blueprint }),
        u_lane_mode: mode, tram: v.tram, a_wmul: { x: v.wmul, y: 0, z: 0 }, u_spread: lanes.spread,
        u_lanes: { x: G, y: lanes.t, z: lanes.grow, w: lanes.share * G }, u_width: { x: wLine, y: 0, z: lanes.share * G }, u_bp: { x: bp.mid, y: bp.rail },
      });
      if (d) drawn.push([mode === 2 ? -d.lane_off : mode === 3 ? d.lane_off : 0, d.w]);
    }
    assert(drawn.length > 0, `${view}, zoom ${z.toFixed(1)}: no stroke drawn`);
    for (const rail of [-lanes.spread * G / 2, lanes.spread * G / 2]) {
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
