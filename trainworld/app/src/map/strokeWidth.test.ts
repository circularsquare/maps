// T-6066, T-6112 (docs/track-rules.md R38): a stroke's width is decided by its kind (bare track or line, its look, the
// view) and the zoom, never by how many tracks its piece has: each track of a single, double, bundle, crossover or
// station split is drawn one width in every lane mode the renderer draws, built, blueprint or the ghost, a line one
// width on every piece, and a double drawn as one stroke covers its two tracks at their true spacing. T-6143: every
// track lies at its true offset at every zoom, a double's two 2 m either side of its middle, drawn exactly as two single
// tracks there would be. The rule is run from the shader's own source, not a copy.
// Run with: npx vite-node src/map/strokeWidth.test.ts
import { LANE_ONE } from "./networkTypes";
import "./testLocation";
import { GHOST_MIN_PX, GHOST_OUTLINE_PX, HSR_STRIPE_PX, HSR_WIDTH, LINE_PX, MUTE, laneModes, laneOffPx, laneState, lineStripeFade, smoothstep } from "./rendererParts";
import { STROKE_VS, TRAM_WIDTH } from "./rendererShaders";
import { bpRailsPx, bpTrackPx, LINE_K, linePx, lineWidthPx, lineRampPx, pieceOuterPx, trackPx, trackRampPx } from "./strokeWidth";
import { kAtY } from "./geo";
import { linePoints } from "./networkLines";
import { HALF_GAP_M } from "./trackStrokes";
import { BAND_SHARE, COUNT_RANGE, LINE_VIEW_WIDTH, bandGapPx, bandPitch, bandWidth, pairExtra, widthRamp } from "./bandConstants";
import demandSrc from "./demandLayers.ts?raw";
import { interp } from "./gl";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
// the Traffic view's thinnest line, read from demandLayers.ts's source (importing it starts the game's UI)
const W_MIN = Number(/export const W_MIN = ([\d.]+)/.exec(demandSrc)?.[1]);
const TRAFFIC_WIDTH = Number(/export const TRAFFIC_WIDTH = ([\d.]+) \/ LINE_VIEW_WIDTH;/.exec(demandSrc)?.[1]) / LINE_VIEW_WIDTH;
assert(W_MIN > 0 && TRAFFIC_WIDTH > 0, "demandLayers.ts no longer has W_MIN and TRAFFIC_WIDTH in the form read here");

// from `bool bpLine` to the pixel floor (`w = max(w, 1.0);`), GLSL declarations read as JS; a stroke the shader
// moves off screen gives null
const from = STROKE_VS.indexOf("  bool bpLine"), floorAt = STROKE_VS.indexOf("  w = max(w, 1.0);"), to = STROKE_VS.indexOf("\n", floorAt);
assert(from > 0 && floorAt > STROKE_VS.indexOf("  if (ghost) {") && to > from, "STROKE_VS no longer has the bpLine..pixel floor slice");
const body = STROKE_VS.slice(from, to)
  .replace(/^\s*(const float|bool|float|int|vec3|vec4)\s+/gm, "let ")
  .replace(/\{ gl_Position = [^;]*; return; \}/g, "return null;");
const wires = /  if \(\(tram \|\| .*?\n[\s\S]*?\n  \}/.exec(STROKE_VS)?.[0];
assert(wires?.includes("v_wire_hw = hw"), "missing wire pass");
type Drawn = { core: number; w: number; lane_off: number; pairEdge: number; innerGap: number; trafficStripe: number; builtLine: boolean; wire: number; offset: number } | null;
const drawnOf = new Function("env", `with (env) {
${body}
let v_wire_hw = 0, v_wire = 0;
${wires!.replace(/float /g, "let ")}
return { core, w, lane_off, pairEdge, innerGap, trafficStripe, builtLine, wire: v_wire_hw, offset: v_wire };
}`) as (env: object) => Drawn;
const coreOf = (e: object) => drawnOf(e)?.core ?? NaN;
// where a stroke is drawn across, px left of its polyline, by the shader's one line that moves it (bands aside)
const LANE_SHIFT = "  if (lm > 1) off -= axis * (lm == 2 ? 1.0 : -1.0) * lv * lane_off;";
assert(STROKE_VS.includes(LANE_SHIFT), "STROKE_VS no longer moves a lane by `lv * lane_off` alone");
const acrossOf = (d: NonNullable<Drawn>, mode: number, lane: number) => (mode > 1 ? -(mode === 2 ? 1 : -1) * lane * d.lane_off : 0);

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const glsl = { abs: Math.abs, pairExtra, mix, clamp, max: Math.max, min: Math.min, float: Number, bandWidth, gl_VertexID: 0, v_dash: 0 };
// everything the slice reads that this test does not vary: no selection, band, cap, crowding or overlay
const quiet = {
  smoothstep, rail: 0, u_wire: 0, vec4: (_colour: number, offset: number) => offset,
  sel: false, u_sel_edge_n: 0, u_mute: { x: 0, y: 0 }, u_only_sel: 0, u_full_pass: 0, u_full_px: 0, u_full_out: 0, u_full_dash: 0,
  u_band: 0, u_band_pitch: 0, a_across: { x: 0, y: 0, z: 0, w: 0 }, a_start: 0, a_start_ref: { w: 0 }, a_end: 0, a_end_ref: { w: 0 }, bandEnd: () => ({ x: 0, w: 0, z: 0 }),
  a_full: { x: 0, y: 0 }, u_cap: 0, u_band_gap: 0,
  u_paint: 0, u_hsr: { x: 1, y: 0, z: 0 }, u_lane_off: 0, u_band_m: 0,
  striped: false, busway: false, road: false, hsr: false,
};
// the ghost's least width across its rails and its outline (rendererDraw `strokeUniforms`, dpr 1)
const ghostMin = { x: GHOST_MIN_PX, y: 2 * GHOST_OUTLINE_PX };
type Bp = { mid: number; rail: number };
// the zoom the later checks read widths at (every ramp is flat past zoom 15), a line's width and blueprint's `u_bp` there
const Z = 16, wLine = lineRampPx(Z, 1, 1), bpU = bpRailsPx(wLine, 1);
// (the lanes off a one-stroke double's middle as rendererDraw sets them once its tracks are drawn apart)
const env = (o: { kind: number; traffic: number; z: number; flags: number; lane: number; blueprint?: boolean; ghost?: boolean; casing?: number; mode?: number; t?: number; G?: number; width?: number; lt?: number; overlay?: boolean; bp?: Bp; tram?: boolean; hsr?: number }) => ({
  ...glsl, ...quiet,
  u_paint: o.overlay ? 1 : 0,
  u_kind: o.kind, u_band_traffic: o.traffic, u_lane_mode: o.mode ?? (o.kind === 1 ? 0 : 2), u_casing: o.casing ?? 0,
  u_lanes: { x: o.G ?? 4, y: o.t ?? 0, z: o.z, w: 0.6 * (o.G ?? 4) }, u_width: { x: o.width ?? 8.58, y: 0, z: o.lt ?? 1 }, u_bp: { x: (o.bp ?? bpU).mid, y: (o.bp ?? bpU).rail },
  u_lane_off: laneOffPx({ gap: o.G ?? 4 }, true),
  flags: o.flags, a_lane: { x: o.lane * LANE_ONE / 255, y: o.lane * LANE_ONE / 255 }, a_wmul: { x: 1, y: 0, z: 0 },
  blueprint: !!o.blueprint || !!o.ghost, tram: !!o.tram, bpTrack: !!o.blueprint && o.kind === 0,
  // (high speed: `o.hsr` is its one-stroke multiple, u_hsr.x)
  hsr: o.hsr !== undefined, striped: o.hsr !== undefined, u_hsr: { x: o.hsr ?? 1, y: HSR_STRIPE_PX[0], z: HSR_STRIPE_PX[1], w: lineStripeFade(o.width ?? wLine) },
  ghost: !!o.ghost, placement: !!o.ghost, u_ghost_layer: o.ghost ? 1 : -1, u_ghost_min: ghostMin,
});

// The double's extra width must fade with the band too, including before the pools touch.
const rampBody = /float widthRamp\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
assert(rampBody, "STROKE_VS needs a width ramp");
const shaderRamp = new Function("lowCm", "highCm", "pitch", "clamp", "abs", rampBody);
for (const lane of [0, 1]) {
  let prev = Infinity;
  for (const pitch of [9, 10, 10.01, 12, 15, 16]) {
    const loss = shaderRamp(1000, 1500, pitch, clamp, Math.abs);
    assert(Math.abs(loss - widthRamp(1000, 1500, pitch)) < 1e-6, "CPU and shader ramp disagree");
    const d = drawnOf({ ...env({ kind: 1, traffic: 0, z: 0, flags: 0, lane, mode: 0 }), u_band: 1, u_band_pitch: pitch, a_start_ref: { w: 1500 }, a_end_ref: { w: 1500 }, bandEnd: () => ({ x: 0, w: 0, z: loss }) });
    assert(d && d.w <= prev + 1e-6 && (pitch !== 10.01 || prev - d.w < 0.05), "band width jumps at first contact");
    prev = d.w;
  }
}

// every shape a piece's stroke takes: [flags, lane] for single, double and a station's split on single track (T-3212).
// A 3+ bundle's or crossover's track is drawn as a single (lane 0, no flag): nothing else tells the shader its piece.
// A split, where it has parted, is drawn as a double.
const F_SPLIT = 8192;
const shapes: [string, number, number][] = [["single, or a bundle's or crossover's track", 0, 0], ["double", 0, 1], ["split", F_SPLIT, 1]];
// each look's stroke at zoom `zoom` on its kind of track: its kind, ramp (u_width.x) and overlay; for rails, one track's
// width at growth z (`rail`), its one-stroke multiple (`hsr`, built high-speed track only) and what the pass draws of a
// width (`layer`, the 1 px floor included)
type Kind = { name: string; tram?: boolean; hsr?: boolean };
type Look = { kind: number; width: number; overlay?: boolean; blueprint?: boolean; ghost?: boolean; casing?: number; bp: Bp; tram?: boolean; hsr?: number; rail?: (z: number) => number; oneHsr?: number; layer?: (w: number) => number };
const kinds: Kind[] = [{ name: "rail" }, { name: "tram", tram: true }, { name: "high speed", hsr: true }];
const pairBody = /float pairExtra\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
assert(pairBody && STROKE_VS.includes("u_width.x * slot + toMid + pairEdge * 0.5"), "missing pair edge adjustment");
const shaderPair = new Function("lonePx", "linePx", "gapPx", "n", "max", "abs", pairBody);
for (let i = 100; i <= 150; i++) for (const k of kinds) {
  const zoom = i / 10, width = lineRampPx(zoom, 1, 1), pitch = bandPitch(width), gap = bandGapPx(pitch);
  const base = env({ kind: 1, traffic: 0, z: 0, flags: 0, lane: 1, mode: 0, width, G: laneState(zoom).gap,
    tram: k.tram, hsr: k.hsr ? interp(zoom, HSR_WIDTH) : undefined });
  const lone = drawnOf(base)!.w;
  for (const count of [2, 3, 4]) {
    const x = (count - 1) * BAND_SHARE / 2, z = count / COUNT_RANGE;
    const d = drawnOf({ ...base, u_band: 1, u_band_gap: gap, a_across: { z, w: z },
      bandEnd: () => ({ x, z: 1 - BAND_SHARE, w: 0 }) })!;
    const span = (count - 1) * pitch + d.pairEdge + d.w, old = count * pitch - gap;
    const expected = count === 2 ? Math.max(old, 1.1 * lone) : old;
    assert(Math.abs(span - expected) < 1e-6, `${k.name} at ${zoom}: ${count} lines span ${span}, expected ${expected}`);
    assert(Math.abs(d.w - d.pairEdge - pitch + gap) < 1e-6, "inside edge moved");
    assert(Math.abs(shaderPair(lone, width, gap, count, Math.max, Math.abs) - d.pairEdge) < 1e-6, "shader and CPU pair adjustment differ");
  }
}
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
for (let i = 90; i <= 200; i++) {
  const zoom = i / 10, lanes = laneState(zoom), { t, gap: G, grow: z, share } = lanes;
  for (const traffic of [0, 1]) {
    const stroke = (lane: number, mode: number) => drawnOf({
      ...env({ kind: 1, traffic, z, flags: 0, lane, mode, t, lt: share * G, G, width: lineRampPx(zoom, 1, 1), hsr: interp(zoom, HSR_WIDTH) }),
      a_wmul: { x: traffic ? TRAFFIC_WIDTH * W_MIN : 1, y: 0, z: 0 },
    });
    const mode = traffic && t > 0 ? 2 : 0;
    const one = stroke(0, mode)!, pair = stroke(1, mode)!;
    const outer = mode === 0 ? pair.w : pair.w + 2 * pair.lane_off;
    assert(Math.abs(outer - one.w - G) <= 0.5, `high speed, traffic ${traffic}, zoom ${zoom}: middle ${outer} px, two tracks ${one.w + G} px`);
    assert(one.trafficStripe === pair.trafficStripe && one.wire === pair.wire, "a pair's stripe must be a single track's width");
    assert(one.offset === 0 && pair.offset === 0, "high speed needs a centred wire");
  }
}
// The transparent centre replaces the painted stripe continuously as the two tracks separate.
for (const kind of kinds) for (const mute of [1, MUTE![0]]) for (const cap of [0, 4]) for (const lane of [1, 2.5]) {
  let last: { expectedWhite: number; expectedInk: number; white: number; ink: number } | undefined;
  for (let i = 180; i <= 400; i++) {
    const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
    const ramp = lineRampPx(zoom, 1, 1), gap = G * lane;
    const width = Math.min(cap || Infinity, lineWidthPx(zoom, 1, 1, lanes, kind.tram ? TRAM_WIDTH : undefined) * mute);
    const stroke = (lane: number, casing = 0) => drawnOf({
      ...env({ kind: 1, traffic: 0, z, flags: 0, lane, mode: 0, t, lt: share * G, G, width: ramp, tram: kind.tram, hsr: kind.hsr ? 1 : undefined, casing }),
      u_mute: { x: mute }, u_cap: cap,
    })!;
    const what = [kind.name, zoom, mute, cap, lane].join(" ");
    const pair = stroke(lane), wire = Math.max(0.7, 0.11 * width) * lineStripeFade(width);
    const stripe = kind.hsr && wire >= 0.2 ? wire : 0;
    const clear = Math.max(0, pair.innerGap * 2), white = Math.max(clear, pair.offset === 0 ? 2 * pair.wire : 0), ink = (pair.w - white) / 2;
    assert(near(stroke(0).w, Math.max(1, width)), what + ": single width");
    assert(near(pair.w, Math.max(1, width + gap)), what + ": double width");
    assert(near(clear, Math.max(0, gap - width)), what + ": transparent centre");
    assert(near(white, Math.max(stripe, gap - width)), what + ": centre stripe");
    assert(near(Math.max(0, 2 * stroke(lane, 2).innerGap), Math.max(0, gap - width - 2)), what + ": casing");
    const expectedWhite = Math.max(stripe, gap - width), expectedInk = (Math.max(1, width + gap) - expectedWhite) / 2;
    assert(Math.abs(ink - expectedInk) <= 0.25, what + ": colour span");
    if (last) {
      // At high zoom even 0.05 zoom moves real rails several pixels. Bound the step beyond that motion.
      assert(Math.abs(white - last.white - (expectedWhite - last.expectedWhite)) <= 0.5, what + ": white jump");
      assert(Math.abs(ink - last.ink - (expectedInk - last.expectedInk)) <= 0.5, what + ": ink jump");
    }
    last = { expectedWhite, expectedInk, white, ink };
  }
}
const stripeBody = /float hs = [^;]+;[\s\S]*?if \(striped .*?\) \{/.exec(STROKE_VS)?.[0];
const stripeShare = /const float STRIPE_SHARE = [^;]+;/.exec(STROKE_VS)?.[0];
assert(stripeBody && stripeShare, "missing stripe half-width");
const stripe = new Function("env", `with (env) { ${stripeShare.replace("const float", "const")} ${stripeBody.replace("float hs", "let hs")} return hs; } return 0; }`);
for (const width of [HSR_STRIPE_PX[0], 3.25, 4, HSR_STRIPE_PX[1]]) {
  const half = (traffic: number, cw: number) => {
    const e = env({ kind: 1, traffic, z: 0, flags: 0, lane: 1, hsr: 1, G: 0, width });
    const d = drawnOf({ ...e, a_wmul: { x: cw / (traffic ? width : width * LINE_K) } })!;
    const hs = stripe({ ...e, ...d, lm: 0, bpShape: false, cw, full: false, v_aa: 0 });
    assert(traffic ? !d.wire : !hs, "duplicate high-speed marking");
    return traffic ? hs : d.wire;
  };
  const wire = 0.35 * lineStripeFade(width);
  assert(near(half(0, width), wire >= 0.1 ? wire : 0), "Line wire must follow the tram fade");
  assert(near(half(1, width), 0.18 * width * lineStripeFade(width)), "Traffic stripe must follow the ramp");
  assert(half(1, 1) === 0.5 * lineStripeFade(width), "thin Traffic stripe must fade from zero to one pixel");
}
assert(laneModes(true, "rails").join() === "2,3,1" && laneModes(true, "band").join() === "1,2,3", "laneModes' order");
assert(laneModes(true, "line").join() === "0", "one Line stroke at every zoom");
const partedStripe = (opts: { traffic?: number; overlay?: boolean; blueprint?: boolean; ghost?: boolean; kind?: number }, t = 1) => stripe({
  ...env({ kind: 0, traffic: 0, z: 0, flags: 0, lane: 1, hsr: 1, ...opts }),
  lm: 1, G: 10, t, w: 10, builtLine: false, bareOpen: opts.kind !== 1, bpShape: !!opts.blueprint || !!opts.ghost,
  full: false, v_aa: 0, u_ghost_layer: opts.ghost ? 2 : -1,
});
assert(partedStripe({}) === 0.4 && partedStripe({}, 0) === 0.4, "Line view grey stripe needs half the usual width");
for (const opts of [{ traffic: 1 }, { traffic: 1, kind: 1 }, { overlay: true }, { blueprint: true }, { ghost: true, kind: 2 }]) {
  assert(partedStripe(opts) === 0.8, `unexpected stripe change for ${JSON.stringify(opts)}`);
}
// while a double's tracks touch its rails are one stroke, and lines are until their lanes part
assert(laneModes(false, "rails").join() === "0" && laneModes(false, "line").join() === "0", "one stroke while touching");
let n = 0;
// far out (zoom 10: the 1 px floor and the ghost's least) and close in (zoom 16)
for (const zoom of [10, Z]) for (const k of kinds) for (const [view0, look] of viewsAt(zoom, k)) {
  const { kind, width, rail, layer } = look, line = kind === 1, view = `zoom ${zoom}, ${k.name}: ${view0}`;
  // each track's width once apart: a line's share of the gap, built track as much thinner (rendererDraw `stroke`; the
  // shader scales built tram's), blueprint and the ghost the share itself (`u_lanes.w`)
  const uz = (G: number) => 0.6 * G * width / lineRampPx(zoom, 1, 1);
  const ltOf = (G: number) => (look.blueprint || look.ghost ? 0.6 * G : uz(G) * (k.tram ? TRAM_WIDTH : 1));
  const core0 = coreOf(env({ ...look, traffic: 0, z: 0, flags: 0, lane: 0, G: 0, lt: uz(4) }));
  for (const z of [0, 0.25, 0.5, 1]) for (const t of [0, 0.5, 1]) {
    const G = gapAt(z, t), lt = ltOf(G);
    // the lane modes the renderer draws, with built track's tracks touching or not (`bareApart`); mode 1 is the band
    const modes = line ? laneModes(true, "line")
      : [false, true].flatMap((apart) => laneModes(apart, "rails")).filter((m) => m !== 1);
    for (const mode of modes) {
      const drawn: [string, number][] = [];
      let single = NaN;
      for (const [shape, flags, lane] of shapes) {
        // (lane mode 3 is a double's second track: one-track shapes draw nothing there)
        const d = drawnOf(env({ ...look, traffic: 0, z, flags, lane, mode, t, G, lt: uz(G) }));
        if (!d) continue;
        const what = `${view}, growth ${z}, parting ${t}, lane mode ${mode}: ${shape}`;
        // a rail's one width is its look's at this growth; a line's never moves
        const core = rail ? rail(z) : core0;
        assert(near(d.core, core), `${what}: core ${d.core} != its one width ${core}`);
        const one = rail ? rail(z) * (mode === 0 ? look.oneHsr ?? 1 : 1) : 0;
        if (mode === 0 && lane > 0) {
          // a double (or a parted split) drawn as one stroke covers its two tracks at their true spacing; a line's
          // stroke on it is the line drawn on each track (floored lines aside)
          const want = rail && layer ? layer(pieceOuterPx(one, G, 2)) : single > 1 ? single + G : NaN;
          if (!Number.isNaN(want)) assert(near(d.w, want), `${what} is ${d.w} px, not its two tracks ${G} px apart, ${want}`);
          n++;
          continue;
        }
        // in lane modes each track of a double lies 2 m (G / 2) off its middle
        if (mode > 1 && lane > 0) assert(near(Math.abs(acrossOf(d, mode, lane)), G / 2), `${what}: its track ${acrossOf(d, mode, lane)} px off its middle, not ${G / 2}`);
        if (mode === 0) single = d.w;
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
// where built track's tracks start being drawn apart (`bareApart`: 4 m as wide as one built track) and past it, no piece
// of rails changes its outer width: one stroke before, its tracks at their lane offsets after
for (const apartAt of [1, 2]) for (const k of kinds) for (const [view0, look] of viewsAt(Z, k)) {
  const { rail } = look;
  if (!rail) continue;
  const G = trackPx(Z, 1, 1, !!look.overlay) * apartAt, uz = 0.6 * G * look.width / wLine;
  for (const [shape, flags, lane] of shapes) {
    const what = `${k.name}: ${view0}, ${shape}, at 4 m = ${G.toFixed(2)} px`;
    const one = drawnOf(env({ ...look, traffic: 0, z: 0, flags, lane, mode: 0, t: 0, G, lt: uz }));
    const apart = [2, 3].map((mode) => drawnOf(env({ ...look, traffic: 0, z: 0, flags, lane, mode, t: 0, G, lt: uz }))).filter((d) => d !== null);
    assert(one && apart.length > 0, `${what}: drawn`);
    const outer = Math.max(...apart.map((d) => 2 * d!.lane_off * lane + d!.w));
    assert(near(one!.w, outer), `${what}: ${one!.w} px as one stroke, ${outer} px with its tracks apart`);
    n++;
  }
}
// T-6143 (track-rules R38): at every zoom a double as one stroke covers exactly its two tracks drawn as single tracks at
// +-2 m, and drawn track by track each of its tracks is 2 m off its middle, a single track's width; each track of a
// four-track piece (its own polyline, 2 and 6 m either side) stays on its polyline, one track wide
let s0 = 0;
for (const zoom of [10, 15, 17]) for (const k of kinds) for (const [view0, look] of viewsAt(zoom, k)) {
  const { rail, layer } = look;
  if (!rail || !layer) continue;
  const lanes = laneState(zoom), G = lanes.gap, lt = 0.6 * G * look.width / lineRampPx(zoom, 1, 1), z = lanes.grow, t = lanes.t;
  const base = { ...look, traffic: 0, z, t, G, lt }, view = `zoom ${zoom}, ${k.name}: ${view0}`;
  const one = rail(z) * (look.oneHsr ?? 1), lane = look.blueprint || look.ghost ? 0.6 * G : lt * (k.tram ? TRAM_WIDTH : 1);
  const pair = drawnOf(env({ ...base, flags: 0, lane: 1, mode: 0 }));
  assert(pair && near(pair.w, layer(pieceOuterPx(one, G, 2))), `${view}: a double as one stroke ${pair?.w} px, not its two tracks 4 m apart ${layer(pieceOuterPx(one, G, 2))}`);
  for (const mode of [0, 2]) {
    const member = drawnOf(env({ ...base, flags: 0, lane: 0, mode }));
    assert(member && acrossOf(member, mode, 0) === 0 && near(member.w, layer(mode === 0 ? one : mix(rail(z), lane, t))), `${view}, lane mode ${mode}: a four-track piece's track is ${member?.w} px, ${member && acrossOf(member, mode, 0)} px off its own place`);
    s0++;
    if (mode === 0) continue;
    for (const m of [2, 3]) {
      const d = drawnOf(env({ ...base, flags: 0, lane: 1, mode: m }));
      assert(d && near(acrossOf(d, m, 1), (m === 2 ? -1 : 1) * G / 2) && near(d.w, member!.w), `${view}, lane mode ${m}: a double's track ${d && acrossOf(d, m, 1)} px off its middle, ${d?.w} px; a single track ${member!.w} px`);
    }
  }
  s0++;
}
console.log(`strokeWidth: ${s0} pieces at zoom 10, 15 and 17 draw each track at its true offset; ok`);
// a line planned along a blueprint double, as one stroke, fills the blueprint's middle under it (T-331)
for (const z of [0, 0.25, 0.5, 1]) {
  const G = gapAt(z, 0), planned = drawnOf(env({ kind: 1, traffic: 0, z, flags: 0, lane: 1, mode: 0, G, width: wLine, blueprint: true }))?.w;
  const middle = drawnOf(env({ kind: 0, traffic: 0, z, flags: 0, lane: 1, mode: 0, G, width: trackRampPx(Z, 1, 1, false), blueprint: true }))?.w;
  assert(planned !== undefined && middle !== undefined && near(planned, middle), `growth ${z}: a planned line on a blueprint double ${planned} px, the double's middle ${middle} px`);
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

const L = 200, k0 = kAtY(0), centre = Float64Array.from({ length: 9 }, (_, i) => (i % 3 === 0 ? (i / 3) * L * k0 / 2 : 0));
// a piece's tracks as the sim lays them (`rail_polylines`): track t at offs[3t + i] m to the left of centre point i (the
// centre line runs east, local y south)
const piece = (offs: number[]) => Array.from({ length: offs.length / 3 }, (_, t) => Float64Array.from(centre, (v, k) => (k % 3 === 1 ? -offs[t * 3 + Math.floor(k / 3)] * k0 : v)));
const tracks: [string, Float64Array, number][] = [];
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
    assert(linePoints(dr, reverse, null, 0) === null, `${shape} ${t}: a lone unshifted stroke stays on its rail`);
    m++;
  }
}
console.log(`strokeWidth: ${m} line strokes on one track of a bundle, crossover or double stay on their rails; ok`);

// T-5878: a line run both ways over a plain double is sent as one row on the middle of its two rails (sim
// `line_polylines_in`, track-rules E19), which I5 lets lie up to half the pitch from either rail. That is only sound if
// the stroke the shader draws on that middle covers both rails at every zoom, in every view a line is drawn in: one
// stroke (mode 0) while the tracks are closed, the two lanes and any Traffic band once they part (rendererDraw.ts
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
    const bp = bpRailsPx(wLine, 1);
    const drawn: [number, number][] = [];
    const apart = lanes.t > 0;
    for (const mode of laneModes(apart, v.traffic || v.blueprint ? "band" : "line")) {
      const d = drawnOf({
        ...env({ kind: 1, traffic: v.traffic, z: lanes.grow, flags: 0, lane: 1, blueprint: v.blueprint }),
        u_lane_mode: mode, tram: v.tram, a_wmul: { x: v.wmul, y: 0, z: 0 },
        u_lanes: { x: G, y: lanes.t, z: lanes.grow, w: lanes.share * G }, u_width: { x: wLine, y: 0, z: lanes.share * G }, u_bp: { x: bp.mid, y: bp.rail },
      });
      if (d) drawn.push([mode === 2 ? -d.lane_off : mode === 3 ? d.lane_off : 0, d.w]);
    }
    if (v.blueprint) assert(drawn.length === (lanes.t > 0 ? 2 : 1), "planned line must draw exactly one form");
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
