// T-6066, T-6112 (docs/track-rules.md R38): a stroke's width is decided by its kind (bare track or line, its look, the
// view) and the zoom, never by how many tracks its piece has: each track of a single, double, bundle, crossover or
// station split is drawn one width in every lane mode the renderer draws, built, blueprint or the ghost, a line one
// width on every piece, and a double drawn as one stroke covers its two tracks at their true spacing. T-6143: every
// track lies at its true offset at every zoom, a double's two 2 m either side of its middle, drawn exactly as two single
// tracks there would be. The rule is run from the shader's own source, not a copy.
// Run with: npx vite-node src/map/strokeWidth.test.ts
import { F_PAIR_XO, LANE_ONE } from "./networkTypes";
import "./testLocation";
import { GHOST_MIN_PX, GHOST_OUTLINE_PX, HSR_STRIPE_PX, HSR_WIDTH, LANE_PART_PX, LINE_PX, MUTE, laneModes, laneOffPx, laneState, smoothstep, viewStrokeSetup } from "./rendererParts";
import { STROKE_FS, STROKE_VS } from "./rendererShaders";
import { HSR_SOLID_BY, HSR_WHITE_SHARE, LINE_K, TRACK_K, TRAM_WIDTH, VIEW_DIFFERENCES, WIDTH_CHANGES, WIRE_OFF, WIRE_SHARE, bpRailsPx, bpTrackPx, casingPx, railHalfPx, lineCapPx, lineGrowth, linePx, lineRampPx, lineSpreadPx, lineWidthEased, lineWidthPx, pieceOuterPx, ribbonFade, trafficWidth, trackPx, trackRampPx, type ViewParityCase, type ViewParityField } from "./strokeWidth";
import { kAtLat, kAtY, pxPerUnitAt } from "./geo";
import { linePoints } from "./networkLines";
import { HALF_GAP_M, StrokeBuilder } from "./trackStrokes";
import { BAND_SHARE, COUNT_RANGE, LINE_VIEW_WIDTH, acrossAt, bandAt, bandGapPx, bandPitch, bandWidth, lineShiftPx, ribbonMember, pairExtra, readRailOff, widthRamp } from "./bandConstants";
import demandSrc from "./demandLayers.ts?raw";
import rendererPartsSrc from "./rendererParts.ts?raw";
import rendererDrawSrc from "./rendererDraw.ts?raw";
import rendererSrc from "./renderer.ts?raw";
import pickSrc from "./pick.ts?raw";
import rendererTrainsSrc from "./rendererTrains.ts?raw";
import oneWayMarksSrc from "./oneWayMarks.ts?raw";
import { interp } from "./gl";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
// the Traffic view's thinnest line, read from demandLayers.ts's source (importing it starts the game's UI)
const W_MIN = Number(/export const W_MIN = ([\d.]+)/.exec(demandSrc)?.[1]);
const TRAFFIC_WIDTH = Number(/export const TRAFFIC_WIDTH = ([\d.]+) \/ LINE_VIEW_WIDTH;/.exec(demandSrc)?.[1]) / LINE_VIEW_WIDTH;
assert(W_MIN > 0 && TRAFFIC_WIDTH > 0, "demandLayers.ts no longer has W_MIN and TRAFFIC_WIDTH in the form read here");

// Compile `strokeEnd` and the `bpLine..e1` + marks slices directly from STROKE_VS as JS; culled strokes return null.
const endFnMatch = /StrokeEnd strokeEnd\(([^)]+)\)\s*\{([\s\S]*?)\n\}/.exec(STROKE_VS);
assert(endFnMatch, "STROKE_VS missing strokeEnd function");
const endParams = endFnMatch[1].split(",").map((s) => s.trim().split(/\s+/).pop()!).join(", ");
const endBody = endFnMatch[2].replace(/^\s*(const float|bool|float|int|vec2|vec3|vec4)\s+/gm, "let ");
const from = STROKE_VS.indexOf("  bpLine ="), e1At = STROKE_VS.indexOf("  StrokeEnd e1 ="), to = STROKE_VS.indexOf("\n", e1At);
assert(from > 0 && e1At > from && to > e1At, "STROKE_VS no longer has the bpLine..e1 slice");
const body = STROKE_VS.slice(from, to)
  .replace(/^\s*(const float|bool|float|int|vec2|vec3|vec4|StrokeEnd)\s+/gm, "let ")
  .replace(/\{ gl_Position = [^;]*; return; \}/g, "return null;");
// what main shares with `strokeEnd` at file scope: declared here when the slice sets it, else given by `env`
const fileScope = /\nbool ([^;]+);\nint ([^;]+);\nfloat ([^;]+);\nstruct StrokeEnd/.exec(STROKE_VS);
assert(fileScope, "STROKE_VS missing the file-scope values above StrokeEnd");
const fileNames = fileScope.slice(1).join(", ").split(", ");
const mainText = STROKE_VS.slice(STROKE_VS.indexOf("void main()"));
for (const name of fileNames) assert(new RegExp(`\\n  ${name} = `).test(mainText) && !new RegExp(`\\b(bool|int|float) ${name}\\b|, ${name} = `).test(mainText), `main must set the file-scope \`${name}\`, never a local of that name`);
const sliceSets = fileNames.filter((name) => new RegExp(`\\n  ${name} = `).test("\n" + body));
const markFrom = STROKE_VS.indexOf("  vec3 rail ="), markTo = STROKE_VS.indexOf("\n  // T-1125:");
assert(markFrom > to && markTo > markFrom, "STROKE_VS missing stripe/wire block");
const StrokeEnd = (w: number, cw: number, lineWidth: number, pairW: number, pairEdge: number, innerGap: number, midCw: number, faint: number, shift: number, trackW: number) =>
  ({ w, cw, lineWidth, pairW, pairEdge, innerGap, midCw, faint, shift, trackW });
const marksClean = STROKE_VS.slice(markFrom, markTo)
  .replace(/^\s*(const float|bool|float|int|vec2|vec3|vec4|StrokeEnd)\s+/gm, "let ")
  .replace(/v_stripe = vec4\([^,]+,\s*mix\(hs0, hs1, u\)\);/g, "v_stripe_hs = mix(hs0, hs1, u);")
  .replace(/v_stripe\.xy = [^;]+;/g, "")
  .replace(/v_stripe\.x = [^;]+;/g, "")
  .replace(/v_stripe\.z = /g, "v_stripe_z = ")
  .replace(/v_stripe\.w = /g, "v_stripe_w = ");
type Drawn = { core: number; lineK: number; loneW: number; cas: number; w: number; cw: number; lineWidth: number; lane_off: number; pairW: number; pairEdge: number; innerGap: number; builtLine: boolean; wire: number; offset: number; stripe: number; dash: number; period: number; fade: number; flags: number; midT: number; bandA: number; shift: number; e0: ReturnType<typeof StrokeEnd>; e1: ReturnType<typeof StrokeEnd> } | null;
const packFade = /int packWireFade\([^{]+\{([^}]+)\}/.exec(STROKE_VS)?.[1];
const unpackFade = /float unpackWireFade\([^{]+\{([^}]+)\}/.exec(STROKE_FS)?.[1];
assert(packFade && unpackFade, "missing wire fade packing");
const drawnOf = new Function("env", `with (env) {
function packWireFade(opacity) { ${packFade} }
function unpackWireFade(flags) { ${unpackFade} }
let ${sliceSets.join(", ")};
function strokeEnd(${endParams}) {
${endBody}
}
let v_dash = 0, v_aa = 0, v_stroke_flags = 0, v_wire_hw = 0, v_wire = 0, v_wire_dash = 0, v_stripe_hs = 0, v_stripe_z = 0, v_stripe_w = 0;
${body}
let u = typeof u_override === "number" ? u_override : along;
let e = along < 0.5 ? e0 : e1;
${marksClean}
return { core, lineK, loneW, cas, w: e.w, cw: e.cw, lineWidth: e.lineWidth, lane_off, pairW: e.pairW, pairEdge: e.pairEdge, innerGap: e.innerGap, builtLine, wire: v_wire_hw, offset: v_wire, stripe: v_stripe_hs, dash: v_dash, period: v_wire_dash, fade: unpackWireFade(v_stroke_flags), flags: v_stroke_flags, midT: v_stripe_w, bandA: v_stripe_z, shift: e.shift, e0, e1 };
}`) as (env: object) => Drawn;
const coreOf = (e: object) => drawnOf(e)?.core ?? NaN;
// where a stroke is drawn across, px left of its polyline, by the shader's one line that moves it (bands aside)
const LANE_SHIFT = "  if (lm > 1) shift -= (lm == 2 ? 1.0 : -1.0) * lv * lane_off;";
assert(STROKE_VS.includes(LANE_SHIFT), "STROKE_VS no longer moves a lane by `lv * lane_off` alone");
const acrossOf = (d: NonNullable<Drawn>, mode: number, lane: number) => (mode > 1 ? -(mode === 2 ? 1 : -1) * lane * d.lane_off : 0);

const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;
const widthEasedBody = /float lineWidthEased\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
const growthBody = /float lineGrowth\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
const spreadBody = /float lineSpreadPx\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
assert(widthEasedBody && growthBody && spreadBody, "STROKE_VS missing LINE_WIDTH_GLSL / LINE_SPREAD_GLSL");
const shaderWidthEased = new Function("baseW", "lt", "muteW", "extra", "t", "cap", "mix", "min", widthEasedBody.replace(/^\s*float\s+/gm, "let ")) as (baseW: number, lt: number, muteW: number, extra: number, t: number, cap: number, mx: typeof mix, mn: typeof Math.min) => number;
const shaderGrowth = new Function("G", "partAt", "clamp", growthBody) as (G: number, partAt: number, cl: typeof clamp) => number;
const shaderSpread = new Function("g", "growth", "W", "ribbon", "max", spreadBody) as (g: number, growth: number, W: number, ribbon: number, max: typeof Math.max) => number;
const twin = (name: string) => {
  const m = new RegExp(`float ${name}\\(([^)]+)\\) \\{ (return [^}]+;) \\}`).exec(STROKE_VS);
  assert(m, `STROKE_VS missing ${name}`);
  return new Function("mix", ...m[1].split(", ").map((p) => p.replace("float ", "")), m[2]).bind(null, mix) as (...a: number[]) => number;
};
const glsl = {
  trafficWidth: twin("trafficWidth"), ribbonFade: twin("ribbonFade"),
  abs: Math.abs, pairExtra, mix, clamp, max: Math.max, min: Math.min, float: Number, bandWidth, gl_VertexID: 0,
  StrokeEnd, lineShiftPx, int: Math.trunc,
  lineWidthEased: (baseW: number, lt: number, muteW: number, extra: number, t: number, cap: number) => shaderWidthEased(baseW, lt, muteW, extra, t, cap, mix, Math.min),
  lineGrowth: (G: number, partAt: number) => shaderGrowth(G, partAt, clamp),
  lineSpreadPx: (g: number, growth: number, W: number, ribbon: number) => shaderSpread(g, growth, W, ribbon, Math.max),
};
// everything the slice reads that this test does not vary: no selection, band, cap, crowding or overlay
const quiet = {
  smoothstep, u_wire: 0, u_casing_rgb: 0, u_bp_off_rail: 0, u_bp_rail: 0, u_sel: 0, v_color: 0, swOff: false,
  LINE_GAP: 128, MIDDLE: 256, STRIPE_ONLY: 32, ROAD: 64, BEAM: 1024, monorail: false, rubber: false, u_pillar: 0,
  vec4: (_colour: number, offset: number) => offset,
  sel: false, u_sel_edge_n: 0, u_mute: { x: 0, y: 0 }, u_only_sel: 0, u_full_pass: 0, u_full_px: 0, u_full_out: 0, u_full_dash: 0,
  u_places: false, u_place_closed: -1, u_place_scale: 0, vec3: () => ({ x: 0, y: 0, z: 0 }),
  placeAt: () => ({ z: 0 }), placeBand: (p: { z: number }) => ({ x: 0, y: 0, z: p.z * (1 - BAND_SHARE), w: 0 }),
  u_band: 0, u_band_pitch: 0, a_across: { x: 0, y: 0, z: 0, w: 0 }, a_rail_off: { x: 0, y: 0 }, a_start: 0, a_start_ref: { w: 0 }, a_end: 0, a_end_ref: { w: 0 }, bandEnd: () => ({ x: 0, w: 0, z: 0 }),
  bandWords: (v: unknown) => v, bandStart: () => 0,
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
  hsr: o.hsr !== undefined, striped: o.hsr !== undefined, u_hsr: { x: o.hsr ?? 1, y: HSR_STRIPE_PX[0], z: HSR_STRIPE_PX[1] },
  ghost: !!o.ghost, placement: !!o.ghost, u_ghost_layer: o.ghost ? 1 : -1, u_ghost_min: ghostMin,
});

for (let i = 100; i <= 210; i++) {
  const zoom = i / 10, lanes = laneState(zoom);
  for (const [dpr, lineScale] of [[1, 1], [2, 1.5]]) {
    const G = lanes.gap * dpr, line = lineRampPx(zoom, dpr, lineScale);
    for (const [blueprint, overlay] of [[true, false], [false, false], [false, true]]) {
      const width = trackRampPx(zoom, dpr, lineScale, overlay);
      const uniforms = env({ kind: 0, traffic: 0, flags: 0, lane: 1, mode: 2, blueprint, overlay,
        width, G, t: lanes.t, z: lanes.grow, lt: lanes.share * G * width / line,
        bp: bpRailsPx(line, dpr), casing: casingPx(zoom, dpr, lineScale) });
      uniforms.u_lanes.w = lanes.share * G;
      const drawn = drawnOf(uniforms), half = railHalfPx(zoom, dpr, lineScale, lanes, blueprint, overlay);
      assert(drawn && Math.abs(half - drawn.w / (2 * dpr)) < 1e-8,
        `rail half width ${half} vs shader ${drawn?.w} device px at ${zoom}, dpr ${dpr}, blueprint ${blueprint}, overlay ${overlay}`);
    }
  }
}

for (const lat of [0, 41, 60]) for (let i = 0; i <= 220; i++) {
  const zoom = i / 10, lanes = laneState(zoom, kAtLat(lat));
  const setup = viewStrokeSetup("line", zoom, lanes, 1, { lineBands: true, paint: false, hasTrafficBands: false });
  assert(!lanes.t || setup.bandOn === 0, "band share must vanish before lane easing");
}
for (const zoom of [9, 15, 18.5, 20]) {
  const setup = (lineBands: boolean, paint: boolean, view: "line" | "traffic" = "line") =>
    viewStrokeSetup(view, zoom, laneState(zoom), 1, { lineBands, paint, hasTrafficBands: false, hasTrafficPlaces: true }).bandOn;
  assert(setup(true, false) === (zoom > 17 ? 0 : 1), "stored places hold until bundles open");
  assert(setup(false, false) === 0 && setup(true, true) === 0 && setup(true, false, "traffic") === setup(true, false), "Traffic takes its stored places as Line view does");
}
for (const zoom of [15, 17.2, 18.5, 20]) for (const lane of [0, 1]) {
  const lanes = laneState(zoom), width = lineRampPx(zoom, 1, 1);
  const setup = viewStrokeSetup("line", zoom, lanes, 1, { lineBands: true, paint: false, hasTrafficBands: false });
  const base = env({ kind: 1, traffic: 0, z: lanes.grow, flags: 0, lane, width, G: lanes.gap, t: lanes.t, lt: lanes.share * lanes.gap });
  const gap = bandGapPx(width * BAND_SHARE);
  const placed = (z: number) => drawnOf({ ...base, u_places: true, u_place_closed: setup.closed, u_band: setup.bandOn, u_band_gap: gap, placeAt: () => ({ z }) })!.w;
  const lone = drawnOf(base)!.w;
  assert(placed(0) === lone, "unbundled place keeps the lone width");
  assert(Math.abs(placed(1) - (zoom > 17 ? lone : width * BAND_SHARE - gap)) < 1e-6, `a bundled line's width at ${zoom}: ${placed(1)}`);
  // Once 4 m is 10 px on screen the solid line is one width in both views, whoever rides it.
  if (lanes.gap >= 10) for (const riders of [0.3, 1, 3]) {
    const traffic = drawnOf({ ...env({ kind: 1, traffic: 1, z: lanes.grow, flags: 0, lane, width, G: lanes.gap, t: lanes.t, lt: lanes.share * lanes.gap }),
      a_wmul: { x: riders, y: 0, z: 0 }, u_place_closed: setup.closed })!;
    assert(Math.abs(traffic.w - placed(1)) < 1e-6, `solid line at ${zoom}, lane ${lane}, riders ${riders}: Traffic ${traffic.w}, Line ${placed(1)}`);
  }
}
// With places on, a Traffic line's solid width follows the share its place does. So two lines in the order of their tracks,
// which are at least a line's width apart, never overlap while bundles open, and on its own track a line is Line view's.
{
  let cases = 0;
  const drawnLine = (traffic: 0 | 1, zoom: number, riders: number, lane: number, kind: { tram: boolean; hsr?: number }) => {
    const lanes = laneState(zoom), width = lineRampPx(zoom, 1, 1);
    const { closed, bandOn } = viewStrokeSetup("traffic", zoom, lanes, 1, { lineBands: true, paint: false, hasTrafficBands: false, hasTrafficPlaces: true });
    return drawnOf({ ...env({ kind: 1, traffic, z: lanes.grow, flags: 0, lane, mode: 0, width, G: lanes.gap, t: lanes.t, lt: lanes.share * lanes.gap, ...kind }),
      a_wmul: { x: riders, y: 0, z: 0 }, u_places: true, u_place_closed: closed, u_band: bandOn, u_band_gap: bandGapPx(width * BAND_SHARE), placeAt: () => ({ z: 1 }) })!;
  };
  for (let zoom = 15; zoom <= 18.5; zoom += 0.05) for (const kind of [{ tram: false }, { tram: true }, { tram: false, hsr: 1 }]) for (const lane of [0, 1]) {
    const lanes = laneState(zoom), width = lineRampPx(zoom, 1, 1), closed = viewStrokeSetup("traffic", zoom, lanes, 1, { lineBands: true, paint: false, hasTrafficBands: false }).closed;
    const tracks = lineWidthPx(zoom, 1, 1, lanes) + lane * lanes.gap;
    for (const a of [0.33, 1, 4.3]) {
      const w = drawnLine(1, zoom, a, lane, kind).w;
      if (closed === 0) assert(near(w, drawnLine(0, zoom, 1, lane, kind).w), `on its own track at ${zoom} a Traffic line with ${a} riders is ${w} px, not Line view's width`);
      for (const b of [0.33, 1, 4.3]) {
        const apart = closed * width * (a + b) / 2 + (1 - closed) * tracks, half = (w + drawnLine(1, zoom, b, lane, kind).w) / 2;
        assert(half <= apart + 1e-6, `at ${zoom} (closed ${closed}), lane ${lane}, lines ${a} and ${b} wide are ${apart} px apart and need ${half}`);
        cases++;
      }
    }
  }
  for (const closed of [-1, 0, 0.3, 1]) for (const t of [0, 0.4]) assert(near(trafficWidth(1.24, 3, closed), glsl.trafficWidth(1.24, 3, closed)) && near(ribbonFade(t, closed), glsl.ribbonFade(t, closed)), "CPU and shader disagree on Traffic's width or fade");
  console.log(`strokeWidth: ${cases} pairs of Traffic lines side by side while bundles open; ok`);
}
// With places off a line's scale, its width alone and its red edge are the riders' multiple of its kind's, in both views.
for (const traffic of [0, 1]) for (const blueprint of [false, true]) for (const [tram, hsr] of [[false, undefined], [true, undefined], [false, 1]] as const) for (const riders of [0.33, 1, 2.5]) for (const zoom of [13, 15, 16.3, 16.7, 17.2, 18.5]) {
  const lanes = laneState(zoom), width = lineRampPx(zoom, 1, 1), lt = lanes.share * lanes.gap;
  const d = drawnOf({ ...env({ kind: 1, traffic, z: lanes.grow, flags: 0, lane: 1, mode: 0, width, G: lanes.gap, t: lanes.t, lt, blueprint, tram, hsr }),
    a_wmul: { x: riders, y: 0, z: 0 }, a_full: { x: -1, y: 0 }, u_full_pass: 1, u_full_px: 1.75 })!;
  const kind = blueprint ? mix(TRACK_K, 1, lanes.grow) : traffic ? 1 : LINE_K * (tram ? TRAM_WIDTH : 1);
  const parted = blueprint ? 0.6 * lanes.gap : lt * (tram && !traffic ? TRAM_WIDTH : 1);
  const what = `places off, traffic ${traffic}, planned ${blueprint}, tram ${tram}, high speed ${!!hsr}, riders ${riders}, zoom ${zoom}`;
  assert(near(d.lineK, kind * riders), `${what}: scale ${d.lineK}, not ${kind * riders}`);
  assert(near(d.loneW, mix(width * riders * kind, parted, lanes.t)), `${what}: width alone ${d.loneW}`);
  assert(near(d.cas, 1.75 + 0.15 * width * riders), `${what}: red edge ${d.cas}`);
}
// The pale band behind a high-speed double has no white centre of its own until its tracks part.
{
  const band = (t: number) => drawnOf({ ...env({ kind: 1, traffic: 1, z: 1, flags: 0, lane: 1, mode: 1, G: 6, t, hsr: 1 }), u_place_closed: t > 0 ? 0 : 0.5 })!;
  assert(band(0).wire === 0 && band(0).bandA === 0.5 && band(0.5).wire > 0, "a high-speed double's pale band paints its centre before its tracks part");
}
// At its stored place a planned line of any kind is as wide as a built one, with the same pair and the same open middle.
for (const zoom of [13.5, 15, 16.4, 17.2, 18.5, 20]) for (const size of [0.5, 1, 2]) for (const [tram, hsr] of [[false, undefined], [true, undefined], [false, 1]] as const) for (const lane of [0, 1]) for (const share of [0, 0.5, 1]) {
  const lanes = laneState(zoom), width = lineRampPx(zoom, 1, size), lt = lanes.share * lanes.gap;
  const { closed } = viewStrokeSetup("line", zoom, lanes, size, { lineBands: true, paint: false, hasTrafficBands: false });
  for (const mode of laneModes(lanes.t > 0, "line")) {
    const [built, planned] = [false, true].map((blueprint) => {
      const e = env({ kind: 1, traffic: 0, z: lanes.grow, flags: 0, lane, mode, width, G: lanes.gap, t: lanes.t, lt, blueprint, tram, hsr, bp: bpRailsPx(width, 1) });
      // (the parted width blueprint would take, `u_lanes.w`, as the renderer sets it)
      return drawnOf({ ...e, u_lanes: { ...e.u_lanes, w: lt }, u_places: true, u_place_closed: closed, u_band: closed, u_band_gap: bandGapPx(width * BAND_SHARE), placeAt: () => ({ z: share }) });
    });
    assert(JSON.stringify(built) === JSON.stringify(planned), `planned ${tram ? "tram" : hsr ? "high speed" : "rail"} line at ${zoom}, size ${size}, lane ${lane}, share ${share}, mode ${mode}: ${JSON.stringify(planned)}, built ${JSON.stringify(built)}`);
    assert(built || mode === 1, "a line is drawn");
  }
}
// At its stored place a Line view line is as wide through a station's box, whose limit is `boxCap`, as outside it.
for (let zoom = 14; zoom <= 18.5; zoom += 0.1) for (const lane of [0, 1]) for (const share of [0, 0.5, 1]) for (const hsr of [undefined, 1]) {
  const lanes = laneState(zoom), width = lineRampPx(zoom, 1, 1), boxCap = 2.6;
  const widthAt = (view: "line" | "traffic", inBox: boolean) => {
    const setup = viewStrokeSetup(view, zoom, lanes, 1, { lineBands: true, paint: false, hasTrafficBands: false, hasTrafficPlaces: true });
    assert(setup.placed, "both views draw lines at their stored places");
    return drawnOf({ ...env({ kind: 1, traffic: setup.trafficUniform, z: lanes.grow, flags: 0, lane, width, G: lanes.gap, t: lanes.t, lt: lanes.share * lanes.gap, hsr }),
      u_cap: inBox ? lineCapPx(boxCap, setup.boxLimit) : 0, u_places: setup.placed, u_place_closed: setup.closed, u_band: setup.bandOn, u_band_gap: bandGapPx(width * BAND_SHARE), placeAt: () => ({ z: share }) })!.w;
  };
  assert(widthAt("line", true) === widthAt("line", false), `a placed line at ${zoom}, lane ${lane}, share ${share}: ${widthAt("line", true)} px in a box, ${widthAt("line", false)} outside`);
  assert(widthAt("traffic", true) < widthAt("traffic", false), `Traffic keeps the box's limit at ${zoom}, lane ${lane}`);
}
const lineCaps = [...rendererDrawSrc.matchAll(/\bdrawLines\(\s*([^,)]+)/g)].map((m) => m[1].trim());
assert(lineCaps.length > 0 && lineCaps.every((cap) => cap === "lineCap") && /\blineCap = lineCapPx\(/.test(rendererDrawSrc), `rendererDraw must draw every line by lineCapPx's limit, not ${lineCaps}`);

// The double's extra width must fade with the band too, including before the pools touch.
const rampBody = /float widthRamp\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
assert(rampBody, "STROKE_VS needs a width ramp");
const shaderRamp = new Function("low", "high", "pitch", "clamp", rampBody);
for (const lane of [0, 1]) {
  let prev = Infinity;
  for (const pitch of [9, 10, 10.01, 12, 15, 16]) {
    const loss = (1 - BAND_SHARE) * shaderRamp(10, 15, pitch, clamp);
    assert(Math.abs(loss - (1 - BAND_SHARE) * widthRamp(10, 15, pitch)) < 1e-6, "CPU and shader ramp disagree");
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
const LINE_SHIFT_CALL = "shift += lineShiftPx(bandOn, u_width.x * (tBand ? tShift : slot), band.y * u_band_m, u_width.x, tBand ? 0.0 : pairEdge, tBand ? 1.0 : bandCap, railOff * 16.0 * u_band_m, shiftGrowth, loneW, n);";
assert(pairBody && STROKE_VS.includes(LINE_SHIFT_CALL), "missing pair edge / lineShiftPx adjustment");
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
  const wl = lineRampPx(zoom, 1, 1), bp = bpRailsPx(wl, 1), h = k.hsr ? interp(zoom, HSR_WIDTH) : undefined;
  const floor = (w: number) => Math.max(w, 1), common = { bp, tram: k.tram, hsr: h };
  const built = (overlay: boolean) => () => trackPx(zoom, 1, 1, overlay);
  const bpRail = (z: number) => bpTrackPx(wl, 1, z);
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
const solidAt = (t: number) => Math.min(1, t / HSR_SOLID_BY);
for (const lane of [0, 1, 2.5]) {
  const G = 2, cap = 1;
  const bare = env({ kind: 0, traffic: 0, z: 0, flags: 0, mode: 0, lane, G });
  assert(near(drawnOf({ ...bare, u_cap: cap })!.w, cap + lane * G), "station cap must preserve bare track spacing");
}
for (let i = 90; i <= 200; i++) {
  const zoom = i / 10, lanes = laneState(zoom), { t, gap: G, grow: z, share } = lanes;
  for (const traffic of [0, 1]) {
    const stroke = (lane: number, mode: number) => drawnOf({
      ...env({ kind: 1, traffic, z, flags: 0, lane, mode, t, lt: share * G, G, width: lineRampPx(zoom, 1, 1), hsr: interp(zoom, HSR_WIDTH) }),
      a_wmul: { x: traffic ? TRAFFIC_WIDTH * W_MIN : 1, y: 0, z: 0 },
    });
    const mode = 0;
    const one = stroke(0, mode)!, pair = stroke(1, mode)!;
    const outer = pair.w;
    const loneW = mix(lineRampPx(zoom, 1, 1) * (traffic ? TRAFFIC_WIDTH * W_MIN : LINE_K), share * G, t);
    const wantGap = lineSpreadPx(G, lineGrowth(G, loneW), loneW);
    assert(Math.abs(outer - one.w - wantGap) <= 0.5, `high speed, traffic ${traffic}, zoom ${zoom}: middle ${outer} px, two tracks ${one.w + wantGap} px`);
    assert(one.stripe === 0 && pair.stripe === 0 && one.offset === 0 && pair.offset === 0, "high speed line paints centred white only, no stripe");
    assert(near(one.wire, (HSR_WHITE_SHARE / 2) * one.cw * (1 - solidAt(t))), "single high speed white fades early");
    assert(near(pair.wire, (HSR_WHITE_SHARE / 2) * pair.cw), "double high speed white is a third of cw");
  }
}
// The transparent centre replaces the painted white continuously as the two tracks separate.
for (const kind of kinds) for (const mute of [1, MUTE[0]]) for (const cap of [0, 4]) for (const lane of [1, 2.5]) {
  let last: { expectedWhite: number; expectedInk: number; white: number; ink: number } | undefined;
  for (let i = 180; i <= 400; i++) {
    const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
    const ramp = lineRampPx(zoom, 1, 1), gap = G * lane;
    const loneW = lineWidthPx(zoom, 1, 1, lanes, kind.tram ? TRAM_WIDTH : 1) * mute;
    const width = Math.min(cap || Infinity, loneW);
    const stroke = (lane: number, casing = 0) => drawnOf({
      ...env({ kind: 1, traffic: 0, z, flags: 0, lane, mode: 0, t, lt: share * G, G, width: ramp, tram: kind.tram, hsr: kind.hsr ? 1 : undefined, casing }),
      u_mute: { x: mute }, u_cap: cap,
    })!;
    const what = [kind.name, zoom, mute, cap, lane].join(" ");
    const pair = stroke(lane);
    const growth = lineGrowth(G, loneW);
    const spread = lineSpreadPx(gap, growth, loneW);
    const plainSpread = lineSpreadPx(Math.min(lane, 1) * G, growth, loneW);
    const stripe = kind.hsr ? HSR_WHITE_SHARE * Math.max(1, width + plainSpread) : 0;
    const isMid = (pair.flags & 256) !== 0;
    assert(isMid === (!!kind.hsr && cap === 0), what + ": MIDDLE flag");
    const clear = isMid ? 0 : Math.max(0, pair.innerGap * 2);
    const white = Math.max(isMid ? Math.max(0, pair.innerGap * 2) : clear, kind.hsr ? 2 * pair.wire : 0), ink = (pair.w - white) / 2;
    assert(near(stroke(0).w, Math.max(1, width)), what + ": single width");
    assert(near(pair.w, Math.max(1, width + spread)), what + ": double width");
    assert(near(clear, isMid ? 0 : Math.max(0, spread - width)), what + ": transparent centre");
    assert(near(white, Math.max(stripe, spread - width)), what + ": centre middle");
    assert(near(Math.max(0, 2 * stroke(lane, 2).innerGap), Math.max(0, spread - width - 2)), what + ": casing");
    const expectedWhite = Math.max(stripe, spread - width), expectedInk = (Math.max(1, width + spread) - expectedWhite) / 2;
    assert(Math.abs(ink - expectedInk) <= 0.25, what + ": colour span");
    if (last) {
      // At high zoom even 0.05 zoom moves real rails several pixels. Bound the step beyond that motion.
      assert(Math.abs(white - last.white - (expectedWhite - last.expectedWhite)) <= 0.5, what + ": white jump");
      assert(Math.abs(ink - last.ink - (expectedInk - last.expectedInk)) <= 0.5, what + ": ink jump");
    }
    last = { expectedWhite, expectedInk, white, ink };
  }
}
// T-6967, T-7003 invariant: every high speed line stroke paints its white centre inside the stroke itself,
// HSR_WHITE_SHARE of its drawn colour width (cw) on two tracks and fading early on one track, centred, with no
// floor or second marking, in Line and Traffic view, built or planned, alone or in a ribbon, in boxes, muted,
// selected, crowded, zoom 9-20.
let hsrCases = 0;
for (const blueprint of [false, true]) {
  const trafficCases = blueprint ? [{ traffic: 0, wmul: 1, crowd: 0 }] : [
    { traffic: 0, wmul: 1, crowd: 0 },
    { traffic: 1, wmul: TRAFFIC_WIDTH * W_MIN, crowd: 0 },
    { traffic: 1, wmul: 1, crowd: 0 },
    { traffic: 1, wmul: 2.5, crowd: 1.5 },
  ];
  for (const tv of trafficCases) for (const lane of [0, 1, 2.5]) for (const ribbon of [0, 2, 3]) for (const cap of [0, 4]) {
    if (blueprint && (cap > 0 || ribbon > 0)) continue;
    for (const mute of [1, MUTE[0]]) for (const sel of [false, true]) {
      const look = blueprint ? "band" : "line";
      let lastSingle: { white: number; expected: number } | undefined;
      for (let i = 180; i <= 400; i++) {
        const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
        const ramp = lineRampPx(zoom, 1, 1), apart = lanes.t > 0, bp = bpRailsPx(ramp, 1);
        const pitch = bandPitch(ramp), gap = bandGapPx(pitch);
        const shared = ribbon > 0 && !apart;
        const x = shared ? (ribbon - 1) * BAND_SHARE / 2 : 0, az = shared ? ribbon / COUNT_RANGE : 0;
        const base = {
          ...env({ kind: 1, traffic: tv.traffic, z, flags: 0, lane, t, lt: share * G, G, width: ramp, bp, blueprint, hsr: 1 }),
          a_wmul: { x: tv.wmul, y: 0, z: 0 }, u_cap: cap, u_mute: { x: mute }, sel, u_width: { x: ramp, y: sel ? 2 : 0, z: share * G },
          u_band: shared ? 1 : 0, u_band_gap: shared ? gap : 0, a_across: { x: 0, y: 0, z: az, w: az },
          bandEnd: () => (shared ? { x, z: 1 - BAND_SHARE, w: 0 } : { x: 0, z: 0, w: 0 }),
          a_full: { x: tv.crowd, y: 0 }, u_full_dash: 16,
        };
        let drawnCount = 0;
        for (const m of laneModes(apart, look)) {
          if (cap > 0 && m === 1) continue;
          const col = drawnOf({ ...base, u_lane_mode: m });
          if (!col) continue;
          drawnCount++;
          assert(col.stripe === 0 && col.offset === 0, `HSR stroke painted stripe or off-centre wire at z=${zoom} m=${m}`);
          const partedDoubleRail = m > 1 && lane > 0;
          const paleSingleBand = m === 1 && lane === 0;
          const plainCol = lane > 1 ? drawnOf({ ...base, u_lane_mode: m, a_lane: { x: LANE_ONE / 255, y: LANE_ONE / 255 } })! : col;
          const wireCw = m === 1 && tv.traffic ? Math.max(plainCol.lineWidth + plainCol.pairW, 1) : plainCol.cw;
          const expectedWire = partedDoubleRail || paleSingleBand ? 0 : (HSR_WHITE_SHARE / 2) * wireCw * (lane > 0 ? 1 : 1 - solidAt(t));
          assert(near(col.wire, expectedWire), `white hw ${col.wire} != ${expectedWire} at z=${zoom} m=${m}`);
          if (lane === 0 && m !== 1) {
            const white = 2 * col.wire, expected = 2 * expectedWire;
            if (lastSingle) assert(Math.abs(white - lastSingle.white - (expected - lastSingle.expected)) <= 0.5, `single white jump at z=${zoom} m=${m}`);
            lastSingle = { white, expected };
          }
        }
        assert(drawnCount > 0, `no HSR stroke drawn at z=${zoom} traffic=${tv.traffic} bp=${blueprint} lane=${lane} cap=${cap}`);
        hsrCases++;
      }
    }
  }
}
console.log(`strokeWidth: ${hsrCases} high-speed white invariant cases; ok`);
// Fragment coverage of HSR white from STROKE_FS's own expression: summed across the stroke equals 2*hw to 0.05 px,
// and peak brightness stays constant across subpixel offsets (no diagonal dotting).
const rWireExpr = /float rWire = ([^;]+);/.exec(STROKE_FS)?.[1];
const covExpr = /\? (clamp\(rWire \+ 0\.5[^:]+): 0\.0;/.exec(STROKE_FS)?.[1];
assert(rWireExpr && covExpr, "STROKE_FS missing wire coverage expression");
const covFn = new Function("dWire", "v_wire_hw", "v_wire", "clamp", "max", `const rWire = ${rWireExpr}; return ${covExpr};`) as (d: number, hw: number, v_wire: { w: number }, cl: typeof clamp, max: typeof Math.max) => number;
for (let hi = 5; hi <= 600; hi += 5) {
  const hw = hi / 100;
  let peakMin = Infinity, peakMax = 0;
  for (const shift of [0, 0.25, 0.5, 0.75]) {
    let sum = 0, peak = 0;
    for (let k = -10; k <= 10; k++) {
      const c = covFn(Math.abs(k - shift), hw, { w: 0 }, clamp, Math.max);
      sum += c;
      if (c > peak) peak = c;
    }
    assert(sum > 0 && Math.abs(sum - 2 * hw) <= 0.05, `wire coverage sum ${sum} != ${2 * hw} for hw=${hw} shift=${shift}`);
    if (peak < peakMin) peakMin = peak;
    if (peak > peakMax) peakMax = peak;
  }
  assert(peakMax - peakMin < 1e-6, `HSR white peak beats across subpixel offsets for hw=${hw}: ${peakMin} vs ${peakMax}`);
}
// T-7004 invariant: built double-track high-speed Line view strokes outside station boxes stay flagged MIDDLE,
// keep a filled middle of half width max(cw / 6, innerGap) (never see-through), fade from white to pale with a
// centre line a third of the middle wide early in the parting, and match T-7003's white third at t = 0.
const midMhExpr = /float mh = (max\(v_wire_hw, v_stripe\.x\));/.exec(STROKE_FS)?.[1];
const midChExpr = /float ch = ([^;]+);/.exec(STROKE_FS)?.[1];
const midCovExpr = /float mid = ([^;]+);/.exec(STROKE_FS)?.[1];
const cenCovExpr = /float cen = ([^;]+);/.exec(STROKE_FS)?.[1];
const underAlphaExpr = /a = (mid > 0\.0 \? [^;]+);/.exec(STROKE_FS)?.[1];
assert(midMhExpr && midChExpr && midCovExpr && cenCovExpr && underAlphaExpr && STROKE_FS.includes("else if (!mid && gap > 0.0)"), "STROKE_FS missing MIDDLE block");
// Verify under/over compositing gives exact opacity `a` at every coverage `mid` for both opaque (1.0) and faded (0.55) lines.
const underAlphaFn = new Function("a", "mid", "max", `return ${underAlphaExpr};`) as (a: number, mid: number, max: typeof Math.max) => number;
for (const alpha of [1.0, 0.55]) for (const m of [0, 0.25, 0.5, 0.75, 1]) {
  const aOver = alpha * (1 - m), aUnder = underAlphaFn(alpha, m, Math.max);
  const comp = aOver + (1 - aOver) * aUnder;
  assert(Math.abs(comp - alpha) < 1e-6, `MIDDLE under/over composite ${comp} != ${alpha} at mid=${m}`);
}
const midFs = new Function("x", "v_wire_hw", "innerGap", "t", "clamp", "max", `
  const v_cap = { z: x }, v_stripe = { x: innerGap, w: t };
  const abs = Math.abs;
  const mh = ${midMhExpr};
  const rMid = max(mh, 1.0);
  const mid = ${midCovExpr};
  const ch = ${midChExpr};
  const rCen = max(ch, 1.0);
  const cen = ${cenCovExpr};
  return { mh, ch, mid, cen, cenWeight: cen * t };
`) as (x: number, hw: number, innerGap: number, t: number, cl: typeof clamp, max: typeof Math.max) => { mh: number; ch: number; mid: number; cen: number; cenWeight: number };
for (const traffic of [0, 1]) {
  const middle = (lane: number, t = 0.25) => drawnOf({
    ...env({ kind: 1, traffic, z: 1, flags: 0, lane, t, G: 8, hsr: 1 }),
    u_casing_rgb: 1, vec4: (colour: number) => colour,
  })!;
  const pair = middle(1);
  assert(middle(0).wire === 0, "single still white a quarter into parting");
  // Read colour through the vec4 stub's usual offset slot, with only the casing channel lit.
  assert(pair.offset > 0 && near(pair.offset, middle(1, 1).offset) && pair.midT === 1, "double must be fully pale with full centre line a quarter into parting");
}
let midCases = 0;
for (const lane of [1, 2.5]) for (const mute of [1, MUTE[0]]) for (const ribbon of [0, 2]) {
  let last: { w: number; expected: number } | undefined;
  for (let i = 180; i <= 400; i++) {
    const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
    const ramp = lineRampPx(zoom, 1, 1), apart = t > 0;
    const pitch = bandPitch(ramp), gap = bandGapPx(pitch);
    const shared = ribbon > 0 && !apart;
    const bx = shared ? (ribbon - 1) * BAND_SHARE / 2 : 0, az = shared ? ribbon / COUNT_RANGE : 0;
    const baseMid = {
      ...env({ kind: 1, traffic: 0, z, flags: 0, lane, mode: 0, t, lt: share * G, G, width: ramp, hsr: 1 }),
      u_mute: { x: mute }, u_cap: 0,
      u_band: shared ? 1 : 0, u_band_gap: shared ? gap : 0, a_across: { x: 0, y: 0, z: az, w: az },
      bandEnd: () => (shared ? { x: bx, z: 1 - BAND_SHARE, w: 0 } : { x: 0, z: 0, w: 0 }),
    };
    const d = drawnOf(baseMid)!;
    const what = `MIDDLE lane=${lane} mute=${mute} ribbon=${ribbon} z=${zoom}`;
    assert((d.flags & 256) !== 0 && (d.flags & 128) !== 0 && (d.flags & 32) === 0, `${what}: mode 0 must set MIDDLE and LINE_GAP only`);
    assert(near(d.midT, solidAt(t)), `${what}: midT ${d.midT} != ${solidAt(t)}`);
    // Mode 1 under-pass draws the pale middle before track/line crossovers when t > 0, and is skipped at t = 0.
    const u = drawnOf({ ...baseMid, u_lane_mode: 1 });
    if (t > 0) {
      assert(u && (u.flags & 256) !== 0 && (u.flags & 32) !== 0 && near(u.w, d.w) && near(u.cw, d.cw) && near(u.innerGap, d.innerGap) && near(u.wire, d.wire),
        `${what}: mode 1 under-pass must match mode 0 geometry with MIDDLE|STRIPE_ONLY`);
    } else {
      assert(u === null, `${what}: mode 1 under-pass must skip when t == 0`);
    }
    const fs0 = midFs(0, d.wire, d.innerGap, d.midT, clamp, Math.max);
    const plainD = lane > 1 ? drawnOf({ ...baseMid, a_lane: { x: LANE_ONE / 255, y: LANE_ONE / 255 } })! : d;
    const expectedMh = Math.max(plainD.cw / 6, d.innerGap);
    assert(near(d.wire, plainD.cw / 6), `${what}: v_wire_hw ${d.wire} != plain double ${plainD.cw / 6}`);
    assert(near(fs0.mh, expectedMh), `${what}: mh ${fs0.mh} != ${expectedMh}`);
    assert(near(fs0.ch, plainD.cw / 18), `${what}: ch ${fs0.ch} != plain double ${plainD.cw / 18}`);
    if (t === 0 && d.innerGap <= plainD.cw / 6) {
      const wire0 = covFn(0, d.wire, { w: 0 }, clamp, Math.max);
      assert(near(fs0.mid, wire0) && fs0.cenWeight === 0, `${what}: t=0 differs from T-7003 white third`);
    }
    const mw = 2 * fs0.mh, expectedW = 2 * expectedMh;
    if (last) assert(Math.abs(mw - last.w - (expectedW - last.expected)) <= 0.5, `${what}: middle width jump`);
    last = { w: mw, expected: expectedW };
    // Traffic built high-speed doubles get the pale middle too (T-6998 L2), with no LINE_GAP on mode 1.
    const tr0 = drawnOf({ ...env({ kind: 1, traffic: 1, z, flags: 0, lane, mode: 0, t, lt: share * G, G, width: ramp, hsr: 1 }), u_cap: 0 })!;
    assert((tr0.flags & 256) !== 0 && (tr0.flags & 128) !== 0 && (tr0.flags & 32) === 0, `${what}: Traffic mode 0 must set MIDDLE and LINE_GAP`);
    const tr1 = drawnOf({ ...env({ kind: 1, traffic: 1, z, flags: 0, lane, mode: 1, t, lt: share * G, G, width: ramp, hsr: 1 }), u_cap: 0 });
    if (t > 0) {
      assert(tr1 && (tr1.flags & 256) !== 0 && (tr1.flags & 32) !== 0 && (tr1.flags & 128) === 0 && near(tr1.bandA, t),
        `${what}: Traffic mode 1 must set MIDDLE|STRIPE_ONLY without LINE_GAP and carry bandA=t`);
    } else {
      assert(tr1 === null, `${what}: Traffic mode 1 must skip when t == 0`);
    }
    midCases++;
  }
}
console.log(`strokeWidth: ${midCases} high-speed double MIDDLE invariant cases; ok`);
// T-7001 invariant: tram lines move their two thin wires onto their tracks over t (one centred wire on single track,
// one per track on doubles/splits), floored at innerGap + hw on built lines so wires stay inside their track's colour,
// sized from cw (lineWidth on builtLine), including crowded Traffic ribbons. Planned tram lines stay unchanged.
let tramCases = 0, tramCrowdedCases = 0;
const tramTrafficCases = [
  { traffic: 0, wmul: 1, crowd: 0 },
  { traffic: 1, wmul: TRAFFIC_WIDTH * W_MIN, crowd: 0 },
  { traffic: 1, wmul: 1, crowd: 0 },
  { traffic: 1, wmul: 2.5, crowd: 1.5 },
];
for (const tv of tramTrafficCases) for (const lane of [0, 1, 2.5]) for (const ribbon of [0, 2, 3]) for (const cap of [0, 4]) {
  for (const mute of [1, MUTE[0]]) for (const sel of [false, true]) {
    const look = "line";
    let last: { off: number; expected: number } | undefined;
    for (let i = 180; i <= 400; i++) {
      const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
      const ramp = lineRampPx(zoom, 1, 1), apart = lanes.t > 0;
      const pitch = bandPitch(ramp), gap = bandGapPx(pitch);
      const shared = ribbon > 0 && !apart;
      const x = shared ? (ribbon - 1) * BAND_SHARE / 2 : 0, az = shared ? ribbon / COUNT_RANGE : 0;
      const base = {
        ...env({ kind: 1, traffic: tv.traffic, z, flags: 0, lane, t, lt: share * G, G, width: ramp, tram: true }),
        a_wmul: { x: tv.wmul, y: 0, z: 0 }, u_cap: cap, u_mute: { x: mute }, sel, u_width: { x: ramp, y: sel ? 2 : 0, z: share * G },
        u_band: shared ? 1 : 0, u_band_gap: shared ? gap : 0, a_across: { x: 0, y: 0, z: az, w: az },
        bandEnd: () => (shared ? { x, z: 1 - BAND_SHARE, w: 0 } : { x: 0, z: 0, w: 0 }),
        a_full: { x: tv.crowd, y: 0 }, u_full_dash: 16,
      };
      let drawnCount = 0;
      for (const m of laneModes(apart, look)) {
        if (cap > 0 && m === 1) continue;
        const col = drawnOf({ ...base, u_lane_mode: m });
        if (!col) continue;
        drawnCount++;
        const what = `tram t=${tv.traffic} crowd=${tv.crowd} lane=${lane} rib=${ribbon} cap=${cap} mute=${mute} sel=${sel} z=${zoom} m=${m}`;
        if (m === 1) {
          assert(col.wire === 0 && col.offset === 0, `${what}: mode 1 band must not draw wires`);
          continue;
        }
        const wireWidth = col.builtLine ? col.lineWidth : col.cw;
        const expectedHw = (WIRE_SHARE / 2) * wireWidth;
        assert(near(col.wire, expectedHw), `${what}: wire hw ${col.wire} != ${expectedHw}`);
        const expectedOff = (m === 0 || (m === 2 && lane <= 0))
          ? Math.max(mix(WIRE_OFF * col.cw, 0.5 * col.pairW, t), col.builtLine ? col.innerGap + expectedHw : 0)
          : 0;
        assert(near(col.offset, expectedOff), `${what}: wire offset ${col.offset} != ${expectedOff}`);
        if (col.innerGap > 0) {
          assert(col.offset - col.wire >= col.innerGap - 1e-6 && col.offset + col.wire <= 0.5 * col.cw + 1e-6,
            `${what}: wire [${col.offset - col.wire}, ${col.offset + col.wire}] outside track colour [${col.innerGap}, ${0.5 * col.cw}]`);
        }
        if (tv.crowd > 0 && shared) {
          assert(col.wire > 0, `${what}: crowded Traffic ribbon must draw wires`);
          tramCrowdedCases++;
        }
        if (m === 0 || (m === 2 && lane <= 0)) {
          if (last) assert(Math.abs(col.offset - last.off - (expectedOff - last.expected)) <= 0.5, `${what}: wire offset jump`);
          last = { off: col.offset, expected: expectedOff };
        }
      }
      assert(drawnCount > 0, `no tram stroke drawn at z=${zoom} traffic=${tv.traffic} lane=${lane} cap=${cap}`);
      tramCases++;
    }
  }
}
assert(tramCrowdedCases > 0, "crowded Traffic tram ribbon must be exercised");
// Planned tram lines stay unchanged: no wires while t == 0, centred wire on each parted track once t > 0.
let tramBpCases = 0;
for (const lane of [0, 1, 2.5]) for (const mute of [1, MUTE[0]]) for (const sel of [false, true]) {
  for (let i = 180; i <= 400; i++) {
    const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
    const ramp = lineRampPx(zoom, 1, 1), apart = lanes.t > 0, bp = bpRailsPx(ramp, 1);
    const base = {
      ...env({ kind: 1, traffic: 0, z, flags: 0, lane, t, lt: share * G, G, width: ramp, bp, blueprint: true, tram: true }),
      u_mute: { x: mute }, sel, u_width: { x: ramp, y: sel ? 2 : 0, z: share * G },
    };
    for (const m of laneModes(apart, "band")) {
      const col = drawnOf({ ...base, u_lane_mode: m });
      if (!col) continue;
      const what = `planned tram lane=${lane} mute=${mute} sel=${sel} z=${zoom} m=${m}`;
      if (t <= 0 || m === 1) {
        assert(col.wire === 0 && col.offset === 0, `${what}: planned tram must not draw wire when t<=0 or m==1`);
      } else {
        const expectedHw = (WIRE_SHARE / 2) * col.cw;
        assert(near(col.wire, expectedHw) && col.offset === 0, `${what}: planned tram wire differs`);
      }
      tramBpCases++;
    }
  }
}
console.log(`strokeWidth: ${tramCases} tram wire (${tramCrowdedCases} crowded ribbon) + ${tramBpCases} planned tram invariant cases; ok`);
// T-7024 invariant: a built Line-view tram line is TRAM_WIDTH (0.75) of a train line at every zoom, keeps its wires
// at true width with no cut-off (drawn fainter below 1 px), and Traffic view matches rail.
for (let i = 180; i <= 400; i++) {
  const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes, ramp = lineRampPx(zoom, 1, 1);
  for (const mute of [1, MUTE[0]]) {
    const rail = drawnOf({ ...env({ kind: 1, traffic: 0, z, flags: 0, lane: 0, mode: 0, t, lt: share * G, G, width: ramp }), u_mute: { x: mute } })!;
    const tram = drawnOf({ ...env({ kind: 1, traffic: 0, z, flags: 0, lane: 0, mode: 0, t, lt: share * G, G, width: ramp, tram: true }), u_mute: { x: mute } })!;
    assert(near(tram.lineWidth, rail.lineWidth * TRAM_WIDTH), `Line view z=${zoom} mute=${mute}: tram ${tram.lineWidth} != ${TRAM_WIDTH} * rail ${rail.lineWidth}`);
    assert(tram.wire > 0 && near(tram.wire, (WIRE_SHARE / 2) * tram.lineWidth), `Line view z=${zoom} mute=${mute}: tram wire ${tram.wire} hidden or wrong`);
    const tRail = drawnOf({ ...env({ kind: 1, traffic: 1, z, flags: 0, lane: 0, mode: 0, t, lt: share * G, G, width: ramp }), u_mute: { x: mute } })!;
    const tTram = drawnOf({ ...env({ kind: 1, traffic: 1, z, flags: 0, lane: 0, mode: 0, t, lt: share * G, G, width: ramp, tram: true }), u_mute: { x: mute } })!;
    assert(near(tTram.lineWidth, tRail.lineWidth), `Traffic view z=${zoom} mute=${mute}: tram ${tTram.lineWidth} != rail ${tRail.lineWidth}`);
  }
}
console.log(`strokeWidth: T-7024 tram Line-view ${TRAM_WIDTH}x ratio, no-cutoff wires & Traffic parity ok`);
assert(laneModes(true, "rails").join() === "2,3,1" && laneModes(true, "band").join() === "1,2,3", "laneModes' order");
assert(laneModes(true, "line").join() === "1,0" && laneModes(false, "line").join() === "0", "built line laneModes (under-pass mode 1 then stroke mode 0 once apart)");
const partedStripe = (opts: { traffic?: number; overlay?: boolean; blueprint?: boolean; ghost?: boolean; kind?: number }, t = 1) => {
  const d = drawnOf({
    ...env({ kind: 0, traffic: 0, z: 0, flags: 0, lane: 1, hsr: 1, mode: 1, G: 10, t, ...opts }),
    u_ghost_layer: opts.ghost ? 2 : -1,
  });
  return d?.stripe ?? 0;
};
assert(partedStripe({}) === 0.4 && partedStripe({}, 0) === 0.4, "Line view grey stripe needs half the usual width");
assert(partedStripe({ traffic: 1 }) === 0.4 && partedStripe({ traffic: 1 }, 0) === 0.4, "Traffic view grey stripe needs half the usual width (T-6968)");
assert(partedStripe({ traffic: 1, kind: 1 }) === 0, "lines paint no stripe in colour pass");
for (const opts of [{ overlay: true }, { blueprint: true }, { ghost: true, kind: 2 }]) {
  assert(partedStripe(opts) === 0.8, `unexpected stripe change for ${JSON.stringify(opts)}`);
}
for (const zoom of [12, 14, 16, 18]) {
  const k = kAtLat(40.78), m = pxPerUnitAt(zoom) * k;
  const { gap: G, t, grow: z, share } = laneState(zoom, k);
  const width = trackRampPx(zoom, 1, 1, false), lt = share * G * width / lineRampPx(zoom, 1, 1);
  for (const monorail of [true, false]) {
    const d = drawnOf({
      ...env({ kind: 0, traffic: 0, z, flags: 0, lane: 0, mode: 2, t, G, lt, width, tram: !monorail }),
      monorail, busway: !monorail, road: !monorail, u_band_m: m,
    });
    const mark = monorail ? "pillar" : "busway dash";
    assert(d && near(d.period / m, monorail ? 30 : 12), `${mark} spacing at zoom ${zoom}`);
    if (zoom === 12 || zoom === 18) assert(d.fade === (zoom === 12 ? 0 : 1), `${mark} fade at zoom ${zoom}`);
  }
}
// R38: narrowing the monorail beam must leave both the track and casing at regular track's width and position.
for (let i = 180; i <= 400; i++) {
  const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
  const width = trackRampPx(zoom, 1, 1, false), lt = share * G * width / lineRampPx(zoom, 1, 1);
  for (const mode of laneModes(t > 0, "rails")) for (const lane of [0, 1]) for (const casing of [0, casingPx(zoom, 1, 1)]) {
    const base = env({ kind: 0, traffic: 0, z, flags: 0, lane, mode, t, G, lt, width, casing });
    const rail = drawnOf(base), mono = drawnOf({ ...base, monorail: true });
    assert(rail ? mono && (mono.flags & quiet.BEAM) && near(mono.w, rail.w) && near(mono.shift, rail.shift) : !mono,
      `monorail at zoom ${zoom}, lane ${lane}, mode ${mode}, casing ${casing}`);
    if (!mono) continue;
    const selected = drawnOf({ ...base, monorail: true, sel: true, u_width: { ...base.u_width, y: 3 } })!;
    const plain = drawnOf({ ...base, monorail: true, u_casing: 0 })!;
    assert(near(selected.wire, plain.wire) && near(mono.wire, plain.wire) && near(selected.e0.trackW, plain.e0.trackW),
      `pillar layout changed with selection or casing at zoom ${zoom}, lane ${lane}, mode ${mode}`);
  }
}
// T-6968: bare track (built, any kind) draws the same in Line and Traffic view at every zoom and lane mode.
for (const k of kinds) for (let zi = 18; zi <= 40; zi++) {
  const zoom = zi / 2, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
  const wTrack = trackRampPx(zoom, 1, 1, false), lt = share * G * wTrack / lineRampPx(zoom, 1, 1);
  for (const apart of [false, true]) for (const mode of laneModes(apart, "rails")) for (const lane of [0, 1]) {
    const a = drawnOf(env({ kind: 0, traffic: 0, z, flags: 0, lane, mode, t, G, lt, width: wTrack, tram: k.tram, hsr: k.hsr ? interp(zoom, HSR_WIDTH) : undefined }));
    const b = drawnOf(env({ kind: 0, traffic: 1, z, flags: 0, lane, mode, t, G, lt, width: wTrack, tram: k.tram, hsr: k.hsr ? interp(zoom, HSR_WIDTH) : undefined }));
    assert((a === null) === (b === null), `bare track ${k.name} z=${zoom} m=${mode} differs in Line vs Traffic`);
    if (a && b) {
      assert(near(a.w, b.w) && near(a.lane_off, b.lane_off) && near(a.stripe, b.stripe) && near(a.wire, b.wire) && near(a.offset, b.offset),
        `bare track ${k.name} z=${zoom} m=${mode} differs in Line vs Traffic`);
      if (k.tram) {
        const wantHw = mode === 1 ? 0 : (WIRE_SHARE / 2) * a.cw;
        const wantOff = wantHw > 0 && mode === 0 ? WIRE_OFF * a.cw : 0;
        assert(near(a.wire, wantHw) && near(a.offset, wantOff), `bare tram z=${zoom} m=${mode} wire differs`);
      }
    }
  }
}
// while a double's tracks touch its rails are one stroke, and lines are until their lanes part
assert(laneModes(false, "rails").join() === "0" && laneModes(false, "line").join() === "0", "one stroke while touching");
let n = 0;
// far out (zoom 10: the 1 px floor and the ghost's least) and close in (zoom 16)
for (const zoom of [10, Z]) for (const k of kinds) for (const [view0, look] of viewsAt(zoom, k)) {
  const { kind, width, rail, layer } = look, line = kind === 1, view = `zoom ${zoom}, ${k.name}: ${view0}`;
  // each track's width once apart: a line's share of the gap, built track as much thinner (rendererDraw `stroke`),
  // blueprint and the ghost the share itself (`u_lanes.w`)
  const uz = (G: number) => 0.6 * G * width / lineRampPx(zoom, 1, 1);
  const ltOf = (G: number) => (look.blueprint || look.ghost ? 0.6 * G : uz(G));
  const core0 = coreOf(env({ ...look, traffic: 0, z: 0, flags: 0, lane: 0, G: 0, lt: uz(4) }));
  for (const z of [0, 0.25, 0.5, 1]) for (const t of [0, 0.5, 1]) {
    const G = gapAt(z, t), lt = ltOf(G);
    // the lane modes the renderer draws, with built track's tracks touching or not (`bareApart`); mode 1 is the band
    const modes = line ? laneModes(true, "line").filter((m) => m !== 1)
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
          // stroke on it adds the spread owner's spacing term (floored lines aside)
          const want = rail && layer ? layer(pieceOuterPx(one, G, 2)) : single > 1 ? single + lineSpreadPx(G, lineGrowth(G, single), single) : NaN;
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
  const one = rail(z) * (look.oneHsr ?? 1), lane = look.blueprint || look.ghost ? 0.6 * G : lt;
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
// linePx (tram TRAM_WIDTH of rail in Line view, matching rail as bare track); a turn-back crossover its ramp, a preview a line's scale
for (const [view, kind, width, overlay] of views.filter(([, l]) => !l.blueprint && !l.ghost).map(([v, l]) => [v, l.kind, l.width, !!l.overlay] as const)) {
  const c = coreOf(env({ kind, traffic: 0, z: 0, flags: 0, lane: 0, width, overlay }));
  const want = kind === 0 ? trackPx(Z, 1, 1, overlay) : linePx(Z, 1, 1);
  assert(near(c, want), `${view}: the shader's width ${c} px != strokeWidth.ts's ${want}`);
  const tram = coreOf({ ...env({ kind, traffic: 0, z: 0, flags: 0, lane: 0, width, overlay }), tram: true });
  const wantTram = kind === 1 ? want * TRAM_WIDTH : want;
  assert(near(tram, wantTram), `${view}, tram: ${tram} px != ${wantTram}`);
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
// Load PAIR_COVER_M / TRACK_PITCH_M from the sim's draw_params() so the proof tracks the sim's pair limit.
const fsMod = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fsMod);
const simWasm = await import("../wasm/track/sim");
await simWasm.default({ module_or_path: readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url)) });
const drawParams = simWasm.TrackApi.draw_params();
assert(drawParams.length >= 6 && drawParams[0] > 0 && drawParams[5] > drawParams[0], `draw_params missing PAIR_COVER_M: ${Array.from(drawParams)}`);
const pairCoverLane = drawParams[5] / drawParams[0];
const misses: string[] = [];
for (const pairLane of [1, pairCoverLane]) for (const [view, v] of pairViews) {
  let worst = Infinity, worstZ = 0, missFrom = NaN, missTo = NaN;
  for (let i = 0; i <= 100; i++) {
    const z = 10 + i / 10, lanes = laneState(z), wLine = interp(z, LINE_PX), G = lanes.gap;
    const g = pairLane * G;
    const bp = bpRailsPx(wLine, 1);
    if (!v.blueprint) {
      const tw = !v.traffic && v.tram ? TRAM_WIDTH : 1;
      const lineK = v.traffic ? 1 : LINE_K * tw;
      const loneW = mix(wLine * v.wmul * lineK, lanes.share * G * tw, lanes.t);
      const growth = lineGrowth(G, loneW);
      assert(g * growth + 1e-9 >= g - loneW, `${view} lane=${pairLane} z=${z.toFixed(1)}: spread floor bound (${g * growth} < ${g - loneW})`);
    }
    const drawn: [number, number][] = [];
    const apart = lanes.t > 0;
    for (const mode of laneModes(apart, v.blueprint ? "band" : "line")) {
      const d = drawnOf({
        ...env({ kind: 1, traffic: v.traffic, z: lanes.grow, flags: 0, lane: pairLane, blueprint: v.blueprint }),
        u_lane_mode: mode, tram: v.tram, a_wmul: { x: v.wmul, y: 0, z: 0 },
        u_lanes: { x: G, y: lanes.t, z: lanes.grow, w: lanes.share * G }, u_width: { x: wLine, y: 0, z: lanes.share * G }, u_bp: { x: bp.mid, y: bp.rail },
      });
      if (d) drawn.push([mode === 2 ? -pairLane * d.lane_off : mode === 3 ? pairLane * d.lane_off : 0, d.w]);
    }
    if (v.blueprint) assert(drawn.length === (lanes.t > 0 ? 2 : 1), "planned line must draw exactly one form");
    assert(drawn.length > 0, `${view} lane=${pairLane}, zoom ${z.toFixed(1)}: no stroke drawn`);
    for (const rail of [-g / 2, g / 2]) {
      const margin = Math.max(...drawn.map(([c, w]) => w / 2 - Math.abs(rail - c)));
      if (margin < worst) [worst, worstZ] = [margin, z];
      if (margin < -0.5) [missFrom, missTo] = [Number.isNaN(missFrom) ? z : missFrom, z];
    }
  }
  console.log(`strokeWidth: pair row (lane ${pairLane}), ${view}: worst rail margin ${worst.toFixed(2)} px at zoom ${worstZ.toFixed(1)}`);
  if (worst < -0.5) misses.push(`${view} (lane ${pairLane}): misses its rail by ${(-worst).toFixed(2)} px at zoom ${worstZ.toFixed(1)} (zoom ${missFrom.toFixed(1)} to ${missTo.toFixed(1)} past the 0.5 px edge)`);
}
assert(misses.length === 0, `a pair row's stroke does not cover its two rails:\n${misses.join("\n")}`);
console.log(`strokeWidth: a pair row's stroke covers both rails of its double at lanes 1 and ${pairCoverLane} in ${pairViews.length} views, zoom 10 to 20; ok`);

// T-6592 L2 / T-6998 L1 invariant: built line double-track spread comes from strokeWidth.ts (`lineGrowth`, `lineSpreadPx`),
// using the line's eased unbanded width `partAt` in both views, scaled by (1 - bandShare) in ribbons, with no zoom jump.
let spreadCases = 0;
const spreadViews = [
  { name: "Line", traffic: 0, wmul: 1 },
  { name: "Traffic thin", traffic: 1, wmul: TRAFFIC_WIDTH * W_MIN },
  { name: "Traffic mid", traffic: 1, wmul: 1 },
  { name: "Traffic busy", traffic: 1, wmul: 2.5 },
];
for (const kind of kinds) for (const sv of spreadViews) for (const mute of [1, MUTE[0]]) for (const cap of [0, 4]) for (const lane of [1, 2.5]) {
  let last: { w: number; expected: number } | undefined;
  for (let i = 180; i <= 400; i++) {
    const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
    assert(Math.abs(lineGrowth(G, LANE_PART_PX) - z) < 1e-9, `lineGrowth(G, LANE_PART_PX) != laneState.grow at z=${zoom}`);
    const tw = !sv.traffic && kind.tram ? TRAM_WIDTH : 1;
    const ramp = lineRampPx(zoom, 1, 1), lt = share * G * tw;
    const lineK = sv.traffic ? 1 : LINE_K * tw;
    const baseW = ramp * sv.wmul * lineK * mute;
    const loneW = mix(baseW, lt * mute, t);
    const oneW = Math.min(cap || Infinity, loneW);
    const g = lane * G, growth = lineGrowth(G, loneW), spread = lineSpreadPx(g, growth, loneW);
    assert(near(glsl.lineGrowth(G, loneW), growth) && near(glsl.lineSpreadPx(g, growth, loneW, 0), spread), `GLSL spread twin differs at z=${zoom}`);
    const mk = (ln: number, bandOn = 0, zLoss = 0) => drawnOf({
      ...env({ kind: 1, traffic: sv.traffic, z, flags: 0, lane: ln, mode: 0, t, lt: share * G, G, width: ramp, tram: kind.tram, hsr: kind.hsr ? 1 : undefined }),
      a_wmul: { x: sv.wmul, y: 0, z: 0 }, u_mute: { x: mute }, u_cap: cap,
      u_band: bandOn, bandEnd: () => ({ x: 0, w: 0, z: zLoss }),
    })!;
    const what = `${kind.name} ${sv.name} mute=${mute} cap=${cap} lane=${lane} z=${zoom}`;
    const pair = mk(lane);
    assert(near(pair.pairW, spread), `${what}: shader pairW ${pair.pairW} != ${spread}`);
    const expectedW = Math.max(1, oneW + spread);
    assert(near(pair.w, expectedW), `${what}: double w ${pair.w} != ${expectedW}`);
    if (cap === 0 && lane === 1) assert(pair.w / 2 >= g / 2 - 1e-6, `${what}: rails outside stroke (${pair.w / 2} < ${g / 2})`);
    for (const bs of [0.5, 1]) {
      const rib = mk(lane, bs, 1 - BAND_SHARE);
      const ribLoneW = cap > 0 ? mix(ramp * lineK * mute, lt * mute, t) : loneW;
      const wantRib = lineSpreadPx(g, lineGrowth(G, ribLoneW), ribLoneW, bs);
      assert(near(rib.pairW, wantRib), `${what}: ribbon (${bs}) pairW ${rib.pairW} != ${wantRib}`);
    }
    if (last) assert(Math.abs(pair.w - last.w - (expectedW - last.expected)) <= 0.5, `${what}: width jump`);
    last = { w: pair.w, expected: expectedW };
    spreadCases++;
  }
}
console.log(`strokeWidth: ${spreadCases} double-track spread invariant cases; ok`);

// A planned single fills the blueprint middle. Neither the high-speed fill nor a second parted track draws a single.
const usedChanges = new Set<string>();
let widthCases = 0;
for (const kind of kinds) for (const planned of [false, true]) for (const mute of [1, MUTE[0]]) for (const sel of [false, true]) {
  for (let i = 180; i <= 400; i++) {
    const zoom = i / 20, { gap: G, t, grow: z, share } = laneState(zoom);
    const width = lineRampPx(zoom, 1, 1), bp = bpRailsPx(width, 1), apart = t > 0;
    const modes = laneModes(apart, planned ? "band" : "line");
    const draw = (lane: number, flags: number, cap: number, mode: number, blueprint = planned) => drawnOf({
      ...env({ kind: 1, traffic: 0, z, flags, lane, mode, t, G, width, bp, blueprint, tram: kind.tram, hsr: kind.hsr ? 1 : undefined }),
      u_mute: { x: mute }, sel, u_cap: cap, u_width: { x: width, y: sel ? 2 : 0, z: share * G },
    });
    const single = draw(0, 0, 0, 0, false);
    const what = `${kind.name} z=${zoom} planned=${planned} mute=${mute} sel=${sel}`;
    assert(single, `${what}: plain single culled`);
    for (const lane of [0, 0.5, 1, 2.5, 5]) for (const flags of [0, F_PAIR_XO]) for (const cap of [0, 4]) for (const mode of modes) {
      const drawn = draw(lane, flags, cap, mode);
      if (!drawn) continue;
      widthCases++;
      if (near(drawn.w, single.w)) continue;
      const changes = WIDTH_CHANGES.filter(d => d.predicate({ lane, G, loneW: single.lineWidth, cap, planned }));
      assert(changes.length, `${what} lane=${lane} flags=${flags} cap=${cap} mode=${mode}: width ${drawn.w} differs from single ${single.w}; add an entry to WIDTH_CHANGES with its reason (a visible one goes to Anita first), or draw it at the single-track width`);
      for (const change of changes) usedChanges.add(change.key);
    }
  }
}
for (const change of WIDTH_CHANGES) assert(usedChanges.has(change.key), `Unused WIDTH_CHANGES entry: ${change.key}`);
console.log(`strokeWidth: one width along a line's way in ${widthCases} drawn cases, ${usedChanges.size} named exceptions; ok`);

// T-6998 L2: CPU and GLSL lineWidthEased twins agree.
for (const baseW of [2, 8.58, 25]) for (const lt of [1, 6]) for (const muteW of [1, MUTE[0]]) for (const extra of [0, 2]) for (const t of [0, 0.5, 1]) for (const cap of [0, 4]) {
  assert(near(lineWidthEased(baseW, lt, muteW, extra, t, cap), glsl.lineWidthEased(baseW, lt, muteW, extra, t, cap)),
    `lineWidthEased CPU vs GLSL differ for (${baseW}, ${lt}, ${muteW}, ${extra}, ${t}, ${cap})`);
}

// T-6998 L2: Line vs Traffic numeric parity loop — every built and planned line width/gap/white/culling matches
// when Traffic is riders-neutral, except fields explicitly named by a matching VIEW_DIFFERENCES entry.
const allowedDiffs = (c: ViewParityCase): Set<ViewParityField> => {
  const out = new Set<ViewParityField>();
  for (const d of VIEW_DIFFERENCES) if (d.predicate(c)) for (const f of d.fields) out.add(f);
  return out;
};
const parityKinds: { name: "rail" | "tram" | "hsr"; tram?: boolean; hsr?: boolean }[] = [
  { name: "rail" }, { name: "tram", tram: true }, { name: "hsr", hsr: true },
];
const laneShapes: { name: string; l0: number; l1: number; verts: number[] }[] = [
  { name: "single", l0: 0, l1: 0, verts: [0] },
  { name: "double", l0: 1, l1: 1, verts: [0] },
  { name: "wide double", l0: 2.5, l1: 2.5, verts: [0] },
  { name: "single->double", l0: 0, l1: 1, verts: [0, 1] },
];
let parityCases = 0;
for (const kind of parityKinds) for (const ls of laneShapes) for (const ribbon of [0, 2, 3] as const) {
  for (const planned of [false, true]) {
    if (planned && (ribbon > 0 || ls.l0 !== ls.l1)) continue;
    for (const mute of [1, MUTE[0]]) for (const sel of [false, true]) for (const cap of [0, 4]) {
      if (planned && cap > 0) continue;
      for (let i = 180; i <= 400; i++) {
        const zoom = i / 20, lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes;
        const ramp = lineRampPx(zoom, 1, 1), apart = t > 0, bp = bpRailsPx(ramp, 1);
        const setupL = viewStrokeSetup("line", zoom, lanes, 1, { lineBands: true, paint: false, hasTrafficBands: false, hasTrafficPlaces: true });
        const setupT = viewStrokeSetup("traffic", zoom, lanes, 1, { lineBands: true, paint: false, hasTrafficBands: false, hasTrafficPlaces: true });
        assert(setupL.placed && setupT.placed, `z=${zoom}: both views draw lines at their stored places`);
        assert(near(setupL.bandOn, setupT.bandOn), `z=${zoom}: bandOn differs between Line (${setupL.bandOn}) and Traffic (${setupT.bandOn})`);
        const gap = bandGapPx(bandPitch(ramp));
        const neutralWmul = LINE_K * (kind.tram ? TRAM_WIDTH : 1);
        const fade = ribbonFade(t, setupT.closed);
        for (const mode of laneModes(apart || fade > 0, "line")) {
          if (cap > 0 && mode === 1) continue;
          // (a planned line at its stored place is drawn as a built one)
          const pcase: ViewParityCase = { kind: kind.name, blueprint: false, ribbon, lane: Math.max(ls.l0, ls.l1), cap, mute, sel, zoom, t, closed: setupT.closed, mode };
          const allowed = allowedDiffs(pcase);
          for (const vid of ls.verts) {
            const mk = (traffic: 0 | 1) => drawnOf({
              ...env({ kind: 1, traffic, z, flags: 0, lane: ls.l1, mode, t, lt: share * G, G, width: ramp, bp, blueprint: planned, tram: kind.tram, hsr: kind.hsr ? 1 : undefined }),
              gl_VertexID: vid,
              a_lane: { x: ls.l0 * LANE_ONE / 255, y: ls.l1 * LANE_ONE / 255 },
              a_wmul: { x: traffic ? neutralWmul : 1, y: 0, z: 0 },
              u_mute: { x: mute }, sel, u_cap: cap, u_width: { x: ramp, y: sel ? 2 : 0, z: share * G },
              u_places: true, u_place_closed: setupL.closed, u_band: setupL.bandOn, u_band_gap: gap,
              placeAt: () => ({ z: ribbon > 0 ? 1 : 0 }),
            });
            const dL = mk(0), dT = mk(1);
            const what = `parity ${kind.name} ${ls.name} v=${vid} rib=${ribbon} planned=${planned} mute=${mute} sel=${sel} cap=${cap} z=${zoom} m=${mode}`;
            if (dT) {
              // T-6998-check fixes 1 & 2: mode 0 never carries pale-band fade; mode 1 carries bandA = 1 - closed and never sets LINE_GAP.
              if (mode === 0) assert(dT.bandA === 0, `${what}: mode 0 must not carry pale-band fade`);
              if (mode === 1) assert((dT.flags & 128) === 0 && near(dT.bandA, fade), `${what}: mode 1 pale band must skip LINE_GAP and fade as bundles open`);
            }
            if ((dL === null) !== (dT === null)) {
              assert(allowed.has("drawn"), `${what}: culling differs (Line=${dL !== null}, Traffic=${dT !== null}) without VIEW_DIFFERENCES entry`);
              parityCases++;
              continue;
            }
            if (dL && dT) {
              const fields: [ViewParityField, number, number][] = [
                ["w", dL.w, dT.w], ["cw", dL.cw, dT.cw], ["lineWidth", dL.lineWidth, dT.lineWidth],
                ["pairW", dL.pairW, dT.pairW], ["pairEdge", dL.pairEdge, dT.pairEdge],
                ["innerGap", dL.innerGap, dT.innerGap], ["lane_off", dL.lane_off, dT.lane_off],
                ["wire", dL.wire, dT.wire], ["offset", dL.offset, dT.offset], ["flags", dL.flags, dT.flags],
              ];
              for (const [f, a, b] of fields) {
                if (!near(a, b)) assert(allowed.has(f), `${what}: ${f} differs (Line=${a}, Traffic=${b}) without VIEW_DIFFERENCES entry`);
              }
            }
            parityCases++;
          }
        }
      }
    }
  }
}
// Parity for viewStrokeSetup (fold, pitch, oneWayChevrons) at line scales 0.5, 1, 2.
let setupCases = 0;
for (const scale of [0.5, 1, 2]) for (let i = 180; i <= 400; i += 2) {
  const zoom = i / 20, lanes = laneState(zoom);
  const sL = viewStrokeSetup("line", zoom, lanes, scale, { lineBands: true, paint: false, hasTrafficBands: false, hasTrafficPlaces: true, lineScale: scale });
  const sT = viewStrokeSetup("traffic", zoom, lanes, scale, { lineBands: true, paint: false, hasTrafficBands: false, hasTrafficPlaces: true, lineScale: scale });
  const allowed = allowedDiffs({ kind: "rail", blueprint: false, ribbon: 0, lane: 1, cap: 0, mute: 1, sel: false, zoom, t: lanes.t, closed: sT.closed });
  assert(near(sL.bandOn, sT.bandOn), `setup scale=${scale} z=${zoom}: bandOn differs`);
  if (!near(sL.pitch, sT.pitch)) assert(allowed.has("pitch"), `setup scale=${scale} z=${zoom}: pitch differs without VIEW_DIFFERENCES`);
  if (sL.oneWayChevrons !== sT.oneWayChevrons) assert(allowed.has("oneWayChevrons"), `setup scale=${scale} z=${zoom}: oneWayChevrons differs without VIEW_DIFFERENCES`);
  setupCases++;
}
// T-6998-check fix 3: rendererDraw skips mode 1 on casing/crowded passes for built lines (both views).
assert(/look\s*===\s*"line"\s*&&\s*\(cas\s*>\s*0\s*\|\|\s*full\)\s*&&\s*mode\s*===\s*1/.test(rendererDrawSrc),
  "rendererDraw must skip mode 1 for casing and crowded passes on built lines");
console.log(`strokeWidth: ${parityCases} Line-vs-Traffic shader parity + ${setupCases} setup parity cases; ok`);

// T-6998 L2, T-7060: Source tag check — every line of STROKE_VS, STROKE_FS, rendererParts.ts, rendererDraw.ts,
// renderer.ts, pick.ts, rendererTrains.ts, and oneWayMarks.ts that reads a Traffic or overlay view flag must end with
// `// view: <key>` where <key> is in VIEW_DIFFERENCES, and every key must be used.
const FIX_HINT = "add an entry to VIEW_DIFFERENCES with its reason (a visible one goes to Anita first) and tag the line, or draw it through the shared width";
const validKeys = new Set(VIEW_DIFFERENCES.map((d) => d.key));
const usedKeys = new Set<string>();
const flagRe = /\b(trafficLine|trafficBand|u_band_traffic|tBand|trafficWidths|trafficBands|fullTraffic|u_paint|paintCode|byOverlay)\b|\b(?:opt|flags)\.paint\b/;
const tagRe = /\/\/\s*view:\s*(\w+)\s*$/;
const checkSource = (name: string, src: string, extraLine?: (line: string, inSetup: boolean) => boolean) => {
  let inSetup = false;
  const lines = src.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i], trimmed = raw.trim();
    if (trimmed.includes("): ViewStrokeSetup {")) { inSetup = true; continue; }
    else if (inSetup && trimmed === "}") inSetup = false;
    if (!trimmed || trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("/*") || trimmed.startsWith("import ") || trimmed.startsWith("uniform ")) continue;
    const code = raw.replace(/\/\/.*$/, "").replace(/"[^"]*"/g, "");
    const hit = flagRe.test(code) || (extraLine ? extraLine(code, inSetup) : false);
    if (!hit) continue;
    const m = tagRe.exec(raw);
    assert(m && validKeys.has(m[1]), `${name}:${i + 1}: untagged or unknown view branch (${m ? m[1] : "missing // view: <key>"}) — ${FIX_HINT}\n  ${trimmed}`);
    usedKeys.add(m[1]);
  }
};
const endFnAt = STROKE_VS.indexOf("StrokeEnd strokeEnd(");
assert(endFnAt > 0, "STROKE_VS missing StrokeEnd strokeEnd(");
checkSource("rendererShaders.ts#STROKE_VS", STROKE_VS.slice(endFnAt));
checkSource("rendererShaders.ts#STROKE_FS", STROKE_FS);
checkSource("rendererParts.ts", rendererPartsSrc, (code, inSetup) => inSetup && /\btraffic\b/.test(code) && !/const traffic\b/.test(code));
checkSource("rendererDraw.ts", rendererDrawSrc);
checkSource("renderer.ts", rendererSrc);
checkSource("pick.ts", pickSrc);
checkSource("rendererTrains.ts", rendererTrainsSrc);
checkSource("oneWayMarks.ts", oneWayMarksSrc);
for (const k of validKeys) {
  assert(usedKeys.has(k), `VIEW_DIFFERENCES key "${k}" is unused — remove it or tag its branch`);
}
console.log(`strokeWidth: source tag check ok (${usedKeys.size}/${validKeys.size} VIEW_DIFFERENCES keys used)`);

// T-7027 invariant: tapered segments extrapolate per-end values over their round-cap overhangs so every segment
// hits its own exact width, gap, wire offset, wire half-width and shift at ua = 0 and ua = len, neighbours agree
// at every shared joint with zero step, and tiny/steep segments never produce negative quad width.
const cornerBody = /vec2 strokeCorner\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
assert(cornerBody, "STROKE_VS missing strokeCorner");
const vec2 = (x: number, y: number) => ({ x, y });
type Vec = ReturnType<typeof vec2>;
const lengthOf = (v: Vec) => Math.hypot(v.x, v.y);
const corner = new Function("env", "delta", "along", "side", "q0", "q1", `with (env) {
  let u, fraction, v_cap;
  const point = (() => { ${cornerBody.replace(/^\s*(float|vec2)\s+/gm, "let ")} })();
  return { ...point, u, ua: v_cap[0], we: 2 * v_cap[3] };
}`).bind(null, {
  ...glsl, vec2, vec4: Array.of, length: lengthOf,
  normalize: (v: Vec) => vec2(v.x / lengthOf(v), v.y / lengthOf(v)),
}) as (delta: Vec, along: number, side: number, q0: number, q1: number) => Vec & { u: number; ua: number; we: number };
for (const slope of [0, 0.5, 2, 5]) for (const along of [0, 1]) for (const side of [-1, 1]) {
  const delta = vec2(10, 10 * slope);
  const { x, y } = corner(delta, along, side, 6, 6);
  const across = (delta.x * y - delta.y * x) / lengthOf(delta);
  const overhang = (delta.x * x + delta.y * y) / lengthOf(delta);
  assert(near(across, side * 3) && near(overhang, along ? 3 : -3),
    `stroke corner at slope ${slope}, end ${along}, side ${side}: across ${across}, overhang ${overhang}`);
}
let taperCases = 0;
for (const kind of kinds) for (const zoom of [14, 15, 16, 17, 18]) {
  const lanes = laneState(zoom), { gap: G, t, grow: z, share } = lanes, ramp = lineRampPx(zoom, 1, 1);
  const seg = (l0: number, l1: number, b0 = 0, b1 = 0) => {
    const base = {
      ...env({ kind: 1, traffic: 0, z, flags: 0, lane: l1, mode: 0, t, lt: share * G, G, width: ramp, tram: kind.tram, hsr: kind.hsr ? 1 : undefined }),
      a_lane: { x: l0 * LANE_ONE / 255, y: l1 * LANE_ONE / 255 },
      u_band: b0 > 0 || b1 > 0 ? 1 : 0,
      bandEnd: (a: number) => ({ x: 0, y: 0, z: a === 0 ? b0 : b1, w: 0 }),
      a_start: 0, a_end: 1,
    };
    const d0 = drawnOf({ ...base, gl_VertexID: 0, u_override: 0 })!;
    const d1 = drawnOf({ ...base, gl_VertexID: 1, u_override: 1 })!;
    return { base, d0, d1 };
  };
  // Two adjacent island-approach segments sharing joint lane = 1.6 (and a ribbon taper 0 -> 0.1 -> 0.2).
  const pairs: [number, number, number, number, number, number][] = [
    [1.0, 1.6, 2.3, 0, 0, 0],
    [1.0, 1.0, 1.0, 0, 0.1, 0.2],
  ];
  for (const [lA, lB, lC, bA, bB, bC] of pairs) {
    const s1 = seg(lA, lB, bA, bB), s2 = seg(lB, lC, bB, bC);
    const len = 2 * G; // 8 m segment at this zoom
    const evalAt = (s: ReturnType<typeof seg>, targetUa: number) => {
      const v0 = corner(vec2(len, 0), 0, 1, s.d0.w, s.d1.w);
      const v1 = corner(vec2(len, 0), 1, 1, s.d0.w, s.d1.w);
      assert(v0.we > 0 && v1.we > 0, `negative quad width at z=${zoom}`);
      const lam = (targetUa - v0.ua) / (v1.ua - v0.ua);
      const uAt = mix(v0.u, v1.u, lam);
      const atV0 = drawnOf({ ...s.base, gl_VertexID: 0, u_override: v0.u })!;
      const atV1 = drawnOf({ ...s.base, gl_VertexID: 1, u_override: v1.u })!;
      return {
        w: mix(v0.we, v1.we, lam),
        aa: 0.5 * mix(mix(s.d0.cw, s.d1.cw, v0.u), mix(s.d0.cw, s.d1.cw, v1.u), lam),
        innerGap: mix(mix(s.d0.innerGap, s.d1.innerGap, v0.u), mix(s.d0.innerGap, s.d1.innerGap, v1.u), lam),
        wire: mix(atV0.wire, atV1.wire, lam),
        offset: mix(atV0.offset, atV1.offset, lam),
        shift: mix(mix(s.d0.shift, s.d1.shift, v0.u), mix(s.d0.shift, s.d1.shift, v1.u), lam),
        uAt,
      };
    };
    if (len >= Math.max(1, Math.abs(s1.d1.w - s1.d0.w)) && len >= Math.max(1, Math.abs(s2.d1.w - s2.d0.w))) {
      const s1Start = evalAt(s1, 0), s1End = evalAt(s1, len), s2Start = evalAt(s2, 0);
      assert(near(s1Start.w, s1.d0.w) && near(s1Start.aa, 0.5 * s1.d0.cw) && near(s1Start.innerGap, s1.d0.innerGap) && near(s1Start.wire, s1.d0.wire) && near(s1Start.offset, s1.d0.offset),
        `T-7027 ${kind.name} z=${zoom}: start ua=0 not exact`);
      assert(near(s1End.w, s2Start.w) && near(s1End.aa, s2Start.aa) && near(s1End.innerGap, s2Start.innerGap) && near(s1End.wire, s2Start.wire) && near(s1End.offset, s2Start.offset) && near(s1End.shift, s2Start.shift),
        `T-7027 ${kind.name} z=${zoom}: joint step between adjacent segments`);
      taperCases++;
    }
  }
}
assert(taperCases > 0 && STROKE_VS.includes("\nout float v_aa;") && STROKE_VS.includes("\nout vec4 v_inner;"),
  "T-7027 taperCases must run and v_aa/v_inner must be interpolated");
// Tiny and steep segments never go negative (no bowtie).
for (const len of [0, 0.01, 0.5, 2, 10]) for (const [q0, q1] of [[1, 20], [20, 1], [5, 15], [12, 12]]) {
  const v0 = corner(vec2(len, 0), 0, 1, q0, q1);
  const v1 = corner(vec2(len, 0), 1, 1, q0, q1);
  assert(v0.we > 0 && v1.we > 0, `T-7027 bowtie on len=${len} q=${q0}->${q1}: we=${v0.we}, ${v1.we}`);
}
console.log(`strokeWidth: ${taperCases} T-7027 tapered-segment exactness & joint-continuity cases; ok`);

// T-7025: two one-track strokes at +-g/2 shifted by lineShiftPx cover the pair stroke's outline at every zoom,
// without changing the pair's width (lineSpreadPx unchanged); LINE_SHIFT_GLSL matches CPU; forward and reversed
// StrokeBuilder rows at +2 m both shift toward the piece's middle via a_rail_off without touching ribbon metres.
{
  const shiftBody = /float lineShiftPx\([^{]+\{([\s\S]*?)\n\}/.exec(STROKE_VS)?.[1];
  assert(shiftBody, "STROKE_VS missing LINE_SHIFT_GLSL");
  const gpuShift = new Function("bandOn", "slotPx", "midPx", "lineW", "pairEdgePx", "capScale", "doubleMidPx", "growth", "loneW", "count", "ribbonMember", "abs", "sign", "lineSpreadPx", shiftBody.replace("float weight", "let weight")) as (
    bandOn: number, slotPx: number, midPx: number, lineW: number, pairEdgePx: number, capScale: number, doubleMidPx: number, growth: number, loneW: number, count: number, member: typeof ribbonMember,
    abs: typeof Math.abs, sign: typeof Math.sign, spread: typeof lineSpreadPx,
  ) => number;
  let t7025Cases = 0;
  for (let zi = 180; zi <= 400; zi++) {
    const zoom = zi / 20, lanes = laneState(zoom), { gap: G, t, share } = lanes;
    const width = lineRampPx(zoom, 1, 1), lt = share * G;
    for (const k of kinds) {
      for (const state of ["plain", "muted", "selected"] as const) {
        const muteW = state === "muted" ? 0.45 : 1, extra = state === "selected" ? 2 : 0;
        const lineK = LINE_K * (k.tram ? TRAM_WIDTH : 1);
        const loneW = Math.max(1, (width * lineK * muteW + extra) * (1 - t) + lt * (k.tram ? TRAM_WIDTH : 1) * t);
        const growth = lineGrowth(G, loneW);
        for (const lane of [1, 2.5, 3]) {
          const g = lane * G;
          for (const ribbon of [false, true]) {
            const bandOn = ribbon ? 1 : 0, bandShare = ribbon ? 1 : 0;
            const pairSpread = lineSpreadPx(g, growth, loneW, bandShare);
            const pairHalf = 0.5 * (loneW + pairSpread);
            for (const side of [-1, 1]) {
              const truePos = side * 0.5 * g;
              const doubleMidPx = -truePos;
              const ribMidPx = ribbon ? -truePos : 0;
              const sCpu = lineShiftPx(bandOn, 0, ribMidPx, width, 0, 1, doubleMidPx, growth, loneW, ribbon ? 2 : 0);
              const sGpu = gpuShift(bandOn, 0, ribMidPx, width, 0, 1, doubleMidPx, growth, loneW, ribbon ? 2 : 0, ribbonMember, Math.abs, Math.sign, lineSpreadPx);
              assert(near(sCpu, sGpu), `T-7025 GLSL ${sGpu} != CPU ${sCpu} at z=${zoom} ${k.name} ${state} lane=${lane} ribbon=${ribbon}`);
              const centre = truePos + sCpu;
              const outer = Math.abs(centre) + 0.5 * loneW;
              assert(Math.abs(outer - pairHalf) < 1e-6, `T-7025 outline mismatch at z=${zoom} ${k.name} ${state} lane=${lane} ribbon=${ribbon}: outer=${outer} pairHalf=${pairHalf}`);
              if (!ribbon) {
                assert(Math.abs(centre - truePos) <= 0.5 * loneW + 1e-6, `T-7025 row misses its own rail at z=${zoom} ${k.name} ${state} lane=${lane}: shift=${sCpu} halfW=${0.5 * loneW}`);
              }
              t7025Cases++;
            }
          }
        }
      }
    }
  }
  // Sign test: a one-track row at +2 m (y = -2 in local y-down, mid = -2 m left of a->b) added forward and reversed
  // shifts toward the piece's middle (y = 0, i.e. +y in local y-down) via a_rail_off, leaving ribbon metres 0.
  const pts = Float64Array.from([0, -2, 0, 100, -2, 0]);
  const across = Float32Array.from([-Math.PI / 2, -Math.PI / 2]); // unit (0, -1) = north = left of east (+x)
  const mid = Float32Array.from([-2, -2]); // -off_at = -2 m toward middle (south = +y)
  for (const rev of [false, true]) {
    const sb = new StrokeBuilder(true, 0, false, true);
    sb.add(pts, 1, 1, 0, rev, 0, 0, 0, undefined, undefined, undefined, undefined, undefined, across, mid);
    const s = sb.build();
    const axis = acrossAt(s.band, 0, 0, s.seg);
    const b = bandAt(s.band!, 0, 0);
    assert(b.metres === 0, `T-7025 sign rev=${rev}: ribbon metres must stay 0, got ${b.metres}`);
    const ro = readRailOff(s.band!, 0, 0);
    const shift = lineShiftPx(0, 0, 0, 10, 0, 1, ro * 1, 0, 10, 0);
    // axis * shift must point in +y (toward y = 0 from y = -2).
    assert(axis.y * shift > 1.9, `T-7025 sign rev=${rev}: shift vector (${axis.x * shift}, ${axis.y * shift}) should move toward middle (+y)`);
  }
  console.log(`strokeWidth: ${t7025Cases} T-7025 outline & sign cases; ok`);
}
