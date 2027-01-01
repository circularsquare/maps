// T-6066, T-6112, T-6592: how wide track (built, blueprint, the ghost) and the lines on it are drawn, double-track's
// line spacing term (`lineGrowth`, `lineSpreadPx`), and high-speed lines' white centre share (T-6967), the one owner
// of the rule (docs/track-rules.md R38): a stroke's width is decided by its kind (bare track or line, its look, the
// view) and the zoom, never by how many tracks its piece has. STROKE_VS takes the scales and spread from here; every
// CPU reader of a drawn width calls the helpers. WIDTH_CHANGES lists where a lone line can change width along its way.

import { interp } from "./gl";

/** T-1821: the Line view's line width as a multiple of the width the Traffic view's scale is set
 * against (Anita, 2026-10-29: "raise normal line thickness by like 30% relative to traffic mode") */
export const LINE_VIEW_WIDTH = 1.3;
export const LINE_SCALE_MIN = 0.5, LINE_SCALE_MAX = 2;
/** A line's width on screen by zoom, CSS px, before its kind's scale. The casing and a selected line's extra width
 * follow the same steps. */
export const LINE_PX: [number, number][] = ([[9, 0.85], [12, 3.9], [15, 6.6]] as [number, number][]).map(([z, px]) => [z, px * LINE_VIEW_WIDTH]);
/** Bare track's width on screen by zoom in the Line and Traffic views, CSS px, before its kind's scale. */
export const TRACK_PX: [number, number][] = [[9, 0.4], [12, 1.8], [15, 3]];
export const CASING_PX: [number, number][] = [[9, 0.6], [12, 2], [15, 2.4]];
export const casingPx = (zoom: number, dpr: number, lineScale: number) => interp(zoom, CASING_PX) * dpr * lineScale;

/** Each built track as a share of its ramp (Anita 12-02: "the thinner variant"), and each Line view line as a share of
 * its (12-07: "as thick as live", live's double-track width) */
export const TRACK_K = 0.71, LINE_K = 1.24;
/** High-speed lines' middle third as a share of a plain double's drawn stroke width (one track pitch; T-7028 keeps
 * one width along widened islands): white far out, pale with a thin centre line close in on built two-track strokes
 * outside boxes, and white on one track until a double's tracks part (Anita 12-18, T-6967, T-7003, T-7004). */
export const HSR_WHITE_SHARE = 1 / 3;
/** Finish the middle's colour change early so the white disappears before the tracks thin much. */
export const HSR_SOLID_BY = 0.25;
/** One track loses its white half a zoom level further out than a double, or a double splitting into two singles looks
 * like two doubles. From and to, as shares of `laneState`'s growth (4 m on screen from 4 to 7 px; it parts over the next 3). */
export const HSR_ONE_SOLID = [7, 7 + 3 * HSR_SOLID_BY].map((px) => (px * Math.SQRT1_2 - 4) / 3) as [number, number];
/** Tram cables (T-2927, T-7001): each wire's offset from centre and width as shares of the stroke width. */
export const WIRE_OFF = 0.17, WIRE_SHARE = 0.11;
export const BEAM_K = 0.6, PILLAR_TINT = 0.35;
export const PILLAR_FADE_WIDTHS = [2.5, 5] as const;
export const BUSWAY_FADE_PX = [3, 6] as const;
export const BARE_PILLAR_TINT = 0.75, PILLAR_RIM_TINT = 0.6;
/** Tram lines' width in Line view (and the diagram) as a share of a train line's width at every zoom (Anita 12-18, T-7024). */
export const TRAM_WIDTH = 0.75;
/** A cable car line's, as `TRAM_WIDTH`, and the cable itself as a share of its track's width. */
export const CABLE_WIDTH = 0.5, CABLE_K = 0.3;

/** The ramp a built track's stroke is scaled from, device px: Level/Speed/Profit (`overlay`) draw track on the line's */
export const trackRampPx = (zoom: number, dpr: number, k: number, overlay: boolean) => interp(zoom, overlay ? LINE_PX : TRACK_PX) * dpr * k;
/** The ramp a line's stroke is scaled from, device px */
export const lineRampPx = (zoom: number, dpr: number, k: number) => interp(zoom, LINE_PX) * dpr * k;
/** One built rail track's width, device px, on any piece: single, each track of a double, bundle or crossover */
export const trackPx = (zoom: number, dpr: number, k: number, overlay: boolean) => TRACK_K * trackRampPx(zoom, dpr, k, overlay);
/** A Line view line's width alone on its track, device px, on any piece */
export const linePx = (zoom: number, dpr: number, k: number) => LINE_K * lineRampPx(zoom, dpr, k);
/** A built line's single-track width: W muted, selection extra faded by parting `t`, eased to track size `lt`, capped in boxes. */
export function lineWidthEased(baseW: number, lt: number, muteW: number, extra: number, t: number, cap = 0) {
  const w = baseW * muteW + extra + (lt * muteW - (baseW * muteW + extra)) * t;
  return cap > 0 ? Math.min(w, cap) : w;
}
export const LINE_WIDTH_GLSL = `float lineWidthEased(float baseW, float lt, float muteW, float extra, float t, float cap) {
  float w = mix(baseW * muteW + extra, lt * muteW, t);
  return cap > 0.0 ? min(w, cap) : w;
}`;
/** A Traffic line's solid width: its riders' (`riders`) in a closed bundle, Line view's (`kind`) on its own track, by the
 * share its place moves by (`placesClosed`), so neighbours only draw apart as bundles open. */
export const trafficWidth = (kind: number, riders: number, closed: number) => kind + (riders - kind) * closed;
export const TRAFFIC_WIDTH_GLSL = "float trafficWidth(float kind, float riders, float closed) { return mix(kind, riders, closed); }";
/** The most a line's stroke may be through a station's box, from the box's own limit `boxCap` (0: none), where the
 * view's lines keep to it (`ViewStrokeSetup.boxLimit`). */
export const lineCapPx = (boxCap: number, boxLimit: boolean) => (boxLimit ? boxCap : 0);
/** One Line-view track in device pixels. The centre spacing sets the lane width once the ramp ends. */
export function lineWidthPx(zoom: number, dpr: number, k: number, lanes: { gap: number; share: number; t: number }, tramWidth = 1) {
  return lineWidthEased(linePx(zoom, dpr, k) * tramWidth, lanes.share * lanes.gap * dpr * tramWidth, 1, 0, lanes.t, 0);
}

/** The black middle of a line on rubber-tired track, and the white dots of one on monorail track, as shares of the
 * line's width (Anita 12-30, the middle 12-31). */
export const RUBBER_LINE = 1 / 12, DOT_SHARE = 1 / 3;
/** the least a monorail line's dots are apart, in line widths */
export const DOT_APART = 5;
/** Metres of ground between a monorail line's dots, and how strong every other dot is (0-1), at a line width of `linePx`
 * and `pxPerM` px a metre: the pillars' 30 m, doubled until the dots are at least DOT_APART line widths apart. Every other dot is
 * gone just as the spacing doubles, so none jumps, and full from 5.8 widths, so few zooms show it pale. One value for the whole map, or a stretch drawn at another width
 * would change its spacing partway along a line. */
export function dotSpacing(linePx: number, pxPerM: number) {
  const widths = 30 * pxPerM / linePx, doubled = 2 ** Math.max(0, Math.ceil(Math.log2(DOT_APART / widths)));
  const f = Math.max(0, Math.min(1, (widths * doubled - DOT_APART) / 0.8));
  return { m: 30 * doubled, odd: f * f * (3 - 2 * f) };
}

/** Case passed to `VIEW_DIFFERENCES` predicates in the Line-vs-Traffic parity loop (`strokeWidth.test.ts`). */
export interface ViewParityCase {
  kind: "rail" | "tram" | "hsr";
  blueprint: boolean;
  ribbon: 0 | 2 | 3;
  lane: number;
  cap: number;
  mute: number;
  sel: boolean;
  zoom: number;
  t: number;
  /** `ViewStrokeSetup.closed` */
  closed: number;
  /** Lane mode for shader checks; omitted for `viewStrokeSetup` checks. */
  mode?: number;
}
export type ViewParityField =
  | "w" | "cw" | "lineWidth" | "pairW" | "innerGap" | "lane_off"
  | "wire" | "offset" | "flags" | "drawn"
  | "oneWayChevrons";
export interface ViewDifference {
  readonly key: string;
  readonly reason: string;
  readonly predicate: (c: ViewParityCase) => boolean;
  readonly fields: readonly ViewParityField[];
}
/** Every intentional difference between map views in stroke drawing and renderer setup (T-6998, T-7060). Enforced by
 * both the Line-vs-Traffic numeric parity loop and the source tag check in `strokeWidth.test.ts`. */
export const VIEW_DIFFERENCES: readonly ViewDifference[] = [
  {
    key: "ridersWidth",
    reason: "Traffic view draws each line at its riders' width (T-3580, T-5464), and at Line view's once it is on its own track (`trafficWidth`).",
    predicate: (c) => !c.blueprint && c.ribbon > 0 && c.cap > 0,
    fields: ["w", "cw", "lineWidth", "pairW", "innerGap", "wire", "offset"],
  },
  {
    key: "ridersRibbon",
    reason: "Traffic lines side by side take the places laid out for their riders' widths, with no band narrowing (bandOut = 0) (T-1799 stage 2).",
    predicate: (c) => c.ribbon > 0 && c.cap === 0,
    fields: ["w", "cw", "lineWidth", "innerGap", "wire", "offset"],
  },
  {
    key: "crowdedMarks",
    reason: "Crowded red edges on shared Traffic ribbons draw in the colour pass (T-819, T-2184, T-2347).",
    predicate: () => false,
    fields: [],
  },
  {
    key: "oneWayChevrons",
    reason: "One-way loop chevrons draw on Line-view strokes only (T-2991).",
    predicate: () => true,
    fields: ["oneWayChevrons"],
  },
  {
    key: "paleBand",
    reason: "Traffic view keeps the pale riders band behind a line in lane mode 1 as bundles open (Anita 10-19, settled a-2026-12-17-72).",
    predicate: (c) => !c.blueprint && c.mode === 1 && c.closed < 1 && c.cap === 0,
    fields: ["drawn", "w", "cw", "innerGap", "wire", "flags"],
  },
  {
    key: "trackOverlay",
    reason: "Track overlays (Level, Speed, Profit, Direction, Reach) colour bare track at line width without line strokes, bands, or one-way chevrons, keeping the full inter-track stripe.",
    predicate: () => false,
    fields: [],
  },
];
export interface WidthCase {
  lane: number;
  G: number;
  loneW: number;
  cap: number;
  planned: boolean;
  /** `ViewStrokeSetup.closed` */
  closed: number;
}
export const WIDTH_CHANGES: readonly {
  readonly key: string;
  readonly reason: string;
  readonly predicate: (c: WidthCase) => boolean;
}[] = [
  {
    key: "parting",
    reason: "A double grows into two separate tracks close up (T-6998).",
    predicate: ({ lane, G, loneW, closed }) => lane > 0 && lineSpreadPx(lane * G, 1 - closed, loneW) > 0,
  },
  {
    key: "stationBox",
    reason: "The station box limits the width of a line through it that has no stored place (`lineCapPx`, T-236).",
    predicate: ({ cap }) => cap > 0,
  },
  {
    key: "planned",
    reason: "A planned line follows the blueprint width on single and double track (T-331).",
    predicate: ({ planned }) => planned,
  },
];

/** A piece of `n` tracks `track` wide drawn as one stroke: what its tracks cover at their true spacing `G` (same units) */
export const pieceOuterPx = (track: number, G: number, n: number) => track + (n - 1) * G;
/** Tracks farther apart at islands still start spreading at the same zoom as an ordinary double,
 * and spread never draws a double narrower than its own rails (`g - W`). */
export const lineSpreadPx = (g: number, growth: number, W: number) => Math.max(g * growth, g - W);
/** `lineGrowth`: double-track spread growth (0-1) as 4 m on screen (`G`) runs from 4/7 of `partAt` to all of it. */
export const LINE_SPREAD_GLSL = `float lineGrowth(float G, float partAt) {
  return partAt <= 0.0 ? 1.0 : clamp((7.0 * G / partAt - 4.0) / 3.0, 0.0, 1.0);
}
float lineSpreadPx(float g, float growth, float W) {
  return max(g * growth, g - W);
}`;

/** Blueprint track (T-322): a dark blue rail this share of a line's width (at least a pixel) along each edge of a light
 * blue middle; the whole, rails included, is BP_NARROW of a line's width and its rails (T-331), the rails at least a pixel */
export const BP_RAIL_SHARE = 0.16, BP_NARROW = 0.75;
/** Blueprint's middle at full width and each of its rails, device px, from a line's width `wLine` (device px): the
 * stroke shader's `u_bp` */
export const bpRailsPx = (wLine: number, dpr: number) => {
  const rail = Math.max(1, BP_NARROW * Math.max(1, BP_RAIL_SHARE * wLine / dpr)) * dpr;
  return { mid: Math.max(0, BP_NARROW * (wLine + 2 * Math.max(1, BP_RAIL_SHARE * wLine / dpr) * dpr) - 2 * rail), rail };
};
/** One blueprint rail track's width, device px, rails included, on any piece: its middle TRACK_K of full width far out,
 * all of it once double track's stroke has grown (`grow`, laneState) */
export const bpTrackPx = (wLine: number, dpr: number, grow: number) => {
  const { mid, rail } = bpRailsPx(wLine, dpr);
  return mid * (TRACK_K + (1 - TRACK_K) * grow) + 2 * rail;
};

/** Outer edge of one rail in CSS px. The blueprint casing pass draws the rails themselves. */
export function railHalfPx(zoom: number, dpr: number, lineScale: number, lanes: { gap: number; share: number; grow: number; t: number }, blueprint: boolean, overlay: boolean) {
  const line = lineRampPx(zoom, dpr, lineScale);
  const ramp = blueprint ? line : trackRampPx(zoom, dpr, lineScale, overlay);
  const core = blueprint ? bpTrackPx(line, dpr, lanes.grow) : TRACK_K * ramp;
  const apart = lanes.share * lanes.gap * dpr * ramp / line;
  const casing = blueprint ? 0 : casingPx(zoom, dpr, lineScale);
  return (lineWidthEased(core, apart, 1, 0, lanes.t) + casing) / (2 * dpr);
}

/** Casing half-width share and inner-gap fade window for a pair's crossover, in shares of u_width.x. */
export const PAIR_XO_CAS = 0.14;
export const PAIR_XO_FADE = [0.06, 0.36] as const;

export const railHitPx = (minPx: number, halfPx: number) => Math.max(minPx, halfPx);
