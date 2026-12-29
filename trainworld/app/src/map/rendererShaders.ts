import { PLACE_GLSL } from "./linePlace";
// The network renderer's shaders (map/renderer.ts): the strokes, stations and bridges, the selection's
// outline, trains and the position probe, with the constants they and the renderer share.

import { CAR_M, CRUSH_PER_CAR, RATED_PER_CAR, SEATS_PER_CAR } from "../game/boarding";
import { FADED_ALPHA, LANE_ONE, BUSWAY_LOOK, CABIN_BELOW, F_CABLE, F_HSR, F_LOOK, F_MONORAIL, F_RUBBER, F_MAGLEV, F_TRAM, F_PAIR_XO, LOOK_SHIFT, PAIR_LOOK_GLSL, RAIL_GLSL, F_WAY_BACK } from "./networkTypes";
import { PROFIT_STOPS, rgb, SPEED_STOPS } from "../game/palette";
import { PSI_PER_UNIT } from "./geo";
import { ACROSS_GLSL, BAND_RECORD_GLSL, BAND_SHARE, BAND_WIDTH_GLSL } from "./bandConstants";
import { PROJECT_GLSL } from "./gl";
import { F_HOLE } from "./strokeSlots";
import { LEVEL_SHOWN_GLSL, strokeModeGlsl } from "./visibility";
import { LEVEL_OF_GLSL } from "./levelCode";
import { LEVEL_MAX } from "../game/types";
import { TRAIN_EVAL_GLSL } from "./trainEval";
import { TRAIN_ROW_GLSL } from "./terminalBays";
import { ANNEX_GLSL, BOX_HW_GLSL, CENTRE_AT_GLSL, CORNER_GLSL, DOT_GLSL, ST_OPEN_NEG, ST_OPEN_POS, ONE_BULGE_K, ONE_BULGE_SHARE, PLATFORM_POINTS, SEL_GLOW_PX, SEL_OUTLINE_PX, SHAPE_GLSL, ST_BUILDING, ST_FLIP, ST_BUFFER, ST_ONE, ST_ONE_NEG, ST_ROOM, ST_TERMINAL, TERMINAL_CAP, TERMINAL_EAR } from "./stationGeometry";
import { PROFILES_PER_RUN } from "./profiles";
import { BARE_PILLAR_TINT, BEAM_K, BUSWAY_FADE_PX, CABLE_K, CABLE_WIDTH, PAIR_XO_CAS, PAIR_XO_FADE, PILLAR_FADE_WIDTHS, PILLAR_RIM_TINT, PILLAR_TINT, HSR_SOLID_BY, HSR_WHITE_SHARE, LINE_K, LINE_SPREAD_GLSL, LINE_WIDTH_GLSL, TRACK_K, TRAFFIC_WIDTH_GLSL, TRAM_WIDTH, WIRE_OFF, WIRE_SHARE } from "./strokeWidth";
import { DIRECTION_GLSL } from "./directionColour";
import { REACH_PLACE_GLSL, REACH_RAMP } from "./reachColour";

export const TEX_W = 2048;
export const LINES_W = 1024;
/** T-5748: how much nearer the rest of a piece picked in part a point may be than its picked track and still be drawn
 * picked (local units): float error, where a stroke for one track lies as near another (tracks closed to one place) */
const PICK_TIE_M = 0.25;
/** Double track's tracks are each this share of the 4 m between their centres (T-658). */
export const LANE_SHARE = 0.6;
/** How much darker a line at capacity is drawn in the traffic view, towards black (T-1125). */
const FULL_DARKEN = "0.14";
/** RGBA texels per selected shape in the outline's texture (SEL_FS): its frame, size and dot, then
 * its centre line (T-254). */
export const SEL_STRIDE = 3 + Math.ceil(PLATFORM_POINTS / 2);
// A platform's centre line (T-254) in the outline's shader: PLATFORM_POINTS points packed two to a
// texel; generated so the point count is set in one place. The station program's fragment shader
// reads it from u_stline itself: as varyings it took 7 of the 8 vectors Firefox allows with
// fingerprinting resistance on (T-3192; checks/shader-varyings.mjs).
const QV = Math.ceil(PLATFORM_POINTS / 2);
// filled element by element: PowerVR's compiler (Pixel 10) rejects an array constructor in a
// fragment shader, "no default precision defined for variable 'vec2[13]'" (T-952)
const qFill = (at: (j: number) => string) => `vec2 q[${PLATFORM_POINTS}]; ${Array.from({ length: PLATFORM_POINTS }, (_, j) => `q[${j}] = ${at(j)};`).join(" ")}`;
const CENTRE_VARS = (dir: "in" | "out") => `flat ${dir} vec4 v_at;\nflat ${dir} highp int v_inst;`;
/** Point i of a station's centre line in the frame at its platform's middle, px: the same arithmetic in
 * the station program's two shaders, so they agree (needs u_stline, u_viewport and PROJECT_GLSL). */
const CENTRE_GLSL = `vec2 centrePoint(int inst, int i, vec2 node, vec2 mid, vec2 along, vec2 across) {
  int t = inst * ${PLATFORM_POINTS} + i;
  vec2 P = texelFetch(u_stline, ivec2(t % ${TEX_W}, t / ${TEX_W}), 0).xy;
  vec4 h = project(node + P);
  vec2 s = h.xy / h.w * (u_viewport * 0.5) - mid;
  return vec2(dot(s, along), dot(s, across));
}`;
/** At most this many selected shapes (stations and bridges) share one outline and glow (T-217). */
export const SEL_MAX = Math.floor(2048 / SEL_STRIDE); // texels in a row: 2048, the narrowest texture WebGL2 guarantees
/** A selected train's ring (T-242): the train's own shape grown by this, CSS px, with a white band
 * between, so the train reads at zoom 11-13 where it is a few px. */
const SEL_RING_GAP_PX = 6;
/** Hovered (T-730): a line's or bare track's colour mixed this far toward white; a station's rim
 * likewise, `HOT_STATIONS` of a complex at most. */
const HOT_LINE_MIX = "0.3";
/** A ramp's colour of `v` as GLSL, into `out`: `stops` blended in order, so the shader cannot drift from the tags' colours. */
const rampBlend = (s: [number, string][], v: string, out = "v_color") => {
  const v3 = (hex: string) => `vec3(${rgb(hex).map((c) => (c / 255).toFixed(4)).join(", ")})`;
  return [`${out} = ${v3(s[0][1])};`, ...s.slice(1).map(([at, hex], i) =>
    `${out} = mix(${out}, ${v3(hex)}, clamp((${v} - ${s[i][0].toFixed(4)}) / ${(at - s[i][0]).toFixed(4)}, 0.0, 1.0));`)].join("\n    ");
};
/** Level colour blended between adjacent whole levels (no uniform decl; sits after `u_level_colours`). */
export const LEVEL_RGB_GLSL = `vec3 levelRgb(float lv) {
  float lh = clamp(${LEVEL_MAX.toFixed(1)} - lv, 0.0, ${(2 * LEVEL_MAX).toFixed(1)});
  int lo = int(floor(lh));
  return mix(u_level_colours[lo], u_level_colours[min(lo + 1, ${2 * LEVEL_MAX})], lh - float(lo));
}`;
const SPEED_RGB_GLSL = `vec3 speedRgb(float v) {
  vec3 c;
  ${rampBlend(SPEED_STOPS, "v", "c")}
  return c;
}`;
/** T-2420: the Profit view's colour, by the edge's stretch's fares over costs (`u_profit`, `u_profit_n` edge ids, and
 * `u_track` where there is no figure), for every shader drawing track. T-6169: an edge holding more than one stretch (a
 * station inside it, `stretchMoney`'s `ratio`) holds minus where its parts follow: how many, where each later one starts
 * (local units along the drawn piece from its end a, renderer `setProfit`), then each one's figure. */
const PROFIT_GLSL = `float profitTexel(int k) { return texelFetch(u_profit, ivec2(k % ${TEX_W}, k / ${TEX_W}), 0).x; }
// edge \`ei\`'s figure \`along\` local units from its end a (a stroke with no edge yet, all ones read as -1, has none)
float profitAt(int ei, float along) {
  float pv = ei >= 0 && ei < u_profit_n ? profitTexel(ei) : 1e30;
  if (pv >= 0.0) return pv;
  int at = int(-pv + 0.5), n = int(profitTexel(at) + 0.5), j = 0;
  for (int i = 1; i < n; i++) if (along >= profitTexel(at + i)) j = i;
  return profitTexel(at + n + j);
}
bool profitParted(int ei) { return ei >= 0 && ei < u_profit_n && profitTexel(ei) < 0.0; }
bool noProfit(float pv) { return pv > 1e29; }
vec3 profitRgb(float pv) {
  if (noProfit(pv)) return u_track;
  vec3 c;
  ${rampBlend(PROFIT_STOPS, "pv", "c")}
  return c;
}`;
export const BP_FADE_GLSL = `vec3 bpFadeRgb(vec3 c, bool swOff) { return swOff ? mix(c, u_bp_off_fade, 0.8) : mix(c, vec3(1.0), 0.45); }`;
export const TRACK_PAINT_GLSL = `${LEVEL_RGB_GLSL}\n${SPEED_RGB_GLSL}\n${DIRECTION_GLSL}\n${PROFIT_GLSL}\n${BP_FADE_GLSL}`;
// Track strokes resume inside the boxes after platforms draw, so both passes need distinct units.
export const STROKE_STATION_UNITS = {
  colours: 2,
  places: 4,
  platformOffsets: 9,
  stationLine: 11,
  profit: 12,
  selectedEdges: 13,
  aheadLines: 14,
  aheadEdges: 15,
} as const;
export const TRACK_PAINT_UNIFORMS = ["u_paint", "u_reach", "u_level_colours", "u_heading", "u_casing_rgb", "u_profit", "u_profit_n", "u_track", "u_bp_off_rail", "u_bp_off_fade", "u_level_hide"] as const;
export interface TrackPaint {
  mode: 0 | 1 | 2 | 3 | 4 | 5;
  reachOffsets: number[];
  levelColours: Float32Array;
  headingColours: Float32Array;
  casingRgb: Float32List;
  profitTex: WebGLTexture | null;
  profitN: number;
  trackRgb: Float32List;
  bpOffRail: Float32List;
  bpOffFade: Float32List;
  levelHide: number;
}
export function setTrackPaint(gl: WebGL2RenderingContext, u: Record<string, WebGLUniformLocation | null>, p: TrackPaint) {
  gl.uniform1i(u.u_paint, p.mode === 3 && !p.profitTex ? 0 : p.mode);
  if (p.mode === 5) gl.uniform4fv(u.u_reach, p.reachOffsets);
  gl.uniform3fv(u.u_level_colours, p.levelColours);
  gl.uniform3fv(u.u_heading, p.headingColours);
  gl.uniform3fv(u.u_casing_rgb, p.casingRgb);
  gl.uniform1i(u.u_profit_n, p.profitTex ? p.profitN : 0);
  gl.activeTexture(gl.TEXTURE0 + STROKE_STATION_UNITS.profit);
  gl.bindTexture(gl.TEXTURE_2D, p.profitTex);
  gl.uniform1i(u.u_profit, STROKE_STATION_UNITS.profit);
  gl.activeTexture(gl.TEXTURE0);
  gl.uniform3fv(u.u_track, p.trackRgb);
  gl.uniform3fv(u.u_bp_off_rail, p.bpOffRail);
  gl.uniform3fv(u.u_bp_off_fade, p.bpOffFade);
  gl.uniform1i(u.u_level_hide, p.levelHide);
}
/** a stroke's colour's last touches: blueprint lighter (T-311), hovered lighter (T-730), muted toward the casing (T-2058) */
const TOUCHED_GLSL = `
const int LIGHTER = 1, SWITCHED_OFF = 2, HOT = 4, MUTED = 8, SPLIT = 16, STRIPE_ONLY = 32, ROAD = 64, LINE_GAP = 128, MIDDLE = 256, KERBS = 512, BEAM = 1024;
bool strokeFlag(int bit) { return (v_stroke_flags & bit) != 0; }
vec3 touchedRgb(vec3 c) {
  if (strokeFlag(LIGHTER)) c = bpFadeRgb(c, strokeFlag(SWITCHED_OFF));
  if (strokeFlag(HOT)) c = mix(c, vec3(1.0), ${HOT_LINE_MIX});
  if (strokeFlag(MUTED)) c = mix(c, u_casing_rgb, u_mute.y);
  return c;
}`;
/** T-2236: a crowded stretch's red edge and darkening (the traffic view) as a share of track at
 * capacity's, by its busiest hour's load as a share of the rated load: FULL_FLOOR just past
 * CROWD_LOAD_FROM, all of it at CROWD_LOAD_STRONG, crush. */
export const FULL_FLOOR = 0.5, CROWD_LOAD_FROM = 1, CROWD_LOAD_STRONG = 1.5;
/** T-1663: the red band is this share of the line's own width on top of the zoom-scaled base, so it reads on thin and thick lines alike. */
const FULL_WIDTH_SHARE = "0.15";
const HOT_RIM_MIX = "0.6";
/** Share toward the casing colour for pale fills (high-speed double middle and Traffic band). */
const PALE_SHARE = "0.6";
export const HOT_STATIONS = 16;
/** T-1812: lines a selected group can draw selected */
export const SEL_SET_MAX = 16;
/** whether a line is the selected one or in the selected group (`u_sel_line`, `u_sel_set`) */
const SEL_GLSL = `bool selectedLine(int c) {
  if (c == u_sel_line) return true;
  for (int i = 0; i < ${SEL_SET_MAX}; i++) {
    if (i >= u_sel_n) break;
    if (u_sel_set[i] == c) return true;
  }
  return false;
}`;

export const STROKE_VS = `#version 300 es
precision highp float;
precision highp int;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform vec3 u_width;        // normal, extra when selected, each track's once apart (T-658)
uniform float u_casing;      // extra px for the casing pass, 0 for the colour pass
uniform vec3 u_casing_rgb;   // white, or dark in the dark theme (game/shades.ts)
uniform float u_cap;         // > 0: no wider than this (px), the track drawn through stations (T-236)
uniform int u_kind;          // 0 track, 1 lines, 2 preview
uniform int u_sel_line;
uniform int u_sel_n;         // T-1812: more lines drawn selected, a selected group's: how many, and which
uniform int u_sel_set[${SEL_SET_MAX}];
uniform highp sampler2D u_sel_edges; // T-5735: per edge id (TEX_W wide), 1: selected track, its strokes and lines drawn selected;
                             // T-5748: 2 or more, picked in part, its shapes from texel value - 2 (renderer \`selectEdges\`)
uniform int u_sel_edge_n;    // how many edge ids it covers, 0 no track selected
uniform ivec2 u_hot;        // the hovered line and bare track edge, -1 none (T-730)
uniform highp sampler2D u_ahead_lines; // T-4145: per line id (LINES_W wide), 1: drawn ahead of the network (map/lineAhead.ts), its network strokes not
uniform highp sampler2D u_ahead_edges; // per edge id (TEX_W wide), 1: neither track nor lines on it drawn from the network
uniform ivec2 u_ahead_n;     // how many line and edge ids those cover, 0 none
uniform int u_ahead;         // T-4114: 1 for the passes drawing the strokes ahead
uniform int u_only_sel;
uniform int u_bp_part;       // T-695: 0 every stroke, 1 all but blueprint, 2 blueprint only
uniform int u_roads;         // 0 every stroke, 1 built busway roads only, 2 all but those
uniform vec4 u_lanes;       // T-658: 4 m in px, how far the tracks have parted (0-1), how far the
                             // stroke has grown to their width (0-1), a blueprint track's width apart
uniform float u_lane_off;    // T-5836: px bare double track's tracks lie off its middle (laneOffPx, the snap's too)
uniform int u_lane_mode;     // 0 one stroke, 1 the band under both tracks, 2 the right track, 3 the left
uniform float u_dim;        // line strokes other than the selected line's: share of full strength (T-233)
uniform vec2 u_mute;        // T-2058 prototype: those strokes' width share (0 as built) and colour mixed to the casing's
uniform int u_paint;          // 0 none, 1 level, 2 speed, 3 profit (u_profit per edge id), 4 direction, 5 reach
uniform highp sampler2D u_profit;
uniform int u_profit_n;
uniform vec3 u_level_colours[${2 * LEVEL_MAX + 1}];   // T-3691: from +5 down to -5
uniform vec3 u_track;
uniform vec3 u_bad;
uniform vec3 u_sel;
uniform vec2 u_bp;           // blueprint track (T-322): its middle's width and each rail's (px)
uniform vec3 u_bp_mid;       // its middle, light blue
uniform vec3 u_bp_rail;      // its two rails, dark blue
uniform vec3 u_bp_off_mid;   // the same switched off (T-333): cold grey rails round a nearly white
uniform vec3 u_bp_off_rail;  // middle in the light theme, dim in the dark one (game/shades.ts)
uniform vec3 u_bp_off_fade;  // what its other colours are mixed towards
uniform highp sampler2D u_line_colours;
uniform int u_full_pass;     // T-819: 1 the pass drawing a red band this much (px) wider than the
uniform float u_full_px;     // casing under the lines on track at capacity, nothing else; 2 (T-1284) the
uniform float u_full_out;    // casing's colour this much (px) wider again, and the red band in dashes
uniform float u_full_dash;   // of this period (px), so it reads on a red line; a crowded band's red edges (T-2184) are drawn with its colour pass
uniform vec3 u_full_rgb;
uniform int u_ghost;         // T-1038: 1 for the preview pass, whose placement strokes are the ghost
uniform int u_ghost_layer;   // T-1054: -1 the other strokes; 0 a ghost's outline, 1 its rails, 2 its middle
uniform vec3 u_ghost_rgb;    // the outline
uniform vec2 u_ghost_min;    // the ghost's least width across its rails (px), and its outline's both sides together
uniform vec3 u_hsr;          // width multiple, track stripe and wire thresholds (device px)
uniform float u_pillar;
uniform vec3 u_wire;         // T-2927: a tram's wires on built track and lines (T-3006: white)
uniform vec3 u_maglev_mid;   // a maglev line's light gray middle
uniform float u_band;        // T-1799: how far lines sharing track are drawn side by side (0-1)
uniform int u_band_traffic;  // 1: the Traffic view, each line its riders' width (a_wmul)
uniform float u_band_gap;    // T-2126: px of casing between bands side by side
uniform float u_band_m;     // T-2132: px a metre of ground is drawn
uniform int u_level_hide;   // T-3420: the levels not drawn, a bit each from level -5; a line not drawn has its colour's alpha 0
uniform int u_mode_hide;    // T-4400: the kinds of track not drawn (visibility.ts MODE_BIT)
in vec4 a_seg;
in uint a_colour;
in uint a_edge;
in float a_level;
in float a_flags;
in float a_speed;
in float a_wmul;            // width as a multiple of the line width (riders, T-084), 1 otherwise
in vec2 a_lane;             // T-658: how far apart its two tracks are at its start and end, 0-1
in vec2 a_full;             // T-819, T-1160: in the traffic view, the line segment's mark: below 0 track at capacity, above 0 its busiest hour's load over the rated load (T-2236), 0 none; and local units along its run to its start (T-2184)
${BAND_RECORD_GLSL}
${ACROSS_GLSL}
${PLACE_GLSL}
out vec3 v_color;
out vec3 v_color_l;         // with SPLIT, the colour of the stroke's left half (across > 0), v_color its right's
flat out int v_stroke_flags; // T-6829: share one component to fit Firefox's eight varying vectors
out float v_alpha;
out vec4 v_cap;             // px: along from the segment's start, along to its end, across, half the width
out vec4 v_stripe;          // LINE_GAP needs interpolated spacing. Other strokes carry the stripe colour in rgb.
out vec4 v_wire;       // T-2927: a tram's wires, their colour and how far each one's middle is from the centre (px)
out float v_wire_hw;        // and each one's half width (px), 0 none
flat out float v_wire_dash; // pillar or centre dash period in device px, 0 for solid wires
flat out float v_dash;      // T-1284: the red band's dash period (px), 0 for every other stroke
out float v_along;          // T-2184: px along the stroke's run, so dashes keep one length round curves
out vec4 v_inner;           // T-2184: a band's red edges over its neighbours: its colour's half width, the red's and the rim's px, strength; 0 none
out float v_aa;             // T-2183: a band's colour's half width (px), its sides smoothed so the gap between bands keeps its width; 0 none
out float v_unpicked;       // T-5748: on a piece picked in part, above 0 where it is not picked, faded out over one unit around 0
flat out int v_profit;      // T-6169: edge id for per-fragment Profit colour on a piece of several stretches, -1 otherwise
out float v_profit_at;      // and local units along its piece from its end a
${SEL_GLSL}
float selTexel(int k) { return texelFetch(u_sel_edges, ivec2(k % ${TEX_W}, k / ${TEX_W}), 0).r; }
// the distance from p to the nearest of n points' lines from texel \`at\`, x, y and 1 where a new line starts
float nearestLine(int at, int n, vec2 p) {
  float best = 1e30;
  vec2 prev = vec2(0.0);
  for (int i = 0; i < n; i++) {
    int k = at + 3 * i;
    vec2 q = vec2(selTexel(k), selTexel(k + 1));
    vec2 d = q - prev;
    float l2 = dot(d, d);
    float t = selTexel(k + 2) < 0.5 && l2 > 0.0 ? clamp(dot(p - prev, d) / l2, 0.0, 1.0) : 1.0;
    best = min(best, distance(p, prev + d * t));
    prev = q;
  }
  return best;
}
// how much nearer p is to the rest of a piece picked in part than to its picked track (its shapes at texel \`at\`)
float unpickedAt(int at, vec2 p) {
  int on = int(selTexel(at)), off = int(selTexel(at + 1));
  return nearestLine(at + 2, on, p) - nearestLine(at + 2 + 3 * on, off, p);
}
${LEVEL_SHOWN_GLSL}
${BAND_WIDTH_GLSL}
${LINE_WIDTH_GLSL}
${TRAFFIC_WIDTH_GLSL}
${LINE_SPREAD_GLSL}
${PAIR_LOOK_GLSL}
${RAIL_GLSL}
${TRACK_PAINT_GLSL}
${TOUCHED_GLSL}
// Bits 0..10 are stroke flags, 16..23 the wire's fade. 11..15 hold Reach's rail, or with 24..30 the Speed view's place
// in depth. A separate varying for any of them would need a ninth varying vector.
int packWireFade(float opacity) { return int(opacity * 255.0 + 0.5) << 16; }
// The Speed view's strokes lie over each other by level, then track with trains, then speed (in steps of 3 km/h). The
// same at all four corners, as v_stroke_flags is flat. 0, which no level packs to, is the back.
int packSpeedOver(float level, float speed) {
  int over = (int(clamp(floor(level + 0.5) + 7.0, 0.0, 15.0)) << 8) | (speed >= 0.0 ? 128 : 0) | int(min(abs(speed) / 3.0, 127.0));
  return ((over & 31) << 11) | ((over >> 5) << 24);
}
// What a stroke's two ends share: set once in main before any strokeEnd call. Main must not redeclare one, which would hide it from strokeEnd.
bool hsr, bpLine, bpTrack, bpShape, bareOpen, trafficLine, builtLine, road, ghost, shared, tBand, casing, full, hsrFill, trafficBand;
int lm;
float lineK, lfm, G, t, tk, lt, core, wl, bandOn, wmul, muteW, extra, cas, look, ghostMargin, lane_off, loneW, growth;
struct StrokeEnd { float w, cw, lineWidth, pairW, innerGap, midCw, faint, shift, trackW; };
// Per-end width, gap and shift chain (T-7027); called for both ends and at one track pitch for HSR's plain middle (T-7028).
// \`narrowed\`: how far its place narrows the line, 0 to ${(1 - BAND_SHARE).toFixed(1)}.
StrokeEnd strokeEnd(float lv, float narrowed) {
  float bandOut = tBand ? 0.0 : bandOn * narrowed; // view: ridersRibbon
  float bandW = (1.0 - bandOut) * muteW;
  float bandShare = bandOn * clamp(narrowed / ${(1 - BAND_SHARE).toFixed(4)}, 0.0, 1.0);
  float loneSpread = lineSpreadPx(lv * G, growth, loneW);
  float pairW = bpLine ? lv * G * (1.0 - bandShare) : loneSpread * (1.0 - bandShare);
  float lineWidth = lineWidthEased(u_width.x * bandWidth(lineK, bandOut), lt, muteW, extra, builtLine ? t * (1.0 - bandShare) : 0.0, u_cap);
  float w, bareSpacing = 0.0, trackW = wl;
  if (lm == 0) {
    if (bareOpen) {
      trackW = core * (hsr && !bpShape ? u_hsr.x : 1.0);
      w = trackW + extra + look;
      bareSpacing = lfm * G;
    } else {
      w = bpLine ? (u_bp.x * tk + pairW) * bandW + extra + cas : lineWidth + pairW + cas;
    }
    if (shared && !casing && !full) {
      w = max(1.0, w - u_band_gap * clamp(narrowed /${(1 - BAND_SHARE).toFixed(2)}, 0.0, 1.0));
    }
  } else if (lm == 1) {
    if (trafficBand) { // view: paleBand
      float rawW = u_width.x * wmul * muteW + extra * (1.0 - t);
      w = max(rawW, lineWidth) + pairW;
    } else if (hsrFill) {
      w = lineWidth + pairW + cas;
    } else {
      w = max(core, lfm * G + wl) + extra + look;
    }
  } else {
    w = bpLine ? max(0.0, wl - 2.0 * u_bp.y) : wl + (casing && !bpTrack ? extra + cas : look);
  }
  if (road && u_kind == 0 && (lm == 0 || lm == 2)) w = max(w, G + lt + extra + cas);
  if (u_cap > 0.0 && !(builtLine && lm == 0)) {
    w = min(w, u_cap);
    trackW = min(trackW, u_cap);
  }
  w += bareSpacing;
  trackW += bareSpacing;
  if (ghost) {
    trackW = max(trackW, u_ghost_min.x);
    w = max(w, u_ghost_min.x);
    w = max(0.0, w + ghostMargin);
  }
  float strokeW = trafficBand ? lineWidth + pairW + cas : w; // view: paleBand
  float innerGap = builtLine && (lm == 0 || hsrFill) ? strokeW * 0.5 - (lineWidth + cas) : 0.0;
  float faint = clamp(w, 0.05, 1.0);
  w = max(w, 1.0);
  float cw = w;
  float midCw = trafficBand ? max(strokeW, 1.0) : cw; // view: paleBand
  float shift = 0.0;
  if (lm > 1) shift -= (lm == 2 ? 1.0 : -1.0) * lv * lane_off;
  return StrokeEnd(w, cw, lineWidth, pairW, innerGap, midCw, faint, shift, trackW);
}
// The cap and width must turn with the shifted segment or a steep swap pinches the stroke.
vec2 strokeCorner(vec2 delta, float along, float side, float q0, float q1, bool joined, vec2 axis, out float u, out float fraction) {
  float len = length(delta);
  vec2 dir = len > 1e-6 ? normalize(delta) : vec2(1.0, 0.0);
  // Extrapolate over the round caps so tapered strokes meet at their joint widths.
  // Translucent stripes must meet on the rails' shared axis. Overlapping round caps would darken every joint.
  float ext = joined ? 0.0 : (along * 2.0 - 1.0) * 0.5 * (along < 0.5 ? q0 : q1);
  float ua = along * len + ext;
  float denom = max(len, max(1.0, abs(q1 - q0)));
  u = along + ext / denom;
  float we = mix(q0, q1, u);
  fraction = len > 1e-6 ? ua / len : 0.0;
  float across = side * we * 0.5;
  v_cap = vec4(ua, len - ua, across, we * 0.5);
  return joined ? axis * across : vec2(dir.x * ext - dir.y * across, dir.y * ext + dir.x * across);
}
void main() {
  v_inner = vec4(0.0);
  v_aa = 0.0;
  v_profit = -1;
  v_stroke_flags = 0;
  v_profit_at = 0.0;
  int flags = int(a_flags);
  // T-4262: a slot of a network's set no segment holds (strokeSlots.ts F_HOLE); T-7650: nor one whose write the card lost,
  // which would paint a dot at the network's origin and pass for drawn (strokeCheck.ts)
  if ((flags & ${F_HOLE}) != 0 || a_seg == vec4(0.0)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  int strokeLook = flags & ${F_LOOK};
  hsr = strokeLook == ${F_HSR};
  bool busway = strokeLook == ${BUSWAY_LOOK};
  bool tram = strokeLook == ${F_TRAM} || busway;
  bool monorail = strokeLook == ${F_MONORAIL};
  bool maglev = strokeLook == ${F_MAGLEV};
  bool rubber = strokeLook == ${F_RUBBER};
  bool cable = strokeLook == ${F_CABLE};
  v_stripe = vec4(0.0);
  v_wire = vec4(0.0);
  v_wire_hw = 0.0;
  v_wire_dash = 0.0;
  v_dash = u_full_pass == 1 ? u_full_dash : 0.0;
  // T-3420: a line the player hid, and track and lines on a hidden level, a ramp fading toward it
  if (u_kind == 1 && texelFetch(u_line_colours, ivec2(int(a_colour) % ${LINES_W}, int(a_colour) / ${LINES_W}), 0).a < 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  if (u_ahead == 0 && u_kind != 2 && int(a_edge) < u_ahead_n.y && texelFetch(u_ahead_edges, ivec2(int(a_edge) % ${TEX_W}, int(a_edge) / ${TEX_W}), 0).r > 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  if (u_kind == 1 && u_ahead == 0 && int(a_colour) < u_ahead_n.x && texelFetch(u_ahead_lines, ivec2(int(a_colour) % ${LINES_W}, int(a_colour) / ${LINES_W}), 0).r > 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float shown0 = 1.0, shown1 = 1.0;
  if (u_level_hide != 0 && u_kind != 2) {
    shown0 = levelShown(${LEVEL_OF_GLSL("a_level", 0)});
    shown1 = levelShown(${LEVEL_OF_GLSL("a_level", 1)}); // i18n-ignore: GLSL
    if (shown0 <= 0.0 && shown1 <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  }
  // T-5735: a selected track is selected with the lines on it, as a selected line is with its strokes
  // (T-5748: a piece picked in part is drawn muted, then selected over that only where picked, \`v_unpicked\`)
  float selE = u_kind != 2 && int(a_edge) >= 0 && int(a_edge) < u_sel_edge_n ? selTexel(int(a_edge)) : 0.0;
  bool lineSel = u_kind == 1 && selectedLine(int(a_colour));
  bool partSel = selE > 1.5 && !lineSel && u_only_sel == 1;
  bool sel = lineSel || (selE > 0.5 && (selE < 1.5 || u_only_sel == 1));
  bool blueprint = (flags & 1) != 0;
  bool placement = (flags & 32) != 0;
  // T-4400: track of a kind the player hid (a busway is the buses'); what is being placed shows whatever its kind
  if (u_kind == 0 && u_mode_hide != 0 && !placement
    && (u_mode_hide & ${strokeModeGlsl("strokeLook")}) != 0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  // the ghost is drawn as blueprint track in three layers, outline then rails then middle (T-1054)
  ghost = u_ghost == 1 && placement;
  if (ghost ? u_ghost_layer < 0 : u_ghost_layer >= 0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  // blueprint track is two dark blue rails either side of a light blue middle (T-322, Anita): the
  // rails are its casing pass, drawn for every segment before any middle, so the joints are clean;
  // the middle is a line wide, so a line planned along it fills it and the rails show either side
  bpTrack = blueprint && !placement && u_kind == 0;
  bool swOff = (flags & 64) != 0;
  // T-3378: a built busway, drawn as one road, never two tracks parting; it has no casing: the bus lines are drawn under
  // the track, and show through its road
  road = busway && !blueprint && !placement;
  if ((u_only_sel == 1 && !sel) || (u_casing > 0.0 && blueprint && !placement && !bpTrack) || (road && u_kind == 0 && u_casing > 0.0) || (u_bp_part == 1 && blueprint) || (u_bp_part == 2 && !blueprint) || (u_roads != 0 && road != (u_roads == 1))) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  // a line planned along blueprint fills the track's middle (T-331: narrower than a line now), but at its stored place it
  // is drawn as a built line is, in its lighter colour and without a casing, which would cut into the built lines under it
  bpLine = blueprint && !placement && u_kind == 1 && !u_places;
  // double track (T-658, track-rules R38): each of its two tracks lies 2 m off its middle (G / 2) at every zoom, drawn as
  // a single track is; while they touch, one stroke a single's width plus G covers both. \`t\` and \`u_lanes.z\` only ease widths
  bool pairXo = (flags & ${F_PAIR_XO}) != 0;
  const float laneScale = 255.0 / ${LANE_ONE}.0;
  float pairLane0 = a_lane.x * laneScale, pairLane1 = a_lane.y * laneScale;
  float lane0 = pairXo ? 0.0 : pairLane0;
  float lane1 = pairXo ? 0.0 : pairLane1;
  lfm = max(lane0, lane1);
  G = u_lanes.x;
  t = u_lanes.y;
  bpShape = bpTrack || bpLine || ghost;
  // T-6112 (track-rules R38): every stroke of rails, built or blueprint track and the ghost, is drawn by one
  // rule, track by track once its tracks no longer touch (\`u_lane_off\`); a built busway (a road) keeps the lines' shapes
  bareOpen = (u_kind == 0 || ghost) && !road;
  trafficLine = u_kind == 1 && u_band_traffic == 1; // view: ridersWidth
  builtLine = u_kind == 1 && !bpLine;
  // (networkTypes.ts \`lookWidth\`)
  float tw = !builtLine ? 1.0 : tram ? ${TRAM_WIDTH.toFixed(2)} : cable ? ${CABLE_WIDTH.toFixed(2)} : 1.0;
  // T-6066, T-6112 (track-rules R38): a stroke's scale is its kind's and look's (strokeWidth.ts), never its piece's track
  // count: blueprint's and the ghost's middle eases from built track's share to all of it as double's stroke grows
  // (\`u_lanes.z\`); a preview stroke (picked track's band, a delete or drag preview) takes a line's, so it covers the
  // lines under it
  tk = bpShape ? mix(${TRACK_K.toFixed(2)}, 1.0, u_lanes.z)
    : u_kind == 0 ? ${TRACK_K.toFixed(2)} : ${LINE_K.toFixed(2)};
  lineK = tw * tk;
  lt = bpShape ? u_lanes.w : u_width.z * tw;
  core = bpShape ? u_bp.x * tk + 2.0 * u_bp.y : u_width.x * tw * tk;
  int id = gl_VertexID;
  float along = float(id & 1);
  // lines sharing track side by side (T-1799): each a band narrower than a line, at its stored place;
  // every casing is drawn before any colour, so the bands get one outline round them all. In the
  // Traffic view each band is its riders' width; through a station's box (u_cap) every view's is a line
  // wide before the cap
  bandOn = u_kind == 1 ? u_band : 0.0;
  tBand = u_band_traffic == 1 && u_cap <= 0.0; // view: ridersRibbon
  bool moved = u_places && bandOn > 0.0;
  vec3 p0 = moved ? placeAt(bandRow(0.0), u_place_scale) : vec3(0.0);
  vec3 p1 = moved ? placeAt(bandRow(1.0), u_place_scale) : vec3(0.0);
  float narrowed0 = p0.z * ${(1 - BAND_SHARE).toFixed(4)}, narrowed1 = p1.z * ${(1 - BAND_SHARE).toFixed(4)};
  shared = bandOn > 0.0 && max(narrowed0, narrowed1) > 0.0;
  wmul = shared && u_cap > 0.0 ? 1.0 : a_wmul;
  // from here the stroke's own width before its tracks part, in line widths
  lineK = builtLine && trafficLine ? trafficWidth(lineK, wmul, u_place_closed) : lineK * wmul; // view: ridersWidth
  // (T-5735: with a track selected the other track fades too, which is all the Level/Speed/Profit views draw)
  bool muted = u_mute.x > 0.0 && !sel && (u_kind == 1 || (u_kind == 0 && u_sel_edge_n > 0));
  muteW = muted && u_kind == 1 ? u_mute.x : 1.0;
  extra = sel ? u_width.y : 0.0;
  full = u_full_pass == 1 || u_full_pass == 2;
  bool fullOut = u_full_pass == 2;
  // a crowded stretch on a band of shared track: its red edges drawn after every
  // line's colour (pass 3), over the bands beside it, since under the ribbon's casing they would not show
  bool waitIn = shared && tBand && a_full.x > 0.0; // view: crowdedMarks
  // (T-2347: drawn with the line's colour, in the line's own order, so no line's edges lie over a line above it)
  bool late = waitIn && u_kind == 1 && u_casing <= 0.0 && u_only_sel == 0 && u_full_pass == 0;
  if (late) v_dash = u_full_dash;
  if (full && (!(u_kind == 1 && a_full.x != 0.0) || waitIn)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float fs = a_full.x < 0.0 ? 1.0 : a_full.x > 0.0 ? ${FULL_FLOOR.toFixed(3)} + ${(1 - FULL_FLOOR).toFixed(3)} * clamp((a_full.x - ${CROWD_LOAD_FROM.toFixed(3)}) / ${(CROWD_LOAD_STRONG - CROWD_LOAD_FROM).toFixed(3)}, 0.0, 1.0) : 0.0;
  cas = full ? u_casing + u_full_px + ${FULL_WIDTH_SHARE} * u_width.x * trafficWidth(1.0, wmul, u_place_closed) + (fullOut ? u_full_out : 0.0) : u_casing;
  // what each look draws of its rails' width (\`core\`): built track adds its casing; blueprint's casing pass is its rails,
  // its colour pass the middle between them (T-322); the ghost's layers are drawn from it below
  look = bpTrack ? (u_casing > 0.0 ? 0.0 : -2.0 * u_bp.y) : cas;
  ghostMargin = u_ghost_layer == 0 ? u_ghost_min.y : u_ghost_layer == 2 ? -2.0 * u_bp.y : 0.0;
  wl = mix(core, lt, t);
  // A station thins each stroke without moving its centre away from the approach.
  loneW = lineWidthEased(u_width.x * lineK, lt, muteW, extra, t, 0.0);
  // with places a double parts as bundles open, at the rate a single's move onto the double's middle fades
  growth = u_kind == 1 ? 1.0 - u_place_closed : lineGrowth(G, loneW);
  if ((flags & ${F_WAY_BACK}) != 0 && growth < 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  const float STRIPE_SHARE = 0.18;
  // A road stays one stroke even when its rails pass draws both lanes.
  bool closed = road && u_kind == 0 && t <= 0.0 && u_lane_mode != 0;
  if (closed && u_lane_mode != 2) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  lm = closed ? 0 : u_lane_mode;
  bool fillGap = maglev && u_kind != 1 && lm == 1 && lfm > 0.0;
  bool striped = hsr || fillGap;
  casing = u_casing > 0.0;
  hsrFill = builtLine && hsr && lfm > 0.0 && u_cap <= 0.0 && !casing && !full && t > 0.0;
  float fade = 1.0 - u_place_closed;
  trafficBand = lm == 1 && trafficLine && !bpLine && !casing && !full && u_cap <= 0.0 && fade > 0.0; // view: paleBand
  lane_off = lm > 0 ? (bareOpen ? u_lane_off : 0.5 * G) : 0.0;
  if (lm == 1) {
    // Only bare rails own a stripe between parted tracks. Traffic keeps its riders' band underneath;
    // built high-speed doubles draw their pale middle here so crossovers (track and line) draw over it.
    bool keep = bareOpen ? !casing && striped && (!ghost || u_ghost_layer == 2)
      : (!builtLine && casing) || trafficBand || hsrFill; // view: paleBand
    if (!keep) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  } else if (lm > 1) {
    if ((casing && !bareOpen) || (lm == 3 && lfm <= 0.0)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  }
  StrokeEnd e0 = strokeEnd(lane0, narrowed0);
  StrokeEnd e1 = strokeEnd(lane1, narrowed1);
  float q0 = e0.w, q1 = e1.w;
  if (late) {
    q0 += u_full_px + ${FULL_WIDTH_SHARE} * e0.cw + u_full_out;
    q1 += u_full_px + ${FULL_WIDTH_SHARE} * e1.cw + u_full_out;
  } else if (shared && !casing && !full && lm == 0) {
    // (half a pixel more each side, for the smoothed edge)
    q0 += 1.0;
    q1 += 1.0;
  }
  float side = id < 2 ? -1.0 : 1.0;
  vec4 c0 = project(a_seg.xy);
  vec4 c1 = project(a_seg.zw);
  vec2 half_vp = u_viewport * 0.5;
  vec2 s0 = c0.xy / c0.w * half_vp;
  vec2 s1 = c1.xy / c1.w * half_vp;
  vec2 track = s1 - s0;
  float trackLen = length(track);
  vec2 dir = trackLen > 1e-6 ? track / trackLen : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  vec2 axis0 = acrossAt(a_looks_across.z, dir, nrm), axis1 = acrossAt(a_looks_across.w, dir, nrm);
  vec2 offset0 = axis0 * e0.shift, offset1 = axis1 * e1.shift;
  if (moved) {
    vec2 delta = a_seg.zw - a_seg.xy;
    offset0 += placeOffset(p0.xy, delta, dir, nrm, bandOn * u_width.x);
    offset1 += placeOffset(p1.xy, delta, dir, nrm, bandOn * u_width.x);
  }
  float u, fraction;
  vec2 corner = strokeCorner(track + (offset1 - offset0), along, side, q0, q1, fillGap, mix(axis0, axis1, along), u, fraction);
  vec4 c = along < 0.5 ? c0 : c1;
  c.xy += (mix(offset0, offset1, along) + corner) / half_vp * c.w;
  gl_Position = c;
  float cwe = mix(e0.cw, e1.cw, u);
  if (late) v_inner = vec4(0.5 * cwe, 0.5 * (u_full_px + ${FULL_WIDTH_SHARE} * cwe), 0.5 * u_full_out, fs);
  else if (shared && !casing && !full && lm == 0) v_aa = 0.5 * cwe;
  float localLen = length(a_seg.zw - a_seg.xy);
  // T-5748: a track's shift is taken back from px to local units, whose y runs south
  v_unpicked = -1.0;
  if (partSel) {
    int shapes = int(selE) - 2;
    float toLocal = trackLen > 1e-6 ? localLen / trackLen : 0.0;
    if (lm < 2 && lfm > 0.0) {
      // one stroke for two tracks keeps the half of each picked one: asked where the tracks are furthest apart, not
      // carried between the ends, which would put the cut off the middle where the rest of the piece is uneven
      bool atB = lane1 > lane0;
      vec2 mid = atB ? a_seg.zw : a_seg.xy;
      vec2 half_apart = (atB ? axis1 * lane1 : axis0 * lane0) * vec2(1.0, -1.0) * 0.5 * G * toLocal;
      bool leftOn = unpickedAt(shapes, mid + half_apart) <= ${PICK_TIE_M.toFixed(2)};
      bool rightOn = unpickedAt(shapes, mid - half_apart) <= ${PICK_TIE_M.toFixed(2)};
      if (!leftOn && !rightOn) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
      // px from the middle. The casing ends a px inside the picked half, or both passes, half there at the middle, leave a seam
      if (leftOn != rightOn) v_unpicked = (leftOn ? -v_cap.z : v_cap.z) + (casing ? 1.0 : 0.0);
    } else {
      // measured at both ends of the segment as drawn and carried along it, so the pick ends exactly where it does
      float shift = lm > 1 ? -(lm == 2 ? 1.0 : -1.0) * lane_off * toLocal : 0.0;
      vec2 shift0 = axis0 * vec2(shift, -shift), shift1 = axis1 * vec2(shift, -shift);
      float u0 = unpickedAt(shapes, a_seg.xy + shift0 * lane0), u1 = unpickedAt(shapes, a_seg.zw + shift1 * lane1);
      // (the fade below starts past the tie, so a tie is drawn whole)
      v_unpicked = mix(u0, u1, fraction) - ${(PICK_TIE_M + 0.5).toFixed(2)};
    }
  }
  v_along = a_full.y * trackLen / max(localLen, 1e-9) + v_cap.x;
  // Blueprint is solid but lighter (T-311): the colour mixed towards white, opaque, because
  // segments overlap at every joint and see-through blueprint would show a bead there. Lines
  // that do not run (faded) stay see-through.
  bool bp = blueprint && !placement;
  v_alpha = (!placement && !bp && (flags & 2) != 0 ? ${FADED_ALPHA} : 1.0) * (u_kind == 1 && !sel ? u_dim : 1.0) * clamp(mix(e0.faint * shown0, e1.faint * shown1, u), 0.0, 1.0);
  float solid = !placement && !bp && (flags & 2) != 0 ? 0.0 : min(shown0, shown1);
  if (pairXo && lm < 2) {
    // Open only past the pair's white casing (~0.14 * u_width.x per side) and fade over ~0.3 * u_width.x so colour appears with master's grey crossover in both views.
    float casHalf = casing ? 0.0 : ${PAIR_XO_CAS} * u_width.x;
    float g0 = strokeEnd(pairLane0, narrowed0).innerGap - casHalf, g1 = strokeEnd(pairLane1, narrowed1).innerGap - casHalf;
    float xo0 = smoothstep(${PAIR_XO_FADE[0]} * u_width.x, ${PAIR_XO_FADE[1]} * u_width.x, g0);
    float xo1 = smoothstep(${PAIR_XO_FADE[0]} * u_width.x, ${PAIR_XO_FADE[1]} * u_width.x, g1);
    if (max(xo0, xo1) <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
    if (cable) xo0 = xo1 = 1.0; // its way round, not a crossover: half faded, its short curve would look darker than its straights
    v_alpha *= clamp(mix(xo0, xo1, u), 0.0, 1.0);
    solid = min(solid, min(xo0, xo1));
  }
  // the height at this end (map/levelCode.ts), its colour blended between the whole levels either side
  vec3 lc = levelRgb(along < 0.5 ? ${LEVEL_OF_GLSL("a_level", 0)} : ${LEVEL_OF_GLSL("a_level", 1)}); // i18n-ignore: GLSL
  bool bpMid = false;
  // T-6137: a stroke's Direction-view look is its own track's (R, the right, also a one-track stroke's), the left's in
  // lane mode 3 and both tracks' shared look for the band between. Anita 12-11 (ask a-23): a double drawn as one stroke
  // is split lengthwise, each half its own track's colour as when drawn apart
  int dirLook = 0, dirLeft = 0;
  v_color_l = vec3(0.0);
  if (u_paint == 4 && u_kind == 0 && !placement) { // view: trackOverlay
    int lL = (flags >> ${LOOK_SHIFT}) & 7, lR = (flags >> ${LOOK_SHIFT + 3}) & 7;
    dirLook = lm == 3 ? lL : lm == 1 ? pairLook(lL, lR) : lR;
    if (lm == 0 && lfm > 0.0 && lL != lR && lL != 0 && lR != 0) dirLeft = lL;
  }
  if (ghost && u_ghost_layer < 2) v_color = u_ghost_layer == 0 ? u_ghost_rgb : u_bp_rail;
  // T-1152: a weaker edge towards the casing's colour, not see-through, which would bead at the joints
  else if (u_casing > 0.0) v_color = bpTrack ? (swOff ? u_bp_off_rail : u_bp_rail) : placement && !ghost ? u_sel : fullOut ? u_casing_rgb : full ? mix(u_casing_rgb, u_full_rgb, fs) : u_casing_rgb;
  else if ((flags & 16) != 0) v_color = u_bad;
  else if ((u_kind == 2 && !placement) || u_paint == 1) v_color = lc; // view: trackOverlay
  else if (u_paint == 2) v_color = speedRgb(abs(a_speed)); // view: trackOverlay
  // T-3130: a ghost has no profit. T-6169: track of more than one stretch takes its colour per fragment (\`v_profit\`),
  // along its piece from \`a_full.x\` (\`fullAttr\`)
  else if ((u_paint == 3 || u_paint == 5) && !placement) { // view: trackOverlay
    int ei = int(a_edge);
    if (u_kind == 0 && (u_paint == 5 || profitParted(ei))) { // view: trackOverlay
      if (u_paint == 5) { // view: trackOverlay
        int rail = railOf(flags);
        if (rail == 0 && lm >= 2 && lfm > 0.0) rail = lm == 3 ? 1 : 2;
        v_stroke_flags |= rail << 11;
      }
      v_profit = ei;
      v_profit_at = a_full.x + fraction * localLen;
      v_color = u_track;
    } else {
      float pv = profitAt(ei, 0.0);
      v_color = profitRgb(pv);
      // A paid busway has no ratio of its own. Its fill and dashes would tint the route below.
      if (road && noProfit(pv)) v_stroke_flags |= KERBS;
    }
  }
  else if (dirLook != 0) {
    vec2 td = trackTangent(along);
    vec2 hd = dot(td, td) > 1e-4 ? td : a_seg.zw - a_seg.xy;
    v_color = directionRgb(dirLook, hd, u_casing_rgb);
    if (dirLeft != 0) {
      v_color_l = directionRgb(dirLeft, hd, u_casing_rgb);
      v_stroke_flags |= SPLIT;
    }
  }
  else if (placement) v_color = ghost ? u_bp_mid : vec3(1.0);
  else if (u_kind == 0 && bpTrack && !sel) { v_color = swOff ? u_bp_off_mid : u_bp_mid; bpMid = true; }
  else if (u_kind == 0) v_color = sel ? u_sel : busway ? mix(u_track, u_casing_rgb, 0.3) : u_track;
  else v_color = texelFetch(u_line_colours, ivec2(int(a_colour) % ${LINES_W}, int(a_colour) / ${LINES_W}), 0).rgb;
  // A stroke fading out (never one only thinner than a pixel, as all track is far out) stays at the back: it would hide what shows through it
  if (u_paint == 2 && u_casing <= 0.0 && solid >= 1.0) // view: trackOverlay
    v_stroke_flags |= packSpeedOver(max(${LEVEL_OF_GLSL("a_level", 0)}, ${LEVEL_OF_GLSL("a_level", 1)}), a_speed); // i18n-ignore: GLSL
  // other blueprint colours (a planned line, a selected blueprint, by height or speed) lighter
  bool lighter = bp && !bpMid && u_casing <= 0.0;
  bool hot = (u_kind == 1 && int(a_colour) == u_hot.x) || (u_kind == 0 && int(a_edge) == u_hot.y);
  // (T-5748: a blueprint's rails, which its casing pass draws, as well)
  bool mutedNow = muted && (u_casing <= 0.0 || bpTrack);
  v_stroke_flags |= (lighter ? LIGHTER : 0) | (swOff ? SWITCHED_OFF : 0) | (hot && u_casing <= 0.0 ? HOT : 0) | (mutedNow ? MUTED : 0);
  v_color = touchedRgb(v_color);
  if (strokeFlag(SPLIT)) v_color_l = touchedRgb(v_color_l);
  // high-speed track (T-817): a thin centre line along bare track and the ghost, light on built
  // track (dark in the dark theme), the rail colour on blueprint; once its tracks part, the
  // stroke's own colour between them
  vec3 rail = bpTrack ? (swOff ? u_bp_off_rail : u_bp_rail) : ghost ? u_bp_rail : placement ? u_sel : u_casing_rgb;
  float wireFade = 1.0;
  float hs0 = lm == 0 ? (bpShape || placement ? max(0.3, STRIPE_SHARE * e0.w)
    : STRIPE_SHARE * e0.cw * smoothstep(u_hsr.y, u_hsr.z, e0.cw))
    : max(0.3, bpShape && bareOpen ? mix(STRIPE_SHARE * e0.w, 0.08 * G, t) : 0.08 * G);
  float hs1 = lm == 0 ? (bpShape || placement ? max(0.3, STRIPE_SHARE * e1.w)
    : STRIPE_SHARE * e1.cw * smoothstep(u_hsr.y, u_hsr.z, e1.cw))
    : max(0.3, bpShape && bareOpen ? mix(STRIPE_SHARE * e1.w, 0.08 * G, t) : 0.08 * G);
  if (fillGap) {
    float halfRail = 0.5 * max(1.0, wl + look);
    hs0 = lane0 * lane_off - halfRail;
    hs1 = lane1 * lane_off - halfRail;
  } else if (lm == 1 && u_kind == 0 && !bpShape && u_paint == 0) { hs0 *= 0.5; hs1 *= 0.5; } // view: trackOverlay
  if (striped && u_kind != 1 && !casing && lm < 2 && !full && v_aa <= 0.0 && (!ghost || u_ghost_layer == 2) && (fillGap || max(hs0, hs1) >= 0.1)) {
    v_stripe = vec4(lm == 0 ? rail : (bpTrack || placement ? rail : v_color), mix(hs0, hs1, u));
    if (fillGap) v_alpha *= 0.35;
    if (lm == 1 && (u_kind == 0 || ghost)) v_stroke_flags |= STRIPE_ONLY;
  }
  if (builtLine && lfm > 0.0 && (lm == 0 || (hsrFill && !trafficLine))) { // view: paleBand
    v_stroke_flags |= LINE_GAP;
    v_stripe.xy = mix(vec2(e0.innerGap, 0.5 * (e0.lineWidth + cas)), vec2(e1.innerGap, 0.5 * (e1.lineWidth + cas)), u);
  }
  // High-speed and maglev lines paint their centre stripe as part of the stroke itself (HSR_WHITE_SHARE of the plain double's cw,
  // no fade or floor; T-7028 keeps one width along widened islands). Single HSR and all maglev lines lose the middle as tracks part (T-7003).
  if (u_kind == 1 && (hsr || maglev) && !placement && !casing && !full && (lm < 2 || lfm <= 0.0)) {
    bool hsrMid = builtLine && hsr && lfm > 0.0 && u_cap <= 0.0;
    if (lm != 1 || hsrFill) {
      float pMid0 = lane0 > 1.0 ? strokeEnd(1.0, narrowed0).midCw : e0.midCw;
      float pMid1 = lane1 > 1.0 ? strokeEnd(1.0, narrowed1).midCw : e1.midCw;
      float solid = min(1.0, t / ${HSR_SOLID_BY});
      float hsrK = ${HSR_WHITE_SHARE / 2} * (hsr && lfm > 0.0 ? 1.0 : 1.0 - solid);
      v_wire = vec4(hsrMid ? mix(u_wire, mix(v_color, u_casing_rgb, ${PALE_SHARE}), solid) : maglev ? u_maglev_mid : u_wire, 0.0);
      v_wire_hw = mix(hsrK * pMid0, hsrK * pMid1, u);
      if (hsrMid) {
        v_stroke_flags |= MIDDLE | (lm == 1 ? STRIPE_ONLY : 0);
        v_stripe.x = mix(e0.innerGap, e1.innerGap, u);
        v_stripe.w = solid;
      }
    }
  } else if (monorail && (u_kind == 0 || ghost)) {
    // Share the wire slots. All layers need the same inset and pitch so the rim follows each pillar.
    v_stroke_flags |= BEAM;
    v_wire_hw = ${(1 - BEAM_K) / 2} * e0.trackW;
    v_wire_dash = 30.0 * u_band_m;
    wireFade = smoothstep(${PILLAR_FADE_WIDTHS[0].toFixed(1)}, ${PILLAR_FADE_WIDTHS[1].toFixed(1)}, v_wire_dash / e0.trackW);
    // Plain built rails have only a pixel or two of colour, so the dot needs its rim for contrast.
    float tint = !casing && (!ghost || u_ghost_layer == 2) ? ${PILLAR_TINT} : 0.0;
    if (!blueprint && u_paint == 0) tint = casing ? ${PILLAR_RIM_TINT} : ${BARE_PILLAR_TINT}; // view: trackOverlay
    v_wire = vec4(vec3(u_pillar), tint);
  } else if (cable && (u_kind == 0 || ghost)) {
    // the monorail's beam, thinner; its towers are marks (gradeMarks.ts)
    v_stroke_flags |= BEAM;
    v_wire_hw = ${(1 - CABLE_K) / 2} * e0.trackW;
  // Tram cables (Anita 12-18): one wire per track close in, two meeting as one on single track as a double's tracks part.
  // True width with no floor or cut-off (same rule as high-speed's white): STROKE_FS draws sub-pixel wires fainter.
  // Rubber-tyred track's dark middle goes where the tram's wires go, as one stripe with no offset.
  } else if ((tram || rubber || (maglev && u_kind != 1 && (lm == 0 || lfm <= 0.0))) && !casing && lm != 1 && !(tram && bpShape && t <= 0.0) && !full && (!ghost || u_ghost_layer == 2)) {
    float hw0 = ${(WIRE_SHARE / 2).toFixed(3)} * (builtLine ? e0.lineWidth : e0.cw);
    float hw1 = ${(WIRE_SHARE / 2).toFixed(3)} * (builtLine ? e1.lineWidth : e1.cw);
    bool pairWire = builtLine && (lm == 0 || (lm == 2 && lfm <= 0.0));
    float wOff0 = builtLine
      ? (pairWire ? max(mix(${WIRE_OFF.toFixed(3)} * e0.cw, 0.5 * e0.pairW, t), e0.innerGap + hw0) : 0.0)
      : (lm == 0 ? ${WIRE_OFF.toFixed(3)} * e0.cw : 0.0);
    float wOff1 = builtLine
      ? (pairWire ? max(mix(${WIRE_OFF.toFixed(3)} * e1.cw, 0.5 * e1.pairW, t), e1.innerGap + hw1) : 0.0)
      : (lm == 0 ? ${WIRE_OFF.toFixed(3)} * e1.cw : 0.0);
    v_wire = vec4(bpShape || placement ? rail : u_wire, mix(wOff0, wOff1, u));
    v_wire_hw = mix(hw0, hw1, u);
    if (busway) {
      if (road) v_stroke_flags |= ROAD;
      v_wire.w = 0.0;
      v_wire_dash = 12.0 * u_band_m;
      wireFade = smoothstep(${BUSWAY_FADE_PX[0].toFixed(1)}, ${BUSWAY_FADE_PX[1].toFixed(1)}, v_wire_dash);
    }
    if (rubber || maglev) {
      // Keep one device pixel of track colour on either side of maglev's pale middle.
      float width = mix(e0.cw, e1.cw, u);
      float middle = min(0.35 * width, 0.5 * width - 1.0);
      v_wire = maglev ? vec4(u_wire, 0.0) : vec4(0.0);
      v_wire_hw = maglev ? (middle < 0.5 ? 0.0 : middle) : 0.15 * width;
      v_wire_dash = -1.0; // below 0: the stripe runs on into the round caps, so a loose end keeps its middle
      wireFade = maglev ? 1.0 : 0.5;
    }
  }
  v_stroke_flags |= packWireFade(wireFade);
  // Traffic pale band behind the line: one fade path in STROKE_FS via v_stripe.z (plain and HSR alike)
  if (trafficBand) v_stripe.z = fade; // view: paleBand
  // T-1125: a line at capacity a little darker under its red edge, as strong as the edge (T-1152)
  if (u_kind == 1 && a_full.x != 0.0 && u_casing <= 0.0 && !full) v_color = mix(v_color, vec3(0.0), ${FULL_DARKEN} * fs);
}`;

// highp: v_cap is device px along the segment, past fp16's 65504 on a long straight zoomed in on a
// phone, where mediump is 16-bit (T-953)
export const STROKE_FS = `#version 300 es
precision highp float;
in vec3 v_color;
in vec3 v_color_l;
flat in highp int v_stroke_flags;
in float v_alpha;
in vec4 v_cap;
in vec4 v_stripe;
in vec4 v_wire;
in float v_wire_hw;
flat in float v_wire_dash;
flat in float v_dash;
in float v_along;
in vec4 v_inner;
in float v_aa;
in float v_unpicked;
flat in int v_profit;
in float v_profit_at;
uniform vec3 u_full_rgb;
uniform vec3 u_casing_rgb;
uniform float u_full_out;
uniform highp sampler2D u_profit;
uniform int u_profit_n;
uniform vec3 u_track;
uniform vec3 u_bp_off_fade;
uniform vec2 u_mute;
out vec4 o;
${BP_FADE_GLSL}
${TOUCHED_GLSL}
float unpackWireFade(highp int flags) { return float((flags >> 16) & 255) / 255.0; }
int unpackSpeedOver(highp int flags) { return ((flags >> 11) & 31) | (((flags >> 24) & 127) << 5); }
${PROFIT_GLSL}
uniform int u_paint;
uniform int u_roads;
uniform vec4 u_reach;
${REACH_PLACE_GLSL}
vec3 reachRgb() {
  if (v_profit >= u_profit_n) return u_track;
  int k = int(profitTexel(v_profit));
  if (k == 0) return u_track;
  int count = int(profitTexel(k)), tracks = int(profitTexel(k+1));
  float x = clamp(v_profit_at / max(profitTexel(k+2), 1e-8), 0.0, 1.0) * profitTexel(k+3);
  int rail = (v_stroke_flags >> 11) & 31;
  if (tracks == 1) rail = 1;
  if (tracks == 2 && rail == 0) rail = v_cap.z >= 0.0 ? 1 : 2;
  float d = 1e30;
  k += 4;
  for (int i = 0; i < count; i++, k += 7) {
    int r = int(profitTexel(k));
    if (rail != 0 && abs(r) != rail) continue;
    float lo = profitTexel(k+1), hi = profitTexel(k+2);
    if (x < lo || x > hi) continue;
    vec2 entry = min(vec2(profitTexel(k+3), profitTexel(k+4)) + u_reach.x,
                     vec2(profitTexel(k+5), profitTexel(k+6)) + u_reach.y);
    d = min(d, min(entry.x + x - lo, entry.y + hi - x));
    float s = u_reach.z;
    if (r < 0 && lo <= s && s <= hi && (x == s || (int(u_reach.w) & (x > s ? 1 : 2)) != 0))
      d = min(d, abs(x - s));
  }
  if (d >= 1e29) return u_track;
  float v = reachPlace(d);
  vec3 c;
  ${rampBlend(REACH_RAMP, "v", "c")}
  // Give pale track (both ends of the ramp) a contrasting rim on light land without changing the ramp at its centre.
  float pale = smoothstep(0.79, 0.9, dot(c, vec3(0.299, 0.587, 0.114)));
  float rim = smoothstep(0.35, 0.9, abs(v_cap.z) / v_cap.w);
  return mix(c, u_track, rim * pale);
}
void main() {
  // smoothed over a px, or a cut down a stroke's middle is jagged on diagonals
  float picked = clamp(0.5 - v_unpicked, 0.0, 1.0);
  if (picked <= 0.0) discard;
  float past = -min(v_cap.x, v_cap.y);
  // Only Reach and Speed enable depth testing. Reading gl_FragCoord for the ignored depth costs a ninth varying vector.
  gl_FragDepth = 0.0;
  if (u_paint == 5) { // view: trackOverlay
    float dist = length(vec2(max(0.0, past), v_cap.z));
    gl_FragDepth = dist / (1.0 + dist);
  }
  // T-2184, T-2347: a crowded band's quad is its colour's width plus its red edges (v_inner.x the colour's half width)
  bool edge = v_inner.x > 0.0 && abs(v_cap.z) >= v_inner.x;
  float hw = v_inner.x > 0.0 ? v_inner.x : v_cap.w;
  float a = past > 0.0 ? clamp(0.5 - (length(vec2(past, v_cap.z)) - hw), 0.0, 1.0) * v_alpha : v_alpha;
  if (v_dash > 0.0 && (v_inner.x <= 0.0 || edge) && mod(v_along, v_dash) > 0.6 * v_dash) discard;
  float pillar = 0.0;
  if (strokeFlag(BEAM)) {
    float beam = hw - v_wire_hw + 0.5 - length(vec2(max(0.0, past), v_cap.z));
    // (a cable's beam has no pillars: no pitch)
    float delta = v_wire_dash > 0.0 ? round(v_along / v_wire_dash) * v_wire_dash - v_along : 1e9;
    // A cap covers its own segment's discs but must never invent one on the extension past a bend.
    if (delta >= -v_cap.x && delta <= v_cap.y)
      pillar = clamp(hw + 0.5 - length(vec2(delta, v_cap.z)), 0.0, 1.0);
    pillar *= unpackWireFade(v_stroke_flags);
    a = v_alpha * max(clamp(beam, 0.0, 1.0), pillar);
    if (a <= 0.0) discard;
  }
  // (a split stroke's two halves meet over a pixel, so a thin one far out blends rather than stipples)
  vec3 c = strokeFlag(SPLIT) ? mix(v_color, v_color_l, clamp(v_cap.z + 0.5, 0.0, 1.0)) : v_color;
  bool parted = v_profit >= 0;
  if (parted) c = touchedRgb(u_paint == 5 ? reachRgb() : profitRgb(profitAt(v_profit, v_profit_at))); // view: trackOverlay
  // the red edges, as a line's own outside its casing, in a rim of the casing's colour
  if (edge) {
    // (no round caps: at a run's end, where the band's width changes, they would ring it)
    float d = abs(v_cap.z);
    if (past > 0.0) discard;
    a = v_alpha;
    c = mix(u_casing_rgb, u_full_rgb, v_inner.w * clamp(v_inner.x + v_inner.y + 0.5 - d, 0.0, 1.0));
    a *= clamp(v_inner.x + v_inner.y + v_inner.z + 0.5 - d, 0.0, 1.0);
  }
  if (v_aa > 0.0) {
    // T-2223: the cap as round as the sides, not half a pixel fatter (it pinched the gap at every
    // joint), and a sharp ramp, so a gap falling between two pixels still leaves them 70% casing
    float d = v_aa + 0.5 - (past > 0.0 ? length(vec2(past, v_cap.z)) : abs(v_cap.z));
    a = v_alpha * clamp(1.6 * d - 0.5, 0.0, 1.0);
  }
  if (strokeFlag(LINE_GAP)) {
    float x = abs(v_cap.z);
    float gap = v_stripe.x;
    bool mid = strokeFlag(MIDDLE);
    // Round the two track ends separately so a wide island cannot extend their caps;
    // a MIDDLE fill keeps a stadium cap across its middle, while its over-pass rounds the two outer tracks at mh.
    if (past > 0.0 && v_aa <= 0.0) {
      if (mid && !strokeFlag(STRIPE_ONLY) && v_stripe.w > 0.0) {
        float mh = max(v_wire_hw, gap);
        float trackR = 0.5 * (v_cap.w - mh);
        float d = length(vec2(past, x - mh - trackR));
        a = v_alpha * clamp(trackR + 0.5 - d, 0.0, 1.0);
      } else {
        float radius = v_stripe.y;
        float dx = mid ? max(0.0, x - gap - radius) : x - gap - radius;
        float d = length(vec2(past, dx));
        a = v_alpha * clamp(radius + 0.5 - d, 0.0, 1.0);
      }
    } else if (!mid && gap > 0.0) {
      a *= 1.0 - clamp(min(2.0 * gap, gap + 0.5 - x), 0.0, 1.0);
    }
  } else if (!strokeFlag(MIDDLE) && (v_stripe.w > 0.0 || strokeFlag(STRIPE_ONLY))) {
    if (v_stripe.w <= 0.0) discard;
    float s = clamp(v_stripe.w + 0.5 - abs(v_cap.z), 0.0, 1.0);
    // (the stroke's own colour between parted tracks, which on track of more stretches is the fragment's)
    if (strokeFlag(STRIPE_ONLY)) { c = parted ? c : v_stripe.rgb; a *= s; }
    else c = mix(c, v_stripe.rgb, s);
  }
  float wire = 0.0;
  float bandA = !strokeFlag(LINE_GAP) && (strokeFlag(MIDDLE) || v_stripe.w <= 0.0) ? v_stripe.z : 0.0;
  float a0 = a, inMid = 0.0, midA = 0.0;
  vec3 pale = mix(c, u_casing_rgb, ${PALE_SHARE});
  if (strokeFlag(MIDDLE)) {
    float mh = max(v_wire_hw, v_stripe.x);
    float rMid = max(mh, 1.0);
    float mid = clamp(rMid + 0.5 - abs(v_cap.z), 0.0, 1.0) * (mh / rMid);
    if (strokeFlag(STRIPE_ONLY)) {
      if (bandA <= 0.0 && past > mh) discard;
      // Match over-pass's (1 - mid) cut so over + (1 - a_over) * under == a at every opacity (opaque and 55% faded).
      a = mid > 0.0 ? (a * mid) / max(1.0 - a * (1.0 - mid), 1e-4) : 0.0;
      float ch = v_wire_hw / 3.0;
      float rCen = max(ch, 1.0);
      float cen = clamp(rCen + 0.5 - abs(v_cap.z), 0.0, 1.0) * (ch / rCen);
      c = mix(v_wire.rgb, c, cen * v_stripe.w);
      if (bandA > 0.0 && past <= mh) { inMid = mid; midA = a; }
    } else if (v_stripe.w > 0.0) {
      // Leave the middle open for the under-pass pale fill and any crossover (track or line) over it.
      if (past <= 0.0) a *= 1.0 - mid;
    } else {
      if (mid > 0.0 && past > mh) discard;
      c = mix(c, v_wire.rgb, mid);
    }
  } else if (strokeFlag(BEAM)) {
    c = mix(c, v_wire.rgb, pillar * v_wire.w);
  } else {
    float dWire = abs(abs(v_cap.z) - v_wire.w);
    float rWire = max(v_wire_hw, v_wire.w > 0.0 ? 0.5 : 1.0);
    wire = v_wire_hw > 0.0 && (v_wire_dash <= 0.0 || mod(v_along, v_wire_dash) < 0.5 * v_wire_dash)
      ? clamp(rWire + 0.5 - dWire, 0.0, 1.0) * (v_wire_hw / rWire) : 0.0;
    wire *= unpackWireFade(v_stroke_flags);
    // T-4246: a round cap's wire runs straight on past the segment's end, so at a corner it stuck out as a spur
    // (the wider the stroke, the longer). A cap is only for the run's ends (a joint's cap lies over the next segment, drawn in
    // the same colour), so past a short stretch (about a mitre's length) it draws no wire and leaves what is under it:
    // the neighbour's own wire, which a straight joint needs kept
    if (wire > 0.0 && v_wire_dash >= 0.0 && past > 0.5 * v_wire.w + v_wire_hw) discard;
    c = mix(c, v_wire.rgb, wire);
  }
  if (bandA > 0.0) {
    c = mix(pale, c, inMid);
    a = max(midA, a0 * bandA);
  }
  // T-3378: a built busway's road: its kerbs solid, between them see-through, so a bus line under it shows; its dashes solid
  if (strokeFlag(ROAD)) {
    float kerb = max(1.0, 0.15 * v_cap.w);
    float k = clamp(abs(v_cap.z) - (v_cap.w - kerb) + 0.5, 0.0, 1.0);
    // Zoomed out, fade the kerbs before they cover the bus line.
    a *= strokeFlag(KERBS) ? k * smoothstep(kerb, 2.0 * kerb, v_cap.w) : max(max(0.3, k), wire);
  }
  // A see-through edge goes to the back, or a faster track's round cap would leave a hole in the next stroke along.
  if (u_paint == 2) // view: trackOverlay
    gl_FragDepth = a * picked < max(v_alpha - 0.004, 0.004) ? 1.0 : 1.0 - float(unpackSpeedOver(v_stroke_flags)) / 8192.0;
  // The depth test lets a pixel take the roads once, at the strongest bit covering it. In steps, so that
  // interpolation noise can't let a second equal bit through; a bit that draws nothing must write no depth.
  if (u_roads == 1) {
    if (a * picked <= 0.0) discard;
    gl_FragDepth = 1.0 - max(1.0, floor(a * picked * 64.0 + 0.5)) / 64.0;
  }
  o = vec4(c * a, a) * picked;
}`;

// Stations (T-144, T-189, T-217): a platform is a band along its track at its true length, bent as
// the track bends, white with a dark rim; zoomed out a dot, one a station (T-313). The quad is laid
// out in the platform's frame at its middle (along the track there, across towards the side it
// bends to) and the fragment shader measures the distance from the band (SHAPE_GLSL). Stations
// drawn over each other make one white shape with one outline round it (T-217): every station's dark shape is drawn first (u_layer 0), then every station's white
// inside its rim (u_layer 1), so a rim inside another station is painted over; then the riders
// waiting on each platform (u_layer 2, T-219). Selected ones are drawn in a pass of their own, after
// the others (u_pass), over one outline and glow round all of them (SEL_FS).
export const STATION_VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform vec2 u_radius;   // dot radius, ordinary and transfer (px)
uniform float u_line;    // a line's width (px): a station covers the lines through it
uniform float u_ring;    // its dark rim (px)
uniform float u_boxes;   // 1: platforms along the track; 0: dots (zoomed out)
uniform highp int u_no_bp; // 1: blueprint stations are not drawn (Settings' Show blueprints)
uniform vec3 u_fixed;   // half width and local units per px at BOX_WIDTH_ZOOM, drawn half pitch now (px)
uniform highp int u_pass; // stations: 0 every one but the selected, 1 the selected only
uniform highp int u_layer; // 0 the dark shape, 1 the white inside the rim, 2 riders waiting (T-219)
uniform highp int u_room; // 1: the waiting rooms joined to the boxes instead (T-1416)
uniform highp int u_bld;  // T-2219: 1 only stations in no station building, 2 only those in one, 0 all
uniform float u_pixel;
in vec3 a_st;
in vec2 a_axis;          // half the platform along its track at its middle, local units
in vec4 a_shape;         // the platform's middle from the node (xy), half the turn along it (z, not read), half its true width (w), local units
in float a_sel;          // 1 drawn selected, -1 not drawn (hidden, T-3420)
in vec4 a_crowd;         // riders waiting (T-219): how full the platform's + and - side is (0-1),
                         // and whether that side is full (zw)
in vec2 a_dcrowd;        // zoomed out (T-228): the station's fullest platform side, 0-1, and 1 if
                         // it is full
in float a_idx;          // T-1763: canonical station index (for u_stline and u_hot_st when gathered)
in float a_tracks;       // the middle of its tracks across from its box's middle, local units; unset (0) where no riders are drawn
uniform highp sampler2D u_stline; // RG32F, per station ${PLATFORM_POINTS} texels: its track's centre line from the node (T-254)
out vec2 v_p;            // in the platform's frame at its middle, px
flat out vec3 v_size;    // half length, half width; 1 a waiting room, 3 a terminal
flat out float v_dot;    // the dot's radius, 0 for a platform
flat out float v_alpha;
flat out vec4 v_crowd;
flat out vec4 v_scr;     // a dot's frame on the screen (T-553): where its x and y axes point, as
                         // (x.x, y.x, x.y, y.y) with the screen's y up, so a pie can start at 12 o'clock
flat out float v_lane;   // 1 on double track: a platform each side of its two tracks close in (T-658); 2 with passing tracks (T-2249);
                         // a one-platform station (T-3332, T-5891): +3 or -3, its platform's side
flat out vec2 v_bulge;   // a one-platform station's bulge: how far it sticks out and its half length, px, 0 none
flat out float v_tracks; // the middle of its tracks across from its drawn box's middle, px
flat out float v_corner; // how far its box's corners are rounded, px
uniform highp int u_hot_st[${HOT_STATIONS}]; // the hovered stations (T-730), u_hot_n of them
uniform highp int u_hot_n;
flat out float v_hot;
// for the fragment shader's centre line (T-254, T-3192): the station's node (local units) and its
// platform's middle on the screen (px, y up), and the station's index in u_stline; -1 a straight
// line v_size.x either side of the middle
${CENTRE_VARS("out")}
${CENTRE_GLSL}
${BOX_HW_GLSL}
${CORNER_GLSL}
${DOT_GLSL}
${CENTRE_AT_GLSL}
${ANNEX_GLSL}
void main() {
  int stIdx = int(a_idx + 0.5);
  v_hot = 0.0;
  for (int k = 0; k < ${HOT_STATIONS}; k++) if (k < u_hot_n && u_hot_st[k] == stIdx) v_hot = 1.0;
  // T-3420: a hidden station (a_sel -1) is not drawn
  if (a_sel < -0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  v_dot = 0.0;
  v_bulge = vec2(0.0);
  v_scr = vec4(1.0, 0.0, 0.0, 1.0);
  v_crowd = a_crowd;
  int flags = int(a_st.z + 0.5);
  v_lane = (flags & 16) != 0 ? 1.0 : 0.0;
  v_alpha = (flags & 8) != 0 ? 0.3 : (flags & 2) != 0 ? 0.6 : 1.0; // 8: a blueprint switched off (T-333)
  vec2 half_vp = u_viewport * 0.5;
  vec2 corner = vec2(float(gl_VertexID & 1) * 2.0 - 1.0, gl_VertexID < 2 ? -1.0 : 1.0);
  bool boxes = u_boxes > 0.5;
  bool sel = a_sel > 0.5;
  bool noCrowd = !boxes || (flags & 2) != 0 || max(a_crowd.x, a_crowd.y) <= 0.0;
  bool noAnnex = u_room > 0 && (!boxes || (flags & ${ST_ROOM}) == 0);
  bool inBld = (flags & ${ST_BUILDING}) != 0;
  if ((u_no_bp == 1 && (flags & 2) != 0) || (u_pass == 1) != sel || (u_layer == 2 && noCrowd) || noAnnex || (u_bld == 1 && inBld) || (u_bld == 2 && !inBld)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  // zoomed out a dot's pie is its platforms' crowd (T-228, T-553): the fullest side's share, and
  // whether it is full
  if (!boxes) v_crowd = vec4(a_dcrowd, 0.0, 0.0);
  // T-3540, T-5891: a one-platform station's riders, both ways' on single track, fill it as its fuller side (as its dot is)
  else if ((flags & ${ST_ONE}) != 0) v_crowd = vec4(vec2(max(a_crowd.x, a_crowd.y)), vec2(max(a_crowd.z, a_crowd.w)));
  vec2 mid = a_st.xy + a_shape.xy;
  vec4 c = project(mid);
  vec4 e = project(mid + a_axis);
  vec4 q = project(mid + vec2(-a_axis.y, a_axis.x));
  vec2 cs = c.xy / c.w * half_vp;
  vec2 axis = e.xy / e.w * half_vp - cs, nrm = q.xy / q.w * half_vp - cs;
  float len = length(axis);
  vec2 along = len > 1e-6 ? axis / len : vec2(1.0, 0.0);
  vec2 across = length(nrm) > 1e-6 ? normalize(nrm) : vec2(-along.y, along.x);
  v_scr = vec4(along.x, across.x, along.y, across.y);
  float axisLoc = length(a_axis);
  // a box is as wide on the ground as a plain line and its rim are at BOX_WIDTH_ZOOM less a
  // quarter, whatever lines are drawn wider (T-239), so its length and width scale together and
  // it keeps one shape from there in; further out it keeps that width on screen (T-553)
  float perLoc = axisLoc > 1e-9 ? len / axisLoc : 0.0;
  float mPx = kAt(mid.y) * perLoc;
  float neg = boxSidePx(a_shape.w * perLoc, perLoc, mPx, flags, ${ST_OPEN_NEG}, boxes);
  float posSide = boxSidePx(a_shape.w * perLoc, perLoc, mPx, flags, ${ST_OPEN_POS}, boxes);
  float hw = 0.5 * (posSide + neg);
  vec2 boxOrigin = cs - across * (0.5 * (posSide - neg));
  v_tracks = a_tracks * perLoc - 0.5 * (posSide - neg);
  v_corner = cornerOf(flags, hw);
  float hl = max(len, hw);
  // zoomed out every station is its own dot at its platform's middle (T-313)
  if (!boxes) v_dot = dotRadius(flags, u_radius, u_line, u_ring, u_pixel);
  float lo, hi, xl, xh;
  // the quad's offset from the platform's middle and its axes on screen (a waiting room's own)
  vec2 shift = vec2(0.0), ra = along, rn = across;
  v_at = vec4(a_st.xy, boxOrigin);
  v_inst = -1;
  if (v_dot > 0.0) {
    v_size = vec3(hl, hw, 0.0);
    lo = -v_dot - 1.0;
    hi = v_dot + 1.0;
    xl = -v_dot - 1.0;
    xh = v_dot + 1.0;
  } else {
    // the track's own line along the platform (T-254, Anita: "ideally we actually fit the
    // track"), in the frame at the middle; the band is hw either side of it, the quad round it
    vec2 q[${PLATFORM_POINTS}];
    float total = 0.0;
    vec2 mn = vec2(1e20), mx = vec2(-1e20);
    v_inst = stIdx;
    for (int i = 0; i < ${PLATFORM_POINTS}; i++) {
      q[i] = centrePoint(stIdx, i, a_st.xy, boxOrigin, along, across);
      if (i > 0) total += length(q[i] - q[i - 1]);
      mn = min(mn, q[i]);
      mx = max(mx, q[i]);
    }
    hl = max(0.5 * total, hw);
    // never shorter than it is wide: the end stretches carry on
    float ext = hl - 0.5 * total;
    v_size = vec3(hl, hw, 0.0);
    // T-3332, T-5891: a one-platform station's bulge at the middle on its platform's side, its depth a share of its
    // box's true width (stationGeometry.ts stationShape; the quad keeps room for it)
    float room = hw;
    if ((flags & ${ST_ONE}) != 0) {
      float depth = ${(2 * ONE_BULGE_SHARE).toFixed(2)} * a_shape.w * perLoc;
      v_bulge = vec2(depth, ${ONE_BULGE_K.toFixed(2)} * hl);
      v_lane = (flags & ${ST_ONE_NEG}) != 0 ? -3.0 : 3.0;
      room = hw + depth;
    }
    lo = mn.y - room - ext - 1.0;
    hi = mx.y + room + ext + 1.0;
    xl = mn.x - room - ext - 1.0;
    xh = mx.x + room + ext + 1.0;
    // a terminal's buffer stop end is drawn thick (T-1416, T-1527, the fragment shader)
    if ((flags & ${ST_TERMINAL}) != 0 && (flags & ${ST_BUFFER}) != 0) {
      v_size.z = 3.0;
      lo -= ${TERMINAL_EAR.toFixed(2)} * u_ring;
      hi += ${TERMINAL_EAR.toFixed(2)} * u_ring;
    }
    if (u_room > 0) {
      // T-1416: the waiting room, joined to the box's side at its middle, its inner edge inside the
      // box's rim so the two are one white shape with one outline, on the side facilityPlace.ts
      // picked (T-1528). As stationGeometry.ts stationAnnexes. Its riders stand in it from its
      // middle out (T-219's fill).
      vec2 qm = q[${PLATFORM_POINTS >> 1}];
      vec2 dl = q[${(PLATFORM_POINTS >> 1) + 1}] - q[${(PLATFORM_POINTS >> 1) - 1}];
      dl = length(dl) > 1e-6 ? normalize(dl) : vec2(1.0, 0.0);
      vec2 nl = vec2(-dl.y, dl.x);
      if (nl.y * ((flags & ${ST_FLIP}) != 0 ? 1.0 : -1.0) < 0.0) nl = -nl;
      float d = annexHalfWidth(perLoc, mPx), l = annexHalfLength(mPx, d);
      float edge = min(min(dot(centreAt(q, -l) - qm, nl), dot(centreAt(q, 0.0) - qm, nl)), dot(centreAt(q, l) - qm, nl));
      vec2 rc = qm + nl * annexOffset(edge + hw, d, u_ring, u_pixel);
      shift = along * rc.x + across * rc.y;
      ra = along * dl.x + across * dl.y;
      rn = along * nl.x + across * nl.y;
      v_scr = vec4(ra.x, rn.x, ra.y, rn.y);
      v_inst = -1;
      v_size = vec3(l, d, float(u_room));
      lo = -d - 1.0;
      hi = d + 1.0;
      xl = -l - 1.0;
      xh = l + 1.0;
      v_lane = 0.0;
      v_bulge = vec2(0.0);
      v_corner = 0.0;
      v_crowd = vec4(vec2(max(a_crowd.x, a_crowd.y)), vec2(max(a_crowd.z, a_crowd.w)));
    }
  }
  v_p = vec2(corner.x < 0.0 ? xl : xh, corner.y < 0.0 ? lo : hi);
  c.xy += (shift + ra * v_p.x + rn * v_p.y) / half_vp * c.w;
  gl_Position = c;
}`;

// A link's bridge (T-217): a straight box between the two platforms' nearest points, as thin as
// BRIDGE_HALF_PX on the ground with the station rim along it, drawn with the stations' layers so it
// joins their white shape. Zoomed out the same program draws the connectors between dots (T-313).
export const BRIDGE_VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform float u_ring;
uniform float u_bridge;  // the white's half width, local units
uniform highp int u_pass;
uniform highp int u_no_bp; // 1: links to a blueprint station are not drawn
in vec4 a_ends;          // its two ends, local units
in vec2 a_bflag;         // drawn selected (both stations are), faded (either is a blueprint)
in float a_idx;          // canonical bridge/connector index (for u_hot_st when culled/gathered)
out vec2 v_p;
flat out vec3 v_size;
flat out float v_dot;
flat out float v_alpha;
flat out vec4 v_crowd;
flat out vec4 v_scr;
flat out float v_lane;
flat out vec2 v_bulge;
flat out float v_tracks;
flat out float v_corner;
uniform highp int u_hot_st[${HOT_STATIONS}]; // the bridges between hovered stations (T-730)
uniform highp int u_hot_n;
flat out float v_hot;
${CENTRE_VARS("out")}
void main() {
  int bIdx = int(a_idx + 0.5);
  v_hot = 0.0;
  for (int k = 0; k < ${HOT_STATIONS}; k++) if (k < u_hot_n && u_hot_st[k] == bIdx) v_hot = 1.0;
  v_dot = 0.0;
  v_lane = 0.0;
  v_bulge = vec2(0.0);
  v_tracks = 0.0;
  v_corner = 0.0;
  v_scr = vec4(1.0, 0.0, 0.0, 1.0);
  v_crowd = vec4(0.0);
  v_alpha = a_bflag.y > 0.5 ? 0.6 : 1.0;
  vec2 half_vp = u_viewport * 0.5;
  vec4 c0 = project(a_ends.xy), c1 = project(a_ends.zw);
  vec4 cx = project(a_ends.xy + vec2(u_bridge, 0.0));
  vec2 s0 = c0.xy / c0.w * half_vp, s1 = c1.xy / c1.w * half_vp;
  float len = length(s1 - s0);
  if ((u_pass == 1) != (a_bflag.x > 0.5) || len < 1e-3 || (u_no_bp == 1 && a_bflag.y > 0.5)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 u = (s1 - s0) / len, n = vec2(-u.y, u.x);
  float hw = length(cx.xy / cx.w * half_vp - s0) + u_ring, hl = 0.5 * len;
  v_size = vec3(hl, hw, 0.0);
  // a straight centre line (the stations' polyline frame, T-254)
  v_at = vec4(0.0);
  v_inst = -1;
  vec2 corner = vec2(float(gl_VertexID & 1) * 2.0 - 1.0, gl_VertexID < 2 ? -1.0 : 1.0);
  v_p = corner * vec2(hl + 1.0, hw + 1.0);
  vec4 c = project(0.5 * (a_ends.xy + a_ends.zw));
  c.xy += (u * v_p.x + n * v_p.y) / half_vp * c.w;
  gl_Position = c;
}`;

export const STATION_FS = `#version 300 es
precision highp float;
uniform float u_ring;
uniform vec3 u_ink;
uniform vec3 u_bad;
uniform vec3 u_crowd_rgb;
uniform vec3 u_bp_mid;
uniform vec3 u_bp_rail;
uniform highp int u_layer;
uniform highp int u_pass;
uniform vec4 u_fade;     // T-5748: with track selected, the stations not selected mixed this much (w) towards the casing's colour (rgb)
uniform float u_tint;    // 1: dots show their crowds as pies (T-228, T-553)
uniform float u_mask;    // 1: the white only marks the stencil (the track drawn through it, T-236)
uniform vec2 u_lanes;    // T-658: 4 m in px, and half a single track's drawn width (px)
uniform vec2 u_viewport;
uniform highp sampler2D u_stline;
${PROJECT_GLSL}
in vec2 v_p;
flat in vec3 v_size;
flat in float v_dot;
flat in float v_alpha;
flat in vec4 v_crowd;
flat in vec4 v_scr;
flat in float v_lane;
flat in vec2 v_bulge;
flat in float v_tracks;
flat in float v_corner;
flat in float v_hot;
${CENTRE_VARS("in")}
${CENTRE_GLSL}
out vec4 o;
${SHAPE_GLSL}
void main() {
  bool bp = v_alpha > 0.45 && v_alpha < 0.99;
  // along and across the platform's own centre line (T-254), as the vertex shader has it; a dot's own frame
  vec2 f = v_p;
  if (v_dot <= 0.0) {
    ${qFill((j) => `v_inst < 0 ? vec2(-v_size.x + 2.0 * v_size.x * ${j}.0 / ${(PLATFORM_POINTS - 1).toFixed(1)}, 0.0) : centrePoint(v_inst, ${j}, v_at.xy, v_at.zw, v_scr.xz, v_scr.yw)`)}
    f = polyFrame(v_p, q);
  }
  float d = v_dot > 0.0 ? length(v_p) - v_dot : boxSdf(f, v_size.xy, v_corner);
  // T-3332: the bulge on a one-platform station's side, a box from the box's far edge out
  if (v_dot <= 0.0 && v_bulge.x > 0.0) {
    float bl = v_bulge.y;
    d = min(d, boxSdf(vec2(f.x, f.y - sign(v_lane) * 0.5 * v_bulge.x), vec2(bl, v_size.y + 0.5 * v_bulge.x), 0.0));
  }
  float inner = clamp(0.5 - d - u_ring, 0.0, 1.0);
  // T-1416, T-1527: a terminal's buffer stop, the platform's -axis end where the track ends, is a
  // dark bar wider than the box so it shows past a train standing in it; v_size.z 1 a waiting
  // room, 3 a buffer stop
  bool terminal = v_dot <= 0.0 && v_size.z > 2.5;
  float cap = terminal ? ${TERMINAL_CAP.toFixed(2)} * u_ring : u_ring;
  if (terminal) {
    inner *= clamp(f.x + v_size.x - cap + 0.5, 0.0, 1.0);
    d = min(d, boxSdf(vec2(f.x + v_size.x - 0.5 * cap, f.y), vec2(0.5 * cap, v_size.y + ${TERMINAL_EAR.toFixed(2)} * u_ring), 0.0));
  }
  float outer = clamp(0.5 - d, 0.0, 1.0);
  if (u_layer == 0) {
    // the whole shape dark, painted white inside the rim next; a blueprint (faded to 0.6, T-2930)
    // is blueprint track's blue: a dark blue rim round a light blue fill
    float a = (v_alpha < 0.99 && !bp ? outer - inner : outer) * (bp ? 1.0 : v_alpha);
    o = vec4(mix(bp ? u_bp_rail : u_ink, vec3(1.0), ${HOT_RIM_MIX} * v_hot) * a, a);
  } else if (u_layer == 1) {
    // marking where the track is drawn over the station (T-236): the white's inside, no colour
    if (u_mask > 0.5) {
      if (inner < 0.5 || v_dot > 0.0) discard;
      o = vec4(0.0);
      return;
    }
    float a = inner * (bp ? 1.0 : v_alpha);
    // a dot (zoomed out) shows its platforms' crowd as a pie (T-228, T-553): the white fills
    // clockwise from 12 o'clock with the crowd grey by the fullest side's share, red once full
    vec3 col = bp ? u_bp_mid : vec3(1.0);
    float share = clamp(v_crowd.x, 0.0, 1.0);    if (v_dot > 0.0 && u_tint > 0.5 && share > 0.0) {
      vec2 s = vec2(dot(v_p, v_scr.xy), dot(v_p, v_scr.zw));
      float turn = atan(s.x, s.y);
      if (turn < 0.0) turn += 6.2831853;
      float r = length(s);
      float cover = share > 0.995 ? 1.0 : clamp(share * 6.2831853 * r - turn * r + 0.5, 0.0, 1.0) * clamp(turn * r + 0.5, 0.0, 1.0);
      col = mix(col, v_crowd.y > 0.5 ? u_bad : u_crowd_rgb, cover);
    }
    o = vec4(col * a, a);
  } else {
    // riders waiting (T-219): each side's half of the platform fills from its middle outwards, as
    // far as its share of the room to stand there, like a train's gauge; red once full (T-559);
    // right up to the rim (T-1121)
    vec2 p = f;
    float reach = v_size.x - (terminal && p.x < 0.0 ? cap : u_ring);
    // on double track (T-658) each side's riders stand on their own platform, from its track's outer edge, where that
    // track is drawn (2 m off the middle of the two), out to the rim: the + side's trains travel along the axis, keeping right, so
    // their track and platform are on the + side
    // a one-platform station (T-3332): its one platform's riders over the whole of its box
    bool one = abs(v_lane) > 2.5;
    vec4 cr = !one ? v_crowd : v_lane < 0.0 ? v_crowd.yyww : v_crowd.xxzz;
    float tl = one ? 0.0 : min(v_lane, 1.0);
    float yin = tl * (0.5 * u_lanes.x + u_lanes.y), y = p.y - v_tracks;
    float ap = inner * clamp(y - yin + 0.5, 0.0, 1.0) * clamp(cr.x * reach - abs(p.x) + 0.5, 0.0, 1.0);
    float am = inner * clamp(0.5 - y - yin, 0.0, 1.0) * clamp(cr.y * reach - abs(p.x) + 0.5, 0.0, 1.0);
    o = vec4((cr.z > 0.5 ? u_bad : u_crowd_rgb) * ap + (cr.w > 0.5 ? u_bad : u_crowd_rgb) * am, ap + am);
  }
  if (u_pass == 0) o.rgb = mix(o.rgb, u_fade.rgb * o.a, u_fade.w);
}`;

// T-5092: faint platform rectangles inside zoomed-in station boxes, matching each station's actual
// side/island layout along its curved centre line (u_stline), drawn inside the station box stencil
// under crowds and tracks.
export const PLATFORM_VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform float u_ring;
uniform vec3 u_fixed;
uniform highp int u_pass;
uniform highp int u_no_bp;
uniform float u_pixel;
uniform vec2 u_track_w; // single-track drawn half width, unspread double-track outer edge (px)
uniform highp sampler2D u_stline;
uniform highp sampler2D u_offsets;
in vec3 a_st;
in vec2 a_axis;
in vec4 a_shape;
in vec4 a_plat;         // station index, packed mode (0-4) | (use0 << 3) | (use1 << 5), p0, p1
in float a_sel;
out float v_u;
out float v_s;
out float v_w;
flat out float v_len;
flat out float v_dpr;
flat out float v_alpha;
flat out int v_mode;
flat out ivec2 v_use;
vec2 stripEdges(int mode, vec2 p, float perLoc, float neg, float posSide) {
  float gap = 0.75 * u_pixel;
  float rimGap = u_ring + 2.0 * u_pixel;
  float singleH = u_track_w.x, dblOut = u_track_w.y;
  float y0 = 0.0, y1 = 0.0;
  if (mode == 0) {
    y0 = max(p.x * perLoc + singleH + gap, -neg + rimGap);
    y1 = min(p.y * perLoc - singleH - gap, posSide - rimGap);
  } else if (mode == 1) {
    float a = p.x * perLoc + singleH + gap, b = p.y * perLoc - singleH - gap;
    y0 = max(a, -neg + rimGap);
    y1 = min(a + 0.55 * max(0.0, b - a), posSide - rimGap);
  } else if (mode == 2) {
    float a = p.x * perLoc + singleH + gap, b = p.y * perLoc - singleH - gap;
    y1 = min(b, posSide - rimGap);
    y0 = max(b - 0.55 * max(0.0, b - a), -neg + rimGap);
  } else if (mode == 3) {
    if (p.y < 0.0) { y0 = -neg + rimGap; y1 = p.x * perLoc - singleH - gap; }
    else { y0 = p.x * perLoc + singleH + gap; y1 = posSide - rimGap; }
  } else {
    float dir = p.y;
    float trackEdge = p.x > 0.5 ? singleH : dblOut;
    float outerEdge = (dir < 0.0 ? neg : posSide) - rimGap;
    if (dir < 0.0) { y0 = -outerEdge; y1 = -trackEdge - gap; }
    else { y0 = trackEdge + gap; y1 = outerEdge; }
  }
  return vec2(y0, y1);
}
${CENTRE_GLSL}
${BOX_HW_GLSL}
void main() {
  if (a_sel < -0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  int flags = int(a_st.z + 0.5);
  bool sel = a_sel > 0.5;
  if ((u_no_bp == 1 && (flags & 2) != 0) || (u_pass == 1) != sel) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 half_vp = u_viewport * 0.5;
  vec2 mid = a_st.xy + a_shape.xy;
  vec4 c = project(mid);
  vec4 e = project(mid + a_axis);
  vec4 q = project(mid + vec2(-a_axis.y, a_axis.x));
  vec2 cs = c.xy / c.w * half_vp;
  vec2 axis = e.xy / e.w * half_vp - cs, nrm = q.xy / q.w * half_vp - cs;
  float len = length(axis);
  vec2 along = len > 1e-6 ? axis / len : vec2(1.0, 0.0);
  vec2 across = length(nrm) > 1e-6 ? normalize(nrm) : vec2(-along.y, along.x);
  float axisLoc = length(a_axis);
  float perLoc = axisLoc > 1e-9 ? len / axisLoc : 0.0;
  float mPx = kAt(mid.y) * perLoc;
  float neg = boxSidePx(a_shape.w * perLoc, perLoc, mPx, flags, ${ST_OPEN_NEG}, true);
  float posSide = boxSidePx(a_shape.w * perLoc, perLoc, mPx, flags, ${ST_OPEN_POS}, true);
  int packed = int(a_plat.y);
  int mode = packed & 7;
  vec2 edges = stripEdges(mode, a_plat.zw, perLoc, neg, posSide);
  if (edges.y - edges.x < 0.75 * u_pixel) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  int idx = gl_VertexID >> 1;
  int row = packed >> 7;
  if (row > 0) {
    int t = (row - 1) * ${PLATFORM_POINTS} + idx;
    vec2 shift = texelFetch(u_offsets, ivec2(t % ${TEX_W}, t / ${TEX_W}), 0).xy;
    edges = stripEdges(mode, a_plat.zw + shift, perLoc, neg, posSide);
    if (edges.y < edges.x) edges = vec2((edges.x + edges.y) * 0.5);
  }
  int side = gl_VertexID & 1;
  int stIdx = int(a_plat.x + 0.5);
  vec2 qCur = centrePoint(stIdx, idx, a_st.xy, cs, along, across);
  vec2 qPrev = idx > 0 ? centrePoint(stIdx, idx - 1, a_st.xy, cs, along, across) : qCur;
  vec2 qNext = idx + 1 < ${PLATFORM_POINTS} ? centrePoint(stIdx, idx + 1, a_st.xy, cs, along, across) : qCur;
  vec2 tang = qNext - qPrev;
  tang = length(tang) > 1e-6 ? normalize(tang) : vec2(1.0, 0.0);
  vec2 nrmL = vec2(-tang.y, tang.x);
  vec2 pos = qCur + nrmL * edges[side];
  bool terminal = (flags & ${ST_TERMINAL}) != 0 && (flags & ${ST_BUFFER}) != 0;
  if (idx == 0) {
    float seg = length(qNext - qCur);
    pos += tang * min((terminal ? ${TERMINAL_CAP.toFixed(2)} * u_ring : u_ring) + 3.5 * u_pixel, 0.85 * seg);
  } else if (idx == ${PLATFORM_POINTS - 1}) {
    float seg = length(qCur - qPrev);
    pos -= tang * min(u_ring + 3.5 * u_pixel, 0.85 * seg);
  }
  v_u = float(side);
  v_s = (float(idx) / float(${PLATFORM_POINTS - 1}) * 2.0 - 1.0) * (len / u_pixel);
  v_w = edges.y - edges.x;
  v_len = len / u_pixel;
  v_dpr = u_pixel;
  v_alpha = (flags & 8) != 0 ? 0.3 : 1.0;
  v_mode = mode;
  v_use = ivec2((packed >> 3) & 3, (packed >> 5) & 3);
  c.xy += (along * pos.x + across * pos.y) / half_vp * c.w;
  gl_Position = c;
}`;

export const PLATFORM_FS = `#version 300 es
precision highp float;
uniform int u_step;
uniform vec3 u_rgb;
uniform float u_alpha;
in float v_u;
in float v_s;
in float v_w;
flat in float v_len;
flat in float v_dpr;
flat in float v_alpha;
flat in int v_mode;
flat in ivec2 v_use;
out vec4 o;
// T-4998: chevron on a platform edge set to boarding only (toward track) or disembarking only (away)
float chevronCov(float s, float y, float yC, float dir, float band, float lenCss, float dpr) {
  float fade = smoothstep(2.2, 3.5, band);
  if (fade <= 0.0) return 0.0;
  float ch = clamp(band * 0.26, 1.0, 2.8);
  float cw = ch * 1.65;
  float th = clamp(ch * 0.34, 0.55, 0.95);
  float stepS = max(24.0, cw * 5.0);
  float xs = mod(s + 0.5 * stepS, stepS) - 0.5 * stepS;
  if (abs(s - xs) + cw > lenCss - max(7.0, cw * 1.8)) return 0.0;
  vec2 pa = vec2(abs(xs), (y - yC) * dir) - vec2(0.0, ch);
  vec2 ba = vec2(cw, -2.0 * ch);
  float t = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
  float d = length(pa - ba * t);
  return fade * clamp((th - d) * dpr + 0.5, 0.0, 1.0);
}
void main() {
  float aa = clamp(min(v_u, 1.0 - v_u) * v_w + 0.5, 0.0, 1.0);
  float a = u_alpha * v_alpha * aa;
  if (u_step < 2) {
    if ((u_step == 0) != (aa >= 1.0)) discard;
  } else {
    if (v_use.x <= 0 && v_use.y <= 0) discard;
    float W = v_w / v_dpr;
    float y = v_u * W;
    float band = v_mode == 0 ? 0.5 * W : W;
    float cov = 0.0;
    if (v_use.x > 0) {
      float yC = v_mode == 0 ? 0.25 * W : 0.5 * W;
      float dir = v_use.x == 1 ? -1.0 : 1.0;
      cov = max(cov, chevronCov(v_s, y, yC, dir, band, v_len, v_dpr));
    }
    if (v_use.y > 0) {
      float yC = v_mode == 0 ? 0.75 * W : 0.5 * W;
      float dir = v_use.y == 1 ? 1.0 : -1.0;
      cov = max(cov, chevronCov(v_s, y, yC, dir, band, v_len, v_dpr));
    }
    if (cov <= 0.0) discard;
    float markA = min(1.0, u_alpha * 4.5) * v_alpha * aa;
    // Over the base alpha a, this gives mix(a, markA, cov).
    a = cov * (markA - a) / (1.0 - a);
  }
  o = vec4(u_rgb * a, a);
}`;

// The selected stations' outline and glow (T-189), round their union (T-217): one quad over all of
// them, each pixel's distance the nearest shape's, so platforms and bridges drawn as one shape get
// one outline. The shapes are the CPU twins (stationGeometry.ts) in CSS px, 3 texels each.
export const SEL_VS = `#version 300 es
precision highp float;
uniform vec4 u_bbox;     // CSS px, y down: left, top, right, bottom
uniform vec2 u_css;      // the canvas, CSS px
void main() {
  vec2 corner = vec2(float(gl_VertexID & 1), gl_VertexID < 2 ? 0.0 : 1.0);
  vec2 s = mix(u_bbox.xy, u_bbox.zw, corner);
  gl_Position = vec4(s.x / u_css.x * 2.0 - 1.0, 1.0 - s.y / u_css.y * 2.0, 0.0, 1.0);
}`;

export const SEL_FS = `#version 300 es
precision highp float;
uniform highp sampler2D u_shapes; // per shape SEL_STRIDE texels: middle, along; across, half length, half width; dot radius; its centre line in its frame (T-254)
uniform int u_count;
uniform float u_dpr;
uniform float u_height;  // the canvas, device px
uniform vec3 u_ink;
uniform float u_outline; // CSS px
uniform float u_glow;
out vec4 o;
${SHAPE_GLSL}
void main() {
  vec2 p = vec2(gl_FragCoord.x, u_height - gl_FragCoord.y) / u_dpr;
  float d = 1e9;
  for (int i = 0; i < u_count; i++) {
    int k = i * ${SEL_STRIDE};
    vec4 a = texelFetch(u_shapes, ivec2(k, 0), 0);
    vec4 b = texelFetch(u_shapes, ivec2(k + 1, 0), 0);
    vec4 c2 = texelFetch(u_shapes, ivec2(k + 2, 0), 0);
    float dotR = c2.x;
    vec2 r = p - a.xy;
    if (dotR > 0.0) { d = min(d, length(r) - dotR); continue; }
    // nowhere nearer than its middle's distance less its half length and width: skip the line
    if (length(r) - max(b.z, c2.z) - max(b.w, c2.w + abs(c2.y)) > d) continue;
    // its own centre line (T-254)
    ${Array.from({ length: QV }, (_, i) => `vec4 t${i} = texelFetch(u_shapes, ivec2(k + ${3 + i}, 0), 0);`).join("\n    ")}
    ${qFill((j) => `t${j >> 1}.${j & 1 ? "zw" : "xy"}`)}
    vec2 pf = polyFrame(vec2(dot(r, a.zw), dot(r, b.xy)), q);
    // (the last point's texel has room for how far its corners are rounded)
    d = min(d, boxSdf(pf, b.zw, t${QV - 1}.z));
    // T-3332: a one-track station's bulge: its middle across (y), half length (z), half width (w)
    if (c2.w > 0.0) d = min(d, boxSdf(vec2(pf.x, pf.y - c2.y), c2.zw, 0.0));
  }
  float line = clamp(u_outline + 0.5 - d, 0.0, 1.0);
  float t = clamp((d - u_outline) / u_glow, 0.0, 1.0);
  float s = max(line, 0.35 * (1.0 - t) * (1.0 - t));
  o = vec4(u_ink * s, s);
}`;

// Shared by the draw shader and the transform-feedback probe, so the probe checks the very
// arithmetic that positions the trains on screen.
const POS_GLSL = `
uniform float u_time;        // game seconds since the render epoch
uniform highp sampler2D u_phases;  // RGBA32F: t, s, v, a
uniform highp sampler2D u_meta;    // RGBA32F, the profile table (profiles.ts metaAt)
uniform highp sampler2D u_samples; // RG32F: run 0 of each line, x/y local units
uniform highp sampler2D u_lines;   // RGBA32F per line: first sample, count, length m, step m
uniform highp sampler2D u_bend_at; // R32F per sample: its bend points' first times 32 plus their count (T-4075, network.ts bendAt)
uniform highp sampler2D u_bends;   // RGBA32F: x, y and side offsets from linear interpolation
uniform highp sampler2D u_lane_tex; // width ramp, metres left to its line's stroke, 0, metres left to rail
uniform int u_back_base;           // T-3250: lines in the table (0 none); row base + line is that line's return run on its own way back, where it has one
uniform highp sampler2D u_tail;    // T-7086, T-6477: RG32F, per-line headers (throats, partner ways, end walks) then way/walk points (lineTails.ts)
uniform int u_tail_rows;           // how many lines the header is laid out for, 0 none
in vec2 a_trip;              // profile, departure - epoch (s)
in float a_end;              // drawn until - epoch (s): standing at the terminal for its next departure (T-206)
in float a_lag;              // drawn this many seconds behind its timetable (T-1965, trainGuard.ts)
in vec4 a_bay;               // where it stands at its ends (T-2980, terminalBays.ts \`assignBays\`)

ivec2 tc(int i, int w) { return ivec2(i % w, i / w); }

// set by trainDist: how far through a stand after its first stop the train is (0-1), else -1
float g_stand = -1.0;
// set by trainDist: a return run drawn along its own way back (T-3250), as a run 0 of its own row
bool g_own = false;
// set by trainDist: how far ahead of its run's end a train is, what its distance to its own rail is multiplied by, and how far it
// has turned: none but for a cabin going round an end (\`roundEnd\`)
vec3 g_round = vec3(0.0, 1.0, 0.0);
${TRAIN_EVAL_GLSL(TEX_W, LINES_W)}
${TRAIN_ROW_GLSL(TEX_W, LINES_W)}`;

export const TRAIN_VS = `#version 300 es
precision highp float;
precision highp int;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform float u_px_per_unit;
uniform vec2 u_min_px;      // minimum length, width in px
uniform bool u_detail;
uniform float u_dpr;
uniform highp sampler2D u_cars;
uniform highp sampler2D u_line_colours;
uniform highp sampler2D u_fill;  // RG32F per sample: how full run 0's and run 1's trains are (T-084)
uniform highp sampler2D u_loads;   // R32F: riders aboard each trip of the hour per stretch (T-164)
uniform highp sampler2D u_stretch; // R32F per sample: its stop-to-stop stretch, run 0's numbering; -1 none
uniform int u_sel_line;            // stop editing (T-233): the edited line's trains stay as they are,
uniform int u_sel_n;               // T-1812: and a selected group's lines
uniform int u_sel_set[${SEL_SET_MAX}];
uniform float u_dim;               // the others' share of full strength
uniform vec2 u_sel_trip;           // the selected train (T-242): profile, departure - epoch; x < 0 none
uniform highp int u_pass;          // 0 every train but the selected, 1 the selected's halo, 2 the selected
uniform float u_psi0;              // the anchor's isometric latitude (T-307): k = cosh(u_psi0 - y * PSI_PER_UNIT)
uniform float u_lane;              // train width ramp as the lanes part
uniform float u_bands;             // px a place's move of one line width is drawn (T-1799)
uniform int u_level_hide;          // T-3420: the levels not drawn (the strokes' u_level_hide), and per sample its height in levels
uniform highp sampler2D u_slevel;
out float v_alpha;
in vec2 a_load;               // this trip's first load in u_loads or -1, seconds to its last stop
in vec4 a_stand;              // its stand at its last stop (T-1785, boarding.ts \`trainStands\`): from, until - epoch (s),
                              // the riders it keeps, the riders it leaves with
${SEL_GLSL}
${POS_GLSL}
${LEVEL_SHOWN_GLSL}
out vec2 v_uv;
flat out float v_k;
out vec2 v_px;
out vec3 v_color;
out vec3 v_empty;
out float v_fill;
out float v_front;
out vec2 v_consist;
out float v_detail;
out float v_cab;
flat out float v_boat;

${PLACE_GLSL}
uniform highp sampler2D u_curve; // per sample, where its line's places are (bandConstants.ts placeRefs)
vec2 laneSample(int i) { return texelFetch(u_lane_tex, tc(i, ${TEX_W}), 0).xy; }
vec3 placeSample(int i) { return placeBetween(texelFetch(u_curve, tc(i, ${TEX_W}), 0).xyz, u_place_scale); }
vec2 laneAt(vec4 L, float d, out vec3 place) {
  float dd = clamp(d, 0.0, L.z);
  float i0 = clamp(floor(dd / L.w), 0.0, max(L.y - 2.0, 0.0));
  float f = clamp((dd - i0 * L.w) / max(min(L.w, L.z - i0 * L.w), 1e-3), 0.0, 1.0);
  int si = int(L.x + i0), sj = si + (L.y > 1.5 ? 1 : 0);
  place = u_places ? mix(placeSample(si), placeSample(sj), f) : vec3(0.0);
  return mix(laneSample(si), laneSample(sj), f);
}
// T-2980, set in main: its drawn run (0 along L, 1 reversed on mirrored L)
int g_run = 0;

// from its own rail (\`side\`) over to its line's stroke (\`lb.y\`) as the line narrows into a slot
float shiftAt(vec2 lb, float share, float side, float pxm) {
  return mix((g_run == 0 ? side : -side) * g_round.y, lb.y, share * u_place_closed) * pxm;
}

void main() {
  vec4 L;
  float d, runLen;
  int line;
  // the selected train is drawn last, over the others, with its halo under it (T-242)
  bool chosen = u_sel_trip.x >= 0.0 && abs(a_trip.x - u_sel_trip.x) < 0.5 && abs(a_trip.y - u_sel_trip.y) < 0.01;
  if ((u_pass == 0) == chosen || !trainDist(L, d, line, runLen)) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  // T-3420: a hidden line's trains
  if (texelFetch(u_line_colours, ivec2(line % ${LINES_W}, line / ${LINES_W}), 0).a < 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec2 carInfo = texelFetch(u_cars, tc(line, ${LINES_W}), 0).xy;
  float rawCars = carInfo.x, held = carInfo.y;
  // a tram (T-2926): its sections as a whole number plus a half; 2.4 m across, sections end to end
  bool tram = rawCars >= 1.0 && fract(rawCars) > 0.25;
  if (tram) rawCars = floor(rawCars);
  // a bus (T-1464): one car under a full car's length, which is its value here; narrower than a train.
  // A boat (T-2194): below 0, its length in cars; one hull, 8 m across
  bool boat = rawCars < 0.0;
  bool cabin = !boat && rawCars < ${CABIN_BELOW.toFixed(1)};
  bool bus = !boat && !cabin && rawCars < 0.99;
  // cabins 72 m apart would be one smear further out
  if (cabin && !u_detail && u_pass != 1) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float cars = boat ? 1.0 : max(1.0, rawCars);
  // T-2957: a bus is one straight body; its minimum on-screen size is 0.65 as long (Anita undid the extra 10%, 2026-11-10)
  const float BUS_LEN = 0.65;
  float vehicleM = abs(rawCars) * ${CAR_M.toFixed(1)};
  v_boat = boat ? 1.0 : 0.0;
  int car = u_detail ? gl_VertexID / 6 : 0;
  if (float(car) >= cars) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float totalM = min(vehicleM, L.z);
  float pitchM = totalM / cars;
  int prof = int(a_trip.x + 0.5);
  int run = (prof / ${PROFILES_PER_RUN}) % 2;
  g_run = g_own ? 0 : run;
  // T-3053: at a through end it stands with its middle at the stop, so up to half its length past the line's end; a cabin goes on there
  float centre = trainCentre(d, L.z, g_run, a_bay, cabin ? 0.0 : totalM);
  d = centre;
  float offsetM = u_detail ? (float(car) + 0.5) * pitchM - totalM * 0.5 : 0.0;
  float carD = u_detail ? centre + offsetM : d;
  vec4 O; int rowL, rowO; bool contStart, contEnd;
  otherRow(line, g_run, a_bay, O, rowL, rowO, contStart, contEnd);
  vec4 Rc; float dc; int rc;
  vec3 p = trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD, Rc, rc, dc);
  // T-3420: a car on a hidden level is not drawn, one on a ramp toward it fades out
  float lvShown = 1.0;
  if (u_level_hide != 0) {
    int sl = int(Rc.x + clamp(floor(clamp(dc, 0.0, Rc.z) / max(Rc.w, 1e-6)), 0.0, max(Rc.y - 1.0, 0.0)));
    lvShown = levelShown(texelFetch(u_slevel, tc(sl, ${TEX_W}), 0).x);
    if (lvShown <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  }
  // local units per metre of ground where the train is (T-307: mercator's scale, 1 / cos(lat))
  float kM = cosh(u_psi0 - p.y * ${PSI_PER_UNIT.toExponential(9)});
  // Both representations share the same width: splitting into cars must not shrink the train.
  // a bus (T-1798) is drawn 1.4 times its size from a distance and 1.2 times its real one close up
  vec2 px = max(bus ? u_min_px * vec2(0.77 * BUS_LEN, 0.77) : boat ? u_min_px * vec2(1.0, 1.3) : tram ? u_min_px * vec2(0.75, 0.885) : u_min_px, vec2(vehicleM, bus ? 2.5 : boat ? 8.0 : tram ? 2.4 : 3.0) * kM * u_px_per_unit * (bus ? 1.2 : 1.0));
  if (u_detail) px.x = max(bus ? 2.8 * BUS_LEN * u_dpr : 2.0 * u_dpr, pitchM * (bus ? 1.2 : 1.0) * kM * u_px_per_unit - (tram ? 0.0 : max(1.5 * u_dpr, kM * u_px_per_unit)));
  // on its own track as double track parts (T-658): narrowing to its true 3 m, so two trains
  // passing never touch
  vec3 pl, plb, plf;
  vec2 lb = laneAt(Rc, dc, pl);
  float lane = u_lane * lb.x;
  px.y = mix(px.y, (tram ? 2.4 : 3.0) * kM * u_px_per_unit, lane);
  if (cabin) px = vec2(max(0.7 * u_min_px.y, 3.0 * kM * u_px_per_unit));
  // Heading along the chord between the train's two real ends (as its bogies sit on the track), not
  // the sample segment under its centre, which turns in steps on curves (T-047). Its real length, never
  // the minimum drawn one: the timetable keeps the real body off a reversal in its row, a longer chord can fold over it.
  float h = g_round.y < 1.0 || g_round.x > 0.0 ? 5.0 : max(0.5 * (u_detail ? pitchM : totalM), 1.0); // a cabin's way round is its run's last 5 m on
  vec4 Rb, Rf; float db, df; int rb, rf;
  vec3 back = trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD - h, Rb, rb, db);
  vec3 front = trainRowAt(L, rowL, O, rowO, contStart, contEnd, line, run, g_run, runLen, a_bay, carD + h, Rf, rf, df);
  vec4 c = project(p.xy);
  vec4 cb = project(back.xy);
  vec4 cf = project(front.xy);
  vec2 half_vp = u_viewport * 0.5;
  vec2 bs = cb.xy / cb.w * half_vp, fs = cf.xy / cf.w * half_vp;
  vec2 sdir = fs - bs;
  float sl = length(sdir);
  sdir = sl > 1e-6 ? sdir / sl : vec2(1.0, 0.0);
  vec2 nrm = vec2(-sdir.y, sdir.x);
  // T-2182: its two ends each shifted by the band there, so a train easing sideways with its band
  // turns with it rather than sliding crabwise
  vec2 lbb = laneAt(Rb, db, plb), lbf = laneAt(Rf, df, plf);
  float pxm = kM * u_px_per_unit;
  float shB = shiftAt(lbb, plb.z, back.z, pxm), shF = shiftAt(lbf, plf.z, front.z, pxm);
  float shift = shiftAt(lb, pl.z, p.z, pxm);
  // each of the three moved with its line there (u_bands: px a line width)
  vec2 move = vec2(0.0);
  if (u_places) {
    vec2 chord = front.xy - back.xy;
    move = placeOffset(pl.xy, chord, sdir, nrm, u_bands);
    bs += placeOffset(plb.xy, chord, sdir, nrm, u_bands) - move;
    fs += placeOffset(plf.xy, chord, sdir, nrm, u_bands) - move;
  }
  if (shB != shift || shF != shift || u_places) {
    bs += nrm * shB;
    fs += nrm * shF;
    vec2 sd = fs - bs;
    float sl2 = length(sd);
    if (sl2 > 1e-6) {
      sdir = sd / sl2;
      nrm = vec2(-sdir.y, sdir.x);
      sl = sl2;
    }
    // (the ends back in the frame of the train's own centre, unshifted, for the bend below)
    bs -= nrm * shift;
    fs -= nrm * shift;
  }
  // A train as one pill bends with its track (T-189): along the circle through its two ends and
  // its middle, as a station's platform does (SHAPE_GLSL); a car close up bends along its own (a tram's
  // street corner is tighter than a car is long, T-4075). k: curvature, 1/px, towards +nrm; ends: where
  // the drawn ends lie across the frame (the drawn pill can be longer than the chord).
  float k = 0.0, ends = 0.0;
  if (!bus && !cabin && sl > 1e-3) {
    float hc = 0.5 * sl, s = dot(c.xy / c.w * half_vp - 0.5 * (bs + fs), nrm);
    k = clamp(-2.0 * s / (hc * hc + s * s), -2.0 / px.x, 2.0 / px.x);
    float hx = 0.5 * px.x;
    ends = k * hx * hx / (1.0 + sqrt(max(0.0, 1.0 - k * hx * k * hx)));
  }
  // Two independent triangles per car, so adjacent cars never share a strip across a bend.
  int tri = gl_VertexID % 6;
  int id = u_detail ? (tri == 0 ? 0 : tri == 1 ? 1 : tri == 2 ? 2 : tri == 3 ? 2 : tri == 4 ? 1 : 3) : gl_VertexID;
  vec2 corner = vec2(float(id & 1) * 2.0 - 1.0, id < 2 ? -1.0 : 1.0);
  // 1 px larger than the train all round, so the soft edge is never cut by the quad (T-047).
  vec2 halfq = px * 0.5 + 1.0;
  // The halo (T-242): room for the outline, the ring and the glow round the whole consist; bent no
  // tighter than its reach, so the bend's centre never falls inside it.
  if (u_pass == 1) {
    float reach = ${(SEL_RING_GAP_PX + SEL_GLOW_PX + 4).toFixed(1)} * u_dpr;
    halfq += reach;
    k = clamp(k, -0.8 / halfq.y, 0.8 / halfq.y);
  }
  vec2 q = vec2(corner.x * halfq.x * (1.0 + halfq.y * abs(k)), corner.y < 0.0 ? min(0.0, ends) - halfq.y : max(0.0, ends) + halfq.y);
  // a cabin going round: on from its run's end, and turned towards the other wire (from the right of its way to the left)
  move += sdir * (g_run == 0 ? g_round.x : -g_round.x) * pxm;
  float turned = p.z > 0.0 ? -g_round.z : g_round.z;
  vec2 ahead = sdir * cos(turned) + nrm * sin(turned), left = nrm * cos(turned) - sdir * sin(turned);
  c.xy += (ahead * q.x + left * q.y + nrm * shift + move) / half_vp * c.w;
  gl_Position = c;
  v_uv = q;
  v_k = k;
  v_px = px;
  vec3 lc = texelFetch(u_line_colours, ivec2(line % ${LINES_W}, line / ${LINES_W}), 0).rgb;
  v_color = lc * 0.48;
  v_alpha = (selectedLine(line) ? 1.0 : u_dim) * lvShown;
  // How full it is (T-084): the stretch it runs, from the sample ahead of it on its way.
  float i = floor(clamp(d, 0.0, L.z) / L.w) + (g_run == 0 ? 1.0 : 0.0);
  int si = int(L.x + clamp(i, 0.0, L.y - 1.0));
  vec2 f = texelFetch(u_fill, tc(si, ${TEX_W}), 0).xy;
  v_fill = run == 0 ? f.x : f.y;
  // Its own load from the boarding account where there is one (T-164); the fill above only says how
  // a train without one is drawn, striped or solid. At its last stop, from the riders it keeps
  // (none where it turns back) to those it leaves with, as the platform empties (boarding.ts \`standLoad\`).
  float st = texelFetch(u_stretch, tc(si, ${TEX_W}), 0).x;
  if (a_load.x >= 0.0 && st >= 0.0) {
    float aboard;
    if (u_time - a_trip.y - a_lag >= a_load.y) {
      aboard = mix(a_stand.z, a_stand.w, clamp((u_time - a_stand.x) / max(a_stand.y - a_stand.x, 1.0), 0.0, 1.0));
    } else {
      aboard = texelFetch(u_loads, tc(int(a_load.x + st + 0.5), ${TEX_W}), 0).x;
      // standing at a stop: from the load it came in with to the one it leaves with (T-1785); a
      // stand between stops has the same stretch behind it as ahead
      int sb = int(L.x + clamp(i + (g_run == 0 ? -2.0 : 2.0), 0.0, L.y - 1.0));
      float back = texelFetch(u_stretch, tc(sb, ${TEX_W}), 0).x;
      if (g_stand >= 0.0 && back >= 0.0 && abs(back - st) > 0.5) {
        float came = texelFetch(u_loads, tc(int(a_load.x + st + (run == 0 ? -1.0 : 1.0) + 0.5), ${TEX_W}), 0).x;
        aboard = mix(came, aboard, g_stand);
      }
    }
    float seats = ${SEATS_PER_CAR.toFixed(1)} * held, rated = ${RATED_PER_CAR.toFixed(1)} * held, crush = ${CRUSH_PER_CAR.toFixed(1)} * held;
    // T-2186: half full at seats, 1 at rated, then a second band to 2 at crush (red rim, T-207)
    v_fill = aboard >= crush - 0.5 ? 2.0 : cabin ? aboard / crush : aboard <= seats ? (seats > 0.0 ? 0.5 * max(0.0, aboard) / seats : 0.0) : aboard <= rated ? 0.5 + 0.5 * (aboard - seats) / (rated - seats) : crush > rated ? min(1.99, 1.0 + (aboard - rated) / (crush - rated)) : 2.0;
  } else {
    // no account for this train (its line's stops just changed, or demand is not in yet): no
    // gauge, rather than the forecast's average train in its place (T-230, Anita); striped as
    // "not worked out yet" where its line shows loads (T-324), never solid like a full train
    v_fill = v_fill >= 0.0 || v_fill < -1.5 ? -2.0 : -1.0;
  }
  v_empty = mix(lc, vec3(1.0), 0.18);
  v_front = g_run == 0 ? 1.0 : -1.0;
  v_consist = vec2(u_detail && !cabin ? totalM * kM * u_px_per_unit : px.x, offsetM * kM * u_px_per_unit);
  v_detail = u_detail ? 1.0 : 0.0;
  // (-1: a cabin, for its corners)
  v_cab = cabin ? -1.0 : u_detail && (g_run == 0 ? float(car) == cars - 1.0 : car == 0) ? 1.0 : 0.0;
}`;

// A capsule at city scale, or separate rounded cars close up (T-103), with a white edge.
// With riders known (T-084) the core fills from the back across the whole consist: dark up to
// how full the train is, a slight tint of the line
// colour beyond; half way means every seat taken, full means the rated load. Past it a second band
// of the dark shade turned towards red fills from the back again, whole at crush, where the train
// has a red edge (T-2186).
export const TRAIN_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
flat in float v_k;
in vec2 v_px;
in vec3 v_color;
in vec3 v_empty;
in float v_fill;
in float v_front;
in vec2 v_consist;
in float v_detail;
in float v_cab;
in float v_alpha;
flat in float v_boat;
uniform float u_dpr;
uniform vec3 u_bad;
uniform highp int u_pass;
uniform vec3 u_ink;
uniform vec3 u_band;
uniform bool u_hollow;
out vec4 o;
${SHAPE_GLSL}
void main() {
  // along the train's bend and across it (T-189)
  vec2 p = arc(v_uv, v_k);
  float r = v_cab < -0.5 ? v_px.y / 3.0 : v_detail > 0.5 || v_boat > 0.5 ? min(2.0 * u_dpr, v_px.y * 0.22) : v_px.y * 0.5;
  vec2 q = abs(p) - (v_px * 0.5 - r);
  float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
  if (v_boat > 0.5) {
    // a boat's hull (T-2194): its front third narrows to a point
    float hx = v_px.x * 0.5, hy = v_px.y * 0.5, bow = hx - min(0.66 * v_px.x, 1.6 * v_px.y);
    vec2 n = normalize(vec2(hy, hx - bow));
    d = max(d, dot(vec2(p.x * v_front - bow, abs(p.y) - hy), n));
  }
  if (u_pass == 1) {
    // the selected train's halo (T-242), from the train out: an outline in the map ink as a
    // selected station has (T-189), a band in the casing's colour, a ring of the same shape in the
    // ink, and a soft glow beyond it; dark, then white, in the light theme (T-543)
    float ol = ${SEL_OUTLINE_PX.toFixed(1)} * u_dpr, gap = ${SEL_RING_GAP_PX.toFixed(1)} * u_dpr, gw = ${SEL_GLOW_PX.toFixed(1)} * u_dpr;
    float edge = clamp(ol + 0.5 - d, 0.0, 1.0);
    float ring = clamp(1.25 * u_dpr + 0.5 - abs(d - gap), 0.0, 1.0);
    float t = clamp((d - gap - 1.25 * u_dpr) / gw, 0.0, 1.0);
    float glow = d > gap ? 0.35 * (1.0 - t) * (1.0 - t) : 0.0;
    float white = d > ol && d < gap ? 0.9 : 0.0;
    float s = max(max(edge, ring), glow);
    o = vec4(u_ink, 1.0) * s + vec4(u_band, 1.0) * white * (1.0 - s);
    return;
  }
  float a = clamp(0.5 - d, 0.0, 1.0) * v_alpha;
  vec3 core = v_color;
  vec3 rim = vec3(1.0);
  if (v_fill >= 0.0) {
    float back = (p.x + v_consist.y) * v_front + v_consist.x * 0.5;
    core = mix(v_empty, v_color, clamp(min(v_fill, 1.0) * v_consist.x - back + 0.5, 0.0, 1.0));
    if (v_fill > 1.0) core = mix(core, mix(v_color, u_bad, 0.65), clamp((v_fill - 1.0) * v_consist.x - back + 0.5, 0.0, 1.0));
    if (v_fill > 1.995) rim = u_bad;
  } else if (v_fill < -1.5) {
    // riders not worked out yet (T-324): diagonal stripes of the line colour and white
    float w = max(2.0, 2.0 * u_dpr);
    core = mod(p.x + p.y, 2.0 * w) < w ? v_empty : vec3(1.0);
  }
  // A front cab reads as a train once each car is large enough to see it.
  if (v_detail > 0.5 && v_px.x > 18.0 * u_dpr) {
    bool cab = v_cab > 0.5 && p.x * v_front > v_px.x * 0.30 && abs(p.y) < v_px.y * 0.30;
    if (cab) core *= 0.55;
  }
  // a full train's red edge is wider than the white one, so it reads at a glance (T-207; T-218,
  // Anita: "not super noticeable", 50% thicker than T-207's 2.6 px)
  float rimW = v_fill > 1.995 ? 3.9 : 1.7;
  // the start menu's logo (T-1567): white inside a rim of the line's colour
  if (u_hollow) { core = vec3(1.0); rim = v_color / 0.48; rimW = max(1.7, 0.28 * v_px.y); }
  vec3 col = mix(core, rim, clamp(d + rimW, 0.0, 1.0));
  o = vec4(col * a, a);
}`;

export const PROBE_VS = `#version 300 es
precision highp float;
precision highp int;
uniform float u_psi0;
${POS_GLSL}
out vec3 v_pos;
void main() {
  vec4 L;
  float d, runLen;
  int line;
  if (trainDist(L, d, line, runLen)) {
    int run = (int(a_trip.x + 0.5) / ${PROFILES_PER_RUN}) % 2;
    int gr = g_own ? 0 : run;
    vec4 O, R; int rowL, rowO, rr; float rd; bool cs, ce;
    otherRow(line, gr, a_bay, O, rowL, rowO, cs, ce);
    v_pos = trainRowAt(L, rowL, O, rowO, cs, ce, line, run, gr, runLen, a_bay, d, R, rr, rd);
    if (g_round.x > 0.0) {
      vec2 way = lineAt(L, d + 5.0).xy - lineAt(L, d - 5.0).xy;
      v_pos.xy += normalize(way) * (gr == 0 ? g_round.x : -g_round.x) * cosh(u_psi0 - v_pos.y * ${PSI_PER_UNIT.toExponential(9)});
    }
    v_pos.z *= g_round.y;
  } else v_pos = vec3(1e9);
  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}`;

export const PROBE_FS = `#version 300 es
precision mediump float;
out vec4 o;
void main() { o = vec4(0.0); }`;

// T-3979: tapering wedge station polygon fill and end-cap rim
export const WEDGE_FILL_VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
in vec2 a_pos;
void main() {
  gl_Position = project(a_pos);
}`;

export const WEDGE_FILL_FS = `#version 300 es
precision mediump float;
uniform vec3 u_rgb;
uniform float u_alpha;
out vec4 o;
void main() {
  o = vec4(u_rgb * u_alpha, u_alpha);
}`;

export const WEDGE_RIM_VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform float u_half;
in vec4 a_seg;
in vec2 a_corner;
out float v_d;
void main() {
  vec2 half_vp = u_viewport * 0.5;
  vec4 a = project(a_seg.xy), b = project(a_seg.zw);
  vec2 sa = a.xy / a.w * half_vp, sb = b.xy / b.w * half_vp;
  vec2 d = sb - sa;
  float len = length(d);
  if (len < 1e-6) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); v_d = 0.0; return; }
  vec2 u = d / len, n = vec2(-u.y, u.x);
  float w = u_half + 1.0;
  float along = a_corner.x < 0.0 ? -u_half : len + u_half;
  float across = a_corner.y * w;
  vec2 s = sa + u * along + n * across;
  v_d = across;
  gl_Position = vec4(s / half_vp, 0.0, 1.0);
}`;

export const WEDGE_RIM_FS = `#version 300 es
precision highp float;
uniform vec3 u_rgb;
uniform float u_alpha;
uniform float u_half;
in float v_d;
out vec4 o;
void main() {
  float a = u_alpha * (1.0 - smoothstep(u_half - 0.5, u_half + 0.5, abs(v_d)));
  o = vec4(u_rgb * a, a);
}`;
