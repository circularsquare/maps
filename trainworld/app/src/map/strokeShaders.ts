import { PLACE_GLSL } from "./linePlace";
import { FADED_ALPHA, LANE_ONE, BUSWAY_LOOK, F_CABLE, F_HSR, F_LOOK, F_MONORAIL, F_RUBBER, F_MAGLEV, F_TRAM, F_PAIR_XO, LOOK_SHIFT, PAIR_LOOK_GLSL, RAIL_GLSL, F_WAY_BACK } from "./networkTypes";
import { ACROSS_GLSL, BAND_RECORD_GLSL, BAND_SHARE, BAND_WIDTH_GLSL } from "./bandConstants";
import { PROJECT_GLSL } from "./gl";
import { F_HOLE } from "./strokeSlots";
import { LEVEL_SHOWN_GLSL, strokeModeGlsl } from "./visibility";
import { LEVEL_OF_GLSL } from "./levelCode";
import { LEVEL_MAX } from "../game/types";
import { BARE_PILLAR_TINT, BEAM_K, BUSWAY_FADE_PX, CABLE_K, CABLE_WIDTH, DOT_SHARE, PAIR_XO_CAS, PAIR_XO_FADE, PILLAR_FADE_WIDTHS, PILLAR_RIM_TINT, PILLAR_TINT, RUBBER_LINE, HSR_ONE_SOLID, HSR_SOLID_BY, HSR_WHITE_SHARE, LINE_K, LINE_SPREAD_GLSL, LINE_WIDTH_GLSL, TRACK_K, TRAFFIC_WIDTH_GLSL, TRAM_WIDTH, WIRE_OFF, WIRE_SHARE } from "./strokeWidth";
import { REACH_PLACE_GLSL, REACH_RAMP } from "./reachColour";
import { BP_FADE_GLSL, CROWD_LOAD_FROM, CROWD_LOAD_STRONG, FULL_FLOOR, LINES_W, PROFIT_GLSL, rampBlend, SEL_GLSL, SEL_SET_MAX, TEX_W, TRACK_PAINT_GLSL } from "./rendererShaders";

/** T-5748: how much nearer the rest of a piece picked in part a point may be than its picked track and still be drawn
 * picked (local units): float error, where a stroke for one track lies as near another (tracks closed to one place) */
const PICK_TIE_M = 0.25;
/** How much darker a line at capacity is drawn in the traffic view, towards black (T-1125). */
const FULL_DARKEN = "0.14";
/** Hovered (T-730), a line's or bare track's colour mixed this far toward white. */
const HOT_LINE_MIX = "0.3";
/** a stroke's colour's last touches: blueprint lighter (T-311), hovered lighter (T-730), muted toward the casing (T-2058) */
const TOUCHED_GLSL = `
const int LIGHTER = 1, SWITCHED_OFF = 2, HOT = 4, MUTED = 8, SPLIT = 16, STRIPE_ONLY = 32, ROAD = 64, LINE_GAP = 128, MIDDLE = 256, KERBS = 512, BEAM = 1024, DOTS = 1 << 31;
bool strokeFlag(int bit) { return (v_stroke_flags & bit) != 0; }
vec3 touchedRgb(vec3 c) {
  if (strokeFlag(LIGHTER)) c = bpFadeRgb(c, strokeFlag(SWITCHED_OFF));
  if (strokeFlag(HOT)) c = mix(c, vec3(1.0), ${HOT_LINE_MIX});
  if (strokeFlag(MUTED)) c = mix(c, u_casing_rgb, u_mute.y);
  return c;
}`;
/** T-1663: the red band is this share of the line's own width on top of the zoom-scaled base, so it reads on thin and thick lines alike. */
const FULL_WIDTH_SHARE = "0.15";
/** Share toward the casing colour for pale fills (high-speed double middle and Traffic band). */
const PALE_SHARE = "0.6";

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
uniform vec2 u_dots;        // a monorail line's dots (strokeWidth.ts dotSpacing): local units between them, and how strong every other one is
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
// Bits 0..10 and 31 are stroke flags, 16..23 the wire's fade. 11..15 hold Reach's rail, or with 24..30 the Speed view's place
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
      w = max(1.0, w - u_band_gap * bandShare);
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
  // A stroke not drawn sets off and goes on to the next of main's two exits: Windows' shader compiler works through
  // every path to a return, which a player waits through at first start. What it reads until then must be safe to read.
  bool off = false;
  v_inner = vec4(0.0);
  v_aa = 0.0;
  v_profit = -1;
  v_stroke_flags = 0;
  v_profit_at = 0.0;
  int flags = int(a_flags);
  // T-4262: a slot of a network's set no segment holds (strokeSlots.ts F_HOLE); T-7650: nor one whose write the card lost,
  // which would paint a dot at the network's origin and pass for drawn (strokeCheck.ts)
  if ((flags & ${F_HOLE}) != 0 || a_seg == vec4(0.0)) off = true;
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
  if (u_kind == 1 && texelFetch(u_line_colours, ivec2(int(a_colour) % ${LINES_W}, int(a_colour) / ${LINES_W}), 0).a < 0.5) off = true;
  if (u_ahead == 0 && u_kind != 2 && int(a_edge) < u_ahead_n.y && texelFetch(u_ahead_edges, ivec2(int(a_edge) % ${TEX_W}, int(a_edge) / ${TEX_W}), 0).r > 0.5) off = true;
  if (u_kind == 1 && u_ahead == 0 && int(a_colour) < u_ahead_n.x && texelFetch(u_ahead_lines, ivec2(int(a_colour) % ${LINES_W}, int(a_colour) / ${LINES_W}), 0).r > 0.5) off = true;
  float shown0 = 1.0, shown1 = 1.0;
  if (u_level_hide != 0 && u_kind != 2) {
    shown0 = levelShown(${LEVEL_OF_GLSL("a_level", 0)});
    shown1 = levelShown(${LEVEL_OF_GLSL("a_level", 1)}); // i18n-ignore: GLSL
    if (shown0 <= 0.0 && shown1 <= 0.0) off = true;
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
    && (u_mode_hide & ${strokeModeGlsl("strokeLook")}) != 0) off = true;
  // the ghost is drawn as blueprint track in three layers, outline then rails then middle (T-1054)
  ghost = u_ghost == 1 && placement;
  if (ghost ? u_ghost_layer < 0 : u_ghost_layer >= 0) off = true;
  // blueprint track is two dark blue rails either side of a light blue middle (T-322, Anita): the
  // rails are its casing pass, drawn for every segment before any middle, so the joints are clean;
  // the middle is a line wide, so a line planned along it fills it and the rails show either side
  bpTrack = blueprint && !placement && u_kind == 0;
  bool swOff = (flags & 64) != 0;
  // T-3378: a built busway, drawn as one road, never two tracks parting; it has no casing: the bus lines are drawn under
  // the track, and show through its road
  road = busway && !blueprint && !placement;
  if ((u_only_sel == 1 && !sel) || (u_casing > 0.0 && blueprint && !placement && !bpTrack) || (road && u_kind == 0 && u_casing > 0.0) || (u_bp_part == 1 && blueprint) || (u_bp_part == 2 && !blueprint) || (u_roads != 0 && road != (u_roads == 1))) off = true;
  // a line planned along blueprint fills the track's middle (T-331: narrower than a line now), but at its stored place it
  // is drawn as a built line is, in its lighter colour and without a casing, which would cut into the built lines under it
  if (off) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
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
  if (full && (!(u_kind == 1 && a_full.x != 0.0) || waitIn)) off = true;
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
  if ((flags & ${F_WAY_BACK}) != 0 && growth < 0.5) off = true;
  const float STRIPE_SHARE = 0.18;
  // A road stays one stroke even when its rails pass draws both lanes.
  bool closed = road && u_kind == 0 && t <= 0.0 && u_lane_mode != 0;
  if (closed && u_lane_mode != 2) off = true;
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
    if (!keep) off = true;
  } else if (lm > 1) {
    if ((casing && !bareOpen) || (lm == 3 && lfm <= 0.0)) off = true;
  }
  if (off) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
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
    bool halves = lm < 2 && lfm > 0.0;
    vec2 at0, at1;
    if (halves) {
      // one stroke for two tracks keeps the half of each picked one: asked where the tracks are furthest apart, not
      // carried between the ends, which would put the cut off the middle where the rest of the piece is uneven
      bool atB = lane1 > lane0;
      vec2 mid = atB ? a_seg.zw : a_seg.xy;
      vec2 half_apart = (atB ? axis1 * lane1 : axis0 * lane0) * vec2(1.0, -1.0) * 0.5 * G * toLocal;
      at0 = mid + half_apart; at1 = mid - half_apart;
    } else {
      // measured at both ends of the segment as drawn and carried along it, so the pick ends exactly where it does
      float shift = lm > 1 ? -(lm == 2 ? 1.0 : -1.0) * lane_off * toLocal : 0.0;
      vec2 shift0 = axis0 * vec2(shift, -shift), shift1 = axis1 * vec2(shift, -shift);
      at0 = a_seg.xy + shift0 * lane0; at1 = a_seg.zw + shift1 * lane1;
    }
    // unpickedAt asked from this one place: Windows' shader compiler copies it in at every call
    float u0 = 0.0, u1 = 0.0;
    for (int k = 0; k < 2; k++) {
      float un = unpickedAt(shapes, k == 0 ? at0 : at1);
      if (k == 0) u0 = un; else u1 = un;
    }
    if (halves) {
      bool leftOn = u0 <= ${PICK_TIE_M.toFixed(2)}, rightOn = u1 <= ${PICK_TIE_M.toFixed(2)};
      if (!leftOn && !rightOn) off = true;
      // px from the middle. The casing ends a px inside the picked half, or both passes, half there at the middle, leave a seam
      if (leftOn != rightOn) v_unpicked = (leftOn ? -v_cap.z : v_cap.z) + (casing ? 1.0 : 0.0);
    } else {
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
    if (max(xo0, xo1) <= 0.0) off = true;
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
    if (road) v_stroke_flags |= KERBS;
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
  // no fade or floor; T-7028 keeps one width along widened islands). A maglev double loses the middle as its tracks part (T-7003), either
  // kind on one track before that (HSR_ONE_SOLID).
  if (u_kind == 1 && (hsr || maglev) && !placement && !casing && !full && (lm < 2 || lfm <= 0.0)) {
    bool hsrMid = builtLine && hsr && lfm > 0.0 && u_cap <= 0.0;
    if (lm != 1 || hsrFill) {
      float pMid0 = lane0 > 1.0 ? strokeEnd(1.0, narrowed0).midCw : e0.midCw;
      float pMid1 = lane1 > 1.0 ? strokeEnd(1.0, narrowed1).midCw : e1.midCw;
      float solid = lfm > 0.0 ? min(1.0, t / ${HSR_SOLID_BY}) : clamp((u_lanes.z - ${HSR_ONE_SOLID[0]}) / ${HSR_ONE_SOLID[1] - HSR_ONE_SOLID[0]}, 0.0, 1.0);
      float hsrK = ${HSR_WHITE_SHARE / 2} * (hsr && lfm > 0.0 ? 1.0 : 1.0 - solid);
      v_wire = vec4(hsrMid ? mix(u_wire, mix(v_color, u_casing_rgb, ${PALE_SHARE}), solid) : maglev ? u_maglev_mid : u_wire, 0.0);
      v_wire_hw = mix(hsrK * pMid0, hsrK * pMid1, u);
      if (hsrMid) {
        v_stroke_flags |= MIDDLE | (lm == 1 ? STRIPE_ONLY : 0);
        v_stripe.x = mix(e0.innerGap, e1.innerGap, u);
        v_stripe.w = solid;
      }
    }
  } else if (u_kind == 1 && (rubber || (monorail && !pairXo)) && !placement && !casing && !full && lm != 1) {
    // One middle down a double's stroke slides into one down each track in the last stretch before the gap between them opens.
    float split0 = builtLine && lm == 0 ? smoothstep(0.75, 1.0, e0.pairW / e0.lineWidth) : 0.0;
    float split1 = builtLine && lm == 0 ? smoothstep(0.75, 1.0, e1.pairW / e1.lineWidth) : 0.0;
    float halfShare = rubber ? ${RUBBER_LINE / 2} : ${DOT_SHARE / 2};
    v_wire_hw = halfShare * mix(mix(e0.cw, e0.lineWidth, split0), mix(e1.cw, e1.lineWidth, split1), u);
    // Never 0: STROKE_FS draws a centred wire under a pixel two pixels wide.
    float middleOff = max(0.01, mix(0.5 * e0.pairW * split0, 0.5 * e1.pairW * split1, u));
    v_wire = vec4(touchedRgb(rubber ? vec3(0.0) : u_wire), middleOff);
    v_wire_dash = -1.0;
    if (monorail) {
      // In ground units scaled by the segment as drawn, so a stroke shifted off its track keeps its neighbours' phase.
      float drawnK = max(v_cap.x + v_cap.y, 1e-3) / max(localLen, 1e-9);
      v_stroke_flags |= DOTS;
      v_along = a_full.y * drawnK + v_cap.x;
      v_wire_dash = u_dots.x * drawnK;
      wireFade = u_dots.y;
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
  } else if ((tram || (rubber && u_kind != 1) || (maglev && u_kind != 1 && (lm == 0 || lfm <= 0.0))) && !casing && lm != 1 && !(tram && bpShape && t <= 0.0) && !full && (!ghost || u_ghost_layer == 2)) {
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
  if (off) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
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
  } else if (strokeFlag(DOTS)) {
    // Not held to its own segment: a round cap lies over the segment before it, and draws that one's dot again.
    float n = round(v_along / v_wire_dash), rDot = max(v_wire_hw, 0.5);
    float dDot = length(vec2(v_along - n * v_wire_dash, abs(v_cap.z) - v_wire.w));
    float inDot = clamp(rDot + 0.5 - dDot, 0.0, 1.0) * (v_wire_hw / rDot) * (v_wire_hw / rDot);
    c = mix(c, v_wire.rgb, inDot * (mod(n, 2.0) > 0.5 ? unpackWireFade(v_stroke_flags) : 1.0));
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
