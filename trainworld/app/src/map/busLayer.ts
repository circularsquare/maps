// How bus lines look on the map (T-1464 stage B1, notes/T-1445.md "What the player sees and pays").
// A bus line has no track, so the network buffers hold no strokes for it; this layer draws its drawn
// route from `lineStats[id].bus` instead, in the renderer's own pass (renderer.ts calls `draw` before
// the track): half a rail line's width in the line's colour on the casing, a planned route as rail
// blueprint is, the 600 m corridor of the selected line as a thin outline under everything, small
// rings for its street stops from zoom 13 and rounded squares for its ends. A stop at a train station
// is drawn like any other, on the route where it passes nearest the station (T-2982), in a second pass
// after the stations (`drawStationStops`), so it reads over the station's mark where they meet
// (T-2948); a thin dashed line in the map's ink, faint, runs from it to the station from zoom 13, the
// transfer, and the same from a plain stop to another line's stop at a station within demand's merge (T-2992,
// game/busLinks.ts). Two plain stops that connect but are drawn apart (one place for demand, or a walk apart)
// get the same dashed line (T-3890, T-4079), as does a BRT station's join with no passage; the hovered
// and the selected stop's places are lit. A loop that runs one way has small arrowheads in its colour along it from zoom 12, sticking
// out on both sides of the route (T-2991, oneWayMarks.ts).
//
// A ferry line (T-2194) has a bus line's row, so it is drawn here too: its route dashed on a continuous
// casing, a solid stroke from each port's landing to its berth, no stops (its ports are stations) and
// no corridor.
//
// In the Speed and Profit track displays (T-2452) a running line's route takes the display's colour in
// place of its own, its width, casing and dashes kept: Speed by its vehicles' run profiles as the rail
// track's (`map/network.ts` `speedAt`), Profit by each stretch's fares over costs (`stretchMoney`'s
// `buses`); the plain track grey where there is no figure, and on a ferry's landings.
// In the Level display (T-3167) every route and landing is the ground level's green at under half the width.
//
// Cost: the geometry is built once per world change and anchor move and kept on the GPU; a frame with
// no bus line returns at the first line of `draw`. Picking and the tags read the same arrays
// (`lineAt`, `stopAt`), on pointer moves only.

import { t } from "../i18n";
import { render } from "preact";
import { Icon } from "./icons";
import { speedColour, profitColour, rgb, rgbf, levelColour } from "../game/palette";
import type { ShadeColours } from "../game/shadeTable";
import type { TrackPaint } from "./rendererParts";
import type { LineInput, LineStats, WorldView } from "../game/types";
import { anchor, eastStep, EARTH_C, kAtY, pxPerUnitAt, toLocal, tornAt, type Anchor } from "./geo";
import { compile, PROJECT_GLSL, PROJECT_UNIFORMS, setCamera, uniforms, type LocalCamera } from "./gl";
import type { Overlay } from "./overlay";
import { SPEED_LEVEL, speedAt } from "./networkEval";
import { topSeg } from "./pick";
import { hidden } from "./visibility";
import { headingAtPlane } from "./halfDot";
import { namedBusStops, rightHand, stationsById } from "../game/world";
import { lineNameRow } from "./trackTagRows";
import type { TipLine } from "./networkTips";
import { ARROW_SPREAD, ARROW_ZOOM, ONE_WAY_STEP_M, oneWayEvery } from "./oneWayMarks";
import { routeWay, selectedPickLimit2, splitRoute, twoWayIntervals } from "./busWay";
import { directionRgb } from "./directionColour";
import { brtJoins, busPlaceOf, busPlaces, busStopLinks } from "../game/busLinks";
import { drawnConnections } from "../game/busConnections";
import { dotGroups } from "../game/complexView";
import { checkPatches, worldDiff } from "../game/worldDiff";
import { ROW_SLOT, metaAt, phaseCount, phaseFirst, profileOf, type ProfileMeta } from "./profiles";
import { FADED_ALPHA } from "./networkTypes";
import { inactiveText } from "../game/lineRunning";
import type { BusAhead } from "./busAhead";
import { sameNumbers } from "../same";

/** Street stops are drawn from this zoom, ends from `END_ZOOM` (T-2950). */
export const BUS_RING_ZOOM = 13;
export const BUS_END_ZOOM = 11;
/** A bus line is this share of a rail line's width, its casing this share of a rail line's. */
const WIDTH_SHARE = 0.45;
/** T-3907: a BRT line's route is drawn this much wider than a plain bus line's (outside the Traffic view, where width is riders) */
const BRT_WIDTH = 1.4;
const CASING_SHARE = 0.6;
/** Ground metres each side of the route that its riders walk from (demand's corridor, sim `BUS_REACH_M`). */
export const CORRIDOR_M = 500;
/** The selected line's corridor outline: opacity of the line's colour, and thickness in CSS px (T-1490). */
const OUTLINE_ALPHA = 0.75;
const OUTLINE_PX = 1;
const HOT_MIX = 0.3;
/** T-2993: the most lines lit at once besides the hovered one */
const LIT_MAX = 16;
/** Bus stop sizes as shares of the bus line's width, and the least radius, device px */
const RING_SHARE = 1.15, END_SHARE = 1.5, MIN_RING_PX = 2.6;
const PICK_SLOP_PX = 6;

const FLAG_BLUEPRINT = 1;
/** T-2194: a ferry line's route, dashed, and the short solid line from a port's landing to its berth */
const FLAG_FERRY = 2, FLAG_SPUR = 4;
/** a ferry's dashes: one dash and gap this many line widths long, the dash this share of it */
const DASH_WIDTHS = 3.2, DASH_ON = 0.6;
/** T-2982: a stop's dashed line to the train station it changes at; its width, CSS px, its dash and
 * gap in its widths, and how opaque the map's ink is in it */
const FLAG_TRANSFER = 8;
/** T-3084: the route a bus line's Edit route is replacing, drawn muted under the draft */
const FLAG_MUTE = 16;
/** T-7505: a line of an inactive city, see-through as a rail line that doesn't run is */
const FLAG_FADED = 32;
/** Anita 2026-11-10: the line's own colour at 40% strength with a little grey mixed in, not plain grey */
const MUTE_ALPHA = 0.4;
const MUTE_GREY = "0.3";
const TRANSFER_PX = 1.5, TRANSFER_DASH_WIDTHS = 4.5, TRANSFER_ALPHA = 0.5;
/** T-3890: a connector between two bus stops that connect but are drawn apart, dashed as a transfer line
 * (T-4079: a white connector is a built passage's alone); at most `LIT_LINKS` lit at once with their stops,
 * in the map's ink at full strength. */
const LIT_LINKS = 16;
/** T-3890: the most stop marks lit at once (a place's stops, hovered or selected) */
const LIT_STOPS = 32;
/** T-2991: an arrow's direction is taken over this many ground metres either side, so one at a
 * corner leans with the turn; how far its barbs reach past the route each side, device px at least
 * and as a share of the route's width */
const ARROW_TURN_M = 12;
const ARROW_BARB_PX = 4, ARROW_BARB_SHARE = 1.5;
/** T-3944: a BRT line's lanes, out of the picking and drawn in pass 5: constructed ones a thin dashed white border
 * just inside the line's colour each side (`brtLane`; outside it, a white casing hid it in the light theme), new ones in the blueprint a band of blueprint round the line's casing (a blueprint station's fill, the
 * blueprint's rail along its edge), and ones in the blueprint on a constructed line's lanes (`FLAG_LANE_FREE`, nothing
 * to pay) only that edge, dashed */
const FLAG_LANE = 64, FLAG_LANE_FREE = 128;
/** the constructed lanes' border: its width, how far inside the colour's edge, its dash and gap, CSS px; drawn once
 * the line's colour is `LANE_MIN_PX` wide; its dashes (and the blueprint's free edge's) are `LANE_PERIOD_M` long */
const LANE_PX = 1, LANE_INSET_PX = 1, LANE_MIN_PX = 5;
/** a dash and its gap in metres of ground at every zoom (the dash is `DASH_ON` of it: 24 m on, 16 m off) */
const LANE_PERIOD_M = 40;
/** the blueprint's band each side: this share of the line's width, at least `LANE_BP_PX` CSS px */
const LANE_BP_SHARE = 0.8, LANE_BP_PX = 3;
/** Bus arrows keep at least this gap, CSS px (Anita, 2026-11-18: seen from zoom 12, a chevron on every side of a small loop). */
const BUS_ARROW_GAP_PX = 50;

/** A bus line as the world gives it (lng, lat pairs flat). */
interface BusSource {
  id: number;
  colour: string;
  built: boolean;
  faded: boolean;
  route: number[];
  street: number[];
  /** the stops demand sees, as lng, lat, kind */
  stops: number[];
  /** their ids, a train station's node or a stop's (`stationNames` has the names) */
  stopIds: number[];
  /** T-2982: each stop at a train station and the station (lng, lat, lng, lat) */
  transfers: number[];
  /** T-2194: a ferry line, and each port's landing and berth (lng, lat, lng, lat) */
  ferry: boolean;
  /** T-3907: on BRT, drawn `BRT_WIDTH` wider */
  brt: boolean;
  /** T-3944: its BRT lanes, runs of [kind, points, lng, lat, ...] (`ClockBus.lanes`) */
  lanes: number[];
  spurs: number[];
  /** the stops riders are counted between, in run 0's order (lng, lat): a ferry's berths, a bus's demand stops */
  marks: number[];
  /** T-2452: those stops' places along each run's profile, m (`LineStats.stopS`), while it runs
   * vehicles; else null */
  stopS: number[][] | null;
  /** T-2991: a loop run one way */
  oneWay: boolean;
  /** T-3147: per stop id served one way, the plane heading of its buses there (`LineStats.oneWayAt`) */
  ways: Record<string, number>;
}

/** T-3890: a connector: its two ends (lng, lat, lng, lat), the two stops' lines and ids, drawn as a
 * blueprint while either line is planned, and whether riders walk it */
interface LinkSource { at: number[]; lines: [number, number]; stops: number[]; bp: boolean; walk: boolean }

/** The sources' geometry in local units of one anchor. */
interface Built {
  a: Anchor;
  /** per route segment: x0, y0, x1, y1 */
  seg: Float32Array;
  /** per route segment: line id, flags, its colour as r * 65536 + g * 256 + b, local units along its
   * line's route at its start (a ferry's dashes run on across its points) */
  info: Float32Array;
  count: number;
  /** the segments before the transfer lines, which come last and are never picked (T-2982) */
  pickCount: number;
  /** per stop: x, y, 1 a ring + 2 a blueprint's, its colour packed as `info` */
  stops: Float32Array;
  stopCount: number;
  /** the first stops, in the pass under the stations; the rest are at a train station, drawn over it */
  plainCount: number;
  stopLine: Int32Array;
  /** T-3147: per stop the local direction its buses go one way, else 0, 0 */
  stopWay: Float32Array;
  /** per stop its id (a train station's node or a stop's) */
  stopId: Int32Array;
  /** per stop 1 for an end */
  stopEnd: Uint8Array;
  /** per line id, local units a ground metre spans there */
  k: Map<number, number>;
  /** per route segment: local units along its line's route at its start */
  cum: Float64Array;
  /** per line id, its first segment and their number */
  range: Map<number, [number, number]>;
  /** per line id, each of its stops' place along the route, in `cum`'s units (made when asked) */
  stopAlong: Map<number, number[]>;
  /** T-2991: one-way loops' arrows, `ARROW_STRIDE` numbers each */
  arrows: Float32Array;
  /** T-3890: per connector drawn, its two stops' ids */
  linkStops: number[];
  /** T-3944: the first lane segment; they run to `count` */
  laneFirst: number;
}

/** Per arrow: x, y, its direction (a unit vector), its colour packed as `info`'s, its line, its
 * place in its line's arrows, the ground metres to the line's nearest stop, 1 on a blueprint */
const ARROW_STRIDE = 9;

/** What the last draw drew, CSS px, for the hit tests; null when it drew nothing. */
/** `stations`: the stops at train stations were drawn too (`drawStationStops`; not while stations are hidden) */
interface Drawn { rings: boolean; ends: boolean; ringR: number; endR: number; stations: boolean }

const SEG_VS = `#version 300 es
precision highp float;
precision highp int;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform float u_width;       // device px across (the corridor's edge in pass 2)
uniform float u_add;         // the casing beyond the line, device px (pass 0)
uniform float u_extra;       // added to the selected line
uniform int u_pass;          // 0 casing, 1 colour, 2 corridor outline (drawn three times, see draw())
uniform int u_sel;
uniform int u_hot;
uniform int u_lit[${LIT_MAX}];   // T-2993: lines the bus tool's route will change with, u_lit_n of them
uniform int u_lit_n;
uniform int u_only;          // -1 every line, -2 the selected line, -3 the dashed transfer lines and connectors alone (drawn last, over the lines), else that line only
uniform float u_dim;
uniform float u_alpha;       // the corridor's
uniform vec3 u_casing_rgb;
uniform vec3 u_bp_mid;
uniform vec3 u_rail_rgb;
uniform float u_rail;        // a blueprint's rail beyond the colour, device px a side
uniform float u_px_per_unit; // device px a local unit spans
in vec4 a_seg;
in vec4 a_info;
in float a_w;                // T-2274: the Traffic view's width by riders, a share of the line's own
in float a_col;              // display colour packed as a_info.z; -1 the line's own, -2 plain track
uniform vec3 u_track_rgb;
uniform float u_xfer;        // T-2982: 1 draws the transfer lines (colour pass only)
uniform float u_xfer_w;      // their width, device px
uniform vec3 u_xfer_rgb;
uniform float u_xfer_alpha;
uniform int u_lit_links[${LIT_LINKS}]; // T-3890: the connectors lit (a transfer line's place in linkStops, its a_info.z)
uniform int u_lit_links_n;
uniform int u_no_bp;         // 1: blueprint pieces are not drawn (Settings' Show blueprints)
uniform int u_lane_kind;     // T-3944: pass 5 draws the blueprint's new lanes (0), the constructed ones (1) or the blueprint's free ones (2)
uniform vec3 u_lane_rgb;     // the constructed lanes' border
uniform float u_lane_edge;   // the new lanes' band's edge in the rail's colour, device px
uniform float u_lane_period; // their dash and gap, device px
uniform float u_lane_in;     // with no stencil, the band's inner edge as a width beyond the line's own; under -1e5 with one
out vec3 v_color;
flat out float v_in;         // T-3944: half that width, device px; -1 for none
flat out float v_edge;       // the band's edge, device px, where it has one (the new lanes'), else 0
out float v_alpha;
out vec4 v_cap;
out float v_dash;            // T-2194: device px along a ferry's route, -1 elsewhere
flat out float v_period;
void main() {
  int id = int(a_info.x + 0.5);
  int flags = int(a_info.y + 0.5);
  bool bp = (flags & ${FLAG_BLUEPRINT}) != 0;
  bool mute = (flags & ${FLAG_MUTE}) != 0;
  bool sel = id == u_sel && !mute;
  bool lit = false;
  for (int k = 0; k < ${LIT_MAX}; k++) if (k < u_lit_n && u_lit[k] == id) lit = true;
  bool xfer = (flags & ${FLAG_TRANSFER}) != 0;
  bool lane = (flags & ${FLAG_LANE}) != 0;
  if ((u_only >= 0 && id != u_only) || (u_only == -2 && (!sel || xfer)) || (u_only == -3 && !xfer) || (xfer && u_only != -3) || (u_pass == 2 && (flags & ${FLAG_FERRY | FLAG_SPUR | FLAG_TRANSFER | FLAG_MUTE}) != 0)
      || (xfer && (u_pass != 1 || u_xfer < 0.5)) || (u_no_bp == 1 && bp) || (lane != (u_pass == 5)) || (lane && u_lane_kind != (!bp ? 1 : (flags & ${FLAG_LANE_FREE}) != 0 ? 2 : 0))) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  bool hotLink = false;
  if (xfer && a_info.z >= 0.0) for (int k = 0; k < ${LIT_LINKS}; k++) if (k < u_lit_links_n && u_lit_links[k] == int(a_info.z + 0.5)) hotLink = true;
  bool paint = u_pass == 1 && !bp && !xfer && !mute;
  float p = paint && a_col >= 0.0 ? a_col : a_info.z;
  vec3 own = vec3(floor(p / 65536.0), mod(floor(p / 256.0), 256.0), mod(p, 256.0)) / 255.0;
  vec3 col = mute ? mix(own, u_xfer_rgb, ${MUTE_GREY}) : paint && a_col < -1.5 ? u_track_rgb : own;
  float w = xfer ? u_xfer_w : u_pass < 2 ? u_width * a_w + (u_pass == 0 ? u_add : 0.0) + (sel || lit ? u_extra : 0.0)
    : lane ? u_width * a_w + u_add + (sel || lit ? u_extra : 0.0) : u_width;
  if (u_pass == 0 && bp) w += 2.0 * u_rail;
  float faint = 1.0;
  if (u_pass < 2) {
    // thinner than a pixel (zoomed far out): a pixel wide and fainter, as the rail strokes are
    faint = clamp(w, 0.05, 1.0);
    w = max(w, 1.0);
  }
  float along = float(gl_VertexID & 1);
  float side = gl_VertexID < 2 ? -1.0 : 1.0;
  vec4 c0 = project(a_seg.xy);
  vec4 c1 = project(a_seg.zw);
  vec2 half_vp = u_viewport * 0.5;
  vec2 s0 = c0.xy / c0.w * half_vp;
  vec2 s1 = c1.xy / c1.w * half_vp;
  vec2 dir = s1 - s0;
  float len = length(dir);
  dir = len > 1e-6 ? dir / len : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  vec4 c = along < 0.5 ? c0 : c1;
  vec2 off = nrm * side * w * 0.5 + dir * (along * 2.0 - 1.0) * w * 0.5;
  c.xy += off / half_vp * c.w;
  gl_Position = c;
  float ext = (along * 2.0 - 1.0) * w * 0.5, ua = along * len + ext;
  v_cap = vec4(ua, len - ua, side * w * 0.5, w * 0.5);
  v_in = lane && u_lane_in > -1e5 ? 0.5 * (u_width * a_w + u_lane_in + (sel || lit ? u_extra : 0.0)) : -1.0;
  v_period = lane ? u_lane_period : xfer ? max(${TRANSFER_DASH_WIDTHS.toFixed(1)} * w, 5.0) : max(${DASH_WIDTHS.toFixed(1)} * w, 6.0);
  v_dash = (u_pass == 1 && (flags & ${FLAG_FERRY | FLAG_TRANSFER}) != 0) || (lane && (!bp || (flags & ${FLAG_LANE_FREE}) != 0)) ? a_info.w * u_px_per_unit + ua : -1.0;
  v_alpha = faint * (u_pass != 2 && (flags & ${FLAG_FADED}) != 0 ? ${FADED_ALPHA} : 1.0) * (u_pass == 2 ? u_alpha : (sel ? 1.0 : mute ? ${MUTE_ALPHA} : u_dim)) * (xfer ? (hotLink ? 1.0 : u_xfer_alpha) : 1.0);
  v_edge = lane && u_lane_kind == 0 ? u_lane_edge : 0.0;
  if (lane) v_color = u_lane_kind == 0 ? u_bp_mid : u_lane_kind == 2 ? u_rail_rgb : u_lane_rgb;
  else if (u_pass == 0) v_color = bp ? u_rail_rgb : u_casing_rgb;
  else if (xfer) v_color = u_xfer_rgb;
  else {
    v_color = col;
    if (u_pass == 1) {
      if (bp) v_color = mix(v_color, vec3(1.0), 0.45);
      if (id == u_hot || lit) v_color = mix(v_color, vec3(1.0), ${HOT_MIX});
    }
  }
}`;

const SEG_FS = `#version 300 es
precision highp float;
in vec3 v_color;
in float v_alpha;
in vec4 v_cap;
in float v_dash;
flat in float v_period;
flat in float v_in;
flat in float v_edge;
uniform vec3 u_rail_rgb;
out vec4 o;
void main() {
  float past = -min(v_cap.x, v_cap.y);
  if (v_in > 0.0 && (past > 0.0 ? length(vec2(past, v_cap.z)) : abs(v_cap.z)) < v_in) discard;
  float a = past > 0.0 ? clamp(0.5 - (length(vec2(past, v_cap.z)) - v_cap.w), 0.0, 1.0) * v_alpha : v_alpha;
  if (v_dash >= 0.0) {
    // a ferry's dash, its ends softened over a pixel
    float f = mod(v_dash, v_period), on = ${DASH_ON.toFixed(2)} * v_period;
    a *= clamp(min(f, on - f) + 0.5, 0.0, 1.0);
  }
  if (a <= 0.0) discard;   // the stencil passes must not mark a cap's empty corners
  vec3 col = v_color;
  // T-3944: the new lanes' band takes the rail's colour along its outer edge
  if (v_edge > 0.0) col = mix(col, u_rail_rgb, clamp((past > 0.0 ? length(vec2(past, v_cap.z)) : abs(v_cap.z)) - (v_cap.w - v_edge) + 0.5, 0.0, 1.0));
  o = vec4(col * a, a);
}`;

const STOP_VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform vec2 u_r;            // a ring's outer radius and an end's half side, device px
uniform vec3 u_rail_rgb;
uniform float u_rings;       // 0: the ends only
uniform float u_keep;        // T-3297: 1 where buses keep right, -1 left
uniform int u_lit_stops[${LIT_STOPS}]; // T-3890: the stops lit (their places in the stops' buffer), u_lit_stops_n of them
uniform int u_lit_stops_n;
uniform int u_no_bp;         // 1: blueprint stops are not drawn
uniform int u_base;          // the first stop this pass draws, in that buffer
in vec4 a_stop;              // x, y, 1 a ring + 2 a blueprint's, the colour packed
in vec2 a_way;               // the local direction a one-way stop's buses go, else 0
out vec2 v_p;
flat out vec2 v_nrm;         // T-3147: the side of the way buses keep to (u_keep, T-3297), clip space; 0 for both ways
flat out vec3 v_color;
flat out float v_end;
flat out float v_r;
void main() {
  int code = int(a_stop.z + 0.5);
  bool ring = (code & 1) != 0, bp = (code & 2) != 0;
  if (u_no_bp == 1 && bp) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  if (ring && u_rings < 0.5) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float r = ring ? u_r.x : u_r.y;
  vec2 corner = vec2(float(gl_VertexID & 1) * 2.0 - 1.0, gl_VertexID < 2 ? -1.0 : 1.0);
  vec2 off = corner * (r + 2.0);
  vec4 c = project(a_stop.xy);
  vec4 c0 = c;
  c.xy += off / (u_viewport * 0.5) * c.w;
  gl_Position = c;
  v_p = off;
  v_r = r;
  v_end = ring ? 0.0 : 1.0;
  v_nrm = vec2(0.0);
  if (ring && dot(a_way, a_way) > 0.0) {
    vec4 c1 = project(a_stop.xy + a_way);
    vec2 d = (c1.xy / c1.w - c0.xy / c0.w) * (u_viewport * 0.5);
    if (length(d) > 1e-6) { d = normalize(d); v_nrm = vec2(d.y, -d.x) * u_keep; }
  }
  float p = a_stop.w;
  v_color = bp ? u_rail_rgb : vec3(floor(p / 65536.0), mod(floor(p / 256.0), 256.0), mod(p, 256.0)) / 255.0;
  for (int k = 0; k < ${LIT_STOPS}; k++) if (k < u_lit_stops_n && u_lit_stops[k] == gl_InstanceID + u_base) v_color = mix(v_color, vec3(1.0), ${HOT_MIX});
}`;

const STOP_FS = `#version 300 es
precision highp float;
uniform vec3 u_fill;
uniform float u_rim;         // device px
in vec2 v_p;
flat in vec2 v_nrm;
flat in vec3 v_color;
flat in float v_end;
flat in float v_r;
out vec4 o;
void main() {
  float d;
  if (v_end > 0.5) {
    float cr = 0.36 * v_r;       // the bus bullet's corner share of the side (BUS_CORNER, game/bullet.ts) x 2
    vec2 q = abs(v_p) - vec2(v_r - cr);
    d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - cr;
  } else d = length(v_p) - v_r;
  float cover = clamp(0.5 - d, 0.0, 1.0);
  if (cover <= 0.0) discard;
  vec3 fillc = u_fill;
  if (v_nrm != vec2(0.0)) fillc = mix(u_fill, v_color, clamp(dot(v_p, v_nrm) + 0.5, 0.0, 1.0));
  vec3 c = mix(fillc, v_color, clamp(d + u_rim + 0.5, 0.0, 1.0));
  o = vec4(c * cover, cover);
}`;

const ARROW_VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform vec3 u_size;         // the route's half width, the arrow's half width, its casing, device px
uniform float u_every;       // every this many-th arrow is drawn
uniform float u_m_px;        // device px a ground metre spans
uniform float u_clear;       // device px from a stop's middle an arrow's back keeps clear of
uniform int u_sel;
uniform int u_hot;
uniform float u_dim;
uniform int u_no_bp;         // 1: blueprint arrows are not drawn
in vec4 a_arrow;             // x, y, direction
in vec4 a_arrow2;            // colour packed, line, its place in its line's arrows, metres to its nearest stop
in float a_bp;
out vec2 v_p;
flat out vec3 v_color;
flat out float v_alpha;
void main() {
  float w = u_size.y, l = 0.8 * w, t = 2.0 * u_size.x;   // a chevron stroked as thick as the route
  if ((u_no_bp == 1 && a_bp > 0.5) || mod(a_arrow2.z, u_every) > 0.5 || a_arrow2.w * u_m_px < u_clear + 0.5 * l) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec4 c0 = project(a_arrow.xy);
  vec4 c1 = project(a_arrow.xy + a_arrow.zw);
  vec2 half_vp = u_viewport * 0.5;
  vec2 dir = c1.xy / c1.w * half_vp - c0.xy / c0.w * half_vp;
  dir = length(dir) > 1e-6 ? normalize(dir) : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  vec2 p = corner * (vec2(0.5 * (l + t), w + 0.5 * t) + u_size.z + 1.0);
  c0.xy += (dir * p.x + nrm * p.y) / half_vp * c0.w;
  gl_Position = c0;
  v_p = p;
  int id = int(a_arrow2.y + 0.5);
  float q = a_arrow2.x;
  vec3 col = vec3(floor(q / 65536.0), mod(floor(q / 256.0), 256.0), mod(q, 256.0)) / 255.0;
  if (a_bp > 0.5) col = mix(col, vec3(1.0), 0.45);
  if (id == u_hot) col = mix(col, vec3(1.0), ${HOT_MIX});
  v_color = col;
  v_alpha = id == u_sel ? 1.0 : u_dim;
}`;

const ARROW_FS = `#version 300 es
precision highp float;
uniform vec3 u_size;
uniform vec3 u_casing_rgb;
in vec2 v_p;
flat in vec3 v_color;
flat in float v_alpha;
out vec4 o;
void main() {
  float w = u_size.y, l = 0.8 * w, t = 2.0 * u_size.x;
  // a chevron, its point ahead, its stroke as thick as the route
  vec2 q = vec2(v_p.x, abs(v_p.y));
  vec2 pa = q - vec2(0.5 * l, 0.0), ba = vec2(-l, w);
  float d = length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0)) - 0.5 * t;
  float body = clamp(0.5 - d, 0.0, 1.0);
  // its casing only off the route, whose own casing is under it
  float rim = q.y > u_size.x ? clamp(0.5 - (d - u_size.z), 0.0, 1.0) : body;
  float a = rim * v_alpha;
  if (a <= 0.0) discard;
  o = vec4(mix(u_casing_rgb, v_color, body / max(rim, 1e-3)) * a, a);
}`;

/** T-3167: in the Level display a route is this share of its usual width, in the ground level's green */
const LEVEL_WIDTH_SHARE = 0.45;
const packed = (r: number, g: number, b: number) => r * 65536 + g * 256 + b;
const pack = (colour: string) => {
  const [r, g, b] = rgb(colour);
  return packed(r, g, b);
};

function segmentMid(b: Built, i: number) {
  return b.cum[i] + 0.5 * Math.hypot(b.seg[i * 4 + 2] - b.seg[i * 4], b.seg[i * 4 + 3] - b.seg[i * 4 + 1]);
}


/** How the renderer styles the pass: its own widths and colours, which this file does not import. */
export interface BusStyle {
  /** a rail line's width and casing, device px (`renderer.draw`'s `wLine` and `casing`), and a selected line's extra */
  wLine: number;
  casing: number;
  wSel: number;
  /** blueprint's fill and rail colours, and the rail's share of a line's width (at least a pixel) */
  bpMid: Float32Array;
  rail: Float32Array;
  railShare: number;
  sel: number;
  hot: number;
  /** T-2993: lines lit as the hovered one, numbers (at most LIT_MAX) */
  lit: readonly number[];
  /** T-3890: bus stops lit (ids): the hovered and the selected stop's places */
  litStops: readonly number[];
  dim: number;
  shades: ShadeColours;
  fill: Float32Array;
  casingRgb: Float32Array;
  /** T-2452: the track display colouring the routes, with the run profiles (the network's keyframes)
   * the Speed view reads, and the plain track's colour */
  paint: TrackPaint | null;
  phases: Float32Array;
  meta: ProfileMeta;
  trackRgb: Float32Array;
  /** T-4262: the target drawn into has a stencil buffer; absent: asked of GL (a getParameter waits for the GPU) */
  stencil?: boolean;
}

const sameSet = (a: ReadonlySet<number>, b: ReadonlySet<number>) => a === b || (a.size === b.size && [...a].every((x) => b.has(x)));
/** T-4150: `busStopLinks` again only when a bus line's stops are other objects */
let stopLinksLast: { lines: { line: number; stops: readonly unknown[] }[]; out: number[] } | null = null;
function stopLinksOf(lines: Parameters<typeof busStopLinks>[0]): number[] {
  const was = stopLinksLast;
  if (was && !checkPatches() && was.lines.length === lines.length && was.lines.every((x, i) => x.line === lines[i].line && x.stops === lines[i].stops)) return was.out;
  const out = busStopLinks(lines);
  stopLinksLast = { lines: lines.map((x) => ({ line: x.line, stops: x.stops })), out };
  return out;
}

/** T-4150 stage 2: each bus line's source as last made, by its figures (its row with it) */
const sourceOf = new WeakMap<LineStats, { l: LineInput; src: BusSource }>();
function busBuilt(st: LineStats, b: NonNullable<LineStats["bus"]>): boolean {
  return b.built && (!!b.ferry || st.status !== "planned");
}

function busSource(l: LineInput, st: LineStats, b: NonNullable<LineStats["bus"]>): BusSource {
  const stops: number[] = [], spurs: number[] = [], stopIds: number[] = [], transfers: number[] = [];
  // a ferry's stops are its ports, drawn as the stations they are
  if (!b.ferry) for (const s of b.stops) {
    stops.push(s.lng, s.lat, s.kind);
    stopIds.push(s.id);
    if (s.at && (s.at[0] !== s.lng || s.at[1] !== s.lat)) transfers.push(s.lng, s.lat, s.at[0], s.at[1]);
  }
  for (const p of b.ferry?.ports ?? []) spurs.push(...p.landing, ...p.berth);
  const marks = b.ferry ? b.ferry.ports.flatMap((p) => p.berth) : b.stops.flatMap((s) => [s.lng, s.lat]);
  const n = marks.length / 2;
  const runs = st.status === "running" && Math.max(l.tph.high, l.tph.medium, l.tph.low) > 0 && st.stopS.length === 2 && st.stopS.every((s) => s.length === n);
  return { id: l.num, colour: l.colour, built: busBuilt(st, b), faded: st.status === "inactive", route: b.routeLL, street: b.streetLL, stops, stopIds, transfers, ferry: !!b.ferry, brt: !!b.brt, lanes: b.lanes ?? [], spurs, marks, stopS: runs ? st.stopS : null, oneWay: !!st.loop && st.oneWay, ways: st.oneWayAt ?? {} };
}

export class BusLayer {
  private gl: WebGL2RenderingContext | null = null;
  private segProg: WebGLProgram | null = null;
  private stopProg: WebGLProgram | null = null;
  private su: Record<string, WebGLUniformLocation | null> = {};
  private pu: Record<string, WebGLUniformLocation | null> = {};
  private segVao: WebGLVertexArrayObject | null = null;
  private stopVao: WebGLVertexArrayObject | null = null;
  private stationStopVao: WebGLVertexArrayObject | null = null;
  private arrowProg: WebGLProgram | null = null;
  private au: Record<string, WebGLUniformLocation | null> = {};
  private arrowVao: WebGLVertexArrayObject | null = null;
  /** T-2991: the one-way arrows in the build drawn (checks read it) */
  arrows = 0;
  private bufs: WebGLBuffer[] = [];
  private lines: BusSource[] = [];
  /** counts `set`s that changed the lines (the renderer's stroke cache, T-1638) */
  version = 0;
  /** T-2982: the dashed lines from stops to the train stations beside them (checks read it) */
  transfers = 0;
  /** T-3890: the connectors between stops at one place for demand, and between stops a walk apart (checks read them) */
  links = 0;
  walks = 0;
  private linkSrc: LinkSource[] = [];
  private byId = new Map<number, BusSource>();
  private built: Built | null = null;
  get pickSegments() { return this.built?.seg; }
  /** the build the GPU holds */
  private onGpu: Built | null = null;
  private last: Drawn | null = null;
  private litList = new Int32Array(LIT_MAX);

  init(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.segProg = compile(gl, SEG_VS, SEG_FS);
    this.stopProg = compile(gl, STOP_VS, STOP_FS);
    this.su = uniforms(gl, this.segProg, [...PROJECT_UNIFORMS, "u_viewport", "u_width", "u_add", "u_extra", "u_pass", "u_sel", "u_hot", "u_lit", "u_lit_n", "u_only", "u_dim", "u_alpha", "u_casing_rgb", "u_bp_mid", "u_rail_rgb", "u_rail", "u_px_per_unit", "u_track_rgb", "u_xfer", "u_xfer_w", "u_xfer_rgb", "u_xfer_alpha", "u_lit_links", "u_lit_links_n", "u_lane_kind", "u_lane_rgb", "u_lane_period", "u_lane_in", "u_lane_edge", "u_no_bp"]);
    this.pu = uniforms(gl, this.stopProg, [...PROJECT_UNIFORMS, "u_viewport", "u_r", "u_rail_rgb", "u_rings", "u_fill", "u_rim", "u_keep", "u_lit_stops", "u_lit_stops_n", "u_base", "u_no_bp"]);
    this.arrowProg = compile(gl, ARROW_VS, ARROW_FS);
    this.au = uniforms(gl, this.arrowProg, [...PROJECT_UNIFORMS, "u_viewport", "u_size", "u_every", "u_m_px", "u_clear", "u_sel", "u_hot", "u_dim", "u_casing_rgb", "u_no_bp"]);
    this.arrowVao = gl.createVertexArray();
    this.segVao = gl.createVertexArray();
    this.stopVao = gl.createVertexArray();
    this.stationStopVao = gl.createVertexArray();
    this.bufs = [];
    this.onGpu = null;
  }

  /** T-3084: the bus line whose route is being redrawn (its number), -1 for none: drawn muted, with no stops */
  private muted = -1;

  /** Mute a line's route while Edit route replaces it; true when that changed what is drawn. */
  setMuted(line: number): boolean {
    if (line === this.muted) return false;
    this.muted = line;
    this.built = null;
    this.version++;
    return true;
  }

  /** T-4147: routes drawn ahead of the world (game/pending.ts), and the world last taken, to draw them over it */
  private over: ReadonlyMap<number, BusAhead> | null = null;
  private lastW: WorldView | null = null;
  private lastHide: ReadonlySet<number> = new Set();

  /** Draw these lines on their new routes until the next call (null: as the world has them); true when that changed
   * what is drawn. */
  setAhead(over: ReadonlyMap<number, BusAhead> | null): boolean {
    if (!over && !this.over) return false;
    this.over = over;
    return this.set(this.lastW, this.lastHide);
  }

  /** Take the world's bus lines; true when what is drawn changed. */
  set(w: WorldView | null, hide: ReadonlySet<number> = new Set()): boolean {
    const was = this.lastW, wasHide = this.lastHide, groups = dotGroups.peek();
    this.lastW = w;
    this.lastHide = hide;
    // T-4150: an edit that changed no bus line, no BRT station and no passage, the places and the groups as they were
    if (w && was && w !== was && !this.over && groups === this.lastGroups && sameSet(hide, wasHide) && busPlaces(w) === busPlaces(was) && w.save.keeps === was.save.keeps && !this.drawnChanged(was, w)) {
      if (checkPatches() && this.rebuilt(w, hide)) console.error("T-4150 check: the bus layer kept differs from a whole build");
      return false;
    }
    this.lastGroups = groups;
    return this.rebuilt(w, hide);
  }

  /** the distance groups last drawn from */
  private lastGroups: unknown = null;

  /** Whether an edit from `a` to `b` changed a bus line, a BRT station or the passages (all the layer reads but the places). */
  private drawnChanged(a: WorldView, b: WorldView): boolean {
    const d = worldDiff(a, b);
    if (!d || d.links) return true;
    for (const id of d.lines) if (a.lineStats[id]?.bus || b.lineStats[id]?.bus) return true;
    // (a BRT station's dashed joins read every station of its group: where they are and whether they are built)
    const groups = dotGroups.peek();
    for (const [x, y] of d.stations.values()) {
      if (x?.brt || y?.brt) return true;
      const g = groups?.of.get((y ?? x)!.id), members = g !== undefined ? groups!.members.get(g) : undefined;
      // (T-4150 stage 2: the world's stations by id only for a group of more than the station itself)
      if (members && members.length > 1 && members.some((id) => stationsById(b).get(id)?.brt)) return true;
    }
    return false;
  }

  /** The layer's lines from the world; true when what is drawn changed. */
  private rebuilt(w: WorldView | null, hide: ReadonlySet<number>): boolean {
    const next: BusSource[] = [], nextLinks: LinkSource[] = [];
    if (w) {
      for (const l of w.save.lines) {
        const st = w.lineStats[l.id], b = st?.bus;
        // T-3420: a line the player hid is not drawn
        if (!b || b.routeLL.length < 4 || hide.has(l.num)) continue;
        // T-4150 stage 2: a line's source is made again only when its row or figures are other objects (`transfers` gets
        // the stop links' dashes below, so each draw has its own copy)
        let k = sourceOf.get(st);
        if (!k || k.l !== l || checkPatches()) sourceOf.set(st, (k = { l, src: busSource(l, st, b) }));
        next.push({ ...k.src, transfers: k.src.transfers.slice() });
      }
      // T-4147: a route drawn ahead replaces the line's, with no stops (the sim places them) until the world holds it
      for (const [num, o] of this.over ?? []) {
        const i = next.findIndex((x) => x.id === num), had = i >= 0 ? next[i] : null;
        if ((!had && o.colour === undefined) || hide.has(num)) continue;
        const line: BusSource = { id: num, colour: o.colour ?? had!.colour, built: had?.built ?? false, faded: had?.faded ?? false, route: o.route, street: [], stops: [], stopIds: [], transfers: [], ferry: !!o.ferry || !!had?.ferry, brt: had?.brt ?? false, lanes: [], spurs: o.ferry?.spurs ?? [], marks: o.ferry?.marks ?? [], stopS: null, oneWay: false, ways: {} };
        if (i >= 0) next[i] = line;
        else next.push(line);
      }
      // T-2992: a plain stop within demand's merge of another line's stop at a train station
      const links = stopLinksOf(w.save.lines.flatMap((l) => { const b = w.lineStats[l.id]?.bus; return b && !b.ferry ? [{ line: l.num, stops: b.stops }] : []; }));
      const byNum = new Map(next.map((x) => [x.id, x]));
      for (let i = 0; i + 4 < links.length; i += 5) byNum.get(links[i])?.transfers.push(links[i + 1], links[i + 2], links[i + 3], links[i + 4]);
      // T-3890: the connectors between stops that connect, both lines drawn
      for (const k of busPlaces(w).links) {
        const la = byNum.get(k.a.line), lb = byNum.get(k.b.line);
        if (la && lb) nextLinks.push({ at: [k.a.lng, k.a.lat, k.b.lng, k.b.lat], lines: [k.a.line, k.b.line], stops: [k.a.id, k.b.id], bp: !la.built || !lb.built, walk: k.walk });
      }
      // T-4083: the connections made from bus stops, dashed as a walk; a station's end lit with the station's stop
      for (const { a, b } of drawnConnections(w)) {
        const la = byNum.get(a.line), lb = b.line >= 0 ? byNum.get(b.line) : undefined;
        if (la && (lb || b.line < 0)) nextLinks.push({ at: [a.lng, a.lat, b.lng, b.lat], lines: [a.line, b.line], stops: [a.id, b.id], bp: !la.built || !b.built, walk: true });
      }
      // T-4079: a BRT station's joins with no passage, lit with the station's stop (its id the station's node)
      for (const [a, b] of brtJoins(w, dotGroups.peek()?.members.values() ?? [])) nextLinks.push({ at: [a.lng, a.lat, b.lng, b.lat], lines: [-2, -2], stops: [a.num, b.num], bp: !a.built || !b.built, walk: true });
    }
    const was = this.lines;
    const sameS = (a: number[][] | null, b: number[][] | null) => a === b || (!!a && !!b && a.length === b.length && a.every((s, k) => sameNumbers(s, b[k])));
    const sameLinks = this.linkSrc.length === nextLinks.length && this.linkSrc.every((x, i) => sameNumbers(x.at, nextLinks[i].at) && sameNumbers(x.stops, nextLinks[i].stops) && x.bp === nextLinks[i].bp);
    if (sameLinks && was.length === next.length && was.every((x, i) => {
      const y = next[i];
      return x.id === y.id && x.route === y.route && x.stopS === y.stopS && x.lanes === y.lanes && x.street === y.street && x.stops === y.stops && x.marks === y.marks && x.spurs === y.spurs && x.colour === y.colour && x.built === y.built && x.brt === y.brt && x.oneWay === y.oneWay && sameNumbers(x.transfers, y.transfers) || x.id === y.id && x.colour === y.colour && x.built === y.built && x.brt === y.brt && x.oneWay === y.oneWay && sameNumbers(x.lanes, y.lanes) && sameNumbers(x.route, y.route) && sameNumbers(x.street, y.street) && sameNumbers(x.stops, y.stops) && sameNumbers(x.transfers, y.transfers) && sameNumbers(x.spurs, y.spurs) && sameNumbers(x.marks, y.marks) && sameS(x.stopS, y.stopS);
    })) return false;
    this.lines = next;
    this.linkSrc = nextLinks;
    this.links = nextLinks.filter((k) => !k.walk).length;
    this.walks = nextLinks.length - this.links;
    this.transfers = next.reduce((n, l) => n + l.transfers.length / 4, 0);
    this.byId = new Map(next.map((l) => [l.id, l]));
    this.built = null;
    this.version++;
    return true;
  }

  /** There is a bus line to draw. */
  get any(): boolean {
    return this.lines.length > 0;
  }

  has(line: number): boolean {
    return this.byId.has(line);
  }

  private local(a: Anchor): Built {
    if (this.built && this.built.a === a) return this.built;
    const profitCuts = (l: BusSource) => this.profit && l.built ? Math.max(0, l.marks.length / 2 - 2) : 0;
    const retraces = (l: BusSource) => l.built && l.oneWay ? twoWayIntervals(l.route) : [];
    const cuts = (l: BusSource) => profitCuts(l) + 2 * retraces(l).length;
    // Buses still go the long way over 180.
    const torn = (l: BusSource, p: [number, number], q: [number, number]) => l.ferry ? tornAt(...p, ...q, a) : null;
    let nSeg = this.linkSrc.length, nStop = 0;
    for (const l of this.lines) {
      for (let i = 2; l.ferry && i + 1 < l.route.length; i += 2) if (torn(l, toLocal(l.route[i - 2], l.route[i - 1], a), toLocal(l.route[i], l.route[i + 1], a))) nSeg++;
      nSeg += l.route.length / 2 - 1 + cuts(l) + l.spurs.length / 4 + l.transfers.length / 4;
      nStop += l.street.length / 2 + l.stops.length / 3;
      for (let k = 0; k + 1 < l.lanes.length; k += 2 + 2 * l.lanes[k + 1]) nSeg += Math.max(0, l.lanes[k + 1] - 1);
    }
    const seg = new Float32Array(nSeg * 4), info = new Float32Array(nSeg * 4);
    const rings: number[] = [], ends: number[] = [], ringLine: number[] = [], endLine: number[] = [];
    const sRings: number[] = [], sEnds: number[] = [], sRingLine: number[] = [], sEndLine: number[] = [];
    const idRings: number[] = [], idEnds: number[] = [], idSRings: number[] = [], idSEnds: number[] = [];
    const wRings: number[] = [], wEnds: number[] = [], wSRings: number[] = [], wSEnds: number[] = [];
    const k = new Map<number, number>();
    const cum = new Float64Array(nSeg), range = new Map<number, [number, number]>();
    const stopAlong = new Map<number, number[]>();
    let at = 0;
    for (const l of this.lines) {
      const muted = l.id === this.muted;
      const col = pack(l.colour), flags = muted ? FLAG_MUTE | (l.ferry ? FLAG_FERRY : 0) : (l.built ? 0 : FLAG_BLUEPRINT) | (l.faded ? FLAG_FADED : 0) | (l.ferry ? FLAG_FERRY : 0), code = l.built ? 0 : 2;
      let px = NaN, py = NaN, sumY = 0, run = 0;
      const first = at;
      // Leave space before the uncut route so the split segments never overwrite unread points.
      at += cuts(l);
      const start = at;
      const segment = (x0: number, y0: number, x1: number, y1: number, from: number) => {
        seg.set([x0, y0, x1, y1], at * 4);
        info.set([l.id, flags, col, from], at * 4);
        cum[at++] = from;
      };
      for (let i = 0; i + 1 < l.route.length; i += 2) {
        const [x, y] = toLocal(l.route[i], l.route[i + 1], a);
        sumY += y;
        if (i > 0) {
          const cut = torn(l, [px, py], [x, y]);
          if (cut) {
            if (px !== cut.out) segment(px, py, cut.out, cut.y, run);
            run += Math.hypot(cut.out - px, cut.y - py);
            px = cut.back;
            py = cut.y;
          }
          if (!cut || px !== x) segment(px, py, x, y, run);
          run += Math.hypot(x - px, y - py);
        }
        px = x;
        py = y;
      }
      if (start > first && at > start) {
        const end = at;
        const stops = profitCuts(l) ? projectStops({ seg, cum, a }, l, start, end) : [];
        if (stops.length) stopAlong.set(l.id, stops);
        at = first;
        splitRoute(seg, cum, start, end, run, stops, retraces(l), segment);
      }
      range.set(l.id, [first, at - first]);
      for (let i = 0; !muted && i + 3 < l.spurs.length; i += 4) {
        const [x0, y0] = toLocal(l.spurs[i], l.spurs[i + 1], a), [x1, y1] = toLocal(l.spurs[i + 2], l.spurs[i + 3], a);
        seg.set([x0, y0, l.ferry ? x0 + eastStep(x1 - x0) : x1, y1], at * 4);
        info.set([l.id, (flags & ~FLAG_FERRY) | FLAG_SPUR, col, 0], at * 4);
        at++;
      }
      k.set(l.id, kAtY(sumY / (l.route.length / 2), a));
      for (let i = 0; !muted && i + 1 < l.street.length; i += 2) {
        const [x, y] = toLocal(l.street[i], l.street[i + 1], a);
        rings.push(x, y, 1 + code, col);
        ringLine.push(l.id);
        idRings.push(-1);
        wRings.push(0, 0);
      }
      for (let i = 0; !muted && i + 2 < l.stops.length; i += 3) {
        const kind = l.stops[i + 2];
        // T-2938, T-2948: a line's two ends are drawn as ends, and its stops at a train station as stops, over it
        const end = kind === 0 || (kind === 1 && (i === 0 || i + 3 >= l.stops.length));
        const [x, y] = toLocal(l.stops[i], l.stops[i + 1], a);
        const h = l.ways[String(l.stopIds[i / 3])];
        const way = !end && h !== undefined ? [Math.cos(h), -Math.sin(h)] : [0, 0];
        if (end) (kind === 1 ? sEnds : ends).push(x, y, code, col), (kind === 1 ? sEndLine : endLine).push(l.id), (kind === 1 ? wSEnds : wEnds).push(0, 0), (kind === 1 ? idSEnds : idEnds).push(l.stopIds[i / 3]);
        else (kind === 1 ? sRings : rings).push(x, y, 1 + code, col), (kind === 1 ? sRingLine : ringLine).push(l.id), (kind === 1 ? wSRings : wRings).push(...way), (kind === 1 ? idSRings : idRings).push(l.stopIds[i / 3]);
      }
    }
    // T-2982: the transfer lines last, out of the picking, each dashed from its stop
    const pickCount = at;
    for (const l of this.lines) {
      for (let i = 0; l.id !== this.muted && i + 3 < l.transfers.length; i += 4) {
        const [x0, y0] = toLocal(l.transfers[i], l.transfers[i + 1], a), [x1, y1] = toLocal(l.transfers[i + 2], l.transfers[i + 3], a);
        seg.set([x0, y0, x1, y1], at * 4);
        info.set([l.id, FLAG_TRANSFER, -1, 0], at * 4);
        at++;
      }
    }
    // T-3890: the connectors, after them; each one's place in `linkStops` in its colour slot
    const linkStops: number[] = [];
    for (const k of this.linkSrc) {
      if (k.lines.includes(this.muted)) continue;
      const [x0, y0] = toLocal(k.at[0], k.at[1], a), [x1, y1] = toLocal(k.at[2], k.at[3], a);
      seg.set([x0, y0, x1, y1], at * 4);
      info.set([-5, FLAG_TRANSFER | (k.bp ? FLAG_BLUEPRINT : 0), linkStops.length / 2, 0], at * 4);
      linkStops.push(k.stops[0], k.stops[1]);
      at++;
    }
    // T-3944: the BRT lanes, last; each run's dashes carried on across its points
    const laneFirst = at;
    for (const l of this.lines) {
      if (l.id === this.muted) continue;
      const v = l.lanes, col = pack(l.colour);
      for (let k = 0; k + 1 < v.length; k += 2 + 2 * v[k + 1]) {
        const kind = v[k], n = v[k + 1], flags = FLAG_LANE | (l.faded ? FLAG_FADED : 0) | (kind < 2 ? FLAG_BLUEPRINT : 0) | (kind === 1 ? FLAG_LANE_FREE : 0);
        let px = 0, py = 0, run = 0;
        for (let i = 0; i < n; i++) {
          const [x, y] = toLocal(v[k + 2 + 2 * i], v[k + 3 + 2 * i], a);
          if (i > 0) {
            seg.set([px, py, x, y], at * 4);
            info.set([l.id, flags, col, run], at * 4);
            run += Math.hypot(x - px, y - py);
            at++;
          }
          px = x;
          py = y;
        }
      }
    }
    const arrows: number[] = [];
    for (const l of this.lines) {
      const r = range.get(l.id);
      if (!l.oneWay || !r || !r[1] || l.id === this.muted) continue;
      const kl = k.get(l.id) ?? 1, step = ONE_WAY_STEP_M * ARROW_SPREAD * kl, col = pack(l.colour), last = r[0] + r[1] - 1;
      const len = cum[last] + Math.hypot(seg[last * 4 + 2] - seg[last * 4], seg[last * 4 + 3] - seg[last * 4 + 1]);
      const near: [number, number][] = [];
      for (let i = 0; i + 1 < l.marks.length; i += 2) near.push(toLocal(l.marks[i], l.marks[i + 1], a));
      for (let i = 0; i + 1 < l.street.length; i += 2) near.push(toLocal(l.street[i], l.street[i + 1], a));
      const way = routeWay(l);
      for (let m = 0; (m + 0.5) * step < len; m++) {
        const s = (m + 0.5) * step;
        if (way(s) === 3) continue;
        const [x, y] = pointAlong(seg, cum, r, s), [x0, y0] = pointAlong(seg, cum, r, s - ARROW_TURN_M * kl), [x1, y1] = pointAlong(seg, cum, r, s + ARROW_TURN_M * kl);
        const d = Math.hypot(x1 - x0, y1 - y0);
        // (nor over the edge of the world as held)
        if (!(d > 0) || d > EARTH_C / 2) continue;
        let clear = Infinity;
        for (const p of near) clear = Math.min(clear, Math.hypot(p[0] - x, p[1] - y));
        arrows.push(x, y, (x1 - x0) / d, (y1 - y0) / d, col, l.id, m, clear / kl, l.built ? 0 : 1);
      }
    }
    const stopCount = (rings.length + ends.length + sRings.length + sEnds.length) / 4;
    this.built = {
      a, seg, info, count: at, pickCount, stops: Float32Array.from([...rings, ...ends, ...sRings, ...sEnds]), stopCount,
      plainCount: (rings.length + ends.length) / 4,
      stopLine: Int32Array.from([...ringLine, ...endLine, ...sRingLine, ...sEndLine]),
      stopId: Int32Array.from([...idRings, ...idEnds, ...idSRings, ...idSEnds]),
      stopWay: Float32Array.from([...wRings, ...wEnds, ...wSRings, ...wSEnds]),
      stopEnd: Uint8Array.from([...ringLine.map(() => 0), ...endLine.map(() => 1), ...sRingLine.map(() => 0), ...sEndLine.map(() => 1)]),
      k, cum, range, stopAlong, arrows: new Float32Array(arrows), linkStops, laneFirst,
    };
    return this.built;
  }

  private upload(b: Built) {
    const gl = this.gl!;
    for (const x of this.bufs) gl.deleteBuffer(x);
    this.bufs = [];
    const put = (data: Float32Array, name: string, size: number, prog: WebGLProgram) => {
      const buf = gl.createBuffer()!;
      this.bufs.push(buf);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data.length ? data : new Float32Array(size), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, name);
      if (loc < 0) return;
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(loc, 1);
    };
    gl.bindVertexArray(this.segVao);
    put(b.seg, "a_seg", 4, this.segProg!);
    put(b.info, "a_info", 4, this.segProg!);
    put(this.segWidths(b), "a_w", 1, this.segProg!);
    this.wBuf = this.bufs[this.bufs.length - 1];
    this.widthsFor = b;
    put(new Float32Array(b.count).fill(-1), "a_col", 1, this.segProg!);
    this.cBuf = this.bufs[this.bufs.length - 1];
    this.coloursFor = [b];
    gl.bindVertexArray(this.stopVao);
    put(b.stops, "a_stop", 4, this.stopProg!);
    const stopBuf = this.bufs[this.bufs.length - 1];
    put(b.stopWay, "a_way", 2, this.stopProg!);
    const wayBuf = this.bufs[this.bufs.length - 1];
    // the stops at train stations: the same buffers from their first, drawn in a pass of their own
    gl.bindVertexArray(this.stationStopVao);
    for (const [name, buf, size] of [["a_stop", stopBuf, 4], ["a_way", wayBuf, 2]] as const) {
      const loc = gl.getAttribLocation(this.stopProg!, name);
      if (loc < 0) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, b.plainCount * size * 4);
      gl.vertexAttribDivisor(loc, 1);
    }
    if (b.arrows.length) {
      gl.bindVertexArray(this.arrowVao);
      const buf = gl.createBuffer()!;
      this.bufs.push(buf);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, b.arrows, gl.STATIC_DRAW);
      for (const [name, size, at] of [["a_arrow", 4, 0], ["a_arrow2", 4, 4], ["a_bp", 1, 8]] as const) {
        const l = gl.getAttribLocation(this.arrowProg!, name);
        if (l < 0) continue;
        gl.enableVertexAttribArray(l);
        gl.vertexAttribPointer(l, size, gl.FLOAT, false, ARROW_STRIDE * 4, at * 4);
        gl.vertexAttribDivisor(l, 1);
      }
    }
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    this.onGpu = b;
  }

  /** Draw the bus lines in the renderer's frame: the shaded corridors first (under everything the
   * renderer draws), then casings, colours and stops. Leaves the blend as it found it. */
  draw(lc: LocalCamera, a: Anchor, vp: readonly [number, number], zoom: number, dpr: number, s: BusStyle) {
    this.last = null;
    if (!this.lines.length || !this.gl || !this.segProg) return;
    const gl = this.gl;
    const b = this.local(a);
    if (!b.count) return;
    if (this.onGpu !== b) this.upload(b);
    if (this.widthsFor !== b && this.wBuf) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.wBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.segWidths(b), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      this.widthsFor = b;
    }
    const cKey = [b, s.paint, s.paint === "speed" ? s.phases : null, s.paint === "speed" ? s.meta : null,
      s.paint === "profit" ? this.profit : null, s.paint === "direction" ? s.shades : null];
    if (this.cBuf && (cKey.length !== this.coloursFor.length || cKey.some((v, i) => v !== this.coloursFor[i]))) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.cBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.segColours(b, s), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);
      this.coloursFor = cKey;
    }
    const bus = s.wLine * WIDTH_SHARE * (s.paint === "level" ? LEVEL_WIDTH_SHARE : 1);
    const u = this.su;
    gl.useProgram(this.segProg);
    gl.uniform1i(this.su.u_no_bp, hidden.blueprints ? 1 : 0);
    setCamera(gl, u, lc);
    gl.uniform2f(u.u_viewport, vp[0], vp[1]);
    gl.uniform1i(u.u_sel, s.sel);
    gl.uniform1i(u.u_hot, s.hot);
    this.litList.fill(-1);
    s.lit.slice(0, LIT_MAX).forEach((v, k) => (this.litList[k] = v));
    gl.uniform1iv(u.u_lit, this.litList);
    gl.uniform1i(u.u_lit_n, Math.min(s.lit.length, LIT_MAX));
    gl.uniform1f(u.u_dim, s.dim);
    gl.uniform1f(u.u_extra, s.wSel * WIDTH_SHARE);
    gl.uniform3fv(u.u_casing_rgb, s.casingRgb);
    gl.uniform3fv(u.u_bp_mid, s.bpMid);
    gl.uniform3fv(u.u_rail_rgb, s.rail);
    gl.uniform3fv(u.u_track_rgb, s.trackRgb);
    gl.uniform1f(u.u_rail, Math.max(1 * dpr, s.railShare * bus));
    gl.uniform1f(u.u_px_per_unit, pxPerUnitAt(zoom) * dpr);
    // T-2982: the transfer lines from where the stop rings show
    gl.uniform1f(u.u_xfer, zoom >= BUS_RING_ZOOM ? 1 : 0);
    gl.uniform1f(u.u_xfer_w, TRANSFER_PX * dpr);
    gl.uniform3fv(u.u_xfer_rgb, rgbf(s.shades.mapInk));
    gl.uniform1f(u.u_xfer_alpha, TRANSFER_ALPHA);
    // T-3890: the connectors of the hovered and the selected stop's places, lit
    const lit = new Set(s.litStops), on: number[] = [];
    for (let i = 0; i < b.linkStops.length && on.length < LIT_LINKS; i += 2) if (lit.has(b.linkStops[i]) || lit.has(b.linkStops[i + 1])) on.push(i / 2);
    const litLinks = new Int32Array(LIT_LINKS).fill(-1);
    litLinks.set(on);
    gl.uniform1iv(u.u_lit_links, litLinks);
    gl.uniform1i(u.u_lit_links_n, on.length);
    gl.bindVertexArray(this.segVao);
    // The selected line's corridor as an outline of its union (T-1490): the stencil gets 1 inside the
    // corridor widened by half the outline and 0 inside it narrowed by half, so what stays 1 is a ring
    // along the edge, however the segments and caps overlap; the colour pass then draws the ring once
    // (the stencil goes to 0 where it draws).
    if (this.byId.has(s.sel) && s.sel !== this.muted && !this.byId.get(s.sel)!.ferry && (s.stencil ?? (gl.getParameter(gl.STENCIL_BITS) ?? 0) > 0)) {
      const edge = 2 * CORRIDOR_M * (b.k.get(s.sel) ?? 1) * pxPerUnitAt(zoom) * dpr, half = 0.5 * OUTLINE_PX * dpr;
      gl.uniform1i(u.u_pass, 2);
      gl.uniform1i(u.u_only, s.sel);
      gl.uniform1f(u.u_alpha, 1);
      gl.enable(gl.STENCIL_TEST);
      gl.clearStencil(0);
      gl.clear(gl.STENCIL_BUFFER_BIT);
      gl.colorMask(false, false, false, false);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
      for (const [ref, width] of [[1, edge + half * 2], [0, Math.max(0, edge - half * 2)]] as const) {
        if (width <= 0) continue;
        gl.stencilFunc(gl.ALWAYS, ref, 0xff);
        gl.uniform1f(u.u_width, width);
        gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.count);
      }
      gl.colorMask(true, true, true, true);
      gl.stencilFunc(gl.EQUAL, 1, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.ZERO);
      gl.uniform1f(u.u_alpha, OUTLINE_ALPHA);
      gl.uniform1f(u.u_width, edge + half * 2);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.count);
      gl.disable(gl.STENCIL_TEST);
    }
    const body = (only: number) => {
      gl.uniform1i(u.u_only, only);
      gl.uniform1f(u.u_width, bus);
      gl.uniform1i(u.u_pass, 0);
      gl.uniform1f(u.u_add, s.casing * CASING_SHARE);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.count);
      gl.uniform1i(u.u_pass, 1);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.count);
    };
    body(-1);
    // the selected line again over the rest, as the rail lines' (renderer.ts)
    if (this.byId.has(s.sel)) body(-2);
    // T-3944: the BRT lanes round their lines, in the line view and the Speed and Profit ones, from where the ends show
    if (b.laneFirst < b.count && !this.traffic && s.paint !== "level" && zoom >= BUS_END_ZOOM) this.drawLanes(b, s, bus, dpr, zoom);
    // the dashed transfer lines and connectors over the lines and lanes, so they show where they lie along a line; the stops are drawn after
    if (zoom >= BUS_RING_ZOOM) {
      gl.uniform1i(u.u_only, -3);
      gl.uniform1f(u.u_width, bus);
      gl.uniform1i(u.u_pass, 1);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.count);
    }
    const ringR = Math.max(MIN_RING_PX * dpr, bus * RING_SHARE), endR = Math.max(MIN_RING_PX * 1.25 * dpr, bus * END_SHARE);
    gl.bindVertexArray(null);
    // T-2991: one-way arrows, in the line view only
    this.arrows = b.arrows.length / ARROW_STRIDE;
    if (this.arrows && zoom >= ARROW_ZOOM && !s.paint) {
      const a = this.au, mPx = pxPerUnitAt(zoom) * kAtY(0, b.a) * dpr;
      gl.useProgram(this.arrowProg);
      gl.uniform1i(this.au.u_no_bp, hidden.blueprints ? 1 : 0);
      setCamera(gl, a, lc);
      gl.uniform2f(a.u_viewport, vp[0], vp[1]);
      gl.uniform3f(a.u_size, 0.5 * bus, 0.5 * bus + Math.max(ARROW_BARB_PX * dpr, ARROW_BARB_SHARE * bus), s.casing * CASING_SHARE);
      gl.uniform1f(a.u_every, oneWayEvery(mPx, dpr, ARROW_SPREAD, BUS_ARROW_GAP_PX));
      gl.uniform1f(a.u_m_px, mPx);
      gl.uniform1f(a.u_clear, Math.max(MIN_RING_PX * 1.25 * dpr, bus * END_SHARE) + 2 * dpr);
      gl.uniform1i(a.u_sel, s.sel);
      gl.uniform1i(a.u_hot, s.hot);
      gl.uniform1f(a.u_dim, s.dim);
      gl.uniform3fv(a.u_casing_rgb, s.casingRgb);
      gl.bindVertexArray(this.arrowVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.arrows);
      gl.bindVertexArray(null);
    }

    this.style = s;
    const rings = zoom >= BUS_RING_ZOOM, ends = zoom >= BUS_END_ZOOM;
    if (ends && b.stopCount) {
      this.litAt = [];
      if (s.litStops.length) {
        const lit = new Set(s.litStops);
        for (let i = 0; i < b.stopCount && this.litAt.length < LIT_STOPS; i++) if (lit.has(b.stopId[i])) this.litAt.push(i);
      }
      this.stopPass(lc, vp, s, bus, ringR, endR, rings, this.stopVao, b.plainCount, 0);
      this.last = { rings, ends, ringR: ringR / dpr, endR: endR / dpr, stations: false };
    }
  }

  private style: BusStyle | null = null;

  /** T-3944: the lanes as a band round each line's casing, drawn through the stencil as the corridor's outline is,
   * so a band is whole across the joints of its segments: the stencil gets 1 inside the band's outer edge and 0
   * inside its inner one, then the colour pass draws where it is 1, once. Each kind with its own band; without a
   * stencil a segment's band is cut out of its own middle only. */
  private drawLanes(b: Built, s: BusStyle, bus: number, dpr: number, zoom: number) {
    const gl = this.gl!, u = this.su;
    const stencil = s.stencil ?? (gl.getParameter(gl.STENCIL_BITS) ?? 0) > 0;
    gl.uniform1i(u.u_pass, 5);
    gl.uniform1i(u.u_only, -1);
    gl.uniform1f(u.u_width, bus);
    gl.uniform3fv(u.u_lane_rgb, rgbf(s.shades.brtLane));
    gl.uniform1f(u.u_lane_period, LANE_PERIOD_M * kAtY(0, b.a) * pxPerUnitAt(zoom) * dpr);
    const casing = s.casing * CASING_SHARE, rail = Math.max(dpr, s.railShare * bus), t = LANE_PX * dpr;
    const band = Math.max(LANE_BP_PX * dpr, LANE_BP_SHARE * bus);
    gl.uniform1f(u.u_lane_edge, rail);
    // each band's inner and outer edges as widths beyond the line's own (negative: inside its colour)
    const inset = LANE_INSET_PX * dpr, bands: [number, number, number][] = [[0, casing, casing + 2 * band], [2, casing + 2 * (band - rail), casing + 2 * band]];
    if (bus * BRT_WIDTH >= LANE_MIN_PX * dpr) bands.unshift([1, -2 * (inset + t), -2 * inset]);
    for (const [kind, inner, outer] of bands) {
      gl.uniform1i(u.u_lane_kind, kind);
      gl.uniform1f(u.u_lane_in, stencil ? -1e6 : inner);
      if (stencil) {
        gl.enable(gl.STENCIL_TEST);
        gl.clearStencil(0);
        gl.clear(gl.STENCIL_BUFFER_BIT);
        gl.colorMask(false, false, false, false);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        for (const [ref, add] of [[1, outer], [0, inner]] as const) {
          gl.stencilFunc(gl.ALWAYS, ref, 0xff);
          gl.uniform1f(u.u_add, add);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.count);
        }
        gl.colorMask(true, true, true, true);
        gl.stencilFunc(gl.EQUAL, 1, 0xff);
        gl.stencilOp(gl.KEEP, gl.KEEP, gl.ZERO);
      }
      gl.uniform1f(u.u_add, outer);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, b.count);
      if (stencil) gl.disable(gl.STENCIL_TEST);
    }
  }

  /** T-2948: the stops at train stations, over the stations the renderer has drawn since `draw`, so
   * the station's mark and the line's stop both read. Nothing when `draw` drew no stops. */
  drawStationStops(lc: LocalCamera, vp: readonly [number, number], dpr: number) {
    const b = this.built, s = this.style, L = this.last;
    if (!this.gl || !this.stopProg || !b || !s || !L || b.stopCount === b.plainCount || this.onGpu !== b) return;
    this.stopPass(lc, vp, s, s.wLine * WIDTH_SHARE, L.ringR * dpr, L.endR * dpr, L.rings, this.stationStopVao, b.stopCount - b.plainCount, b.plainCount);
    L.stations = true;
  }

  /** T-3890: the lit stops' places in the stops' buffer, from the last draw */
  private litAt: number[] = [];
  private litList32 = new Int32Array(LIT_STOPS);

  private stopPass(lc: LocalCamera, vp: readonly [number, number], s: BusStyle, bus: number, ringR: number, endR: number, rings: boolean, vao: WebGLVertexArrayObject | null, count: number, base: number) {
    if (!count) return;
    const gl = this.gl!, p = this.pu;
    gl.useProgram(this.stopProg);
    gl.uniform1i(this.pu.u_no_bp, hidden.blueprints ? 1 : 0);
    setCamera(gl, p, lc);
    this.litList32.fill(-1);
    this.litList32.set(this.litAt);
    gl.uniform1iv(p.u_lit_stops, this.litList32);
    gl.uniform1i(p.u_lit_stops_n, this.litAt.length);
    gl.uniform1i(p.u_base, base);
    gl.uniform2f(p.u_viewport, vp[0], vp[1]);
    gl.uniform2f(p.u_r, ringR, endR);
    gl.uniform3fv(p.u_rail_rgb, s.rail);
    gl.uniform3fv(p.u_fill, s.fill);
    gl.uniform1f(p.u_rim, Math.max(1, 0.45 * bus));
    gl.bindVertexArray(vao);
    gl.uniform1f(p.u_rings, rings ? 1 : 0);
    gl.uniform1f(p.u_keep, rightHand.peek() ? 1 : -1);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
    gl.bindVertexArray(null);
  }

  /** The bus line under the pointer (CSS px), or -1. */
  lineAt(ov: Overlay, px: number, py: number, buswayLines?: readonly string[], direction = false): number {
    if (!this.lines.length) return -1;
    const b = this.local(anchor());
    if (!b.pickCount) return -1;
    const accept = buswayLines && ((j: number) => {
      const id = b.info[j * 4];
      return (direction ? !!this.byId.get(id)?.built : !!this.profit?.has(id)) && buswayLines.includes(String(id));
    });
    const [i, distance2] = topSeg(ov, b.seg, b.pickCount, px, py, PICK_SLOP_PX * PICK_SLOP_PX + 1, undefined, 0, accept);
    if (i < 0) return -1;
    // Selection redraws one route over all others on a shared road.
    const hit = b.info[i * 4], selected = ov.renderer.pickEase.selLine;
    if (!direction || selected === hit || !this.has(selected)) return hit;
    const limit2 = selectedPickLimit2(selected, this.muted, distance2);
    if (limit2 === null) return hit;
    const [over] = topSeg(ov, b.seg, b.pickCount, px, py, limit2, undefined, 0,
      j => b.info[j * 4] === selected && (!accept || accept(j)));
    return over >= 0 ? selected : hit;
  }

  directionAt(ov: Overlay, px: number, py: number, line: number) {
    const l = this.byId.get(line);
    if (!l?.built || line === this.muted) return null;
    const b = this.local(anchor()), r = b.range.get(line), at = ov.screenToLocal(px, py);
    if (!r || !r[1] || !at) return null;
    const end = r[0] + r[1];
    const [, i] = nearestAlong(b, r[0], end + l.spurs.length / 4, at[0], at[1]);
    if (i >= end) return null;
    const k = i * 4;
    return { x: b.seg[k], y: b.seg[k + 1], u: b.seg[k + 2], v: b.seg[k + 3], way: routeWay(l)(segmentMid(b, i)) };
  }

  /** Up to `max` bus lines under the pointer, nearest first, for the resting hover's list. */
  linesAt(ov: Overlay, px: number, py: number, max: number, skip: (id: number) => boolean): number[] {
    if (!this.lines.length) return [];
    const b = this.local(anchor());
    const out: number[] = [];
    while (out.length < max && b.pickCount) {
      const [i] = topSeg(ov, b.seg, b.pickCount, px, py, PICK_SLOP_PX * PICK_SLOP_PX + 1, undefined, 0, (j) => !skip(b.info[j * 4]) && !out.includes(b.info[j * 4]));
      if (i < 0) break;
      out.push(b.info[i * 4]);
    }
    return out;
  }

  /** The stretch between the line's demand stops that the pointer (CSS px) is over, counted from its
   * first stop as the line's riders are; -1 where it cannot tell. */
  stretchAt(ov: Overlay, px: number, py: number, line: number): number {
    const b = this.local(anchor());
    const r = b.range.get(line), at = ov.screenToLocal(px, py);
    if (!r || !r[1] || !at) return -1;
    const stops = this.stopsAlong(b, line);
    if (!stops) return -1;
    return stretchOf(stops, alongRoute(b, r, at[0], at[1]));
  }

  /** Line `line`'s counted stops' places along its route, in `cum`'s units (kept with the build). */
  private stopsAlong(b: Built, line: number): number[] | null {
    const l = this.byId.get(line), r = b.range.get(line);
    if (!l || !r || !r[1]) return null;
    let stops = b.stopAlong.get(line);
    if (!stops) {
      stops = projectStops(b, l, r[0], r[0] + r[1]);
      b.stopAlong.set(line, stops);
    }
    return stops;
  }

  /** T-2274: the Traffic view's widths, per line its stretches' widths as shares of a rail line's
   * (`demandLayers.ts` `RidersWidths`); null draws every line at its own width. */
  setTraffic(widths: Map<number, Float32Array> | null) {
    if (widths === this.traffic) return;
    this.traffic = widths;
    this.widthsFor = null;
    this.version++;
  }
  private traffic: Map<number, Float32Array> | null = null;
  /** the build `wBuf` holds widths for */
  private widthsFor: Built | null = null;
  private wBuf: WebGLBuffer | null = null;

  /** Per route segment the Traffic view's width share (1 outside it, `BRT_WIDTH` on a BRT line). */
  private segWidths(b: Built): Float32Array {
    const out = new Float32Array(b.count).fill(1);
    for (let i = b.laneFirst; i < b.count; i++) if (this.byId.get(b.info[i * 4])?.brt) out[i] = BRT_WIDTH;
    const t = this.traffic;
    if (!t) {
      for (const l of this.lines) {
        const r = l.brt && b.range.get(l.id);
        if (r) out.fill(BRT_WIDTH, r[0], r[0] + r[1]);
      }
      return out;
    }
    for (const [line, ws] of t) {
      const r = b.range.get(line);
      const stops = r && this.stopsAlong(b, line);
      if (!r || !stops || ws.length !== stops.length - 1) continue;
      for (let i = r[0]; i < r[0] + r[1]; i++) {
        const mid = segmentMid(b, i);
        out[i] = (ws[stretchOf(stops, mid)] ?? WIDTH_SHARE) / WIDTH_SHARE;
      }
    }
    return out;
  }

  /** T-2452: the Profit view's figure per running line's number, each stretch's fares over costs
   * (`stretchMoney`'s `buses`; `NO_PROFIT` where none); null outside the view. */
  setProfit(ratios: Map<number, { ratio: Float32Array }> | null) {
    if (ratios === this.profit) return;
    if (!!ratios !== !!this.profit) this.built = null;
    this.profit = ratios;
    this.version++;
  }
  private profit: Map<number, { ratio: Float32Array }> | null = null;
  private cBuf: WebGLBuffer | null = null;
  /** what the colours `cBuf` holds were made from */
  private coloursFor: unknown[] = [];
  /** the run profiles the last draw had, for the hover's speeds */
  private keyframes: { phases: Float32Array; meta: ProfileMeta } | null = null;

  /** Per route segment the display's colour packed (-1 the line's own, -2 plain track). */
  private segColours(b: Built, s: BusStyle): Float32Array {
    const out = new Float32Array(b.count).fill(-1);
    if (!s.paint) return out;
    if (s.paint === "level") return out.fill(pack(levelColour(0)));
    if (s.paint === "reach") return out.fill(-2);
    if (s.paint === "direction") {
      out.fill(-2);
      const both = pack(s.shades.dirBoth);
      for (const l of this.lines) {
        const r = b.range.get(l.id);
        if (!l.built || !r) continue;
        const end = r[0] + r[1];
        if (!l.oneWay) {
          out.fill(both, r[0], end);
          continue;
        }
        const way = routeWay(l);
        for (let i = r[0]; i < end; i++) {
          const k = i * 4;
          const [red, green, blue] = directionRgb(s.shades, b.seg[k + 2] - b.seg[k], b.seg[k + 3] - b.seg[k + 1], way(segmentMid(b, i)), true);
          out[i] = packed(Math.round(red * 255), Math.round(green * 255), Math.round(blue * 255));
        }
      }
      return out;
    }
    if (s.paint === "speed") this.keyframes = { phases: s.phases, meta: s.meta };
    for (const l of this.lines) {
      const r = b.range.get(l.id), stops = r && this.stopsAlong(b, l.id);
      if (!l.built || !r || !stops) continue;
      // a ferry's landings have no figure of their own
      for (let i = r[0] + r[1]; i < b.pickCount && b.info[i * 4] === l.id; i++) out[i] = -2;
      const ratio = this.profit?.get(l.id)?.ratio;
      for (let i = r[0]; i < r[0] + r[1]; i++) {
        const mid = segmentMid(b, i);
        const k = stretchOf(stops, mid);
        let v: number | null = null;
        if (s.paint === "speed") {
          const f = stops[k + 1] > stops[k] ? (mid - stops[k]) / (stops[k + 1] - stops[k]) : 0.5;
          v = runSpeed(l, k, f, s.phases, s.meta);
          out[i] = v === null ? -2 : pack(speedColour(v));
        } else {
          v = ratio && k < ratio.length && ratio[k] < 1e29 ? ratio[k] : null;
          out[i] = v === null ? -2 : pack(profitColour(v));
        }
      }
    }
    return out;
  }

  /** T-2452: the speed the Speed view draws on line `line` under the pointer, km/h; null where its
   * vehicles have no run profile (none run, or the game loading). */
  speedAt(ov: Overlay, px: number, py: number, line: number): number | null {
    const b = this.local(anchor());
    const l = this.byId.get(line), r = b.range.get(line), at = ov.screenToLocal(px, py);
    const stops = l && this.stopsAlong(b, line);
    if (!l || !r || !stops || !at || !this.keyframes) return null;
    const s = alongRoute(b, r, at[0], at[1]), k = stretchOf(stops, s);
    const f = stops[k + 1] > stops[k] ? Math.max(0, Math.min(1, (s - stops[k]) / (stops[k + 1] - stops[k]))) : 0.5;
    return runSpeed(l, k, f, this.keyframes.phases, this.keyframes.meta);
  }

  /** The stop drawn under the pointer: its line, and whether it is an end. */
  stopAt(ov: Overlay, px: number, py: number): { line: number; end: boolean; id?: number } | null {
    const L = this.last, b = this.built;
    if (!L || !b || !b.stopCount) return null;
    const p = SCRATCH;
    // the ends were drawn last, so they are tried first
    for (let i = b.stopCount - 1; i >= 0; i--) {
      const end = b.stopEnd[i] === 1;
      if ((end ? !L.ends : !L.rings) || (i >= b.plainCount && !L.stations)) continue;
      ov.toScreenInto(b.stops[i * 4], b.stops[i * 4 + 1], p, 0);
      const r = (end ? L.endR : L.ringR) + 3;
      if ((p[0] - px) ** 2 + (p[1] - py) ** 2 <= r * r) return { line: b.stopLine[i], end, id: b.stopId[i] };
    }
    return null;
  }
}
const SCRATCH = new Float64Array(2);

function projectStops(b: Pick<Built, "seg" | "cum" | "a">, l: BusSource, from: number, end: number): number[] {
  const stops: number[] = [];
  // Search from the last stop so a route passing a stop twice counts it where it stops.
  for (let i = 0; i + 1 < l.marks.length; i += 2) {
    const [x, y] = toLocal(l.marks[i], l.marks[i + 1], b.a);
    const [s, seg] = nearestAlong(b, from, end, x, y);
    stops.push(s);
    from = seg;
  }
  return stops;
}

/** The place along segments `from` to `to` (exclusive) nearest a local point, in `cum`'s units, and
 * that segment. */
function nearestAlong(b: Pick<Built, "seg" | "cum">, from: number, to: number, x: number, y: number): [number, number] {
  let best = Infinity, s = 0, at = from;
  for (let i = from; i < to; i++) {
    const x0 = b.seg[i * 4], y0 = b.seg[i * 4 + 1], dx = b.seg[i * 4 + 2] - x0, dy = b.seg[i * 4 + 3] - y0, len2 = dx * dx + dy * dy;
    const t = len2 ? Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / len2)) : 0;
    const d = Math.hypot(x0 + t * dx - x, y0 + t * dy - y);
    if (d < best) { best = d; s = b.cum[i] + t * Math.sqrt(len2); at = i; }
  }
  return [s, at];
}

const alongRoute = (b: Built, r: [number, number], x: number, y: number) => nearestAlong(b, r[0], r[0] + r[1], x, y)[0];

/** The point `s` along a line's segments `r` (start, count), in `cum`'s units, held to its ends. */
function pointAlong(seg: Float32Array, cum: Float64Array, r: [number, number], s: number): [number, number] {
  let lo = r[0], hi = r[0] + r[1] - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (cum[mid] <= s) lo = mid;
    else hi = mid - 1;
  }
  const x0 = seg[lo * 4], y0 = seg[lo * 4 + 1], dx = seg[lo * 4 + 2] - x0, dy = seg[lo * 4 + 3] - y0, len = Math.hypot(dx, dy);
  const t = len > 0 ? Math.max(0, Math.min(1, (s - cum[lo]) / len)) : 0;
  return [x0 + t * dx, y0 + t * dy];
}

/** T-2452: the faster of a line's two runs at `f` of the way along run 0's stretch `k`, km/h, from
 * the run profiles as the rail track's Speed view reads them; null without a profile. */
function runSpeed(l: BusSource, k: number, f: number, phases: Float32Array, meta: ProfileMeta): number | null {
  const S = l.stopS, n = S?.[0].length ?? 0;
  if (!S || k < 0 || k > n - 2) return null;
  let best: number | null = null;
  for (const run of [0, 1]) {
    const row = metaAt(meta, profileOf(l.id, run, ROW_SLOT[SPEED_LEVEL]));
    const first = phaseFirst(meta, row), count = phaseCount(meta, row);
    if (!(count > 0)) continue;
    // run 1 runs the stops backwards: its stretch n - 2 - k is run 0's k
    const j = run === 0 ? k : n - 2 - k, g = run === 0 ? f : 1 - f;
    const x = S[run][j] + g * (S[run][j + 1] - S[run][j]);
    best = Math.max(best ?? 0, speedAt(phases, first, count, x));
  }
  return best;
}

/** The stretch a place along the route is on, between stops at `stops` (ascending). */
function stretchOf(stops: number[], s: number): number {
  let k = -1;
  for (const v of stops) if (v <= s) k++;
  return Math.max(0, Math.min(stops.length - 2, k));
}

/** A tag row of a line's badge and its name, as the resting hover's list has them. */
function nameRow(w: WorldView, line: number, deg: number | null = null): HTMLElement | string {
  const l = w.save.lines.find((x) => x.num === line);
  if (!l) return t("busLayer.line", { num: line });
  return lineNameRow(l, true, deg);
}

/** The dock's bus or ferry icon at the tag's icon size, ending a line's name row. */
function vehicleIcon(kind: "bus" | "ferry"): HTMLSpanElement {
  const s = document.createElement("span");
  s.className = "tag-vehicle";
  s.setAttribute("aria-label", t(kind === "ferry" ? "busLayer.ferryLine" : "busLayer.busLine"));
  render(Icon[kind](), s);
  return s;
}

/** The tag for a bus line (hovering its route): as a rail line's, its name and its vehicle's icon, and
 * `rows` (its riders there) once it runs. */
export function busLineTip(w: WorldView, line: number, rows: TipLine[] = [], arrow?: SVGSVGElement | null): TipLine[] {
  const l = w.save.lines.find((x) => x.num === line);
  const st = l && w.lineStats[l.id], b = st?.bus, built = st && b ? busBuilt(st, b) : true;
  const name = nameRow(w, line);
  if (typeof name !== "string") name.append(vehicleIcon(b?.ferry ? "ferry" : "bus"));
  if (built && arrow && typeof name !== "string") name.append(arrow);
  // T-3944: what the blue band round it is
  const bp = b && !b.ferry && b.lanes.length > 0 && b.lanes[0] < 2 ? [t("busLayer.brtBlueprint")] : [];
  if (l && st?.status === "inactive") return [name, inactiveText(w, l), ...bp];
  return built ? [name, ...bp, ...rows] : [name, t("busLayer.notRunning"), ...bp];
}

/** The tag for one of its stops: the line, then the other bus lines stopping at its place (T-3890). */
export function busStopTip(w: WorldView, line: number, end: boolean, stop?: number, ov?: Overlay): TipLine[] {
  const l = w.save.lines.find((x) => x.num === line);
  const way = l && stop !== undefined && stop >= 0 ? w.lineStats[l.id]?.oneWayAt[String(stop)] : undefined;
  const at = way !== undefined && ov ? l && w.lineStats[l.id]?.bus?.stops.find((x) => x.id === stop) : undefined;
  const others = stop !== undefined && stop >= 0 ? [...new Set(busPlaceOf(w, stop)?.stops.map((s) => s.line) ?? [])].filter((n) => n !== line) : [];
  // T-4080: a stop the player named shows its name where the tag says "Bus stop" (T-4378: an end too)
  const own = stop !== undefined && stop >= 0 ? namedBusStops(w).get(String(stop)) : undefined;
  return [own ?? (end ? t("busLayer.endOfLine") : t("busLayer.busStop")), nameRow(w, line, at && ov && way !== undefined ? headingAtPlane(ov, at.x, at.y, way) : null), ...others.map((n) => nameRow(w, n))];
}
