// Marks on the map for meeting and climbing track (T-629, T-655), drawn by the network renderer in
// one instanced pass after the track and before stations and trains:
//   - a flat crossing (an X) and a flat junction (a fork) in a round badge. Big on blueprint track
//     and while drawing (the preview); small and quiet on built track. Both are in the Elevation
//     colour of the level they are on. A built one follows the square root of the map's scale,
//     like the ridership circles (T-1772).
//   - T-2761: the same X in amber where built track crosses at one height and a line runs on one of the two
//     tracks only, which is probably a slip (no train waits there).
//   - one-way track no train can use (T-3164), two arrows pointing at each other or apart in a
//     round badge, in the bad-crossing red, at the node where the ways meet.
//   - T-3899: in the track level view, a thin line across the track where each ramp starts and ends, in the
//     level colour the track has there, a little darker so it shows on the track. Its length is 9/8 of the
//     track's drawn width and its thickness 1/8 of a double track's.
//   - a cable's towers, a grey bar from one cable to the other with a white dot in its middle.
//   - a ramp (a trapezoid, T-3189) for every change of level along track, at the middle of the ramp,
//     pointing along the track toward the level farther from the ground, in that level's
//     Elevation colour (T-1871).
// The data is `NetworkBuffers.marks` (map/markData.ts); the hover tag names a mark (`markTip`).

import { t } from "../i18n";
import { levelLabel } from "../game/format";
import { BAD_RED, LOOSE_AMBER, rgbf } from "../game/palette";
import { shadeColours } from "../game/shades";
import { display, tool } from "../game/ui";
import { LEVEL_MAX } from "../game/types";
import { compileOptional, interp, PROJECT_GLSL, PROJECT_UNIFORMS, setCamera, uniforms, type LocalCamera } from "./gl";
import { LEVEL_RGB_GLSL } from "./rendererShaders";
import type { Overlay } from "./overlay";
import { pointsAt, pointsNear } from "./pointGrid";
import { CROSS_TRAMS_GLSL, crossTrams, M_BAD, M_CONVERGE, M_CROSSING, M_DIVERGE, M_JUNCTION, M_LOOSE, M_NO_PICK, M_PORTAL, M_RAMP, M_RAMPEND, M_REPEAT, M_TOWER, M_XO, MARK_STRIDE } from "./markData";
import { BP_MID_RGB, BP_RAIL_RGB, LANE_M, TRACK_RGB } from "./rendererParts";
import { bpRailsPx, CABLE_K, PILLAR_FADE_WIDTHS } from "./strokeWidth";
import { quietBadgeRadius } from "./stationGeometry";
import type { TipLine } from "./networkTips";
import { elevationFact } from "./trackTagRows";
import { flatLoadRow } from "./capacityMarkers";
import type { WorldView } from "../game/types";
import { hidden, MODE_BIT, LEVEL_HIDDEN_GLSL, levelHidden, pickSkip } from "./visibility";

/** Blueprint and drawing badge radius by zoom, CSS px (the track is 0.85 px wide at zoom 9 and 6.6
 * at 15); a built badge's is `quietBadgeRadius`. */
const LOUD_R: [number, number][] = [[9, 7], [12, 11], [15, 15]];
const RAMP_R: [number, number][] = [[11, 3.5], [13, 5], [15, 7]];
/** Below these zooms the marks are not drawn, so a region is not covered in them. */
const LOUD_ZOOM = 9, QUIET_ZOOM = 11, RAMP_ZOOM = 11;
/** The thicker parts of the wires at a cable's tower, shares of a track's width: half their length (at most `most` of the wires'
 * spacing), half their width, and their rounded corners. */
const TOWER_GRIP = { half: 0.4, most: 0.28, wide: 0.25, corner: 0.08 };
/** How opaque a built mark is. */
export const QUIET_ALPHA = 0.85;
/** T-3899: a ramp end's colour is its level's, this much towards the mark ink, and this opaque. */
const RAMPEND_DARK = 0.3, RAMPEND_ALPHA = 0.9;
/** Towers fade as this much ground (about the space between them) gets as small as they are wide, as a monorail's pillars do. */
export const TOWER_FADE_M = 300;
/** Planned crossover zoomed-out bar: blue is this much wider than the drawn line (`linePx`), at least `XO_MIN_W_PX`
 * (and always twice as long as wide), with a `XO_EDGE_PX` casing edge; slides `XO_GAP_PX` clear of a nearby station circle. */
const XO_EXTRA_W_PX = 2, XO_MIN_W_PX = 8, XO_EDGE_PX = 1.5, XO_GAP_PX = 2;
/** A preview's crossing or junction this close (local units) to one already marked is not drawn. */
const SAME_PLACE = 6;

/** The radii (CSS px) of the loud badge, the quiet badge and the ramp mark at a zoom; 0 = not drawn. */
export function markRadii(zoom: number): [number, number, number] {
  return [zoom >= LOUD_ZOOM ? interp(zoom, LOUD_R) : 0, zoom >= QUIET_ZOOM ? quietBadgeRadius(zoom) : 0, zoom >= RAMP_ZOOM ? interp(zoom, RAMP_R) : 0];
}

const trackIssues = [M_CROSSING, M_JUNCTION, M_LOOSE, M_CONVERGE, M_DIVERGE];

export interface MarkView {
  radii: readonly [number, number, number];
  flat: 0 | 1 | 2;
  ramps: boolean;
  noBp: boolean;
  levelHide: number;
}

/** Flat-mark visibility mode (`u_flat`): 0 hidden, 1 active track issues, 2 also inactive crossings/junctions while placing track. */
export function flatMode(flatMarks: boolean | undefined, allFlatMarks: boolean | undefined): 0 | 1 | 2 {
  return flatMarks === false ? 0 : allFlatMarks ? 2 : 1;
}

/** Visible CSS-px radius of a built mark under `v`, or 0 when culled (mirrors `VS` `markRadius`, excluding `M_NO_PICK`
 * marks, which no pointer finds). */
export function markRadius(shape: number, styleX: number, level: number, v: MarkView): number {
  if (M_NO_PICK.has(shape)) return 0;
  const tier = Math.round(styleX);
  const ramp = shape === M_RAMP || shape === M_PORTAL;
  const inactive = (shape === M_CROSSING || shape === M_JUNCTION) && styleX > 1.5;
  const bp = (tier & 1) === 1;
  let r = ramp ? v.radii[2] : bp ? v.radii[0] : v.radii[1];
  if (!v.ramps && ramp) r = 0;
  if (v.flat < 1 && trackIssues.includes(shape)) r = 0;
  if (inactive && v.flat < 2) r = 0;
  if (v.noBp && bp) r = 0;
  if (levelHidden(level, v.levelHide)) r = 0;
  return r;
}

const MARK_RADIUS_GLSL = `float markRadius(int shape, float styleX, float level) {
  int tier = int(styleX + 0.5);
  bool ramp = shape == ${M_RAMP} || shape == ${M_PORTAL};
  bool rend = shape == ${M_RAMPEND};
  bool inactive = (shape == ${M_CROSSING} || shape == ${M_JUNCTION}) && styleX > 1.5;
  bool bp = (tier & 1) == 1;
  float r = shape == ${M_TOWER} ? 0.5 * (u_tower.x + (bp ? u_tower.z : u_tower.y)) : shape == ${M_XO} ? (u_xo.z > 0.0 ? u_xo.x : 0.0) : rend ? (u_ends > 0.5 && u_ramps > 0.5 ? u_rw[tier] : 0.0) : ramp ? u_r.z : (bp ? u_r.x : u_r.y);
  if (u_ramps < 0.5 && ramp) r = 0.0;
  if (u_flat < 0.5 && (${trackIssues.map(m => `shape == ${m}`).join(" || ")})) r = 0.0;
  if (inactive && u_flat < 1.5) r = 0.0;
  if (u_no_bp == 1 && bp) r = 0.0;
  if (levelHidden(level)) r = 0.0;
  return r;
}`;

export const GRADE_MARKS_VS = `#version 300 es
precision highp float;
${PROJECT_GLSL}
uniform vec2 u_viewport;
uniform vec3 u_r;            // radius in device px: loud badge, quiet badge, ramp mark
uniform float u_rw[12];    // T-3899, T-3914: the track's drawn width (device px) for a ramp end, by tier: rail, tram, high speed, each built single, blueprint single, built double, blueprint double
uniform float u_thick;       // a ramp end's thickness, device px
uniform float u_ends;        // 1: ramp ends are drawn (the track level view)
uniform float u_ramps;       // 0: no marks on ramps and portals
uniform float u_flat;        // 0: hide track issues
uniform int u_level_hide;    // T-3420: the levels hidden (not drawn), a bit each from level -3
uniform int u_no_bp;         // 1: blueprint marks are not drawn (Settings' Show blueprints)
uniform vec4 u_tower;        // for a tower, device px: its two tracks' spacing, one built and one blueprint track's width, \`TOWER_FADE_M\`
uniform vec4 u_xo;           // planned crossover bar: blue half-length (device px), blue half-width (device px), fade alpha (0..1), rail width (device px)
uniform vec2 u_xo_slide;     // device px per local unit, and station circle radius + gap to clear (device px)
uniform float u_dpr;
in vec4 a_mark;              // x, y, shape, angle
in vec4 a_style;             // tier (0 built, 1 blueprint), level, and two of the shape's own (\`MARK_STRIDE\`)
out vec2 v_p;
flat out vec4 v_m;
flat out vec4 v_s;
flat out float v_r;
${LEVEL_HIDDEN_GLSL}
${MARK_RADIUS_GLSL}
void main() {
  int shape = int(a_mark.z + 0.5);
  bool ramp = shape == ${M_RAMP} || shape == ${M_PORTAL};
  bool rend = shape == ${M_RAMPEND}, tower = shape == ${M_TOWER}, xo = shape == ${M_XO};
  float r = markRadius(shape, a_style.x, a_style.y);
  if (r <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float rq = tower ? 2.0 * r + 2.0 : xo ? u_xo.x + ${XO_EDGE_PX.toFixed(1)} * u_dpr + 2.0 : rend ? length(vec2(0.5625 * r, 0.5 * u_thick)) + 2.0 : ramp ? 1.8 * r + 3.0 : r + 3.0;
  vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  vec4 c = project(a_mark.xy);
  v_m = a_mark;
  // T-2031: the ramp's direction as drawn on screen (y down), so it follows a turned map
  if (ramp || rend || tower || xo) {
    vec4 c2 = project(a_mark.xy + 10.0 * vec2(cos(a_mark.w), sin(a_mark.w)));
    vec2 d = (c2.xy / c2.w - c.xy / c.w) * vec2(u_viewport.x, -u_viewport.y);
    v_m.w = atan(d.y, d.x);
    if (xo && a_style.z >= 0.0) {
      float slide = max(0.0, u_xo_slide.y + u_xo.x + ${XO_EDGE_PX.toFixed(1)} * u_dpr - a_style.z * u_xo_slide.x);
      c.xy += vec2(cos(v_m.w), -sin(v_m.w)) * slide / (u_viewport * 0.5) * c.w;
    }
  }
  vec2 p = corner * rq;
  c.xy += vec2(p.x, -p.y) / (u_viewport * 0.5) * c.w;
  gl_Position = c;
  v_p = p;
  v_s = a_style;
  v_r = r;
}`;

export const GRADE_MARKS_FS = `#version 300 es
precision highp float;
uniform vec3 u_ink;          // built marks
uniform vec3 u_bp;           // blueprint marks
uniform vec3 u_fill;         // the badge, and the halo round a ramp mark
uniform vec3 u_bad;
uniform vec3 u_loose;
uniform float u_dpr;
uniform float u_quiet;
uniform vec3 u_level_colours[${2 * LEVEL_MAX + 1}];
uniform float u_thick;       // a ramp end's thickness, device px
uniform vec4 u_tower;
uniform vec3 u_track;
uniform vec4 u_xo;
uniform vec3 u_bp_mid, u_bp_rail, u_xo_off, u_xo_off_mid;
in vec2 v_p;
flat in vec4 v_m;
flat in vec4 v_s;
flat in float v_r;
out vec4 o;
${LEVEL_RGB_GLSL}
${CROSS_TRAMS_GLSL}
float cov(float d) { return clamp(0.5 - d, 0.0, 1.0); }
float seg(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
}
// signed distance to a convex quadrilateral, corners in order, negative inside
float quad(vec2 p, vec2 a, vec2 b, vec2 c, vec2 e) {
  vec2 v[4] = vec2[4](a, b, c, e);
  float d = dot(p - a, p - a), s = 1.0;
  for (int i = 0; i < 4; i++) {
    int j = i == 0 ? 3 : i - 1;
    vec2 ed = v[j] - v[i], w = p - v[i];
    vec2 q = w - ed * clamp(dot(w, ed) / dot(ed, ed), 0.0, 1.0);
    d = min(d, dot(q, q));
    bvec3 k = bvec3(p.y >= v[i].y, p.y < v[j].y, ed.x * w.y > ed.y * w.x);
    if (all(k) || all(not(k))) s = -s;
  }
  return s * sqrt(d);
}
// Where p is by the wire o outside the middle of a bend of radius r and h to either side (h 0: straight): how far along it from
// the bend's middle, and how far off it. p.x is folded to one side.
vec2 wireAt(vec2 p, float h, float r, float o) {
  vec2 c = vec2(p.x, p.y + r);
  float R = max(r + o, 0.0), s = sin(h), k = cos(h);
  if (h == 0.0) return vec2(p.x, p.y - o);
  if (c.x * k < c.y * s) return vec2(atan(c.x, c.y) * R, length(c) - R);
  return vec2(c.x * k - c.y * s + R * h, c.x * s + c.y * k - R);
}
void mark() {
  int shape = int(v_m.z + 0.5);
  bool blueprint = (int(v_s.x + 0.5) & 1) == 1;
  float r = v_r;
  vec3 ink = blueprint ? u_bp : u_ink;
  if (shape == ${M_XO}) {
    vec2 dir = vec2(cos(v_m.w), sin(v_m.w));
    vec2 q = vec2(dot(v_p, dir), dot(v_p, vec2(-dir.y, dir.x)));
    float d = length(vec2(max(abs(q.x) - u_xo.y, 0.0), q.y)) - u_xo.y;
    bool off = int(v_s.x + 0.5) >= 2;
    vec3 rail = off ? u_xo_off : u_bp_rail;
    vec3 mid = off ? u_xo_off_mid : u_bp_mid;
    vec3 col = mix(mix(u_fill, rail, cov(d)), mid, cov(d + u_xo.w));
    float a = cov(d - ${XO_EDGE_PX.toFixed(1)} * u_dpr) * u_xo.z;
    o = vec4(col * a, a);
    return;
  }
  if (shape == ${M_TOWER}) {
    // x along the cable's mean way here, y across it to the outside of its bend: an arc of radius bend.y, bend.x to either side,
    // and straight on from there. The two wires run off beside it, and are thicker here.
    float track = 2.0 * r - u_tower.x, off = 0.5 * u_tower.x;
    vec2 q = vec2(abs(dot(v_p, vec2(cos(v_m.w), sin(v_m.w)))), dot(v_p, vec2(-sin(v_m.w), cos(v_m.w))) * (v_s.z < 0.0 ? -1.0 : 1.0));
    vec2 bend = v_s.z == 0.0 ? vec2(0.0) : vec2(abs(v_s.z), v_s.w * u_tower.x / ${LANE_M.toFixed(1)});
    float beam = max(${CABLE_K} * track, u_dpr);
    vec2 bar = vec2(q.x, abs(q.y)) - vec2(0.5 * beam, off);
    float d = max(bar.x, bar.y), corner = ${TOWER_GRIP.corner} * track;
    vec2 grip = vec2(min(${TOWER_GRIP.half} * track, ${TOWER_GRIP.most} * u_tower.x), ${TOWER_GRIP.wide} * track) - corner;
    for (float side = -1.0; side <= 1.0; side += 2.0) {
      vec2 e = abs(wireAt(q, bend.x, bend.y, side * off)) - grip;
      d = min(d, length(max(e, 0.0)) + min(max(e.x, e.y), 0.0) - corner);
    }
    float dot_r = max(0.24 * track, 0.1 * u_tower.x);
    float white = cov(length(q) - dot_r), body = max(cov(d), cov(length(q) - dot_r - beam * 0.5));
    float a = body * smoothstep(${PILLAR_FADE_WIDTHS[0].toFixed(1)}, ${PILLAR_FADE_WIDTHS[1].toFixed(1)}, u_tower.w / (2.0 * r));
    o = vec4(mix(blueprint ? u_bp : u_track, vec3(1.0), white) * a, a);
    return;
  }
  if (shape == ${M_RAMPEND}) {
    // across the track: a rectangle 9/8 of its width long, in the track's own colour at this height
    vec2 dir = vec2(cos(v_m.w), sin(v_m.w));
    vec2 q = vec2(dot(v_p, dir), dot(v_p, vec2(-dir.y, dir.x)));
    vec2 e = abs(q) - vec2(0.5 * u_thick, 0.5625 * r);
    float d = length(max(e, 0.0)) + min(max(e.x, e.y), 0.0);
    vec3 lc = levelRgb(v_s.y);
    float a = cov(d) * ${RAMPEND_ALPHA.toFixed(2)};
    vec3 col = mix(lc, u_ink, ${RAMPEND_DARK.toFixed(2)});
    o = vec4(col * a, a);
    return;
  }
  if (shape == ${M_RAMP} || shape == ${M_PORTAL}) {
    // along the track: u along the ramp toward its far level, v across it
    vec2 dir = vec2(cos(v_m.w), sin(v_m.w));
    vec2 q = vec2(dot(v_p, dir), dot(v_p, vec2(-dir.y, dir.x)));
    // T-3189: a trapezoid, its narrow side a quarter of the long one, so it is not read as a one-way chevron
    float d = quad(q, vec2(-0.65 * r, -r), vec2(-0.65 * r, r), vec2(0.65 * r, 0.25 * r), vec2(0.65 * r, -0.25 * r));
    float rim = max(1.0, 1.1 * u_dpr);
    float halo = 1.4 * u_dpr;
    vec3 lc = u_level_colours[clamp(${LEVEL_MAX} - int(round(v_s.y)), 0, ${2 * LEVEL_MAX})];
    float body = cov(d), edge = cov(abs(d + rim * 0.5) - rim * 0.5), outer = cov(d - halo);
    vec3 col = mix(u_fill, mix(lc, ink, edge), body);
    float a = outer * (blueprint ? 1.0 : u_quiet);
    o = vec4(col * a, a);
    return;
  }
  float d = length(v_p) - r;
  float ring = cov(abs(d + (blueprint ? 1.5 : 1.0) * u_dpr * 0.5) - (blueprint ? 1.5 : 1.0) * u_dpr * 0.5);
  float g = max(0.8 * u_dpr, 0.1 * r);
  float k = 0.4 * r;
  float glyph;
  if (shape == ${M_JUNCTION}) {
    // a fork: a stem below, two arms up
    vec2 hub = vec2(0.0, 0.1 * r);
    glyph = cov(min(seg(v_p, vec2(0.0, 0.55 * r), hub), min(seg(v_p, hub, vec2(-0.42 * r, -0.55 * r)), seg(v_p, hub, vec2(0.42 * r, -0.55 * r)))) - g);
  } else if (shape == ${M_REPEAT}) {
    // T-3562: a loop with its two ends crossing at the top and leaving it, up and to each side
    vec2 c0 = vec2(0.0, 0.12 * r);
    float lp = abs(length(v_p - c0) - 0.32 * r) - g;
    float tails = min(seg(v_p, vec2(0.12 * r, -0.2 * r), vec2(0.62 * r, -0.55 * r)), seg(v_p, vec2(-0.12 * r, -0.2 * r), vec2(-0.62 * r, -0.55 * r)));
    glyph = cov(min(lp, tails - g));
  } else if (shape == ${M_CONVERGE} || shape == ${M_DIVERGE}) {
    // T-3164: two arrows on one line, pointing at each other or apart; the right one, mirrored
    vec2 q = vec2(abs(v_p.x), v_p.y);
    bool into = shape == ${M_CONVERGE};
    float tip = into ? 0.2 * r : 0.64 * r, back = into ? 0.7 * r : 0.14 * r;
    float wing = tip + (into ? 0.26 : -0.26) * r;
    glyph = cov(min(seg(q, vec2(tip, 0.0), vec2(back, 0.0)), min(seg(q, vec2(tip, 0.0), vec2(wing, 0.24 * r)), seg(q, vec2(tip, 0.0), vec2(wing, -0.24 * r)))) - g);
  } else {
    float over = cov(seg(v_p, vec2(-k, -k), vec2(k, k)) - g);
    float under = cov(seg(v_p, vec2(-k, k), vec2(k, -k)) - g);
    // T-3062: trams crossing: the train's stroke is whole and the tram's is cut short of it, a gap each
    // side; two tram tracks: both strokes cut short of the centre
    int trams = crossTrams(v_s.y);
    float gap = max(1.3 * u_dpr, 0.16 * r);
    if (trams == 1) {
      under *= clamp(abs(v_p.x - v_p.y) * 0.7071 - (g + gap) + 0.5, 0.0, 1.0);
    } else if (trams == 2) {
      float hole = clamp(length(v_p) - (g + gap) * 1.05 + 0.5, 0.0, 1.0);
      over *= hole;
      under *= hole;
    }
    glyph = max(over, under);
  }
  ink = shape == ${M_BAD} || shape == ${M_CONVERGE} || shape == ${M_DIVERGE} ? u_bad : shape == ${M_LOOSE} ? u_loose : u_level_colours[clamp(${LEVEL_MAX} - int(round(v_s.y)), 0, ${2 * LEVEL_MAX})];
  vec3 col = mix(u_fill, ink, max(ring, glyph));
  float a = cov(d) * (blueprint ? 1.0 : u_quiet);
  o = vec4(col * a, a);
}
void main() {
  mark();
}`;

interface Instances {
  vao: WebGLVertexArrayObject;
  buf: WebGLBuffer;
  count: number;
}

/** What `init` compiles, which the renderer begins beforehand (renderer.ts `PROGRAMS`). */
export const PROGRAMS = [[GRADE_MARKS_VS, GRADE_MARKS_FS]] as const;

export class GradeMarks {
  private gl!: WebGL2RenderingContext;
  private prog: WebGLProgram | null = null;
  private u: Record<string, WebGLUniformLocation | null> = {};
  private built: Instances | null = null;
  private drawing: Instances | null = null;
  /** the built network's marks, for hit tests */
  marks: Float32Array = new Float32Array(0);

  init(gl: WebGL2RenderingContext) {
    this.gl = gl;
    // again after a lost context (T-953): the old buffers are gone, the renderer uploads anew
    this.built = this.drawing = null;
    this.prog = compileOptional(gl, GRADE_MARKS_VS, GRADE_MARKS_FS, "grade marks"); // i18n-ignore: diagnostics, not shown to players
    if (this.prog) this.u = uniforms(gl, this.prog, [...PROJECT_UNIFORMS, "u_viewport", "u_r", "u_ink", "u_bp", "u_fill", "u_bad", "u_loose", "u_dpr", "u_quiet", "u_level_colours", "u_flat", "u_ramps", "u_level_hide", "u_no_bp", "u_rw", "u_ends", "u_thick", "u_tower", "u_track", "u_xo", "u_xo_slide", "u_bp_mid", "u_bp_rail", "u_xo_off", "u_xo_off_mid"]);
  }

  private upload(old: Instances | null, data: Float32Array | undefined): Instances | null {
    const gl = this.gl;
    if (old) {
      gl.deleteVertexArray(old.vao);
      gl.deleteBuffer(old.buf);
    }
    if (!data?.length || !this.prog) return null;
    const vao = gl.createVertexArray()!;
    const buf = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    const bytes = MARK_STRIDE * 4;
    for (const [name, size, offset] of [["a_mark", 4, 0], ["a_style", 4, 16]] as const) {
      const loc = gl.getAttribLocation(this.prog, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, bytes, offset);
      gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    return { vao, buf, count: data.length / MARK_STRIDE };
  }

  setNetwork(marks: Float32Array | undefined) {
    this.marks = marks ?? new Float32Array(0);
    this.built = this.upload(this.built, marks);
    this.shown = marks;
  }

  /** the built marks uploaded: `marks`, or fewer (`setShown`) */
  private shown: Float32Array | undefined;
  /** T-4400: the built marks to draw, `marks` less those on track of a hidden kind; the same array again is a no-op */
  setShown(data: Float32Array) {
    if (data === this.shown) return;
    this.shown = data;
    this.built = this.upload(this.built, data);
  }

  /** The drawing tool's marks, or none. A crossing or junction where one is already marked is left out. */
  setPreview(marks: Float32Array | undefined) {
    let keep = marks;
    if (marks && this.marks.length) {
      const out: number[] = [];
      for (let i = 0; i < marks.length; i += MARK_STRIDE) {
        const shape = marks[i + 2];
        let dup = false;
        if (shape === M_CROSSING || shape === M_JUNCTION) {
          const near = pointsNear(this.marks, MARK_STRIDE, marks[i], marks[i + 1], SAME_PLACE);
          for (let k = 0; k < (near?.length ?? this.marks.length / MARK_STRIDE) && !dup; k++) {
            const j = (near?.[k] ?? k) * MARK_STRIDE;
            dup = !M_NO_PICK.has(this.marks[j + 2]) && Math.abs(this.marks[j] - marks[i]) < SAME_PLACE && Math.abs(this.marks[j + 1] - marks[i + 1]) < SAME_PLACE;
          }
        }
        if (!dup) for (let k = 0; k < MARK_STRIDE; k++) out.push(marks[i + k]);
      }
      keep = new Float32Array(out);
    }
    this.drawing = this.upload(this.drawing, keep);
  }

  /** whether the drawing tool has marks */
  get previewing() {
    return !!this.drawing;
  }

  /** `which`: the built network's marks or the drawing tool's (T-4136: those are drawn over the strokes' cache) */
  draw(lc: LocalCamera, vp: readonly [number, number], zoom: number, dpr: number, levelColours: Float32Array, flat: 0 | 1 | 2, ramps: boolean, ends: { w: readonly number[]; thick: number } | null, tower: readonly [number, number, number, number], xo: readonly [number, number, number, number], which: "built" | "drawing") {
    const s = which === "built" ? this.built : this.drawing;
    if (!s) return;
    const [loud, quiet, ramp] = markRadii(zoom);
    if (!loud && !quiet && !ramp) return;
    const gl = this.gl, u = this.u, shades = shadeColours();
    gl.useProgram(this.prog);
    setCamera(gl, u, lc);
    gl.uniform2f(u.u_viewport, vp[0], vp[1]);
    gl.uniform3f(u.u_r, loud * dpr, quiet * dpr, ramp * dpr);
    gl.uniform3fv(u.u_ink, rgbf(shades.markInk));
    gl.uniform3fv(u.u_bp, rgbf(shades.markBlueprint));
    gl.uniform3fv(u.u_fill, rgbf(shades.casing));
    gl.uniform3fv(u.u_bad, rgbf(BAD_RED));
    gl.uniform3fv(u.u_loose, rgbf(LOOSE_AMBER));
    gl.uniform1f(u.u_dpr, dpr);
    gl.uniform1f(u.u_quiet, QUIET_ALPHA);
    gl.uniform3fv(u.u_level_colours, levelColours);
    gl.uniform1f(u.u_flat, flat);
    gl.uniform1f(u.u_ramps, ramps ? 1 : 0);
    gl.uniform1i(u.u_level_hide, hidden.levels);
    gl.uniform1f(u.u_ends, ends && ramp > 0 ? 1 : 0);
    if (ends) gl.uniform1fv(u.u_rw, ends.w);
    gl.uniform1f(u.u_thick, ends ? ends.thick : 0);
    gl.uniform4fv(u.u_tower, hidden.modes & MODE_BIT.cable ? [0, 0, 0, 0] : tower);
    gl.uniform3fv(u.u_track, TRACK_RGB);
    const blueW = Math.max(xo[0] + XO_EXTRA_W_PX * dpr, XO_MIN_W_PX * dpr);
    gl.uniform4f(u.u_xo, blueW, 0.5 * blueW, xo[1], bpRailsPx(blueW, dpr).rail);
    gl.uniform2f(u.u_xo_slide, xo[2], xo[3] + XO_GAP_PX * dpr);
    gl.uniform3fv(u.u_bp_mid, BP_MID_RGB);
    gl.uniform3fv(u.u_bp_rail, BP_RAIL_RGB);
    gl.uniform3fv(u.u_xo_off_mid, rgbf(shades.offMid));
    gl.uniform3fv(u.u_xo_off, rgbf(shades.offRail));
    gl.uniform1i(u.u_no_bp, which === "built" && hidden.blueprints ? 1 : 0);
    gl.bindVertexArray(s.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, s.count);
    gl.bindVertexArray(null);
  }
}

/** The mark of the built network under a screen point (CSS px in the map), as an index into
 * `marks`, or -1. The nearest of those the point is within; only marks `draw` shows. */
export function markAt(ov: Overlay, marks: Float32Array, px: number, py: number, zoom: number): number {
  const radii = markRadii(zoom);
  if (!radii[0] && !radii[1] && !radii[2]) return -1;
  const d = display.peek();
  const view: MarkView = {
    radii,
    flat: flatMode(d.flatMarks, tool.peek() === "track"),
    ramps: d.rampMarks,
    noBp: hidden.blueprints,
    levelHide: hidden.levels,
  };
  let best = -1, bestD = Infinity;
  const at = new Float64Array(2);
  // T-4400: a mark on track of a hidden kind only
  const skip = pickSkip.get(marks);
  const near = pointsAt(ov, marks, MARK_STRIDE, px, py, markReach(Math.max(...radii)));
  for (let k = 0; k < (near?.length ?? marks.length / MARK_STRIDE); k++) {
    const i = (near?.[k] ?? k) * MARK_STRIDE;
    if (skip?.(i)) continue;
    const r = markRadius(marks[i + 2], marks[i + 4], marks[i + 5], view);
    if (r <= 0) continue;
    ov.toScreenInto(marks[i], marks[i + 1], at);
    const dist = Math.hypot(at[0] - px, at[1] - py);
    if (dist <= markReach(r) && dist < bestD) [best, bestD] = [i, dist];
  }
  return best;
}

const markReach = (radius: number) => Math.max(radius, 5) + 1;

/** The hover tag for the mark at `i` of `marks`; a flat junction's or crossing's trains an hour in demand period `period`
 * from `w` (T-4794). */
export function markTip(marks: Float32Array, i: number, w: WorldView | null = null, period = 0): TipLine[] {
  const shape = marks[i + 2], level = marks[i + 5], blueprint = (Math.round(marks[i + 4]) & 1) === 1;
  const out: TipLine[] = [];
  if (shape === M_RAMP) out.push(t("gradeMarks.rampUp", { level: levelLabel(level) }));
  else if (shape === M_PORTAL) out.push(t("gradeMarks.rampDown", { level: levelLabel(level) }));
  else if (shape === M_BAD) out.push(t("gradeMarks.badCross"));
  else if (shape === M_CONVERGE) out.push(t("gradeMarks.converging"));
  else if (shape === M_DIVERGE) out.push(t("gradeMarks.diverging"));
  else if (shape === M_REPEAT) out.push(t("gradeMarks.repeatTrack"));
  else {
    out.push(t(shape === M_JUNCTION ? "gradeMarks.junction" : "gradeMarks.crossing"));
    if (shape === M_LOOSE) out.push(t("gradeMarks.oneLine"));
    if (shape === M_CROSSING && crossTrams(marks[i + 5]) === 1) out.push(t("gradeMarks.tramYields"));
    const use = w && flatLoadRow(w, period, marks[i], marks[i + 1], shape === M_JUNCTION ? 4 : 5);
    if (use) out.push(use);
    out.push(elevationFact(level));
  }
  if (blueprint && shape !== M_BAD) out.push(t("gradeMarks.blueprint"));
  return out;
}
