import { PLACE_STRIDE, placeAt, placeRests } from "./linePlace";
// Band layout constants, profile readers and the train samples' stroke reader shared between the clock worker
// (`lineBands.ts`, `networkLines.ts`) and the main thread (`trafficBands.ts`, renderer, picking). Kept free of
// worker-only imports so main-thread modules never pull `lineBands.ts` / `corridors.ts` into the UI bundle.

import { kAtY, unitPerPxAt, type Anchor, type Pts } from "./geo";
import { LINE_K, LINE_SCALE_MAX, lineRampPx, lineSpreadPx } from "./strokeWidth";
export { LINE_VIEW_WIDTH } from "./strokeWidth";

/** Slot pitch as a share of the line width ramp (Anita, 2026-10-29) */
export const BAND_SHARE = 0.8;
/** Local units, converted at the walk's common latitude so its lines agree on each merge. */
export const bandPitch = (lineWidth: number) => BAND_SHARE * lineWidth;
export const pitchUnits = (zoom: number) => bandPitch(lineRampPx(zoom, 1, 1)) * unitPerPxAt(zoom);
export const pitchAt = (zoom: number, scale = 1, k = kAtY(0)) => pitchUnits(zoom) * scale / k;
export const FIT_UNITS = pitchUnits(15);
/** Slot `slot` of a ribbon of `n` lines: its shift left of the ribbon's middle, line widths. Slots are
 * BAND_SHARE apart, the same for every line, so trains, chevrons and picking read one pitch. */
export const slotShift = (n: number, slot: number) => BAND_SHARE * ((n - 1) / 2 - slot);
export const bandFraction = (out: number) => Math.min(1, Math.max(0, out / (1 - BAND_SHARE)));
/** T-5398: a line's base width before any pair adjustment, line widths, from its track kind's width `kind` (tram, single or double
 * track, high speed) and `out`, how far it has narrowed into a band (`bandOn` x `1 - width share`, 0 alone
 * to 1 - BAND_SHARE in a ribbon): alone `kind`, in a ribbon exactly its slot's BAND_SHARE whatever the
 * kind, so bands tile with no gap for the track to show through and no overlap. `BAND_WIDTH_GLSL` is
 * the same for the stroke shader. */
export const bandWidth = (kind: number, out: number) => (kind + (1 - kind) * bandFraction(out)) * (1 - out);
const PAIR_HALF = 1.1 / 2;
export function pairExtra(lonePx: number, linePx: number, gapPx: number, n: number) {
  return Math.max(0, PAIR_HALF * lonePx - bandPitch(linePx) + gapPx / 2) * Math.max(0, 1 - Math.abs(n - 2));
}
export const BAND_WIDTH_GLSL = `float bandWidth(float kind, float out_) {
  return mix(kind, 1.0, clamp(out_ / ${(1 - BAND_SHARE).toFixed(4)}, 0.0, 1.0)) * (1.0 - out_);
}
float pairExtra(float lonePx, float linePx, float gapPx, float n) {
  return max(0.0, ${PAIR_HALF} * lonePx - ${BAND_SHARE} * linePx + gapPx * 0.5) * max(0.0, 1.0 - abs(n - 2.0));
}`;
/** px of casing left between two bands side by side, at most (Anita, T-2126: "a little like ~1px gap") */
export const BAND_GAP_PX = 1;
/** T-6164: the gap's share of a slot, so two bands carry about one lone line's ink far out, where a fixed pixel would
 * eat a big part of a slot (Anita 12-11: bundled lines look much thinner than a lone one) */
export const BAND_GAP_SHARE = 0.15;
export const bandGapPx = (slotPx: number) => Math.min(BAND_GAP_PX, BAND_GAP_SHARE * slotPx);
/** where a line's slot changes at a node, its shift eases over this much of the edge, m */
export const BAND_RAMP_M = 30;
/** a ribbon that lasts less than this along a line is smoothed over, m: a neighbour track splaying
 * round a platform (up to about 200 m long) or touching at a junction */
export const CORRIDOR_MIN_M = 200;
/** a band's shift is stored as a share of this many line widths (`Strokes.band`, Int16 normalised) */
export const BAND_RANGE = 16;
/** a ribbon wider than this (m, outermost centre lines) is a throat or yard, not a trunk: its tracks
 * are left as they are (a four-track trunk is 8 m across; the Long Island Rail Road's main line with
 * the Port Washington branch beside it at Woodside, seventeen lines on the real New York save, 58 m). It also keeps
 * a line's metres to its middle inside what `Strokes.band` stores (BAND_M_RANGE) */
export const SPAN_M = 70;
/** and the metres from its track to its ribbon's middle as a share of this many (SPAN_M halved, with room) */
export const BAND_M_RANGE = 64;
const CM = 100;
const LOSS = 1 - BAND_SHARE;
const rampStart = (contact: number) => contact * BAND_SHARE / LINE_K;
export const FAR_PITCH = pitchUnits(12);
export const MAX_PITCH = FAR_PITCH * LINE_SCALE_MAX;
// A lone line never touches. Give it a finite contact beyond the widest view so
// easing towards it opens the gap instead of turning back towards zero clearance.
export const SOLO_CONTACT = Math.ceil(MAX_PITCH / rampStart(1)) + 1;
export function widthRamp(low: number, high: number, pitch: number) {
  if (!high) return low / SCALE;
  if (!pitch) return high < 0 ? LOSS : 0;
  return LOSS * Math.max(0, Math.min(1, (pitch * CM - low) / (Math.abs(high) - low)));
}

export const BAND_END = 8;
const END = BAND_END, SCALE = 32767, RADIX = 181, MAX_BENDS = RADIX - 1;
const AXES = 2 * END;
const COUNTS = AXES + 2;
const RAIL_OFF = COUNTS + 2;
const COUNT_SCALE = 256;
export const COUNT_RANGE = SCALE / COUNT_SCALE;
/** Rail offset range stored per segment end in `a_rail_off` (Int16 normalized: ~0.5 mm steps; island doubles reach ~13 m). */
export const RAIL_OFF_RANGE_M = 16;
export const BAND_STRIDE = RAIL_OFF + 2;
/** All read as normalized floats: some Android phones likely misread signed 16-bit integer attributes (notes/T-7408.md). */
export const BAND_ATTRS = [
  { name: "a_start", offset: 0, size: 4 }, { name: "a_start_ref", offset: 4, size: 4 },
  { name: "a_end", offset: END, size: 4 }, { name: "a_end_ref", offset: END + 4, size: 4 },
  { name: "a_across", offset: AXES, size: 4 },
  { name: "a_rail_off", offset: RAIL_OFF, size: 2 },
];

const STEP = Math.PI / SCALE, MIN_NORMAL = 0.05;

export function axisAngle(x: number, y: number) {
  return x || y ? Math.atan2(y, x) : NaN;
}

export function mixAxis(a: number, b: number, t: number) {
  if (!Number.isFinite(a)) return b;
  if (!Number.isFinite(b)) return a;
  const d = b - a;
  return a + t * (d - Math.round(d / Math.PI) * Math.PI);
}

export function writeAcross(b: Int16Array, i: number, side: number, angle: number) {
  b[i * BAND_STRIDE + AXES + side] = Number.isFinite(angle) ? 1 + ((Math.round(angle / STEP) % SCALE + SCALE) % SCALE) : 0;
}

export function writeRailOff(b: Int16Array, i: number, side: number, metres: number) {
  const clamped = Math.max(-RAIL_OFF_RANGE_M, Math.min(RAIL_OFF_RANGE_M, metres));
  b[i * BAND_STRIDE + RAIL_OFF + side] = Math.round((clamped / RAIL_OFF_RANGE_M) * SCALE);
}

export function readRailOff(b: Int16Array, i: number, side: number) {
  return (b[i * BAND_STRIDE + RAIL_OFF + side] / SCALE) * RAIL_OFF_RANGE_M;
}

export function copyAcross(out: Int16Array, i: number, src: Int16Array, j: number, last = j) {
  for (let k = AXES; k < BAND_STRIDE; k += 2) {
    out[i * BAND_STRIDE + k] = src[j * BAND_STRIDE + k];
    out[i * BAND_STRIDE + k + 1] = src[last * BAND_STRIDE + k + 1];
  }
}

// An axis has no sign. Turn it to each segment's left so reversing swaps passes but keeps both rail points.
// Resolve in local coordinates first, then use the same coefficients in the projected frame (both y down).
export function acrossDirection(angle: number, dx: number, dy: number, sx = dx, sy = dy) {
  const l = Math.hypot(sx, sy) || 1;
  let normal = 1, along = 0;
  if (Number.isFinite(angle)) {
    const x = Math.cos(angle), y = Math.sin(angle), d = Math.hypot(dx, dy) || 1;
    const n = (x * dy - y * dx) / d;
    if (Math.abs(n) >= MIN_NORMAL) {
      normal = Math.abs(n);
      along = Math.sign(n) * (x * dx + y * dy) / d;
    }
  }
  return { x: (sy * normal + sx * along) / l, y: (-sx * normal + sy * along) / l };
}

export function acrossAt(b: Int16Array | undefined, i: number, side: number, seg: Pts, sx?: number, sy?: number) {
  const code = b?.[i * BAND_STRIDE + AXES + side], j = i * 4;
  return acrossDirection(code ? (code - 1) * STEP : NaN, seg[j + 2] - seg[j], seg[j + 3] - seg[j + 1], sx, sy);
}

export const ACROSS_GLSL = `
vec2 acrossAt(float code, vec2 dir, vec2 nrm) {
  if (code == 0.0) return nrm;
  float angle = (code * ${SCALE}.0 - 1.0) * ${STEP.toFixed(14)};
  vec2 axis = vec2(cos(angle), sin(angle));
  vec2 delta = a_seg.zw - a_seg.xy;
  vec2 localDir = delta / max(length(delta), 1e-9);
  float n = dot(axis, vec2(localDir.y, -localDir.x));
  return abs(n) < ${MIN_NORMAL} ? nrm : abs(n) * nrm + sign(n) * dot(axis, localDir) * dir;
}`;
export const BEND_ROW = 2048;
export const BEND_FLOATS = 4;
// The reference pitch varies with latitude. Zero requests the stored tangent directly.
export const FIXED_PITCH = 0;
export const BAND_UNIT = BAND_RANGE / SCALE, BAND_M_UNIT = BAND_M_RANGE / SCALE;
export const newBand = (count: number) => new Int16Array(count * BAND_STRIDE);
export const bandCount = (b: Int16Array) => b.length / BAND_STRIDE;
// 15 bits a word, never negative: a normalized -32768 reads the same as -32767.
const WORD = SCALE + 1;
const startOf = (b: Int16Array, o: number) => b[o + 4] + b[o + 5] * WORD;
function setStart(b: Int16Array, o: number, start: number) {
  b[o + 4] = start % WORD;
  b[o + 5] = Math.floor(start / WORD);
}

// Negative bend count reserves the same reference words for a place row.
export function writePlace(b: Int16Array, segment: number, side: number, row: number) {
  const o = segment * BAND_STRIDE + side * END;
  b[o + 3] = -1;
  setStart(b, o, row);
}

export function placeRow(b: Int16Array, segment: number, side: number) {
  const o = segment * BAND_STRIDE + side * END;
  return b[o + 3] < 0 ? startOf(b, o) : -1;
}

/** A segment's place `t` (0-1) along it at `zoom`, between its two ends' rows (`placeAt`'s numbers). */
export function placeAlong(b: Int16Array, places: Int16Array, segment: number, t: number, zoom: number): [number, number, number] {
  const p = placeAt(places, placeRow(b, segment, 0), zoom), q = placeAt(places, placeRow(b, segment, 1), zoom);
  return [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
}

/** The same for the train shader (`placeSample`), a texel: each end's row plus 1, 0 where it never moves its line, and `t`. */
export function placeRefs(out: Float32Array, at: number, b: Int16Array, places: Int16Array, segment: number, t: number) {
  for (const side of [0, 1]) {
    const row = placeRow(b, segment, side);
    out[at + side] = row < 0 || placeRests(places, row) ? 0 : row + 1;
  }
  out[at + 2] = t;
}

export function copyBands(out: Int16Array, at: number, src: Int16Array, first: number, count: number, offset = 0) {
  out.set(src.subarray(first * BAND_STRIDE, (first + count) * BAND_STRIDE), at * BAND_STRIDE);
  if (offset) for (let i = at; i < at + count; i++) for (let o = i * BAND_STRIDE; o < i * BAND_STRIDE + AXES; o += END)
    if (out[o + 3]) setStart(out, o, startOf(out, o) + offset);
}

function visitBends(b: Int16Array, o: number, bends: Float32Array, visit: (at: number, delta: number, count: number) => void) {
  const counts = Math.max(0, b[o + 3]), a = Math.floor(counts / RADIX), n = a + counts % RADIX;
  const start = startOf(b, o), t = b[o + 2] / SCALE;
  for (let k = 0; k < n; k++) {
    const i = (start + k) * BEND_FLOATS, w = k < a ? 1 - t : t;
    visit(bends[i], bends[i + 1] * w, bends[i + 2] * w);
  }
}

/** Interpolate before scaling so train samples round as the stroke does. */
export function bandAt(b: Int16Array, segment: number, t: number, bends?: Float32Array, pitch = FIXED_PITCH) {
  const o = segment * BAND_STRIDE;
  const mix = (k: number) => b[o + k] + (b[o + END + k] - b[o + k]) * t;
  const loss = (at: number) => widthRamp(b[at + 6], b[at + 7], pitch);
  const n = (b[o + COUNTS] * (1 - t) + b[o + COUNTS + 1] * t) / COUNT_SCALE;
  const result = { n, slot: mix(0) * BAND_UNIT, widthLoss: loss(o) * (1 - t) + loss(o + END) * t, metres: mix(1) * BAND_M_UNIT };
  if (bends && pitch !== FIXED_PITCH) {
    if (t < 1) visitBends(b, o, bends, (at, delta, count) => addHinge(result, pitch, at, delta * (1 - t), count * (1 - t)));
    if (t > 0) visitBends(b, o + END, bends, (at, delta, count) => addHinge(result, pitch, at, delta * t, count * t));
  }
  return result;
}

function addHinge(value: { slot: number; metres: number; n: number }, pitch: number, at: number, delta: number, count: number) {
  // Negative contacts are already in the fit count.
  const contact = Math.abs(at);
  const share = widthRamp(rampStart(contact) * CM, contact * CM, pitch) / LOSS;
  value.n += count * (share - (at < 0 ? 1 : 0));
  if (!bendRun(pitch, at)) return;
  value.slot += (at < 0 ? -delta : delta) * BAND_SHARE;
  value.metres -= at * delta;
}

const widestShift = new WeakMap<Int16Array, { bends?: Float32Array; bounds: [number, number, number] }>();
export function bandBounds(b: Int16Array, bends?: Float32Array): [number, number, number] {
  const had = widestShift.get(b);
  if (had && had.bends === bends) return had.bounds;
  let slot = 0, metres = 0, railOff = 0;
  for (let i = 0; i < b.length; i += BAND_STRIDE) {
    for (let o = i; o < i + AXES; o += END) {
      let s = Math.abs(b[o] * BAND_UNIT), m = Math.abs(b[o + 1] * BAND_M_UNIT);
      if (bends && b[o + 3]) visitBends(b, o, bends, (at, delta) => {
        s += Math.abs(delta) * BAND_SHARE;
        m += Math.abs(at * delta);
      });
      slot = Math.max(slot, s);
      metres = Math.max(metres, m);
    }
    railOff = Math.max(railOff, Math.abs(b[i + RAIL_OFF] / SCALE) * RAIL_OFF_RANGE_M, Math.abs(b[i + RAIL_OFF + 1] / SCALE) * RAIL_OFF_RANGE_M);
  }
  const bounds: [number, number, number] = [slot, metres, railOff];
  widestShift.set(b, { bends, bounds });
  return bounds;
}

export interface BandKnots { profile: BandProfile; first: number; count: number; base: number }

function packBends(table: number[], start: number, count: number) {
  const list: [number, number, number][] = [];
  for (let k = 0; k < count; k++) {
    const i = (start + k) * BEND_FLOATS, delta = table[i + 1], n = table[i + 2];
    if (delta || n) list.push([table[i], delta, n]);
  }
  list.sort((a, b) => a[0] - b[0]);
  while (list.length > MAX_BENDS) {
    let best = -1, gap = Infinity;
    for (let i = 0; i + 1 < list.length; i++) {
      // Opposite signs act on opposite sides of the reference pitch, so never join across 0.
      if ((list[i][0] < 0) !== (list[i + 1][0] < 0)) continue;
      const d = list[i + 1][0] - list[i][0];
      if (d < gap) (gap = d), (best = i);
    }
    const a = list[best], b = list[best + 1];
    const at = a[0] === b[0] ? a[0] : (a[0] + b[0]) * 0.5;
    const delta = a[1] + b[1], n = a[2] + b[2];
    if (delta || n) list.splice(best, 2, [at, delta, n]);
    else list.splice(best, 2);
  }
  table.length = start * BEND_FLOATS;
  for (const [at, delta, n] of list) table.push(at, delta, n, 0);
  return list.length;
}

/** Points arrive in travel order, so the right knot is already in the table when it becomes the left. */
export function bendWriter(table: number[], knots: BandKnots) {
  const { profile, first, count } = knots;
  const starts: number[] = [], sizes: number[] = [];
  const append = (k: number) => {
    if (starts[k] !== undefined) return;
    const start = table.length / BEND_FLOATS;
    starts[k] = start;
    knotBends(profile, first + k * KNOT, (i, n, weight) => {
      for (const end = i + n * 3; i < end; i += 3) table.push(profile[i], profile[i + 1] * weight, profile[i + 2] * Math.abs(weight), 0);
    });
    const size = table.length / BEND_FLOATS - start;
    sizes[k] = size > MAX_BENDS ? packBends(table, start, size) : size;
  };
  return (b: Int16Array, segment: number, side: number, place: number) => {
    const o = segment * BAND_STRIDE + side * END;
    const k = Math.max(0, Math.min(count - 1, Math.floor(place)));
    append(k);
    const between = place > k && k + 1 < count;
    if (between) append(k + 1);
    const x = first + k * KNOT + 7;
    const sample = (i: number) => profile[i] + (between ? (place - k) * (profile[i + KNOT] - profile[i]) : 0);
    b[segment * BAND_STRIDE + COUNTS + side] = Math.round(sample(x + 1) * COUNT_SCALE);
    const contact = sample(x);
    const high = Math.round(contact * CM);
    if (high > 0) {
      // Traffic only needs to know whether this end is shared at the reference pitch.
      b[o + 7] = b[o + 6] ? -high : high;
      b[o + 6] = Math.min(high - 1, Math.round(rampStart(contact) * CM));
    }
    const counts = sizes[k] * RADIX + (between ? sizes[k + 1] : 0);
    b[o + 2] = counts && between ? Math.round((place - k) * SCALE) : 0;
    b[o + 3] = counts;
    setStart(b, o, counts ? starts[k] : 0);
  };
}

export function writeBandEnd(b: Int16Array, segment: number, side: 0 | 1, slot: number, widthLoss: number, metres: number, write?: ReturnType<typeof bendWriter>, place = 0) {
  const o = segment * BAND_STRIDE + side * END;
  b[o] = Math.round(slot * (SCALE / BAND_RANGE));
  b[o + 1] = Math.round(Math.max(-1, Math.min(1, metres / BAND_M_RANGE)) * SCALE);
  b[o + 6] = Math.round(widthLoss * SCALE);
  b[o + 7] = 0;
  write?.(b, segment, side, place);
}

export function writeTrackTangent(b: Int16Array, segment: number, side: 0 | 1, x: number, y: number) {
  const o = segment * BAND_STRIDE + side * END;
  b[o] = Math.round(x * SCALE);
  b[o + 1] = Math.round(y * SCALE);
}

export const TRACK_TANGENT_GLSL = `
${BAND_ATTRS.map(({ name, size }) => `in vec${size} ${name};`).join("\n")}
vec4 bandWords(vec4 v) { return round(v * ${SCALE}.0); }
int bandStart(vec4 ref) { return int(ref.x) + int(ref.y) * ${WORD}; }
vec2 trackTangent(float along) {
  return bandWords(along < 0.5 ? a_start : a_end).xy / ${SCALE}.0;
}`;

/** One texel per end, relative to the posted stroke arena, shared by train and chevron uploads. */
export function curveRefs(out: Float32Array, at: number, b: Int16Array, segment: number, t: number, sign: number, widths = false) {
  let ramp = at + 8;
  for (let side = 0; side < 2; side++) {
    const o = segment * BAND_STRIDE + side * END;
    if (widths) {
      out[ramp++] = b[o + 6];
      out[ramp++] = b[o + 7];
    }
    out[at++] = b[o + 3] < 0 ? 0 : startOf(b, o);
    out[at++] = Math.max(0, b[o + 3]);
    out[at++] = b[o + 2];
    out[at++] = sign * (side ? t : 1 - t);
  }
}

const bandGLSL = (fetch: string) => `
uniform float u_band_pitch;
float widthRamp(float lowCm, float highCm, float pitch) {
  if (highCm == 0.0) return lowCm / ${SCALE}.0;
  if (pitch == 0.0) return highCm < 0.0 ? ${LOSS.toFixed(4)} : 0.0;
  return ${LOSS.toFixed(4)} * clamp((pitch * ${CM}.0 - lowCm) / (abs(highCm) - lowCm), 0.0, 1.0);
}
vec4 bandEnd(vec4 base, vec2 ramp, int start, float pitch) {
  vec4 band = vec4(base.x / ${SCALE}.0 * ${BAND_RANGE}.0, base.y / ${SCALE}.0 * ${BAND_M_RANGE}.0, widthRamp(ramp.x, ramp.y, pitch), 0.0);
  int counts = int(base.w);
  if (pitch == ${FIXED_PITCH}.0 || counts == 0) return band;
  int a = counts / ${RADIX}, n = a + counts % ${RADIX};
  float t = base.z / ${SCALE}.0;
  for (int k = 0; k < n; k++) {
    int i = start + k;
    vec3 bend = ${fetch};
    float w = k < a ? 1.0 - t : t;
    float delta = bend.y * w;
    float contact = abs(bend.x) * ${CM}.0;
    float share = widthRamp(contact * ${rampStart(1)}, contact, pitch) / ${LOSS.toFixed(4)};
    band.w += bend.z * w * (share - (bend.x < 0.0 ? 1.0 : 0.0));
    if (bend.x < 0.0 ? pitch < -bend.x : pitch > bend.x) {
      band.x += (bend.x < 0.0 ? -delta : delta) * ${BAND_SHARE};
      band.y -= bend.x * delta;
    }
  }
  return band;
}
vec2 curveShift(vec4 part) {
  if (part.y == 0.0 || part.w == 0.0) return vec2(0.0);
  return part.w * bandEnd(vec4(0.0, 0.0, part.z, part.y), vec2(0.0), int(part.x), u_band_pitch).xy;
}`;

export const BAND_GLSL = `uniform highp sampler2D u_stroke_bends;
${bandGLSL(`texelFetch(u_stroke_bends, ivec2(i % ${BEND_ROW}, i / ${BEND_ROW}), 0).rgb`)}`;

export const trainBandGLSL = (width: number) => `
uniform highp sampler2D u_curve;
uniform int u_curve_tail;
vec4 curveTexel(int i) {
  return texelFetch(u_curve, ivec2(i % ${width}, i / ${width}), 0);
}
vec3 curveBend(int i) {
  return curveTexel(u_curve_tail + i).xyz;
}
${bandGLSL("curveBend(i)")}`;

export function joinBand(out: Int16Array, segment: number, b: Int16Array, first: number, last: number) {
  const o = segment * BAND_STRIDE, a = first * BAND_STRIDE, z = last * BAND_STRIDE + END;
  out.set(b.subarray(a, a + END), o);
  out.set(b.subarray(z, z + END), o + END);
  copyAcross(out, segment, b, first, last);
}

export function sameEnd(a: Int16Array, i: number, b: Int16Array, j: number, x?: Float32Array | Int16Array, y?: Float32Array | Int16Array, lod = false) {
  for (let k = 0; k < END; k++) if (k !== 2 && k !== 4 && k !== 5 && a[i + k] !== b[j + k]) return false;
  // Only simplification can drop an intermediate weight along the same linear knot pair.
  if (a[i + 2] !== b[j + 2] && !(lod && startOf(a, i) === startOf(b, j))) return false;
  const counts = a[i + 3];
  if (!counts) return true;
  const p = startOf(a, i), q = startOf(b, j);
  if (x === y && p === q) return true;
  if (!x || !y) return false;
  const stride = counts < 0 ? PLACE_STRIDE : BEND_FLOATS;
  const n = counts < 0 ? 1 : Math.floor(counts / RADIX) + counts % RADIX;
  for (let k = 0; k < n * stride; k++) if (x[p * stride + k] !== y[q * stride + k]) return false;
  return true;
}

export function sameBands(a: Int16Array, first: number, b: Int16Array, other: number, count: number, x?: Float32Array | Int16Array, y?: Float32Array | Int16Array) {
  for (let k = 0; k < count; k++) {
    const i = (first + k) * BAND_STRIDE, j = (other + k) * BAND_STRIDE;
    for (let h = AXES; h < BAND_STRIDE; h++) if (a[i + h] !== b[j + h]) return false;
    if (!sameEnd(a, i, b, j, x, y) || !sameEnd(a, i + END, b, j + END, x, y)) return false;
  }
  return true;
}

export function bandDiffers(b: Int16Array, a: number, next: number, bends?: Float32Array | Int16Array) {
  const o = a * BAND_STRIDE, p = next * BAND_STRIDE;
  const n = b[o + COUNTS], r = b[o + RAIL_OFF];
  return n !== b[o + COUNTS + 1] || n !== b[p + COUNTS] || n !== b[p + COUNTS + 1]
    || r !== b[o + RAIL_OFF + 1] || r !== b[p + RAIL_OFF] || r !== b[p + RAIL_OFF + 1]
    || !sameEnd(b, o, b, o + END, bends, bends, true)
    || !sameEnd(b, o, b, p, bends, bends, true)
    || !sameEnd(b, o, b, p + END, bends, bends, true);
}

/** Travel fraction, zoom-15 tangent (slot, width loss, Traffic recipe, metres), bend start, bend count, first contact pitch and fit pool size.
 * A positive pitch adds a hinge above it, a negative one below its magnitude. A Traffic cut between
 * samples references their lists so it never needs a new approximation of the pitch function. */
export const KNOT = 9;
export const bendRun = (pitch: number, at: number) => Math.max(0, at < 0 ? -at - pitch : pitch - at);

export type Bend = { at: number; delta: number; count: number };
export type BendSource = { bends: Bend[]; weight: number };

/** The profile owns each sample's bends once. A negative count counts references
 * (start, count, weight) instead of bends, including at cuts shared by several eases. */
export function profileWithBends(head: Float32Array, sources: BendSource[][]): BandProfile {
  const tail: number[] = [], seen = new Map<Bend[], number>();
  const start = (bends: Bend[]) => {
    let at = seen.get(bends);
    if (at === undefined) {
      at = head.length + tail.length;
      seen.set(bends, at);
      for (const b of bends) tail.push(b.at, b.delta, b.count);
    }
    return at;
  };
  sources.forEach((parts, k) => {
    if (!parts.length) return;
    const x = 2 + head[0] + k * KNOT;
    if (parts.length === 1 && parts[0].weight === 1) {
      head[x + 5] = start(parts[0].bends);
      head[x + 6] = parts[0].bends.length;
    } else {
      const starts = parts.map(({ bends }) => start(bends));
      head[x + 5] = head.length + tail.length;
      head[x + 6] = -parts.length;
      parts.forEach(({ bends, weight }, i) => tail.push(starts[i], bends.length, weight));
    }
  });
  if (!tail.length) return head;
  const profile = new Float32Array(head.length + tail.length);
  profile.set(head);
  profile.set(tail, head.length);
  return profile;
}

export function knotBends(b: BandProfile, x: number, visit: (start: number, count: number, weight: number) => void) {
  const start = b[x + 5], count = b[x + 6];
  if (count > 0) visit(start, count, 1);
  for (let i = start; i < start - count * 3; i += 3) visit(b[i], b[i + 1], b[i + 2]);
}

/** The fixed tangent is already the stroke's slot and metres. At another pitch in ground metres,
 * crossing a bend changes the slope and intercept together, leaving the offset continuous. */
export function knotBand(b: BandProfile, x: number, pitch?: number) {
  const value = { n: b[x + 8], slot: b[x + 1], metres: b[x + 4] };
  if (pitch !== undefined) knotBends(b, x, (start, count, weight) => {
    for (let i = start; i < start + count * 3; i += 3) {
      addHinge(value, pitch, b[i], b[i + 1] * weight, b[i + 2] * Math.abs(weight));
    }
  });
  const contact = b[x + 7];
  const widthLoss = pitch && contact ? widthRamp(rampStart(contact) * CM, contact * CM, pitch) : b[x + 2];
  return { ...value, contact, bends: b[x + 6], widthLoss, recipe: b[x + 3] };
}
/** T-1799 stage 3's corridors: tracks side by side drawn as one ribbon. */
export const CORRIDORS = true;
/** "smooth": a change's length, m, for ribbons of up to two lines, and more per line beyond (all of a
 * ribbon's lines take the same length at a change, so they move together) */
export const SMOOTH_M = 250;
export const SMOOTH_PER_LINE_M = 50;
export const SMOOTH_MAX_M = 800;
/** knots per change, along its S-curve */
export const SMOOTH_KNOTS = 9;
/** "hold" (T-2132): a ribbon left and rejoined with the same lines is held across a gap up to this
 * long (m) while the tracks stay within HOLD_M of each other (centre lines; a ribbon is at most
 * SPAN_M across). T-6147: how far a hold looks, not whether the lines hold together: across a held gap wide enough for
 * them, lines go back to their own tracks (lineBands.ts `fitGroups`) */
export const HOLD_RUN_M = 2000;
export const HOLD_M = 50;
export const ribbonMember = (count: number) => count > 0;

/** Across shift of a line stroke end in px (left of its polyline): shared by STROKE_VS, oneWayMarks chevrons,
 * drawnJoins.ts, pick.ts, networkEval.ts and TRAIN_VS. A member's place already contains the pull to the middle,
 * so bandOn hands the stroke from that pull to its place. */
export const lineShiftPx = (
  bandOn: number,
  slotPx: number,
  midPx: number,
  lineW: number,
  pairEdgePx = 0,
  capScale = 1,
  doubleMidPx = 0,
  growth = 1,
  loneW = lineW,
  count = 0,
) => {
  const weight = ribbonMember(count) ? 1 - bandOn : 1;
  return (bandOn > 0 ? bandOn * (slotPx + (lineW > 0 ? midPx : 0) + 0.5 * pairEdgePx) * capScale : 0)
    + (doubleMidPx !== 0 && growth < 1 && weight > 0
      ? Math.sign(doubleMidPx) * (Math.abs(doubleMidPx) - 0.5 * lineSpreadPx(2 * Math.abs(doubleMidPx), growth, loneW, 0)) * weight
      : 0);
};
export const LINE_SHIFT_GLSL = `bool ribbonMember(float count) { return count > 0.0; }
float lineShiftPx(float bandOn, float slotPx, float midPx, float lineW, float pairEdgePx, float capScale, float doubleMidPx, float growth, float loneW, float count) {
  float weight = ribbonMember(count) ? 1.0 - bandOn : 1.0;
  return (bandOn > 0.0 ? bandOn * (slotPx + (lineW > 0.0 ? midPx : 0.0) + 0.5 * pairEdgePx) * capScale : 0.0)
    + (doubleMidPx != 0.0 && growth < 1.0 && weight > 0.0 ? sign(doubleMidPx) * (abs(doubleMidPx) - 0.5 * lineSpreadPx(2.0 * abs(doubleMidPx), growth, loneW, 0.0)) * weight : 0.0);
}`;
/** numbers per recipe of a line's Traffic section (`SlotTable`): ribbon, slot, sign (+1: the ribbon's left to right is
 * left to right of the stroke's travel); the ribbon's middle from the line's track is the strokes' metres (`Strokes.band`),
 * the same in both views */
export const RECIPE = 3;

/**
 * T-6077: the Traffic view's ribbons and each line's knots (map/ribbonSlots.ts, posted as `NetworkBuffers.corridor`):
 * `[nRib, per ribbon: K, per member (line, nS, its stretches there), nLine, per line: colour, length, its section]`, a
 * section `[nRec, recipes (RECIPE each), nKnot, per knot: nr, (recipe, weight) * nr]`. A line segment's `Strokes.knot`
 * places its two ends among its line's knots.
 */
export interface SlotTable { ribAt: Int32Array; lines: Map<number, number> }
export function readSlotTable(t: Float32Array): SlotTable {
  const nRib = t[0] ?? 0, ribAt = new Int32Array(nRib), lines = new Map<number, number>();
  let o = 1;
  for (let r = 0; r < nRib; r++) {
    ribAt[r] = o;
    const K = t[o++];
    for (let m = 0; m < K; m++) o += 2 + t[o + 1];
  }
  for (let i = 0, n = t[o++] ?? 0; i < n; i++, o += 2 + t[o + 1]) lines.set(t[o], o + 2);
  return { ribAt, lines };
}
/** the offset of each knot of the section at `s` (`readSlotTable`'s `lines`) */
export function sectionKnots(t: Float32Array, s: number): Int32Array {
  let o = s + 1 + t[s] * RECIPE;
  const out = new Int32Array(t[o++]);
  for (let k = 0; k < out.length; k++) (out[k] = o), (o += 1 + 2 * t[o]);
  return out;
}
/** `TrafficBands.pick` holds a shift as a share of this many times BAND_RANGE line widths, since a
 * trunk of busy lines is wider than BAND_RANGE */
export const TRAFFIC_PICK_DIV = 4;

export interface BandEdge { id: number; a: number; b: number }

/**
 * A line's bands along its path: `[n, start of each path entry's knots (n + 1), knots..., bends...]`, KNOT
 * numbers per knot including the fit pool size, linear between knots. Each entry has a knot at 0 and at 1.
 */
export type BandProfile = Float32Array;

/** Path entry `k`'s knots in profile `b`: the offset of its first and how many. */
export function bandKnots(b: BandProfile, k: number): [number, number] {
  const n = b[0], o = 2 + n;
  return [o + b[1 + k] * KNOT, b[2 + k] - b[1 + k]];
}

/** Line strokes as a train sample reads them: a line's own (`LineStrokes`, no `colour`) or the network's */
export interface StrokeRead { seg: Pts; edge: Uint32Array; colour?: Uint32Array; stretch?: Float32Array; band?: Int16Array; bends?: Float32Array; count: number }

/** T-6076: segments `lo`..`hi` of one stroke (one piece, line and stretch, each segment starting where the last ended),
 * the segment `s` a run's last sample was on and units a metre there (`perM`), kept from sample to sample */
export interface StrokeWalk { lo: number; hi: number; s: number; perM: number }
export const strokeWalk = (): StrokeWalk => ({ lo: 0, hi: 0, s: 0, perM: 1 });

/** The stroke segment `f` is on, as `[lo, hi)`. (A segment turning back on the last starts another stroke: a line's
 * return row drawn on from its forward row's end on the same piece and stretch, as at a terminal; track never turns
 * more than a right angle between two segments.) */
export function strokeRange(L: StrokeRead, f: number): [number, number] {
  const seg = L.seg, n = L.count, e = L.edge[f], c = L.colour?.[f], st = L.stretch?.[f];
  const joins = (i: number) => L.edge[i] === e && (!L.colour || L.colour[i] === c) && (!L.stretch || Object.is(L.stretch[i], st)) && seg[i * 4] === seg[i * 4 - 2] && seg[i * 4 + 1] === seg[i * 4 - 1]
    && (seg[i * 4 + 2] - seg[i * 4]) * (seg[i * 4 - 2] - seg[i * 4 - 4]) + (seg[i * 4 + 3] - seg[i * 4 + 1]) * (seg[i * 4 - 1] - seg[i * 4 - 3]) >= 0;
  let lo = f, hi = f + 1;
  while (lo > 0 && joins(lo)) lo--;
  while (hi < n && joins(hi)) hi++;
  return [lo, hi];
}

/**
 * T-6076: train sample `q` (`xy`: x, y per sample) of a run whose samples are `q0` to `q1` (exclusive), on its stroke from
 * segment `f`: its band's shift (line widths) and metres to its ribbon's middle from its piece's centre line, which it
 * runs on, both left of its travel, into `out[o]` and `out[o + 1]`. Its place is the nearest point of the stroke, walked
 * to either way from the last sample's (`w`); a stroke drawn against its travel (a return run on a stroke both runs
 * share) turns both round, and a stroke drawn off the centre line adds its offset to the metres it holds from itself.
 * `shift`: the Traffic view's per segment (2: start, end), else the stroke's own. Both views read their trains here.
 */
export function sampleOnStroke(L: StrokeRead, w: StrokeWalk, f: number, xy: ArrayLike<number>, q: number, q0: number, q1: number, shift: Float32Array | null, out: Float32Array, o: number, a?: Anchor, curve?: Float32Array): void {
  const seg = L.seg, x = xy[q * 2], y = xy[q * 2 + 1];
  if (f < w.lo || f >= w.hi) {
    [w.lo, w.hi] = strokeRange(L, f);
    // (the walk starts at the nearest segment: a run may come onto a stroke at its far end, and on a loop the first
    // segment can point away from the sample whichever way it is walked)
    let best = Infinity;
    for (let i = w.lo; i < w.hi; i++) {
      const ax = seg[i * 4], ay = seg[i * 4 + 1], dx = seg[i * 4 + 2] - ax, dy = seg[i * 4 + 3] - ay, l2 = dx * dx + dy * dy;
      const u = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0, d = (ax + u * dx - x) ** 2 + (ay + u * dy - y) ** 2;
      if (d < best) (best = d), (w.s = i);
    }
    w.perM = kAtY(seg[f * 4 + 1], a);
  }
  let s = w.s, dir = 0, t = 0;
  for (;;) {
    const ax = seg[s * 4], ay = seg[s * 4 + 1], dx = seg[s * 4 + 2] - ax, dy = seg[s * 4 + 3] - ay, l2 = dx * dx + dy * dy;
    t = l2 > 0 ? ((x - ax) * dx + (y - ay) * dy) / l2 : dir < 0 ? -1 : 2;
    if (t > 1 && dir >= 0 && s < w.hi - 1) (s++), (dir = 1);
    else if (t < 0 && dir <= 0 && s > w.lo) (s--), (dir = -1);
    else break;
  }
  w.s = s;
  const ax = seg[s * 4], ay = seg[s * 4 + 1], dx = seg[s * 4 + 2] - ax, dy = seg[s * 4 + 3] - ay, len = Math.hypot(dx, dy);
  const u = Math.max(0, Math.min(1, t)), p = Math.max(q0, q - 1), n = Math.min(q1 - 1, q + 1);
  // (travel: the run's samples either side; left of (dx, dy) is (dy, -dx), local y pointing south)
  const sign = (xy[n * 2] - xy[p * 2]) * dx + (xy[n * 2 + 1] - xy[p * 2 + 1]) * dy < 0 ? -1 : 1;
  const off = len > 0 ? ((ax - x) * dy - (ay - y) * dx) / len / w.perM : 0;
  const band = bandAt(L.band!, s, u);
  const v = shift ? shift[s * 2] + (shift[s * 2 + 1] - shift[s * 2]) * u : band.slot;
  if (curve) {
    // Segment zero must be distinguishable from an unbanded sample in either direction.
    curve[o] = sign * (s + 1);
    curve[o + 1] = u;
  }
  out[o] = sign * v;
  out[o + 1] = sign * (band.metres + off);
}
