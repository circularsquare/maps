import { PLACE_STRIDE, placeAt, placeRests } from "./linePlace";
// The band record of a stroke segment (`Strokes.band`), the widths of lines side by side and the train samples' stroke
// reader, shared between the clock worker (`networkLines.ts`) and the main thread (renderer, picking). Kept free of
// worker-only imports, so the page's bundle never takes `networkLines.ts`.

import { kAtY, type Anchor, type Pts } from "./geo";
import { lineSpreadPx } from "./strokeWidth";

/** Two lines side by side are this share of the line width ramp apart (Anita, 2026-10-29) */
export const BAND_SHARE = 0.8;
export const bandFraction = (out: number) => Math.min(1, Math.max(0, out / (1 - BAND_SHARE)));
/** T-5398: a line's base width, line widths, from its track kind's width `kind` (tram, single or double
 * track, high speed) and `out`, how far it has narrowed into a band (0 alone to 1 - BAND_SHARE side by side):
 * alone `kind`, side by side exactly BAND_SHARE whatever the kind, so bands tile with no gap for the track to
 * show through and no overlap. `BAND_WIDTH_GLSL` is the same for the stroke shader. */
export const bandWidth = (kind: number, out: number) => (kind + (1 - kind) * bandFraction(out)) * (1 - out);
export const BAND_WIDTH_GLSL = `float bandWidth(float kind, float out_) {
  return mix(kind, 1.0, clamp(out_ / ${(1 - BAND_SHARE).toFixed(4)}, 0.0, 1.0)) * (1.0 - out_);
}`;
/** px of casing left between two bands side by side, at most (Anita, T-2126: "a little like ~1px gap") */
export const BAND_GAP_PX = 1;
/** T-6164: the gap's share of a slot, so two bands carry about one lone line's ink far out, where a fixed pixel would
 * eat a big part of a slot (Anita 12-11: bundled lines look much thinner than a lone one) */
export const BAND_GAP_SHARE = 0.15;
export const bandGapPx = (slotPx: number) => Math.min(BAND_GAP_PX, BAND_GAP_SHARE * slotPx);

const SCALE = 32767;
// A segment's words: two an end (track: the vertex tangent; a line: its first place row, low then high), then a word an
// end each of how many looks that row has (0: no place), the across axis and the rail offset.
const END = 2, LOOKS = 2 * END, AXES = LOOKS + 2, RAIL_OFF = AXES + 2;
/** Rail offset range stored per segment end in `a_rail_off` (Int16 normalized: ~0.5 mm steps; island doubles reach ~13 m). */
export const RAIL_OFF_RANGE_M = 16;
export const BAND_STRIDE = RAIL_OFF + 2;
/** All read as normalized floats: some Android phones likely misread signed 16-bit integer attributes (notes/T-7408.md). */
export const BAND_ATTRS = [
  { name: "a_ends", offset: 0, size: 4 },
  { name: "a_looks_across", offset: LOOKS, size: 4 },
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
export const newBand = (count: number) => new Int16Array(count * BAND_STRIDE);
export const bandCount = (b: Int16Array) => b.length / BAND_STRIDE;
// 15 bits a word, never negative: a normalized -32768 reads the same as -32767.
const WORD = SCALE + 1;
const startOf = (b: Int16Array, o: number) => b[o] + b[o + 1] * WORD;
function setStart(b: Int16Array, o: number, start: number) {
  b[o] = start % WORD;
  b[o + 1] = Math.floor(start / WORD);
}

/** A line segment's end's first row in the places table, and how many looks it has (`placeLooks`). */
export function writePlace(b: Int16Array, segment: number, side: number, row: number, looks = 1) {
  const o = segment * BAND_STRIDE;
  b[o + LOOKS + side] = looks;
  setStart(b, o + side * END, row);
}

/** `placeLooks` of a segment's end, 0 where it has no place. */
export const looksAt = (b: Int16Array, segment: number, side: number) => b[segment * BAND_STRIDE + LOOKS + side];

export function placeRow(b: Int16Array, segment: number, side: number) {
  return looksAt(b, segment, side) ? startOf(b, segment * BAND_STRIDE + side * END) : -1;
}

/** A segment's place `t` (0-1) along it at `scale`, between its two ends' rows (`placeAt`'s numbers). */
export function placeAlong(b: Int16Array, places: Int16Array, segment: number, t: number, scale: number, look = 0): [number, number, number] {
  const p = placeAt(places, placeRow(b, segment, 0), scale, look), q = placeAt(places, placeRow(b, segment, 1), scale, look);
  return [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
}

/** The same for the shaders (`placeBetween`): each end's row plus 1, 0 where it never moves its line, and `t`. */
export function placeRefs(out: Float32Array, at: number, b: Int16Array, places: Int16Array, segment: number, t: number) {
  for (const side of [0, 1]) {
    const row = placeRow(b, segment, side);
    out[at + side] = row < 0 || placeRests(places, row, looksAt(b, segment, side)) ? 0 : row + 1;
  }
  out[at + 2] = t;
}

/** `offset`: added to the place rows of the segments copied. */
export function copyBands(out: Int16Array, at: number, src: Int16Array, first: number, count: number, offset = 0) {
  out.set(src.subarray(first * BAND_STRIDE, (first + count) * BAND_STRIDE), at * BAND_STRIDE);
  if (offset) for (let i = at; i < at + count; i++) for (const side of [0, 1]) if (looksAt(out, i, side)) {
    const o = i * BAND_STRIDE + side * END;
    setStart(out, o, startOf(out, o) + offset);
  }
}

export function writeTrackTangent(b: Int16Array, segment: number, side: 0 | 1, x: number, y: number) {
  const o = segment * BAND_STRIDE + side * END;
  b[o] = Math.round(x * SCALE);
  b[o + 1] = Math.round(y * SCALE);
}

export const BAND_RECORD_GLSL = `
${BAND_ATTRS.map(({ name, size }) => `in vec${size} ${name};`).join("\n")}
/** a line's first place row at this end, -1 for none */
int bandRow(float along) {
  if ((along < 0.5 ? a_looks_across.x : a_looks_across.y) == 0.0) return -1;
  vec2 row = round((along < 0.5 ? a_ends.xy : a_ends.zw) * ${SCALE}.0);
  return int(row.x) + int(row.y) * ${WORD};
}
vec2 trackTangent(float along) { return along < 0.5 ? a_ends.xy : a_ends.zw; }`;

/** Merged segment `segment` of `out`: its start from segment `first` of `b`, its end from `last`. */
export function joinBand(out: Int16Array, segment: number, b: Int16Array, first: number, last: number) {
  const o = segment * BAND_STRIDE, a = first * BAND_STRIDE, z = last * BAND_STRIDE;
  for (let k = 0; k < END; k++) {
    out[o + k] = b[a + k];
    out[o + END + k] = b[z + END + k];
  }
  for (let k = LOOKS; k < BAND_STRIDE; k += 2) {
    out[o + k] = b[a + k];
    out[o + k + 1] = b[z + k + 1];
  }
}

/** Whether two segment ends hold the same tangent or place, `x` and `y` their places tables. */
export function sameEnd(a: Int16Array, i: number, sideA: number, b: Int16Array, j: number, sideB: number, x?: Int16Array, y?: Int16Array) {
  const looks = looksAt(a, i, sideA), oa = i * BAND_STRIDE + sideA * END, ob = j * BAND_STRIDE + sideB * END;
  if (looks !== looksAt(b, j, sideB)) return false;
  const same = a[oa] === b[ob] && a[oa + 1] === b[ob + 1];
  if (!looks || (same && x === y)) return same;
  if (!x || !y) return false;
  const p = startOf(a, oa), q = startOf(b, ob);
  for (let k = 0; k < looks * PLACE_STRIDE; k++) if (x[p * PLACE_STRIDE + k] !== y[q * PLACE_STRIDE + k]) return false;
  return true;
}

export function sameBands(a: Int16Array, first: number, b: Int16Array, other: number, count: number, x?: Int16Array, y?: Int16Array) {
  for (let k = 0; k < count; k++) {
    const i = first + k, j = other + k;
    for (let h = AXES; h < BAND_STRIDE; h++) if (a[i * BAND_STRIDE + h] !== b[j * BAND_STRIDE + h]) return false;
    if (!sameEnd(a, i, 0, b, j, 0, x, y) || !sameEnd(a, i, 1, b, j, 1, x, y)) return false;
  }
  return true;
}

/** How far, px, a line stroke whose double's middle is `doubleMidPx` off is pulled toward it by what the double narrows by:
 * shared by STROKE_VS, drawnJoins.ts and pick.ts. */
export const lineShiftPx = (doubleMidPx: number, growth: number, loneW: number) =>
  doubleMidPx !== 0 && growth < 1 ? Math.sign(doubleMidPx) * (Math.abs(doubleMidPx) - 0.5 * lineSpreadPx(2 * Math.abs(doubleMidPx), growth, loneW, 0)) : 0;
export const LINE_SHIFT_GLSL = `float lineShiftPx(float doubleMidPx, float growth, float loneW) {
  return doubleMidPx != 0.0 && growth < 1.0 ? sign(doubleMidPx) * (abs(doubleMidPx) - 0.5 * lineSpreadPx(2.0 * abs(doubleMidPx), growth, loneW, 0.0)) : 0.0;
}`;

/** The stroke a train rides on a piece of track: its line's segments `[first, end)`, along the shares `from` to `to` of the
 * piece (0 at its end a, 1 at b), from b to a where `rev` */
export interface StrokeSpan { first: number; end: number; from: number; to: number; rev: boolean }

/** The stroke the last train sample was on, and how far along it each of its points is, ground m */
export interface StrokeWalk { span: StrokeSpan | null; at: Float64Array }
export const strokeWalk = (): StrokeWalk => ({ span: null, at: new Float64Array(0) });

/**
 * T-6076: train sample `o` at (`x`, `y`), `share` of the way from a to b along its piece and going b to a where `back`, on
 * its stroke `span`: into `out[o]` the metres from its piece's centre line, which it runs on, to its stroke, left of its
 * travel; into `curve` its place along the stroke (`NetworkBuffers.sampleCurve`).
 * T-7439: that place follows the distance along the piece, so no shape of track can hold it back. The drawn length and
 * the sim's differ by some metres, so it is the nearest point of the stroke within `reachM` along it of that distance.
 */
export function sampleOnStroke(L: { seg: Pts }, w: StrokeWalk, span: StrokeSpan, share: number, back: boolean, x: number, y: number, reachM: number, out: Float32Array, curve: Float32Array, o: number, a?: Anchor): void {
  const { first, from, to, rev } = span, seg = L.seg, n = span.end - first;
  if (w.span !== span) {
    w.span = span;
    if (w.at.length <= n) w.at = new Float64Array(2 * n + 1);
    for (let i = 0; i < n; i++) {
      const j = (first + i) * 4;
      w.at[i + 1] = w.at[i] + Math.hypot(seg[j + 2] - seg[j], seg[j + 3] - seg[j + 1]) / kAtY((seg[j + 1] + seg[j + 3]) / 2, a);
    }
  }
  const at = w.at, f = to > from ? Math.max(0, Math.min(1, (share - from) / (to - from))) : 0;
  const want = at[n] * (rev ? 1 - f : f);
  let i = 0;
  for (let hi = n - 1; i < hi;) {
    const mid = (i + hi) >> 1;
    if (at[mid + 1] < want - reachM) i = mid + 1;
    else hi = mid;
  }
  let best = Infinity, k = i, u = 0;
  for (; i < n && at[i] <= want + reachM; i++) {
    const j = (first + i) * 4, ax = seg[j], ay = seg[j + 1], dx = seg[j + 2] - ax, dy = seg[j + 3] - ay, l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0, d = (ax + t * dx - x) ** 2 + (ay + t * dy - y) ** 2;
    if (d < best) (best = d), (k = i), (u = t);
  }
  const s = first + k, ax = seg[s * 4], ay = seg[s * 4 + 1], dx = seg[s * 4 + 2] - ax, dy = seg[s * 4 + 3] - ay, l2 = dx * dx + dy * dy;
  // (left of (dx, dy) is (dy, -dx), local y pointing south)
  const off = l2 > 0 ? ((ax - x) * dy - (ay - y) * dx) * (at[k + 1] - at[k]) / l2 : 0;
  const sign = back === rev ? 1 : -1;
  // Segment zero must be distinguishable from a sample on no stroke in either direction.
  curve[o * 2] = sign * (s + 1);
  curve[o * 2 + 1] = u;
  out[o] = sign * off;
}
