// Band layout constants, profile readers and the train samples' stroke reader shared between the clock worker
// (`lineBands.ts`, `networkLines.ts`) and the main thread (`trafficBands.ts`, renderer, picking). Kept free of
// worker-only imports so main-thread modules never pull `lineBands.ts` / `corridors.ts` into the UI bundle.

import { kAtY, unitPerPxAt, type Anchor } from "./geo";
import { lineRampPx } from "./strokeWidth";
export { LINE_VIEW_WIDTH } from "./strokeWidth";

/** a band's width as a share of a line's (Anita, 2026-10-29) */
export const BAND_SHARE = 0.8;
/** Local units, converted at the walk's common latitude so its lines agree on each merge. */
export const pitchUnits = (zoom: number) => BAND_SHARE * lineRampPx(zoom, 1, 1) * unitPerPxAt(zoom);
export const FIT_UNITS = pitchUnits(15);
/** Slot `slot` of a ribbon of `n` lines: its shift left of the ribbon's middle, line widths. Slots are
 * BAND_SHARE apart, the same for every line, so trains, chevrons and picking read one pitch. */
export const slotShift = (n: number, slot: number) => BAND_SHARE * ((n - 1) / 2 - slot);
/** T-5398: a line's drawn width, line widths, from its track kind's width `kind` (tram, single or double
 * track, high speed) and `out`, how far it has narrowed into a band (`bandOn` x `1 - width share`, 0 alone
 * to 1 - BAND_SHARE in a ribbon): alone `kind`, in a ribbon exactly its slot's BAND_SHARE whatever the
 * kind, so bands tile with no gap for the track to show through and no overlap. `BAND_WIDTH_GLSL` is
 * the same for the stroke shader. */
export const bandWidth = (kind: number, out: number) => (kind + (1 - kind) * Math.min(1, Math.max(0, out / (1 - BAND_SHARE)))) * (1 - out);
export const BAND_WIDTH_GLSL = `float bandWidth(float kind, float out_) {
  return mix(kind, 1.0, clamp(out_ / ${(1 - BAND_SHARE).toFixed(4)}, 0.0, 1.0)) * (1.0 - out_);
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
/** numbers per segment of `Strokes.band`: the shift at its start and end, `1 - width share` at both,
 * the metres at both (T-2132) */
export const BAND_STRIDE = 6;
export const BAND_UNIT = BAND_RANGE / 32767, BAND_M_UNIT = BAND_M_RANGE / 32767;
export const newBand = (count: number) => new Int16Array(count * BAND_STRIDE);
export const bandCount = (b: Int16Array) => b.length / BAND_STRIDE;

export function copyBands(out: Int16Array, at: number, src: Int16Array, first: number, count: number) {
  out.set(src.subarray(first * BAND_STRIDE, (first + count) * BAND_STRIDE), at * BAND_STRIDE);
}

/** t = 0 or 1 reads an end. Interpolate before scaling so train samples round as the stroke does. */
export function bandAt(b: Int16Array, segment: number, t: number) {
  const o = segment * BAND_STRIDE;
  return {
    slot: (b[o] + (b[o + 1] - b[o]) * t) * BAND_UNIT,
    widthLoss: (b[o + 2] + (b[o + 3] - b[o + 2]) * t) / 32767,
    metres: (b[o + 4] + (b[o + 5] - b[o + 4]) * t) * BAND_M_UNIT,
  };
}

export function writeBandEnd(b: Int16Array, segment: number, side: 0 | 1, slot: number, widthLoss: number, metres: number) {
  const o = segment * BAND_STRIDE + side;
  b[o] = Math.round(slot * (32767 / BAND_RANGE));
  b[o + 2] = Math.round(widthLoss * 32767);
  b[o + 4] = Math.round(Math.max(-1, Math.min(1, metres / BAND_M_RANGE)) * 32767);
}

// Direction view reuses the line's slot and width fields on track strokes.
export function writeTrackTangent(b: Int16Array, segment: number, side: 0 | 1, x: number, y: number) {
  const o = segment * BAND_STRIDE + side;
  b[o] = Math.round(x * 32767);
  b[o + 2] = Math.round(y * 32767);
}

export const TRACK_TANGENT_GLSL = `
vec2 trackTangent(float along) {
  return along < 0.5 ? a_band.xz : a_band.yw;
}`;

export function joinBand(out: Int16Array, segment: number, b: Int16Array, first: number, last: number) {
  const o = segment * BAND_STRIDE, a = first * BAND_STRIDE, z = last * BAND_STRIDE;
  for (let k = 0; k < BAND_STRIDE; k += 2) {
    out[o + k] = b[a + k];
    out[o + k + 1] = b[z + k + 1];
  }
}

export function sameBands(a: Int16Array, first: number, b: Int16Array, other: number, count: number) {
  const i = first * BAND_STRIDE, j = other * BAND_STRIDE;
  for (let k = 0; k < count * BAND_STRIDE; k++) if (a[i + k] !== b[j + k]) return false;
  return true;
}

/** Even identical segments must stay separate if the band changes along them. */
export function bandDiffers(b: Int16Array, a: number, next: number) {
  if (!sameBands(b, a, b, next, 1)) return true;
  const o = a * BAND_STRIDE;
  for (let k = 0; k < BAND_STRIDE; k += 2) if (b[o + k] !== b[o + k + 1]) return true;
  return false;
}

/** Travel fraction, zoom-15 tangent (slot, width loss, Traffic recipe, metres), bend start and count.
 * A positive pitch adds a hinge above it, a negative one below its magnitude. A Traffic cut between
 * samples references their lists so it never needs a new approximation of the pitch function. */
export const KNOT = 7;
export const bendRun = (pitch: number, at: number) => Math.max(0, at < 0 ? -at - pitch : pitch - at);

export type Bend = { at: number; delta: number };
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
      for (const b of bends) tail.push(b.at, b.delta);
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
  let slot = b[x + 1], metres = b[x + 4];
  if (pitch !== undefined) knotBends(b, x, (start, count, weight) => {
    for (let i = start; i < start + count * 2; i += 2) {
      const at = b[i], delta = b[i + 1] * weight;
      if (!bendRun(pitch, at)) continue;
      slot += (at < 0 ? -delta : delta) * BAND_SHARE;
      metres -= at * delta;
    }
  });
  return { slot, metres, widthLoss: b[x + 2], recipe: b[x + 3] };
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
/** How far a ribbon pulls a line off its own track: all the way to the ribbon's middle (T-6147, reversing T-2141's
 * cap of half a slot pitch, which left a gap between two tracks' lines in one ribbon as wide as a band). A ribbon
 * holds only where its lines would not fit on their own tracks (lineBands.ts `fitGroups`), so a line is pulled off its
 * track only by lines drawn in its way. None with no band (`linePx` 0). `mPx` and `linePx` in any one unit;
 * `RIBBON_PULL_GLSL` for the shaders. */
export const ribbonPull = (mPx: number, linePx: number) => (linePx > 0 ? mPx : 0);
export const RIBBON_PULL_GLSL = `float ribbonPull(float mPx, float linePx) {
  return linePx > 0.0 ? mPx : 0.0;
}`;
/** T-2141: how far a line's point is drawn left of its piece's centre line, in the unit of `lineW` (a line's width
 * as drawn, times the bands' `bandOn`): on its own track `off` (`sampleTrack`), its slot `slot` line widths, and its
 * ribbon's middle `toMid` from the centre line pulled from that track (`ribbonPull`). A stroke's points lie on its
 * track already with its metres measured from there (`bandPoints`), a train's on the centre line with `share` of
 * `off` still to come off its metres (`sampleTrack`'s z); both come out here alike, as do picking and the one-way
 * chevrons. `off` and `toMid` in metres, `perM` units a metre at this zoom. */
export const bandShiftAt = (slot: number, toMid: number, off: number, share: number, lineW: number, bandOn: number, perM: number) =>
  off * perM + slot * lineW + ribbonPull((toMid - share * off) * perM * bandOn, lineW);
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
 * numbers a knot, linear between knots. Each entry has a knot at 0 and at 1.
 */
export type BandProfile = Float32Array;

/** Path entry `k`'s knots in profile `b`: the offset of its first and how many. */
export function bandKnots(b: BandProfile, k: number): [number, number] {
  const n = b[0], o = 2 + n;
  return [o + b[1 + k] * KNOT, b[2 + k] - b[1 + k]];
}

/** Line strokes as a train sample reads them: a line's own (`LineStrokes`, no `colour`) or the network's */
export interface StrokeRead { seg: Float32Array; edge: Uint32Array; colour?: Uint32Array; stretch?: Float32Array; band?: Int16Array; count: number }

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
export function sampleOnStroke(L: StrokeRead, w: StrokeWalk, f: number, xy: ArrayLike<number>, q: number, q0: number, q1: number, shift: Float32Array | null, out: Float32Array, o: number, a?: Anchor): void {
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
  out[o] = sign * v;
  out[o + 1] = sign * (band.metres + off);
}
