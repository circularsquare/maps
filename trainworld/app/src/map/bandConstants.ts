// Band layout constants, profile readers and the train samples' stroke reader shared between the clock worker
// (`lineBands.ts`, `networkLines.ts`) and the main thread (`trafficBands.ts`, renderer, picking). Kept free of
// worker-only imports so main-thread modules never pull `lineBands.ts` / `corridors.ts` into the UI bundle.

import { kAtY, type Anchor } from "./geo";

/** T-1821: the Line view's line width as a multiple of the width the Traffic view's scale is set
 * against (Anita, 2026-10-29: "raise normal line thickness by like 30% relative to traffic mode") */
export const LINE_VIEW_WIDTH = 1.3;
/** a band's width as a share of a line's (Anita, 2026-10-29) */
export const BAND_SHARE = 0.8;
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
/** px of casing left between two bands side by side, at every zoom (Anita, T-2126: "a little like ~1px gap") */
export const BAND_GAP_PX = 1;
/** where a line's slot changes at a node, its shift eases over this much of the edge, m */
export const BAND_RAMP_M = 30;
/** where the ribbon changes along a track (a track comes beside or leaves), the shift eases over this, m */
export const CORRIDOR_EASE_M = 80;
/** a ribbon that lasts less than this along a line is smoothed over, m: a neighbour track splaying
 * round a platform (up to about 200 m long) or touching at a junction */
export const CORRIDOR_MIN_M = 200;
/** a band's shift is stored as a share of this many line widths (`Strokes.band`, Int16 normalised) */
export const BAND_RANGE = 16;
/** and the metres from its track to its ribbon's middle as a share of this many (SPAN_M halved, with room) */
export const BAND_M_RANGE = 64;
/** numbers per segment of `Strokes.band`: the shift at its start and end, `1 - width share` at both,
 * the metres at both (T-2132) */
export const BAND_STRIDE = 6;
/** numbers per knot of a band profile: where along the path entry (0-1, its travel direction), the
 * shift there (line widths, left of travel), `1 - width share`, which recipe (-1 between two), and
 * the metres from the line's track to its ribbon's middle (left of travel), which the shaders draw at
 * the zoom in view so a ribbon is centred on its tracks at every zoom (T-2132) */
export const KNOT = 5;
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
 * SPAN_M across) */
export const HOLD_RUN_M = 2000;
export const HOLD_M = 50;
/** T-2141: a ribbon pulls a line off its own track by at most half a slot pitch on screen. Zoomed out a ribbon's
 * metres to its middle are a sliver of a line width and drawn as they are, so the ribbon is tight and centred on
 * its tracks; as the tracks part on screen (a held or wide ribbon's 25 m, Anita's Paris shots) the pull levels off
 * at this many line widths, the ribbon loosens into each track's lines on their own track, and nothing is left
 * to snap when the lanes take over. `mPx` and `linePx` in any one unit; `RIBBON_PULL_GLSL` for the shaders. */
export const RIBBON_PULL = BAND_SHARE / 2;
/** past this many `c` tanh is 1 in float32; clamped there because some GPUs' tanh is exp(2x) based and gives
 * Inf / Inf = NaN for the thousands of `c` a held ribbon's metres reach zoomed right in */
const PULL_SAT = 10;
export const ribbonPull = (mPx: number, linePx: number) => {
  if (!(linePx > 0)) return 0;
  const c = RIBBON_PULL * linePx;
  return c * Math.tanh(Math.max(-PULL_SAT, Math.min(PULL_SAT, mPx / c)));
};
export const RIBBON_PULL_GLSL = `float ribbonPull(float mPx, float linePx) {
  if (!(linePx > 0.0)) return 0.0;
  float c = ${RIBBON_PULL.toFixed(4)} * linePx;
  return c * tanh(clamp(mPx / c, -${PULL_SAT.toFixed(1)}, ${PULL_SAT.toFixed(1)}));
}`;
/** T-2141: how far a line's point is drawn left of its piece's centre line, in the unit of `lineW` (a line's width
 * as drawn, times the bands' `bandOn`): on its own track `off` (`sampleTrack`), its slot `slot` line widths, and its
 * ribbon's middle `toMid` from the centre line pulled from that track (`ribbonPull`). A stroke's points lie on its
 * track already with its metres measured from there (`bandPoints`), a train's on the centre line with `share` of
 * `off` still to come off its metres (`sampleTrack`'s z); both come out here alike, as do picking and the one-way
 * chevrons. `off` and `toMid` in metres, `perM` units a metre at this zoom. */
export const bandShiftAt = (slot: number, toMid: number, off: number, share: number, lineW: number, bandOn: number, perM: number) =>
  off * perM + slot * lineW + ribbonPull((toMid - share * off) * perM * bandOn, lineW);
/** numbers per box a line looked for tracks in to hold a ribbon (`LineMemo.holds`): x0, y0, x1, y1, and the path entries
 * of the held stretch's first and last samples */
export const HOLD_STRIDE = 6;
/** "align" (T-2140): ribbon changes of one ribbon whose places (on each line's track) are within this
 * many metres are one change; a line's curve is moved only to a point of its track within ALIGN_NEAR_M */
export const ALIGN_M = 100;
/** T-4153: past this many changes in a group, they are found by a grid of their places */
export const ALIGN_GRID = 32;
export const ALIGN_NEAR_M = 80;
/** a change's curve can read how many lines each entry within this many metres has (`smoothKnots`' snap) */
export const SNAP_M = SMOOTH_MAX_M / 2;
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
 * A line's bands along its path: `[n, start of each path entry's knots (n + 1), knots...]`, KNOT
 * numbers a knot, linear between knots. Each entry has a knot at 0 and at 1.
 */
export type BandProfile = Float32Array;

/** Path entry `k`'s knots in profile `b`: the offset of its first and how many. */
export function bandKnots(b: BandProfile, k: number): [number, number] {
  const n = b[0], o = 2 + n;
  return [o + b[1 + k] * KNOT, b[2 + k] - b[1 + k]];
}

/** Path entry `k`'s band at `f` (0-1 along it, in its travel direction): [shift, 1 - width share,
 * metres to the ribbon's middle]. */
export function profileAt(b: BandProfile, k: number, f: number): [number, number, number] {
  const [o, c] = bandKnots(b, k);
  if (c <= 0) return [0, 0, 0];
  if (f <= b[o]) return [b[o + 1], b[o + 2], b[o + 4]];
  for (let i = 1; i < c; i++) {
    const x = o + i * KNOT;
    if (f <= b[x]) {
      const p = x - KNOT, d = b[x] - b[p], t = d > 0 ? (f - b[p]) / d : 1;
      return [b[p + 1] + (b[x + 1] - b[p + 1]) * t, b[p + 2] + (b[x + 2] - b[p + 2]) * t, b[p + 4] + (b[x + 4] - b[p + 4]) * t];
    }
  }
  const x = o + (c - 1) * KNOT;
  return [b[x + 1], b[x + 2], b[x + 4]];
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
  const B = L.band!, b = s * BAND_STRIDE;
  const v = shift ? shift[s * 2] + (shift[s * 2 + 1] - shift[s * 2]) * u : (B[b] + (B[b + 1] - B[b]) * u) * (BAND_RANGE / 32767);
  out[o] = sign * v;
  out[o + 1] = sign * ((B[b + 4] + (B[b + 5] - B[b + 4]) * u) * (BAND_M_RANGE / 32767) + off);
}
