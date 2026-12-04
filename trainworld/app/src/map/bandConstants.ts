// Band layout constants and profile readers shared between the clock worker (`lineBands.ts`) and
// the main thread (`trafficBands.ts`, renderer, picking). Kept free of worker-only imports so
// main-thread modules never pull `lineBands.ts` / `corridors.ts` into the UI bundle.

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
/** numbers per recipe in `LineBands.corridor`: ribbon, slot, sign (+1 a to b); the ribbon's middle
 * from the line's track is the strokes' metres (`Strokes.band`), the same in both views */
export const RECIPE = 3;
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

/** `profileAt`'s shift and metres written to `out[o]` and `out[o + 1]` (turned round with `flip`), the same numbers
 * made without arrays (T-4153: a line's train samples read it once each) */
export function profileInto(b: BandProfile, k: number, f: number, out: Float32Array, o: number, flip: boolean): void {
  const n = b[0], k0 = 2 + n + b[1 + k] * KNOT, c = b[2 + k] - b[1 + k], s = flip ? -1 : 1;
  if (c <= 0) {
    out[o] = 0;
    out[o + 1] = 0;
    return;
  }
  if (f <= b[k0]) {
    out[o] = s * b[k0 + 1];
    out[o + 1] = s * b[k0 + 4];
    return;
  }
  for (let i = 1; i < c; i++) {
    const x = k0 + i * KNOT;
    if (f <= b[x]) {
      const p = x - KNOT, d = b[x] - b[p], t = d > 0 ? (f - b[p]) / d : 1;
      out[o] = s * (b[p + 1] + (b[x + 1] - b[p + 1]) * t);
      out[o + 1] = s * (b[p + 4] + (b[x + 4] - b[p + 4]) * t);
      return;
    }
  }
  const x = k0 + (c - 1) * KNOT;
  out[o] = s * b[x + 1];
  out[o + 1] = s * b[x + 4];
}
