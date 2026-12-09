// Stroke builder, track/preview stroke emitters, and track offset/spread/slot geometry shared
// between the main thread (tools, previews, ghosts) and the clock worker (`networkEdges.ts`,
// `networkLines.ts`). Kept free of worker-only imports (`lineBands`, `corridors`, `terminalBays`,
// `facilityPlace`, `buildingNet`) so main-thread callers never pull worker code into the UI bundle.

import type { PreviewAnswer } from "../workers/clockClient";
import type { ClockEdge } from "../workers/protocol";
import { BAND_M_RANGE, BAND_RANGE, BAND_STRIDE } from "./bandConstants";
import { kAtY } from "./geo";
import { levelCode } from "./levelCode";
import { M_CROSSING, M_JUNCTION, rampMarks } from "./markData";
import {
  F_BAD,
  F_BLUEPRINT,
  F_BUSWAY,
  F_EASE,
  F_HSR,
  F_OFF,
  F_PLACEMENT,
  F_TRAM,
  MIN_SEG_M,
  TRACK,
  type DrawnEdge,
  type LineStrokes,
  type NetworkBuffers,
  type Strokes,
  type TrackStrokes,
} from "./networkTypes";
import { oneWayTrackChevrons } from "./oneWayMarks";
import { platformSpans, runsAgainst, type PlatformSpan } from "./stationGeometry";
import { fractionAlong } from "./stationSnap";
import { F_MEMBER } from "./strokeSlots";

/** Stroke segments into typed arrays that grow by doubling (number[] pushes cost ~25 ms for a
 * 2,000 km network, T-063). */
export class StrokeBuilder {
  private cap = 0;
  count = 0;
  seg = new Float32Array(0);
  colour = new Uint32Array(0);
  edge = new Uint32Array(0);
  level = new Float32Array(0);
  flags = new Float32Array(0);
  dist = new Float32Array(0);
  /** `Strokes.stretch`, only when built with `withStretch` */
  stretch = new Float32Array(0);
  lane = new Uint8Array(0);
  /** `Strokes.band`, only when built with `withStretch` (line strokes) */
  band = new Int16Array(0);
  /** T-4153: whether the last `add` ended on a point near the last one kept, so its last segment took its distance
   * along from `dist` (as float32) */
  popped = false;
  /** `minSeg`: points closer than this (plane m) to the last one kept are dropped (`MIN_SEG_M`). T-4187: `track`, a kept
   * piece of track, whose colour, edge and flags are one value each, and `oneColour`, a kept line's piece, whose colour is:
   * kept by the piece, not per segment (`TrackStrokes`, `LineStrokes`) */
  constructor(private withStretch = false, private minSeg = 0, private track = false, private oneColour = track) {}
  /** room for `n` segments in all */
  reserve(n: number) {
    this.grow(n);
  }
  private grow(need: number) {
    if (need <= this.cap) return;
    // a fresh builder takes what it is asked for: most hold one edge, and a 1,024 floor made every
    // edge's eight arrays ~50 kB (seconds of allocation on a 2,000-edge load, T-1156)
    const cap = this.cap ? Math.max(need, this.cap * 2) : need;
    const g = <T extends Float32Array | Uint32Array | Uint8Array | Int16Array>(a: T, k: number): T => {
      const b = new (a.constructor as any)(cap * k) as T;
      b.set(a);
      return b;
    };
    this.seg = g(this.seg, 4);
    if (!this.oneColour) this.colour = g(this.colour, 1);
    if (!this.track) this.edge = g(this.edge, 1);
    this.level = g(this.level, 1);
    if (!this.track) this.flags = g(this.flags, 1);
    this.dist = g(this.dist, 1);
    this.lane = g(this.lane, 2);
    if (this.withStretch) this.stretch = g(this.stretch, 1);
    if (this.withStretch) this.band = g(this.band, BAND_STRIDE);
    this.cap = cap;
  }
  /** pts: x, y, z triples; `stretch` as `Strokes.stretch`, for every segment added; `lane`: per point of
   * `pts`, 0 single track to 255 double (`Strokes.lane`), or one value for all; `band`: per point, its
   * shift (line widths), `1 - width share` and metres (`Strokes.band`); `from`, if given, gets each
   * added segment's first segment of `pts` (a to b order), which differ once `minSeg` drops points */
  add(pts: ArrayLike<number>, colour: number, edge: number, flags: number, reverse = false, dist0 = 0, stretch?: number, lane: number | ArrayLike<number> = 255, band?: ArrayLike<number>, ease?: Uint8Array, from?: number[]): number {
    const n = pts.length / 3;
    let d = dist0;
    this.popped = false;
    this.grow(this.count + Math.max(0, n - 1));
    if (stretch !== undefined && this.withStretch) this.stretch.fill(stretch, this.count, this.count + Math.max(0, n - 1));
    const first = this.count, ms = this.minSeg;
    // i: the point the next segment starts from; s: where the last one added started
    let i = reverse ? n - 1 : 0, s = i;
    for (let k = 1; k < n; k++) {
      const j = reverse ? n - 1 - k : k;
      const near = ms > 0 && Math.hypot(pts[j * 3] - pts[i * 3], pts[j * 3 + 1] - pts[i * 3 + 1]) < ms;
      if (near && k < n - 1) continue;
      // the last point near the one kept before it: the segment before ends on it instead
      if (near && this.count > first) {
        this.count--;
        from?.pop();
        d = this.dist[this.count];
        i = s;
        this.popped = true;
      }
      const x0 = pts[i * 3], y0 = pts[i * 3 + 1], x1 = pts[j * 3], y1 = pts[j * 3 + 1];
      const c = this.count++, lo = Math.min(i, j), hi = Math.max(i, j);
      from?.push(lo);
      let eased = false;
      for (let q = lo; ease && q < hi && !eased; q++) eased = ease[q] === 1;
      this.seg[c * 4] = x0;
      this.seg[c * 4 + 1] = y0;
      this.seg[c * 4 + 2] = x1;
      this.seg[c * 4 + 3] = y1;
      if (!this.oneColour) this.colour[c] = colour;
      if (!this.track) {
        this.edge[c] = edge;
        this.flags[c] = eased ? flags | F_EASE : flags;
      }
      this.level[c] = levelCode(pts[i * 3 + 2], pts[j * 3 + 2]);
      this.dist[c] = d;
      this.lane[c * 2] = typeof lane === "number" ? lane : lane[i];
      this.lane[c * 2 + 1] = typeof lane === "number" ? lane : lane[j];
      if (band && this.withStretch) {
        const S = 32767 / BAND_RANGE, o = c * BAND_STRIDE;
        this.band[o] = Math.round(band[i * 3] * S);
        this.band[o + 1] = Math.round(band[j * 3] * S);
        this.band[o + 2] = Math.round(band[i * 3 + 1] * 32767);
        this.band[o + 3] = Math.round(band[j * 3 + 1] * 32767);
        this.band[o + 4] = Math.round(Math.max(-1, Math.min(1, band[i * 3 + 2] / BAND_M_RANGE)) * 32767);
        this.band[o + 5] = Math.round(Math.max(-1, Math.min(1, band[j * 3 + 2] / BAND_M_RANGE)) * 32767);
      }
      d += Math.hypot(x1 - x0, y1 - y0);
      s = i;
      i = j;
    }
    return d;
  }
  /** T-4153: segments `a0` to `a1` of `src`, which one `add` made (`popped` as it left it), added again from
   * `dist0` on, on `stretch`, their distances along worked out as `add` works them out */
  copy(src: LineStrokes, a0: number, a1: number, dist0: number, popped: boolean, stretch: number): number {
    const c0 = this.count, m = a1 - a0;
    this.grow(c0 + m);
    this.seg.set(src.seg.subarray(a0 * 4, a1 * 4), c0 * 4);
    if (!this.oneColour) this.colour.set(src.colour!.subarray(a0, a1), c0);
    this.edge.set(src.edge.subarray(a0, a1), c0);
    this.level.set(src.level.subarray(a0, a1), c0);
    this.flags.set(src.flags.subarray(a0, a1), c0);
    this.lane.set(src.lane!.subarray(a0 * 2, a1 * 2), c0 * 2);
    if (this.withStretch) {
      this.stretch.fill(stretch, c0, c0 + m);
      this.band.set(src.band!.subarray(a0 * BAND_STRIDE, a1 * BAND_STRIDE), c0 * BAND_STRIDE);
    }
    const seg = this.seg;
    let d = dist0;
    for (let c = c0; c < c0 + m; c++) {
      if (popped && c === c0 + m - 1) d = Math.fround(d);
      this.dist[c] = d;
      d += Math.hypot(seg[c * 4 + 2] - seg[c * 4], seg[c * 4 + 3] - seg[c * 4 + 1]);
    }
    this.count = c0 + m;
    return d;
  }
  build(): Strokes {
    const n = this.count;
    return {
      seg: this.seg.slice(0, n * 4),
      colour: this.colour.slice(0, n),
      edge: this.edge.slice(0, n),
      level: this.level.slice(0, n),
      flags: this.flags.slice(0, n),
      dist: this.dist.slice(0, n),
      lane: this.lane.slice(0, n * 2),
      ...(this.withStretch ? { stretch: this.stretch.slice(0, n), band: this.band.slice(0, n * BAND_STRIDE) } : {}),
      count: n,
    };
  }
  /** T-4187: the strokes as the network's cache keeps them (a line's, `keepLine`, or a piece of track's, `keepTrack`):
   * every array a view of one buffer, since most pieces are a few segments and an array of its own costs more than
   * its numbers */
  keepLine(): LineStrokes {
    return this.pack() as LineStrokes;
  }
  /** (with room for a speed limit per segment beside them, `EdgeEntry.speed`) */
  keepTrack(): { strokes: TrackStrokes; speed: Float32Array } {
    const strokes = this.pack(), n = this.count;
    return { strokes, speed: new Float32Array(strokes.seg.buffer, 24 * n, n) };
  }
  private pack(): TrackStrokes | LineStrokes {
    const n = this.count, line = this.withStretch, track = this.track, colours = !this.oneColour;
    // (4-byte numbers first, then the bands' 2-byte, then the lanes' bytes, each view on its own size's boundary)
    const buf = new ArrayBuffer(4 * n * (track ? 7 : (line ? 9 : 8) + (colours ? 1 : 0)) + (line ? 2 * BAND_STRIDE * n : 0) + 2 * n);
    let at = 0;
    const take = <T extends Float32Array | Uint32Array | Int16Array | Uint8Array>(src: T, len: number): T => {
      const v = new (src.constructor as new (b: ArrayBuffer, o: number, l: number) => T)(buf, at, len);
      v.set(src.subarray(0, len) as never);
      at += len * src.BYTES_PER_ELEMENT;
      return v;
    };
    const seg = take(this.seg, n * 4);
    if (track) {
      const level = take(this.level, n), dist = take(this.dist, n);
      // (the room for its speeds, `keepTrack`)
      at += 4 * n;
      return { seg, level, dist, lane: take(this.lane, n * 2), count: n };
    }
    const colour = colours ? { colour: take(this.colour, n) } : {}, edge = take(this.edge, n), level = take(this.level, n), flags = take(this.flags, n), dist = take(this.dist, n);
    const stretch = line ? take(this.stretch, n) : undefined, band = line ? take(this.band, n * BAND_STRIDE) : undefined;
    return { seg, ...colour, edge, level, flags, dist, lane: take(this.lane, n * 2), ...(line ? { stretch, band } : {}), count: n };
  }
}

/** T-4187: a copy of kept strokes, every array a view of one new buffer as `StrokeBuilder` keeps them */
export function repacked<S extends TrackStrokes>(s: S): S {
  const out: Record<string, unknown> = { ...s };
  type View = Float32Array | Uint32Array | Int16Array | Uint8Array;
  const views = Object.entries(s).filter((e) => ArrayBuffer.isView(e[1])) as [string, View][];
  // (the widest numbers first, each view on its own size's boundary)
  views.sort((a, b) => b[1].BYTES_PER_ELEMENT - a[1].BYTES_PER_ELEMENT);
  const buf = new ArrayBuffer(views.reduce((n, [, v]) => n + v.byteLength, 0));
  let at = 0;
  for (const [k, v] of views) {
    const w = new (v.constructor as new (b: ArrayBuffer, o: number, l: number) => View)(buf, at, v.length);
    w.set(v as never);
    out[k] = w;
    at += v.byteLength;
  }
  return out as S;
}

/** Preview strokes from a route preview polyline, with geometry speed per segment. `placement`
 * marks live-placement track; `member` marks tracks drawn one-by-one as members of a 3+ or
 * wide/spread double piece (`F_MEMBER`, T-5171). */
export function strokesFromPreview(pts: Float32Array, bad: boolean, speed?: Float32Array, placement = false, simMarks?: ArrayLike<number>, lane: number | ArrayLike<number> = 255, hsr = false, tram = false, member = false): Strokes {
  const b = new StrokeBuilder();
  const flags = F_BLUEPRINT | (bad ? F_BAD : 0) | (placement ? F_PLACEMENT : 0) | (member ? F_MEMBER : 0) | (hsr ? F_HSR : 0) | (tram ? F_TRAM : 0);
  const parts: Float32Array[] = [];
  // the points `from` to `to` with their lanes: each point takes its own segment's, the last its segment before
  const part = (from: number, to: number) => {
    const p = pts.subarray(from * 3, (to + 1) * 3);
    parts.push(p);
    if (typeof lane === "number" || !lane.length) return b.add(p, TRACK, 0xffffffff, flags, false, 0, undefined, typeof lane === "number" ? lane : 255);
    const l = Uint8Array.from({ length: to - from + 1 }, (_, i) => lane[Math.min(from + i, to - 1, lane.length - 1)]);
    return b.add(p, TRACK, 0xffffffff, flags, false, 0, undefined, l);
  };
  // a negative speed is a step with no track (between parallel tracks, parted pieces, quad pairs, or flyover legs): not drawn
  let from = 0;
  if (speed) {
    for (let k = 0; k < speed.length; k++) {
      if (speed[k] >= 0) continue;
      part(from, k);
      from = k + 1;
    }
    if (from > 0) speed = speed.filter((v) => v >= 0);
  }
  part(from, pts.length / 3 - 1);
  const strokes = b.build();
  // T-5171, T-5247: compute ramp marks per contiguous part (never across `-1.0` breaks); parallel `member` tracks share one profile so mark their centre
  strokes.marks = previewMarks(member ? centerOfParts(parts) ?? pts : parts, simMarks);
  if (speed) {
    if (speed.length !== strokes.count) throw new Error("Preview speed/segment length mismatch");
    strokes.speed = speed;
  }
  return strokes;
}

/** T-4776, T-4865: a route preview of one piece of 3 or more tracks (or a wide double) (`PreviewAnswer.tracks`): each track at its offset
 * (`offsetsOf`), drawn as a built piece of that many is (F_MEMBER, T-4704); `speed` per segment of `pts` */
export function strokesFromPreviewTracks(pts: Float32Array, tracks: number, bad: boolean, speed?: Float32Array, simMarks?: ArrayLike<number>, hsr = false, tram = false, spacing?: number, placement = true): Strokes {
  const b = new StrokeBuilder();
  const flags = F_BLUEPRINT | (placement ? F_PLACEMENT : 0) | F_MEMBER | (bad ? F_BAD : 0) | (hsr ? F_HSR : 0) | (tram ? F_TRAM : 0);
  const sp: number[] = [];
  for (const t of parallelTracks(pts, offsetsOf({ tracks, spacing }))) {
    const from: number[] = [];
    b.add(t, TRACK, 0xffffffff, flags, false, 0, undefined, 0, undefined, undefined, from);
    if (speed) for (const k of from) sp.push(speed[k] ?? 0);
  }
  const strokes = b.build();
  strokes.marks = previewMarks(pts, simMarks);
  if (speed) strokes.speed = Float32Array.from(sp);
  return strokes;
}

/** One stroke set from a preview of several alignments (`parts`), red when it cannot be built; `hsr`: drawn as high-speed track (T-1949) */
export function previewStrokes(a: PreviewAnswer, hsr = false): Strokes | null {
  const parts = a.parts ?? new Uint32Array([0, a.pts.length / 3]);
  const all: Strokes[] = [];
  for (let k = 0; k + 1 < parts.length; k++) {
    const pts = a.pts.subarray(parts[k] * 3, parts[k + 1] * 3);
    // the track model's crossings and junctions belong to the whole preview: given to the first part
    const lane = a.partLanes?.[k] ?? 255;
    if (pts.length >= 6) {
      all.push(
        lane > 0 && lane < 255
          ? strokesFromPreviewTracks(pts, lane, !a.ok, undefined, all.length ? undefined : a.marks, hsr, false, undefined, false)
          : strokesFromPreview(pts, !a.ok, undefined, false, all.length ? undefined : a.marks, lane, hsr),
      );
    }
  }
  if (!all.length) return null;
  if (all.length === 1) return all[0];
  const marks = all.flatMap((s) => (s.marks ? Array.from(s.marks) : []));
  const n = all.reduce((s, x) => s + x.count, 0);
  const out: Strokes = {
    seg: new Float32Array(n * 4), colour: new Uint32Array(n), edge: new Uint32Array(n), level: new Float32Array(n),
    flags: new Float32Array(n), dist: new Float32Array(n), count: n, marks: marks.length ? new Float32Array(marks) : undefined,
    lane: new Uint8Array(n * 2),
  };
  let o = 0;
  for (const s of all) {
    out.seg.set(s.seg.subarray(0, s.count * 4), o * 4);
    out.colour.set(s.colour.subarray(0, s.count), o);
    out.edge.set(s.edge.subarray(0, s.count), o);
    out.level.set(s.level.subarray(0, s.count), o);
    out.flags.set(s.flags.subarray(0, s.count), o);
    out.dist.set(s.dist.subarray(0, s.count), o);
    out.lane!.set(s.lane!.subarray(0, s.count * 2), o * 2);
    o += s.count;
  }
  return out;
}

/** Parts as a placement preview, red when it cannot be built. */
export function strokesFromParts(parts: Float32Array[], bad: boolean, placement = true, lane = 255, singles = 0): Strokes {
  const b = new StrokeBuilder();
  // (the first `singles` parts are one track each, drawn single width)
  parts.forEach((pts, i) => b.add(pts, TRACK, 0xffffffff, F_BLUEPRINT | (placement ? F_PLACEMENT : 0) | (bad ? F_BAD : 0), false, 0, undefined, i < singles ? 0 : lane));
  return b.build();
}

/** T-5146: rendered track polylines with their per-piece (or per-vertex) lane widths as a preview stroke set. */
export function strokesFromDrawn(parts: readonly { pts: Float32Array; lane: number | Uint8Array }[], bad: boolean, placement = false): Strokes {
  const b = new StrokeBuilder();
  const flags = F_BLUEPRINT | (placement ? F_PLACEMENT : 0) | (bad ? F_BAD : 0);
  for (const p of parts) b.add(p.pts, TRACK, 0xffffffff, flags, false, 0, undefined, p.lane);
  return b.build();
}

/** T-4148: edges the track model added, as the strokes the network will lay for them (blueprint, their kind's look, double
 * track's lanes), for drawing them ahead of it; `pts` are local units, x, y, z each */
export function strokesFromPieces(pieces: readonly { edge: number; pts: Float32Array; tracks: number; kind: number }[]): Strokes {
  const b = new StrokeBuilder(false, MIN_SEG_M);
  for (const p of pieces) {
    const flags = F_BLUEPRINT | (p.kind === 1 ? F_HSR : 0) | (p.kind >= 2 ? F_TRAM : 0) | (p.kind === 4 ? F_BUSWAY : 0);
    addPiece(b, p.pts, p.edge, flags, p);
  }
  return b.build();
}

/** T-4214 stage E: pieces of the map the tools pick on drawn in place of the drawn edges they replace (map/clickMap.ts
 * `openUnder`), with the look network.ts lays an edge with (built or blueprint, switched off, high speed, tram, busway, its
 * tracks); `pts` are local units, x, y, z each. Its junction tapers and single-track splits wait for the network. */
export function strokesFromRows(pieces: readonly { pts: Float32Array; row: { id: number; built: boolean; off?: boolean; hsr?: boolean; kind?: number; tracks: number; offsets?: number[]; spread?: number[] } }[]): Strokes {
  const b = new StrokeBuilder(false, MIN_SEG_M);
  for (const { pts, row: e } of pieces) {
    const flags = (e.built ? 0 : F_BLUEPRINT | (e.off ? F_OFF : 0)) | (e.hsr ? F_HSR : 0) | (e.kind ? F_TRAM : 0) | (e.kind === 4 ? F_BUSWAY : 0);
    addPiece(b, pts, e.id, flags, e);
  }
  return b.build();
}

/** Several edges' local polylines (x, y, z triples) as one stroke set, for the drag-selected
 * blueprint's highlight band (T-333). */
export function strokesFromEdges(lines: Float32Array[], singles = 0): Strokes {
  const b = new StrokeBuilder();
  // T-3956: the first `singles` lines are one track each, drawn single width
  lines.forEach((pts, i) => b.add(pts, TRACK, 0xffffffff, F_PLACEMENT, false, 0, undefined, i < singles ? 0 : 255));
  return b.build();
}

/** A preview's marks (T-629): the ramps and portals of its track, then the crossings and flat
 * junctions the track model found (`sim`: x, y, then 1 for a junction or a crossing's packed level,
 * which carries its tram tracks, T-3535), all in the blueprint tier. */
export function previewMarks(pts: ArrayLike<number> | readonly ArrayLike<number>[], sim?: ArrayLike<number>): Float32Array | undefined {
  const m: number[] = [];
  if (Array.isArray(pts)) {
    for (const p of pts) rampMarks(p, 1, m);
  } else rampMarks(pts as ArrayLike<number>, 1, m);
  if (sim) for (let k = 0; k + 2 < sim.length; k += 3) m.push(sim[k], sim[k + 1], sim[k + 2] === 1 ? M_JUNCTION : M_CROSSING, 0, 1, sim[k + 2] === 1 ? 0 : sim[k + 2]);
  return m.length ? new Float32Array(m) : undefined;
}

/** Shared rail-drawing constants owned by `sim/src/track/params.rs` (`TrackApi.draw_params`, T-5171): half the track
 * pitch, and how far a single-lead link runs along its double (`leadStrokes`). */
export let HALF_GAP_M = 2;
export let TAPER_M = 40;

/** T-5171: sync the app's rail-drawing constants from WASM (`TrackApi.draw_params()`: pitch, ease, taper, ...). */
export function setDrawParams(p: ArrayLike<number>) {
  if (p.length < 3) return;
  HALF_GAP_M = p[0] / 2;
  TAPER_M = p[2];
}

/** An edge's points as drawn, with their `Strokes.lane` values; `src`, when points were added: per
 * segment, the edge's own segment it lies on. `more`: a piece of more than two tracks' further tracks, each its own
 * single-track points (T-3955). */
export interface LanePoints { lpts: Float32Array; lane: number | Uint8Array; src: number[] | null; more?: { pts: Float32Array; src: number[] }[] }

/** A piece's tracks (T-3955, `ClockEdge.offsets`): per track its offset and where it is drawn at the piece's a and
 * b ends, m left looking from a to b; without rows, today's: single on the centre line, double 2 m either side (more
 * tracks as far apart about it). */
export const offsetsOf = (e: { offsets?: number[]; tracks: number; spacing?: number }): number[] =>
  e.offsets?.length ? e.offsets
    : e.tracks >= 2 ? Array.from({ length: e.tracks * 3 }, (_, k) => (Math.floor(k / 3) - (e.tracks - 1) / 2) * (e.spacing ?? 2 * HALF_GAP_M))
    : [0, 0, 0];

export const NO_TRACKS: number[] = [];

/** T-4828: a piece's tracks pushed apart at its stations (`ClockEdge.spread`), 6 numbers per push (`SPREAD_N`): the
 * track's index in `offsets`' order, from and to (shares of the piece from a: the platforms, where it is moved all the
 * way; T-4940: beyond the piece's ends where an S runs on into it past a joint), how far it moves (m, left looking a to
 * b) and the length of the S before `from` and of the S after `to` (shares of the piece). */
export const SPREAD_N = 6;

/** T-4828: how far track `t`'s station platforms push it aside at `at` (a share of its piece from a), m left looking a to
 * b: the pushes whose platforms hold `at` (a station's box sits on its platforms; the S beyond them is the sim's to draw) */
function platformPush(spread: readonly number[], t: number, at: number): number {
  let o = 0;
  for (let k = 0; k + SPREAD_N - 1 < spread.length; k += SPREAD_N) if (spread[k] === t && at >= spread[k + 1] - 1e-9 && at <= spread[k + 2] + 1e-9) o += spread[k + 3];
  return o;
}

/** T-5121: whether a single-track piece eases as one full-length smooth S (crossover or parting S): both ends sit on
 * opposite sides of its base offset `offs[0]`. */
export const isFullS = (offs: readonly number[]) => offs.length === 3 && (offs[1] - offs[0]) * (offs[2] - offs[0]) < -1e-6;

/** A polyline's length, m (x, y, z triples in local units). */
export function drawnLenM(pts: ArrayLike<number>): number {
  let at = 0;
  for (let k = 3; k + 2 < pts.length; k += 3) at += Math.hypot(pts[k] - pts[k - 3], pts[k + 1] - pts[k - 2]);
  return at / kAtY(pts[1]);
}

/** `pts` (x, y, z triples, local units, y south) moved `off(i)` m to the left looking along it at each point, along the
 * mean of its two segments' normals there, scaled by `kAtY` as the sim lays a track off its centre line. */
export function shifted(pts: Float32Array, off: (i: number) => number): Float32Array {
  const n = pts.length / 3;
  if (n < 2) return pts;
  const out = new Float32Array(pts.length);
  for (let i = 0; i < n; i++) {
    let dx: number, dy: number;
    if (i === 0) {
      dx = pts[3] - pts[0]; dy = pts[4] - pts[1];
    } else if (i === n - 1) {
      dx = pts[i * 3] - pts[(i - 1) * 3]; dy = pts[i * 3 + 1] - pts[(i - 1) * 3 + 1];
    } else {
      const dx0 = pts[i * 3] - pts[(i - 1) * 3], dy0 = pts[i * 3 + 1] - pts[(i - 1) * 3 + 1], d0 = Math.hypot(dx0, dy0) || 1;
      const dx1 = pts[(i + 1) * 3] - pts[i * 3], dy1 = pts[(i + 1) * 3 + 1] - pts[i * 3 + 1], d1 = Math.hypot(dx1, dy1) || 1;
      dx = dx0 / d0 + dx1 / d1; dy = dy0 / d0 + dy1 / d1;
      if (Math.hypot(dx, dy) < 1e-9) { dx = dx0; dy = dy0; }
    }
    const d = Math.hypot(dx, dy) || 1, o = off(i) * kAtY(pts[i * 3 + 1]);
    out[i * 3] = pts[i * 3] + (dy / d) * o;
    out[i * 3 + 1] = pts[i * 3 + 1] - (dx / d) * o;
    out[i * 3 + 2] = pts[i * 3 + 2];
  }
  return out;
}

/** T-5473: each track of `offs` (`offsetsOf`) at its own offset along centre line `pts`, where the sim's rails
 * (`rail_polylines`) are not to hand: a preview, a piece drawn ahead of the network. */
export const parallelTracks = (pts: Float32Array, offs: readonly number[]): Float32Array[] =>
  Array.from({ length: offs.length / 3 }, (_, t) => (offs[t * 3] ? shifted(pts, () => offs[t * 3]) : pts));

/** T-4847: the tracks of `offs` (`offsetsOf`, the sim's id order) by slot, from the left looking a to b (internal to
 * `slotOffsets` until T-5857 deletes both). */
const slotOrder = (offs: readonly number[]) => Array.from({ length: offs.length / 3 }, (_, t) => t).sort((p, q) => offs[q * 3] - offs[p * 3]);

/** T-4847: each track's offset from piece `e`'s centre line, m left looking a to b, by slot from the left; T-4828: `at`
 * (a share of the piece from a) where its stations push them aside (`ClockEdge.spread`), else their own. */
export function slotOffsets(e: { offsets?: number[]; tracks: number; spread?: number[]; lengthM?: number }, at?: number): number[] {
  const offs = offsetsOf(e), sp = at !== undefined && e.spread?.length ? e.spread : null;
  return slotOrder(offs).map((t) => offs[t * 3] + (sp ? platformPush(sp, t, at!) : 0));
}

/** Whether the track in `slot` of piece `e` connects to nothing at its end b (`atB`) or a (`ClockEdge.loose`, which is
 * in `offsets`' order), using the sim's slot order from `shownNet` (matching `world.peek()`). */
export const looseAt = (e: { id: number; tracks: number; loose?: number[] }, slot: number, atB: boolean) => {
  if (!e.loose) return false;
  const d = shownNet?.edgeDraw?.get(e.id);
  if (!d) {
    if (import.meta.env.DEV && e.tracks > 1) console.error(`T-5837: looseAt missing DrawnEdge for piece ${e.id}`); // i18n-ignore: dev only
    return !!((e.loose[slot] ?? 0) & (atB ? 2 : 1));
  }
  const idx = d.order[slot];
  if (idx === undefined) {
    if (import.meta.env.DEV) console.error(`T-5837: looseAt missing slot ${slot} in order for piece ${e.id}`); // i18n-ignore: dev only
    return false;
  }
  return !!((e.loose[idx] ?? 0) & (atB ? 2 : 1));
};

/** T-5247: centre polyline of parallel `member` preview parts (midpoint of all tracks when equal length). */
function centerOfParts(parts: readonly Float32Array[]): Float32Array | undefined {
  if (!parts.length) return undefined;
  if (parts.length === 1) return parts[0];
  const n = parts[0].length;
  if (n < 6 || parts.some((p) => p.length !== n)) return parts[0];
  const out = new Float32Array(n);
  const inv = 1 / parts.length;
  for (let k = 0; k < n; k += 3) {
    let x = 0, y = 0;
    for (const p of parts) {
      x += p[k];
      y += p[k + 1];
    }
    out[k] = x * inv;
    out[k + 1] = y * inv;
    out[k + 2] = parts[0][k + 2];
  }
  return out;
}

/** T-5247: centre offset (m, left looking from a to b) of a piece's tracks in its body, or 0 if unshifted. */
export function centerOffsetM(e: Pick<ClockEdge, "offsets" | "tracks"> | undefined): number {
  const o = e?.offsets;
  if (!o?.length) return 0;
  let lo = Infinity, hi = -Infinity;
  for (let k = 0; k < o.length; k += 3) {
    if (o[k] < lo) lo = o[k];
    if (o[k] > hi) hi = o[k];
  }
  return Number.isFinite(lo) ? (lo + hi) * 0.5 : 0;
}

/** Whether piece `e` (with < 3 tracks) has non-standard track offsets (shifted single track, or double track not
 * symmetric at ±2 m). Shared by `anchorSpans` and `stationTool.ts` `pickSpans`. */
export function isWideNarrowEdge(e: Pick<ClockEdge, "offsets" | "tracks">): boolean {
  if (!e.offsets?.length || e.tracks >= 3) return false;
  return e.tracks === 1
    ? Math.abs(e.offsets[0]) > 0.01
    : Math.abs(e.offsets[0] + e.offsets[3]) > 0.01 || Math.abs(Math.abs(e.offsets[0] - e.offsets[3]) - 4) > 0.01;
}

/** T-4857, T-5063: where an anchor's box(es) lie across its piece `e` (`platformSpans`), one per contiguous run of
 * `slots` (`ClockNode.slots`); empty for plain 1-track and unspread, unshifted 2-track anchors (which use the standard
 * station box / one-track bar) unless `force` is set (e.g. blueprint additions beside a built station, or `plannedSlots`).
 * T-4828: `at`, the anchor's share of the way along the piece from a, where its tracks are pushed apart (`anchorAt`). */
export function anchorSpans(
  e: Pick<ClockEdge, "offsets" | "tracks" | "spread" | "lengthM"> | undefined,
  slots: readonly number[] | undefined,
  at?: number,
  force = false,
): PlatformSpan[] {
  if (!e || !slots?.length) return [];
  const curOffs = slotOffsets(e, at);
  if (!force && e.tracks < 3) {
    const spread = !!e.spread?.length && at !== undefined && slotOffsets(e).some((o, i) => Math.abs(o - curOffs[i]) > 0.01);
    if (!spread && !isWideNarrowEdge(e)) return [];
  }
  return platformSpans(curOffs, slots);
}

/** T-5429: `anchorSpans` of a station's `slots` across piece `e` (drawn along `pts`, a to b), the piece they count on
 * (`ClockNode.anchor`, else `slotsOn`), the station at local (x, y). `end`, for a station at a track end `node` of `e`:
 * the way its box is laid out along from there (`platformShape`'s first); where that runs against `e` its spans mirror. */
export function stationSpans(
  e: Pick<ClockEdge, "a" | "offsets" | "tracks" | "spread" | "lengthM"> | undefined,
  pts: ArrayLike<number> | undefined,
  slots: readonly number[] | undefined,
  x: number,
  y: number,
  force: boolean,
  end?: { node: number; first: ArrayLike<number> },
): PlatformSpan[] {
  const spans = anchorSpans(e, slots, anchorAt(e, pts, x, y), force);
  return end && e && pts && spans.length && runsAgainst(end.first, pts, e.a === end.node) ? spans.map((s) => ({ ...s, off: -s.off })) : spans;
}

/** T-4828: an anchor at local point (x, y)'s share of the way along its piece `e` from a (`anchorSpan`), where the piece
 * is pushed apart at stations; undefined where it is not (the share would change nothing). */
export const anchorAt = (e: Pick<ClockEdge, "spread"> | undefined, pts: ArrayLike<number> | undefined, x: number, y: number): number | undefined =>
  e?.spread?.length && pts && pts.length >= 6 ? fractionAlong(pts, x, y) : undefined;

/** T-4828: whether piece `e` is drawn track by track where a single track or the tracks of a double would be one stroke:
 * 3 tracks or more, or its tracks pushed apart at a station (`ClockEdge.spread`). A tool outlining its tracks
 * (`slotLines`) draws each then. */
export const drawnEach = (e: Pick<ClockEdge, "tracks" | "spread">): boolean => e.tracks > 2 || !!e.spread?.length;

/** T-5473: the network the page draws, and (T-5837) a reader for `clickMap`'s patched view when edits are ahead of it */
let shownNet: Pick<NetworkBuffers, "edgePts" | "edgeDraw"> | undefined;
let patchedNetOf: (() => Pick<NetworkBuffers, "edgePts" | "edgeDraw"> | null | undefined) | undefined;
export function putShownNet(n: Pick<NetworkBuffers, "edgePts" | "edgeDraw">) { shownNet = n; }
export function setPatchedNetReader(fn: (() => Pick<NetworkBuffers, "edgePts" | "edgeDraw"> | null | undefined) | undefined) { patchedNetOf = fn; }

/** T-5836, T-5837: piece `e`'s sim rails along `pts` (`NetworkBuffers.edgeDraw`), undefined for plain singles/busways
 * or another network */
const drawnAs = (pts: Float32Array, e: Pick<ClockEdge, "id">): DrawnEdge | undefined => {
  const p = patchedNetOf?.();
  if (p?.edgePts.get(e.id) === pts) return p.edgeDraw?.get(e.id);
  return shownNet?.edgePts.get(e.id) === pts ? shownNet.edgeDraw?.get(e.id) : undefined;
};

const midCache = new WeakMap<DrawnEdge, Float32Array>();
/** T-5837: cached midpoint polyline of a one-stroke double's two sim rails (read through `drawnLines`). */
export function midOf(d: DrawnEdge): Float32Array {
  let m = midCache.get(d);
  if (!m) {
    const [p, q] = d.rails;
    if (p && q && p.length === q.length) {
      m = new Float32Array(p.length);
      for (let k = 0; k < p.length; k++) m[k] = (p[k] + q[k]) * 0.5;
    } else {
      m = p;
    }
    midCache.set(d, m);
  }
  return m;
}

/** Whether a piece is drawn as a single double-track stroke whose two lanes part on screen (`laneOffPx`). */
export const oneStroke = (d: DrawnEdge | undefined): boolean => !!d && d.rails.length === 2 && d.lane !== 0;

/** The polylines a piece is drawn with: its one-stroke midpoint when `oneStroke`, else its sim rails. */
export const drawnLines = (d: DrawnEdge | undefined): Float32Array[] => (!d ? [] : oneStroke(d) ? [midOf(d)] : d.rails);

/** T-3956, T-4847, T-5837: each track of piece `e` as the sim drew it along `pts` (x, y, z triples), in slot order
 * from the left; `[pts]` for a plain single track or busway. */
export function slotLines(pts: Float32Array, e: Pick<ClockEdge, "id">): Float32Array[] {
  return drawnAs(pts, e)?.rails ?? [pts];
}

/** The point on polyline `pts` (x, y, z triples) nearest (x, y), how far off it is, in local units, and where in `pts`
 * the segment it is on starts. */
export function nearestPoint(pts: Float32Array, x: number, y: number): [number, number, number, number] {
  let best = Infinity, bx = pts[0], by = pts[1], at = 0;
  for (let k = 0; k + 5 < pts.length; k += 3) {
    const x0 = pts[k], y0 = pts[k + 1], dx = pts[k + 3] - x0, dy = pts[k + 4] - y0, l2 = dx * dx + dy * dy;
    const t = l2 ? Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / l2)) : 0;
    const px = x0 + t * dx, py = y0 + t * dy, d = (px - x) ** 2 + (py - y) ** 2;
    if (d < best) [best, bx, by, at] = [d, px, py, k];
  }
  return [bx, by, Math.sqrt(best), at];
}

/** T-5836: one track of a piece as drawn by the pointer (`railHit`): the point on it (local units), its slot from the
 * left looking a to b, how far the pointer is off it (CSS px), and `same`: no one track can be told there, the next
 * drawn under 1 px from it (a double drawn as one stroke) */
export interface RailHit { x: number; y: number; slot: number; px: number; same: boolean }

/** T-5836: the track of piece `e` (centre line `pts`) drawn nearest local point (x, y), `perPx` local units to a CSS px.
 * Tracks are the sim's rails as drawn (`slotLines`); a double drawn as one stroke has its two `lane/255 × laneOffPx`
 * CSS px either side of the stroke on screen, where the shader puts them (`rnd.laneOffPx`). */
export function railHit(pts: Float32Array, e: Pick<ClockEdge, "id" | "offsets" | "tracks" | "spread">, x: number, y: number, perPx: number, laneOffPx: number): RailHit | null {
  if (pts.length < 6 || !(perPx > 0 && Number.isFinite(perPx))) return null;
  const d = drawnAs(pts, e);
  if (e.tracks === 2 && oneStroke(d)) {
    const p = drawnLines(d)[0], laneOf = d!.lane;
    const [cx, cy, , k] = nearestPoint(p, x, y);
    const dx = p[k + 3] - p[k], dy = p[k + 4] - p[k + 1], l = Math.hypot(dx, dy) || 1;
    const f = Math.min(1, Math.hypot(cx - p[k], cy - p[k + 1]) / l), i = k / 3;
    const lane = typeof laneOf === "number" ? laneOf : laneOf[i] + (laneOf[Math.min(i + 1, laneOf.length - 1)] - laneOf[i]) * f;
    // (slot 0 the left track, as `shifted` lays it: local y runs south)
    const off = (lane / 255) * laneOffPx * perPx, ox = (dy / l) * off, oy = (-dx / l) * off;
    const d0 = Math.hypot(x - cx - ox, y - cy - oy), d1 = Math.hypot(x - cx + ox, y - cy + oy), slot = d0 <= d1 ? 0 : 1;
    const s = slot === 0 ? 1 : -1;
    return { x: cx + s * ox, y: cy + s * oy, slot, px: Math.min(d0, d1) / perPx, same: 2 * off < perPx };
  }
  const lines = d ? drawnLines(d) : [pts];
  let bx = 0, by = 0, bd = Infinity, slot = -1, next = -1, nextD = Infinity;
  for (let t = 0; t < lines.length; t++) {
    const [qx, qy, qd] = nearestPoint(lines[t], x, y);
    if (qd < bd) [next, nextD, bx, by, bd, slot] = [slot, bd, qx, qy, qd, t];
    else if (qd < nextD) [next, nextD] = [t, qd];
  }
  if (slot < 0) return null;
  // (a piece whose drawn tracks are not its count, as one drawn ahead of the network may be, tells none apart)
  const same = lines.length !== e.tracks || (next >= 0 && nearestPoint(lines[next], bx, by)[2] < perPx);
  return { x: bx, y: by, slot, px: bd / perPx, same };
}

/** T-3137 / T-5171: a route ghost's chevrons (`s`) where every piece it lays would run one way, the same way
 * (`PreviewAnswer.ways`: 1 along the drawing, 2 against); else none. */
export function ghostChevrons(s: Strokes, ways: ArrayLike<number> | undefined): Float32Array | undefined {
  if (!ways?.length || !ways[0]) return undefined;
  for (let k = 1; k < ways.length; k++) if (ways[k] !== ways[0]) return undefined;
  const out: number[] = [];
  oneWayTrackChevrons(s, ways[0] as 1 | 2, [], out);
  return out.length ? new Float32Array(out) : undefined;
}

/** Whether a 2-track piece needs track-by-track drawing (`apart`) because its base spacing or either tapered end
 * sits wider than a standard 4 m double stroke (`2 * HALF_GAP_M`) can draw with `Strokes.lane` (T-4865, T-5343). */
export function isWideDouble(tracks: number, offs: readonly number[]): boolean {
  if (tracks !== 2 || offs.length !== 6) return false;
  const pitch = 2 * HALF_GAP_M;
  return (
    Math.abs(Math.abs(offs[0] - offs[3]) - pitch) > 1e-3
    || Math.abs(offs[1] - offs[4]) > pitch + 1e-3
    || Math.abs(offs[2] - offs[5]) > pitch + 1e-3
  );
}

/** T-4776 / T-5171: a piece drawn ahead of the network (`strokesFromPieces`, `strokesFromRows`) into `b`, before the
 * sim's rails for it reach the page: a single or a double as one stroke at its tracks' middle, more (or a double wider
 * than one stroke or pushed apart at a station) each track at its own offset (`parallelTracks`). */
function addPiece(b: StrokeBuilder, pts: Float32Array, edge: number, flags: number, e: { offsets?: number[]; tracks: number; kind?: number; spread?: number[] }) {
  const offs = e.kind === 4 ? [0, 0, 0] : offsetsOf(e);
  if (e.tracks > 2 || (e.tracks === 2 && (!!e.spread?.length || isWideDouble(e.tracks, offs)))) {
    for (const t of parallelTracks(pts, offs)) b.add(t, TRACK, edge, flags | F_MEMBER, false, 0, undefined, 0);
    return;
  }
  const mid = offs.length === 6 ? (offs[0] + offs[3]) / 2 : offs[0];
  b.add(mid ? shifted(pts, () => mid) : pts, TRACK, edge, flags, false, 0, undefined, e.tracks === 2 && e.kind !== 4 ? 255 : 0);
}

/** T-3332: which side of a platform's axis (ax, ay), local units with y down, a one-track station's track
 * is on, from its trains' heading (rad, counter-clockwise from east) and the running side: 1 the + side
 * ((-ay, ax)), where trains along the axis keep right, -1 the other. */
export function oneSideAlong(heading: number, left: boolean, ax: number, ay: number): number {
  const along = Math.cos(heading) * ax - Math.sin(heading) * ay >= 0;
  return along !== left ? 1 : -1;
}
