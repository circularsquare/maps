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
  type LineStrokes,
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
  const tp = trackPoints(pts, offsetsOf({ tracks, spacing }), undefined, true);
  const sp: number[] = [];
  for (const t of [{ pts: tp.lpts, src: tp.src }, ...(tp.more ?? [])]) {
    const from: number[] = [];
    b.add(t.pts, TRACK, 0xffffffff, flags, false, 0, undefined, 0, undefined, undefined, from);
    if (speed) for (const k of from) sp.push(speed[t.src ? t.src[k] : k] ?? 0);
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

/** T-5146: one track of a single-stroke double-track polyline (`side`: +1 left / slot 0, -1 right / slot 1), offset by
 * `±(lane/255) * HALF_GAP_M` perpendicular to the centreline, matching the track shader's two lanes. */
export function offsetLaneLine(pts: Float32Array, lane: number | Uint8Array, side: 1 | -1): Float32Array {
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
    const d = Math.hypot(dx, dy) || 1;
    const l = typeof lane === "number" ? lane : lane[i];
    const o = side * (l / 255) * HALF_GAP_M * kAtY(pts[i * 3 + 1]);
    // left of (dx, dy) in local coords (y south) is (+dy / d, -dx / d)
    out[i * 3] = pts[i * 3] + (dy / d) * o;
    out[i * 3 + 1] = pts[i * 3 + 1] - (dx / d) * o;
    out[i * 3 + 2] = pts[i * 3 + 2];
  }
  return out;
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

/** Shared rail-drawing constants owned by `sim/src/track/params.rs` (`TrackApi.draw_params`, T-5171). */
export let HALF_GAP_M = 2;
export let EASE_M = 80;
export let TAPER_M = 40;
export let OFFSET_STEP_M = 5;
export let LEG_REACH_M = 300;

/** T-5171: sync the app's rail-drawing constants from WASM (`TrackApi.draw_params()`). */
export function setDrawParams(p: ArrayLike<number>) {
  if (p.length < 5) return;
  HALF_GAP_M = p[0] / 2;
  EASE_M = p[1];
  TAPER_M = p[2];
  OFFSET_STEP_M = p[3];
  LEG_REACH_M = p[4];
}

/** T-5171: the active rail-drawing constants `[TRACK_PITCH_M, EASE_M, TAPER_M, OFFSET_STEP_M, LEG_REACH_M]`. */
export const drawParams = () => [2 * HALF_GAP_M, EASE_M, TAPER_M, OFFSET_STEP_M, LEG_REACH_M];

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

/** Whether a track's drawn offset changes along its piece (`offsetsOf`'s triples). */
export const offsetsMove = (o: readonly number[]) => {
  for (let k = 0; k + 2 < o.length; k += 3) if (o[k + 1] !== o[k] || o[k + 2] !== o[k]) return true;
  return false;
};

/** `offsets` with the tracks of `ends` (0 a, 1 b) at their own offsets there: a station where single track splits
 * (T-3212) draws its own way into the double, so the double keeps its tracks apart there. */
export const ownAt = (o: readonly number[], ends: readonly number[]) => o.map((v, k) => (k % 3 === 1 && ends.includes(0)) || (k % 3 === 2 && ends.includes(1)) ? o[k - (k % 3)] : v);

/** T-3120: per end (a, b), the tracks leaving that node beside a single track's shifted end, on the side it moves
 * away from: each its points from the node out (x, y pairs, local units, as far as LEG_REACH_M and a half) and whether
 * it is double track. */
/** T-5418b: `run`, where the piece is part of a longer run (`ClockEdge.run`), measures the hold along it as `drawn.rs::Held`:
 * the piece's start along the run, the run's length, and each run end's shift (m, the piece's frame). */
export type Held = [{ pts: number[]; tracks: number }[], { pts: number[]; tracks: number }[]] & { run?: { start: number; len: number; shift: [number, number] } };

/** The distance from (x, y) to the polyline `xy` (x, y pairs). */
export function distTo(xy: readonly number[], x: number, y: number): number {
  let best = Infinity;
  for (let k = 0; k + 3 < xy.length; k += 2) {
    const ax = xy[k], ay = xy[k + 1], bx = xy[k + 2], by = xy[k + 3];
    const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0;
    best = Math.min(best, Math.hypot(ax + dx * t - x, ay + dy * t - y));
  }
  return best;
}

export const NO_TRACKS: number[] = [];

const smoothUnit = (x: number) => { const t = Math.max(0, Math.min(1, x)); return t * t * (3 - 2 * t); };

/** T-4828: a piece's tracks pushed apart at its stations (`ClockEdge.spread`), 6 numbers per push (`SPREAD_N`): the
 * track's index in `offsets`' order, from and to (shares of the piece from a: the platforms, where it is moved all the
 * way; T-4940: beyond the piece's ends where an S runs on into it past a joint), how far it moves (m, left looking a to
 * b) and the length of the S before `from` and of the S after `to` (shares of the piece). */
export const SPREAD_N = 6;

/** T-4828: how far track `t` is pushed aside (m, left looking a to b) `s` m from a along a piece `len` m long by its
 * stations' platforms (`spread`, `ClockEdge.spread`): all the way along the platforms, and along each S beyond them
 * over two equal curves, as the sim lays it (`geom::s_radius`). */
export function spreadAt(spread: readonly number[], t: number, s: number, len: number): number {
  let o = 0;
  for (let k = 0; k + SPREAD_N - 1 < spread.length; k += SPREAD_N) {
    if (spread[k] !== t) continue;
    const a = spread[k + 1] * len, b = spread[k + 2] * len, d = spread[k + 3], l0 = spread[k + 4] * len, l1 = spread[k + 5] * len;
    if (s >= a && (s < b || (s <= b && (l1 > 0 || b >= len - 1e-6)))) { o += d; continue; }
    const l = s < a ? l0 : l1;
    if (l <= 0) continue;
    // m into the S, from where it leaves the track's own line
    const x = s < a ? s - (a - l) : b + l - s;
    if (x <= 0) continue;
    if (x >= l) { o += d; continue; }
    const m = Math.abs(d), r = (l * l + m * m) / (4 * m), half = (u: number) => r - Math.sqrt(Math.max(0, r * r - u * u));
    o += Math.sign(d) * (x <= l / 2 ? half(x) : m - half(l - x));
  }
  return o;
}

/** T-4828: where each push of `spread` changes along a piece `len` m long (`spreadAt`), m from a: four places a push,
 * where its first S starts, its platforms start and end, and where its second S ends; empty for none */
export function spreadZones(spread: readonly number[], len: number): number[] {
  const out: number[] = [];
  for (let k = 0; k + SPREAD_N - 1 < spread.length; k += SPREAD_N) {
    const a = spread[k + 1] * len, b = spread[k + 2] * len;
    out.push(a - spread[k + 4] * len, a, b, b + spread[k + 5] * len);
  }
  return out;
}

/** T-4828: the furthest piece `e`'s stations push any of its tracks aside, m; 0 for none */
export const spreadMost = (e: { spread?: readonly number[] }): number => {
  let m = 0;
  for (let k = 0; e.spread && k + SPREAD_N - 1 < e.spread.length; k += SPREAD_N) m = Math.max(m, Math.abs(e.spread[k + 3]));
  return m;
};

/** T-4828: the pushes of `spread` on track `t`, as the pushes of a piece of that one track */
export const spreadOne = (spread: readonly number[], t: number): number[] => {
  const out: number[] = [];
  for (let k = 0; k + SPREAD_N - 1 < spread.length; k += SPREAD_N) if (spread[k] === t) out.push(0, spread[k + 1], spread[k + 2], spread[k + 3], spread[k + 4], spread[k + 5]);
  return out;
};

/** T-5401, T-5418b: stored lateral record stride in `ClockEdge.eases`: `[track_idx, d0, pos0, len0, d1, pos1, len1, w0,
 * w1, shape]` (`lateral.rs`: counted where `w0 <= s < w1`, shape 0 smooth, 1 linear). */
export const EASE_N = 10;
/** T-5418b: an open window bound as the sim sends it, m (`lateral.rs::OPEN_M`). */
const OPEN_M = 1e9;

/** Track t's offset as drawn (m, left looking from a to b), `s` m from a along a piece `len` m long drawn with
 * `offs` (`offsetsOf`): eased from where it meets the node at each end, single track over EASE_M (or full length for a
 * crossover / parting S whose ends lie on opposite sides of its base offset, T-5121), the tracks of a piece of more
 * over TAPER_M (`trackPoints`); T-4828: pushed aside at stations by `spread` (`spreadAt`); T-5401: split-invariant
 * stored eases (`eases`). Every reader of where a track is drawn along its piece comes here. */
export function offsetAlong(offs: readonly number[], t: number, s: number, len: number, spread: readonly number[] = NO_TRACKS, eases: readonly number[] = NO_TRACKS): number {
  return easedAlong(offs, t, s, len, eases) + (spread.length ? spreadAt(spread, t, s, len) : 0);
}

/** T-5121: whether a single-track piece eases as one full-length smooth S (crossover or parting S): both ends sit on
 * opposite sides of its base offset `offs[0]`. */
export const isFullS = (offs: readonly number[]) => offs.length === 3 && (offs[1] - offs[0]) * (offs[2] - offs[0]) < -1e-6;

/** T-5401: evaluate stored or default end-ease ramps (`single`: smoothstep, else straight), matching `lateral.rs::ease_value`. */
function easeValue(single: boolean, d0: number, pos0: number, len0: number, d1: number, pos1: number, len1: number, s: number): number {
  let o = 0;
  if (Math.abs(d0) > 1e-9 && len0 > 0) {
    const u = (s - pos0) / len0;
    o += d0 * (single ? 1 - smoothUnit(u) : Math.max(0, Math.min(1, 1 - u)));
  }
  if (Math.abs(d1) > 1e-9 && len1 > 0) {
    const u = (pos1 - s) / len1;
    o += d1 * (single ? 1 - smoothUnit(u) : Math.max(0, Math.min(1, 1 - u)));
  }
  return o;
}

/** T-5399: unified end-ease / taper ramp lengths matching `drawn.rs::taper_lens`. */
function taperLens(single: boolean, da: number, db: number, len: number): [number, number] {
  const hasA = Math.abs(da) > 1e-6, hasB = Math.abs(db) > 1e-6;
  if ((!hasA && !hasB) || len <= 0) return [0, 0];
  if (single) {
    const r = da * db < -1e-6 ? len : Math.min(EASE_M, len);
    return [hasA ? r : 0, hasB ? r : 0];
  }
  if (hasA && hasB) {
    const r = len < 2 * TAPER_M ? len : TAPER_M;
    return [r, r];
  }
  const r = Math.min(TAPER_M, len);
  return [hasA ? r : 0, hasB ? r : 0];
}

/** T-5418b: track t's stored profile `s` m from a: the sum of its records whose window holds `s` (each window
 * `w0 <= s < w1` in 0.1 mm, as `lateral.rs::ease_sum` counts it), each in its own shape. */
export function easeSum(eases: readonly number[], t: number, s: number): number {
  let o = 0;
  const q = Math.round(s * 1e4);
  for (let k = 0; k + EASE_N - 1 < eases.length; k += EASE_N) {
    if (eases[k] !== t || q < Math.round(eases[k + 7] * 1e4) || q >= Math.round(eases[k + 8] * 1e4)) continue;
    o += easeValue(eases[k + 9] === 0, eases[k + 1], eases[k + 2], eases[k + 3], eases[k + 4], eases[k + 5], eases[k + 6], s);
  }
  return o;
}

/** `offsetAlong` without the stations' push: the base offset, the stored profile (`easeSum`), and the ramp that meets the
 * drawn ends on top of it (`drawn.rs::track_ease_off`) */
export function easedAlong(offs: readonly number[], t: number, s: number, len: number, eases: readonly number[] = NO_TRACKS): number {
  const own = offs[t * 3], single = offs.length === 3;
  const a0 = eases.length ? easeSum(eases, t, 0) : 0, a1 = eases.length ? easeSum(eases, t, len) : 0;
  const ea = offs[t * 3 + 1] - own - a0, eb = offs[t * 3 + 2] - own - a1;
  const base = own + (eases.length ? easeSum(eases, t, s) : 0);
  const [rl0, rl1] = taperLens(single, ea, eb, len);
  if (Math.abs(ea) <= 1e-4 && Math.abs(eb) <= 1e-4) return base;
  return base + easeValue(single, ea, 0, rl0, eb, len, rl1, s);
}

/** A polyline's length as `trackPoints` measures it, m (x, y, z triples in local units). */
export function drawnLenM(pts: ArrayLike<number>): number {
  let at = 0;
  for (let k = 3; k + 2 < pts.length; k += 3) at += Math.hypot(pts[k] - pts[k - 3], pts[k + 1] - pts[k - 2]);
  return at / kAtY(pts[1]);
}

/** T-4034: track `t` of a piece drawn track by track (`LanePoints.more`) as a line's ribbon is drawn along it, or null
 * where the piece is drawn as one stroke. */
export function trackLane(dr: LanePoints, t: number | undefined): LanePoints | null {
  if (!dr.more?.length || t === undefined || t < 0 || t > dr.more.length) return null;
  return { lpts: t === 0 ? dr.lpts : dr.more[t - 1].pts, lane: 0, src: null };
}

/**
 * T-3955 (T-3444 stage 3d): an edge's points as drawn from its tracks (`offsetsOf`): each track at its own offset,
 * eased at each end to where the sim says it meets the node (`TrackApi::track_rows`): single track over EASE_M
 * (smoothly; on a piece shorter than that, from one end's to the other's over its length), the tracks of a piece of
 * more over TAPER_M (evenly, half the piece at most each end). One track is drawn shifted off the centre line, two as
 * one stroke at their middle with their gap as its `Strokes.lane`, more each on its own (`LanePoints.more`). Points
 * are added every OFFSET_STEP_M where any offset changes. T-4828: pushed aside at stations by `spread` (`spreadAt`), a
 * double then drawn track by track, as its gap there is wider than a stroke's lanes reach.
 */
export function trackPoints(pts: Float32Array, offs: readonly number[], held?: Held, apart = false, spread: readonly number[] = NO_TRACKS, eases: readonly number[] = NO_TRACKS): LanePoints {
  const n = pts.length / 3, tracks = offs.length / 3;
  apart ||= spread.length > 0;
  // on the centre line, or double track 2 m either side all along: the points as given (T-4038: unless its tracks are
  // drawn `apart`, a double running ways of its own, whose lines and trains each keep to their own track)
  const plain = !held && !apart && !eases.length && !offsetsMove(offs) && (tracks === 1 ? offs[0] === 0 : tracks === 2 && Math.abs(offs[0] + offs[3]) < 1e-6 && Math.abs(Math.abs(offs[0] - offs[3]) - 2 * HALF_GAP_M) < 1e-6);
  if (n < 2 || plain) return { lpts: pts, lane: tracks === 2 ? 255 : 0, src: null };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const kk = kAtY(pts[1]), len = at[n - 1] / kk;
  const smooth = smoothUnit;
  const Ls = isFullS(offs) ? len : Math.min(EASE_M, len);
  let Lt = 0;
  for (let t = 0; t < tracks; t++) {
    const [r0, r1] = taperLens(tracks === 1, offs[t * 3 + 1] - offs[t * 3], offs[t * 3 + 2] - offs[t * 3], len);
    Lt = Math.max(Lt, r0, r1);
  }
  Lt ||= 1;
  /** track t's offset s m from a */
  const offAt = (t: number, s: number) => offsetAlong(offs, t, s, len, spread, eases);
  /** T-3120: how far a single track's end shifted off its line is held off it at (x, y), `s` m from a: as far from
   * each track beside it on its other side as double track's two tracks are drawn apart (`Held`), fading out by
   * LEG_REACH_M, and over the far half of a piece shorter than that */
  const holdAt = (s: number, x: number, y: number) => {
    let o = 0;
    const run = held?.run, rs = (run?.start ?? 0) + s, rl = run?.len ?? len;
    for (const end of [0, 1] as const) {
      const near = held?.[end];
      const d = end === 0 ? rs : rl - rs, e = run ? run.shift[end] : offs[1 + end] - offs[0];
      if (!near?.length || Math.abs(e) <= 1e-9 || d > LEG_REACH_M) continue;
      let m = 0;
      for (const q of near) { const g = distTo(q.pts, x, y) / kk; m = Math.max(m, q.tracks >= 2 ? (q.tracks - 1) * HALF_GAP_M - g : HALF_GAP_M - g / 2); }
      const t = Math.max(0, Math.min(1, (LEG_REACH_M - d) / (0.2 * LEG_REACH_M)));
      const far = rl > 0 && rl < LEG_REACH_M ? smooth((d / rl - 0.5) / 0.5) : 0;
      o += Math.sign(e) * Math.min(Math.abs(e), Math.max(0, m) * smooth(t) * (1 - far));
    }
    return o;
  };
  // where the offsets change, m from a (T-4828: and each S of a station's push, `zones` with the platforms' ends after
  // them, which get a point of their own so the track runs straight along the platforms)
  const moves = offsetsMove(offs) || eases.length > 0;
  const reach = tracks === 1 ? Ls : Lt;
  // (a hold reaches LEG_REACH_M from its run's ends, which a split half may hold without moving itself)
  const hs = held?.run?.start ?? 0, hl = held?.run?.len ?? len;
  const holds = (s: number) => !!held && (hs + s < LEG_REACH_M || hl - hs - s < LEG_REACH_M);
  const spZones = spread.length ? spreadZones(spread, len) : NO_TRACKS;
  const easeSpans: number[] = [];
  const zones: number[] = spZones.length ? [...spZones] : [];
  // each ramp where its record counts (`wasm/draw.rs`), and each window bound inside the piece a point of its own
  for (let k = 0; k + EASE_N - 1 < eases.length; k += EASE_N) {
    const w0 = Math.max(0, eases[k + 7]), w1 = Math.min(len, eases[k + 8]);
    for (const w of [eases[k + 7], eases[k + 8]]) if (Math.abs(w) < OPEN_M) zones.push(w);
    for (const [a, b, on] of [[eases[k + 2], eases[k + 2] + eases[k + 3], Math.abs(eases[k + 1]) > 1e-9 && eases[k + 3] > 0], [eases[k + 5] - eases[k + 6], eases[k + 5], Math.abs(eases[k + 4]) > 1e-9 && eases[k + 6] > 0]] as const) {
      const lo = Math.max(a, w0), hi = Math.min(b, w1);
      if (on && lo < hi) { easeSpans.push(lo, hi); zones.push(lo, hi); }
    }
  }
  const inS = (s: number) => {
    for (let z = 0; z + 3 < spZones.length; z += 4) if ((s > spZones[z] && s < spZones[z + 1]) || (s > spZones[z + 2] && s < spZones[z + 3])) return true;
    for (let z = 0; z + 1 < easeSpans.length; z += 2) if (s > easeSpans[z] && s < easeSpans[z + 1]) return true;
    return false;
  };
  const varies = (s: number) => (moves && (s < reach || s > len - reach)) || holds(s) || (zones.length > 0 && inS(s));
  /** whether an S starts or ends strictly between s0 and s1 m from a */
  const zoneIn = (s0: number, s1: number) => zones.some((z) => z > s0 + 1e-6 && z < s1 - 1e-6);
  /** one stroke's points: `place(s, x, y)` its shift left of a to b (m) at s m from a, the centre line's point (x, y),
   * and its lane value at s m */
  const stroke = (place: (s: number, x: number, y: number) => number, laneOf: ((s: number) => number) | null, cutsOnly = false) => {
    const out: number[] = [], lane: number[] = [], src: number[] = [];
    const put = (k: number, f: number) => {
      const s = (at[k] + (at[k + 1] - at[k]) * f) / kk;
      const dx = pts[k * 3 + 3] - pts[k * 3], dy = pts[k * 3 + 4] - pts[k * 3 + 1], d = Math.hypot(dx, dy) || 1;
      // left on the ground is the local frame's right (local y runs south); scale by kAtY(y) matching sim's track_pos_at (T-5171)
      const x = pts[k * 3] + dx * f, y = pts[k * 3 + 1] + dy * f, o = place(s, x, y) * kAtY(y);
      out.push(x + (dy / d) * o, y - (dx / d) * o, pts[k * 3 + 2] + (pts[k * 3 + 5] - pts[k * 3 + 2]) * f);
      if (laneOf) lane.push(laneOf(s));
      src.push(k);
    };
    for (let k = 0; k < n - 1; k++) {
      put(k, 0);
      const seg = (at[k + 1] - at[k]) / kk;
      // (two tracks closing about their middle: a point where the narrowing starts, as before T-3955, so the stroke
      // keeps its width zoomed out up to the node)
      if (cutsOnly) {
        for (const c of [Lt, len - Lt]) if (c > at[k] / kk + 1e-6 && c < at[k + 1] / kk - 1e-6) put(k, (c - at[k] / kk) / seg);
      } else if (seg > OFFSET_STEP_M && (varies(at[k] / kk) || varies(at[k + 1] / kk) || zoneIn(at[k] / kk, at[k + 1] / kk))) {
        const s0 = at[k] / kk, ds: number[] = [];
        for (let d = OFFSET_STEP_M; d < seg - 1e-6; d += OFFSET_STEP_M) if (varies(s0 + d)) ds.push(d);
        for (const z of zones) if (z > s0 + 1e-6 && z < s0 + seg - 1e-6) ds.push(z - s0);
        if (zones.length) {
          ds.sort((x, y) => x - y);
          let w = 0;
          for (let j = 0; j < ds.length; j++) if (w === 0 || ds[j] - ds[w - 1] > 1e-6) ds[w++] = ds[j];
          ds.length = w;
        }
        for (const d of ds) put(k, d / seg);
      }
    }
    put(n - 2, 1);
    src.pop();
    return { pts: new Float32Array(out), lane: laneOf ? Uint8Array.from(lane) : 0, src };
  };
  if (tracks === 1) {
    // the ease or the hold, whichever is further off the line, plus any station spread (`drawn.rs::track_off_with_held`)
    const s = stroke(
      held
        ? (d, x, y) => {
            const a = easedAlong(offs, 0, d, len, eases) - offs[0], h = holdAt(d, x, y);
            return offs[0] + (Math.abs(h) > Math.abs(a) ? h : a) + (spread.length ? spreadAt(spread, 0, d, len) : 0);
          }
        : (d) => offAt(0, d),
      null,
    );
    return { lpts: s.pts, lane: 0, src: s.src };
  }
  if (tracks === 2 && !apart) {
    const still = [1, 2].every((k) => offs[k] + offs[3 + k] === offs[0] + offs[3]);
    const s = stroke((x) => (offAt(0, x) + offAt(1, x)) / 2, (x) => Math.round(255 * Math.max(0, Math.min(1, Math.abs(offAt(0, x) - offAt(1, x)) / (2 * HALF_GAP_M)))), still);
    return { lpts: s.pts, lane: s.lane, src: s.src };
  }
  // the first track carries the piece's lines, each other its own stroke
  const first = stroke((x) => offAt(0, x), null);
  const more = Array.from({ length: tracks - 1 }, (_, t) => stroke((x) => offAt(t + 1, x), null)).map((s) => ({ pts: s.pts, src: s.src }));
  return { lpts: first.pts, lane: 0, src: first.src, more };
}

/** T-4847: the tracks of `offs` (`offsetsOf`, the sim's id order) by slot, from the left looking a to b (TWT7's order,
 * as `OneTrack.slot` and `TrackEdge.ways` count them): the left one has the largest offset. */
export const slotOrder = (offs: readonly number[]) => Array.from({ length: offs.length / 3 }, (_, t) => t).sort((p, q) => offs[q * 3] - offs[p * 3]);

/** T-4847: each track's offset from piece `e`'s centre line, m left looking a to b, by slot from the left; T-4828: `at`
 * (a share of the piece from a) where its stations push them aside (`ClockEdge.spread`), else their own. */
export function slotOffsets(e: { offsets?: number[]; tracks: number; spread?: number[]; lengthM?: number }, at?: number): number[] {
  const offs = offsetsOf(e), sp = at !== undefined && e.spread?.length ? e.spread : null, len = e.lengthM || 1;
  return slotOrder(offs).map((t) => offs[t * 3] + (sp ? spreadAt(sp, t, at! * len, len) : 0));
}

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

/** T-5247: drawn centre polyline of a piece's `trackPoints` (`tp.lpts` when single or paired stroke; midpoint of
 * outermost slots when drawn track-by-track). */
export function centerLineOf(tp: LanePoints, offs: readonly number[]): Float32Array {
  if (!tp.more?.length) return tp.lpts;
  const order = slotOrder(offs);
  const a = order[0] === 0 ? tp.lpts : tp.more[order[0] - 1].pts;
  const b = order[order.length - 1] === 0 ? tp.lpts : tp.more[order[order.length - 1] - 1].pts;
  if (a === b || a.length !== b.length) return a;
  const out = new Float32Array(a.length);
  for (let k = 0; k < a.length; k += 3) {
    out[k] = (a[k] + b[k]) * 0.5;
    out[k + 1] = (a[k + 1] + b[k + 1]) * 0.5;
    out[k + 2] = a[k + 2];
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
  return end && e && pts && spans.length && runsAgainst(end.first, pts, e.a === end.node) ? spans.map((s) => ({ off: -s.off, half: s.half })) : spans;
}

/** T-4828: an anchor at local point (x, y)'s share of the way along its piece `e` from a (`anchorSpan`), where the piece
 * is pushed apart at stations; undefined where it is not (the share would change nothing). */
export const anchorAt = (e: Pick<ClockEdge, "spread"> | undefined, pts: ArrayLike<number> | undefined, x: number, y: number): number | undefined =>
  e?.spread?.length && pts && pts.length >= 6 ? fractionAlong(pts, x, y) : undefined;

/** T-4828: whether piece `e` is drawn track by track where a single track or the tracks of a double would be one stroke:
 * 3 tracks or more, or its tracks pushed apart at a station (`ClockEdge.spread`). A tool outlining its tracks
 * (`slotLines`) draws each then. */
export const drawnEach = (e: Pick<ClockEdge, "tracks" | "spread">): boolean => e.tracks > 2 || !!e.spread?.length;

const slotLinesCache = new WeakMap<Float32Array, { e: unknown; lines: Float32Array[] }>();

/** T-3956, T-4847: each track of piece `e` alone as it is drawn along its centre line `pts` (x, y, z triples), by slot
 * from the left: one track picked is outlined, and found under the pointer, on its own track whatever the count
 * (T-4828: pushed aside at stations as drawn). */
export function slotLines(pts: Float32Array, e: Pick<ClockEdge, "offsets" | "tracks" | "spread" | "eases">): Float32Array[] {
  const hit = slotLinesCache.get(pts);
  if (hit && hit.e === e) return hit.lines;
  const offs = offsetsOf(e), lp = trackPoints(pts, offs, undefined, true, e.spread ?? NO_TRACKS, e.eases ?? NO_TRACKS);
  const lines = slotOrder(offs).map((t) => (t === 0 ? lp.lpts : lp.more?.[t - 1]?.pts ?? lp.lpts));
  slotLinesCache.set(pts, { e, lines });
  return lines;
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

/** T-4776 / T-5171: a piece drawn ahead of the network (`strokesFromPieces`, `strokesFromRows`) into `b`, using the
 * same `trackPoints` pipeline as built track (single/double/3+/wide/spread/eased). */
function addPiece(b: StrokeBuilder, pts: Float32Array, edge: number, flags: number, e: { offsets?: number[]; tracks: number; kind?: number; spread?: number[]; eases?: number[] }) {
  if (e.kind === 4) {
    b.add(pts, TRACK, edge, flags, false, 0, undefined, 0);
    return;
  }
  const spread = e.spread ?? NO_TRACKS;
  const eases = e.eases ?? NO_TRACKS;
  const offs = offsetsOf(e);
  const apart = e.tracks === 2 && (spread.length > 0 || eases.length > 0 || isWideDouble(e.tracks, offs));
  const tp = trackPoints(pts, offs, undefined, apart, spread, eases);
  const member = e.tracks > 2 || apart;
  b.add(tp.lpts, TRACK, edge, flags | (member ? F_MEMBER : 0), false, 0, undefined, tp.lane);
  for (const m of tp.more ?? []) b.add(m.pts, TRACK, edge, flags | F_MEMBER, false, 0, undefined, 0);
}

/** T-3332: which side of a platform's axis (ax, ay), local units with y down, a one-track station's track
 * is on, from its trains' heading (rad, counter-clockwise from east) and the running side: 1 the + side
 * ((-ay, ax)), where trains along the axis keep right, -1 the other. */
export function oneSideAlong(heading: number, left: boolean, ax: number, ay: number): number {
  const along = Math.cos(heading) * ax - Math.sin(heading) * ay >= 0;
  return along !== left ? 1 : -1;
}
