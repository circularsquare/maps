import { placeLooks, PLACE_STRIDE } from "./linePlace";
// Stroke builder, track/preview stroke emitters, and track offset/spread/slot geometry shared
// between the main thread (tools, previews, ghosts) and the clock worker (`networkEdges.ts`,
// `networkLines.ts`). Kept free of worker-only imports (`corridors`,`terminalBays`,
// `facilityPlace`, `buildingNet`) so main-thread callers never pull worker code into the UI bundle.

import { kindOf, TRACK_SPECS, type TrackSpec } from "../game/trackKinds";
import { LANE_ONE } from "./networkTypes";
import type { PreviewAnswer } from "../workers/clockClient";
import type { ClockEdge } from "../workers/protocol";
import { writePlace, acrossDirection, axisAngle, writeAcross, writeRailOff, BAND_STRIDE, bendWriter, type BandKnots, newBand, writeBandEnd, writeTrackTangent } from "./bandConstants";
import { kAtY, WORLD_ANCHOR, type Pts } from "./geo";
import { levelCode } from "./levelCode";
import { M_CROSSING, M_JUNCTION, rampMarks } from "./markData";
import {
  F_BAD,
  F_BLUEPRINT,
  BUSWAY_LOOK,
  F_MONORAIL,
  F_RUBBER,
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
import { LAYOUT_EPS_M, mirrorSpan, platformSpans, runsAgainst, spanForRun, TRAM_BOX, type BoxRoom, type PlatformSpan } from "./stationGeometry";

/** Stroke segments into typed arrays that grow by doubling (number[] pushes cost ~25 ms for a
 * 2,000 km network, T-063). */
export class StrokeBuilder {
  private cap = 0;
  count = 0;
  seg: Pts;
  colour = new Uint32Array(0);
  edge = new Uint32Array(0);
  level = new Float32Array(0);
  flags = new Float32Array(0);
  dist = new Float32Array(0);
  /** `Strokes.stretch`, only when built with `withStretch` */
  stretch = new Float32Array(0);
  lane = new Uint8Array(0);
  /** `Strokes.band`: line strokes (`withStretch`), and track (`track`: vertex tangents, T-6137); `knot` with `withStretch` */
  band = new Int16Array(0);
  knot = new Float32Array(0);
  private bends: number[] = [];
  private places?: number[];
  private banded: boolean;
  /** `minSeg`: points closer than this (plane m) to the last one kept are dropped (`MIN_SEG_M`). T-4187: `track`, a kept
   * piece of track, whose colour, edge and flags are one value each, and `oneColour`, a kept line's piece, whose colour is:
   * kept by the piece, not per segment (`TrackStrokes`, `LineStrokes`) */
  constructor(private withStretch = false, private minSeg = 0, private track = false, private oneColour = track) {
    this.seg = track || withStretch ? new Float64Array(0) : new Float32Array(0);
    this.banded = withStretch || track;
  }
  /** room for `n` segments in all */
  reserve(n: number) {
    this.grow(n);
  }
  private grow(need: number) {
    if (need <= this.cap) return;
    // a fresh builder takes what it is asked for: most hold one edge, and a 1,024 floor made every
    // edge's eight arrays ~50 kB (seconds of allocation on a 2,000-edge load, T-1156)
    const cap = this.cap ? Math.max(need, this.cap * 2) : need;
    const g = <T extends Pts | Uint32Array | Uint8Array | Int16Array>(a: T, k: number): T => {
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
    if (this.banded) this.band = g(this.band, BAND_STRIDE);
    if (this.withStretch) this.knot = g(this.knot, 2);
    this.cap = cap;
  }
  /** pts: x, y, z triples; `stretch` as `Strokes.stretch`, for every segment added; `lane`: per point of
   * `pts`, 0 single track to LANE_ONE double (`Strokes.lane`), or one value for all; `band`: per point, its
   * shift (line widths), `1 - width share` and metres (`Strokes.band`); `from`, if given, gets each
   * added segment's first segment of `pts` (a to b order), which differ once `minSeg` drops points; `knot`: per point of
   * `pts`, its local knot position before adding the Traffic section's base */
  add(pts: ArrayLike<number>, colour: number, edge: number, flags: number, reverse = false, dist0 = 0, stretch?: number, lane: number | ArrayLike<number> = LANE_ONE, band?: ArrayLike<number>, ease?: Uint8Array, from?: number[], knot?: ArrayLike<number>, knots?: BandKnots, across?: Float32Array, mid?: Float32Array, places?: Int16Array): number {
    const n = pts.length / 3;
    let d = dist0;
    this.grow(this.count + Math.max(0, n - 1));
    // (the segments added before the first band have none, 0)
    if ((band || across || mid) && !this.banded) (this.banded = true), (this.band = newBand(this.cap));
    if (stretch !== undefined && this.withStretch) this.stretch.fill(stretch, this.count, this.count + Math.max(0, n - 1));
    const write = knots ? bendWriter(this.bends, knots) : undefined;
    const base = knots?.base ?? 0;
    const first = this.count, ms = this.minSeg;
    // i: the point the next segment starts from; s: where the last one added started
    let i = reverse ? n - 1 : 0, s = i;
    for (let k = 1; k < n; k++) {
      const j = reverse ? n - 1 - k : k;
      const near = ms > 0 && Math.hypot(pts[j * 3] - pts[i * 3], pts[j * 3 + 1] - pts[i * 3 + 1]) < ms;
      if (near && k < n - 1) continue;
      // the last point near the one kept before it: the segment before ends on it instead
      const replaced = near && this.count > first;
      if (replaced) {
        this.count--;
        from?.pop();
        d = this.dist[this.count];
        i = s;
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
      if (this.withStretch) (this.knot[c * 2] = knot && base >= 0 ? base + knot[i] : -1), (this.knot[c * 2 + 1] = knot && base >= 0 ? base + knot[j] : -1);
      if (across) {
        writeAcross(this.band, c, 0, across[i]);
        writeAcross(this.band, c, 1, across[j]);
      }
      if (mid) {
        const sgn = reverse ? -1 : 1;
        writeRailOff(this.band, c, 0, sgn * mid[i]);
        writeRailOff(this.band, c, 1, sgn * mid[j]);
      }
      if (places) {
        const table = this.places ??= [], looks = placeLooks(places, n), words = looks * PLACE_STRIDE;
        // Defer the last point until a short final segment can no longer replace it.
        if (!replaced) table.push(...places.subarray(i * words, (i + 1) * words));
        const row = table.length / PLACE_STRIDE - looks;
        writePlace(this.band, c, 0, row, looks);
        if (c > first) writePlace(this.band, c - 1, 1, row, looks);
        if (k === n - 1) {
          table.push(...places.subarray(j * words, (j + 1) * words));
          writePlace(this.band, c, 1, row + looks, looks);
        }
      }
      if (band) {
        writeBandEnd(this.band, c, 0, band[i * 3], band[i * 3 + 1], band[i * 3 + 2], write, knot?.[i]);
        // The last short segment may replace this end. Only keep bends for points that survive.
        if (c > first) writeBandEnd(this.band, c - 1, 1, band[i * 3], band[i * 3 + 1], band[i * 3 + 2], write, knot?.[i]);
        if (k === n - 1) writeBandEnd(this.band, c, 1, band[j * 3], band[j * 3 + 1], band[j * 3 + 2], write, knot?.[j]);
      }
      d += Math.hypot(x1 - x0, y1 - y0);
      s = i;
      i = j;
    }
    if (this.track && this.count > first) {
      // Direction view needs a common tangent on both sides of a joint to blend smoothly.
      let prevUx = 0, prevUy = 0;
      for (let c = first; c < this.count; c++) {
        const dx = this.seg[c * 4 + 2] - this.seg[c * 4], dy = this.seg[c * 4 + 3] - this.seg[c * 4 + 1];
        const len = Math.hypot(dx, dy);
        const ux = len > 0 ? dx / len : prevUx, uy = len > 0 ? dy / len : prevUy;
        if (c === first) {
          writeTrackTangent(this.band, c, 0, ux, uy);
        } else {
          let tx = prevUx + ux, ty = prevUy + uy;
          const tl = Math.hypot(tx, ty);
          if (tl > 1e-6) { tx /= tl; ty /= tl; } else { tx = ux; ty = uy; }
          writeTrackTangent(this.band, c - 1, 1, tx, ty);
          writeTrackTangent(this.band, c, 0, tx, ty);
        }
        if (c === this.count - 1) writeTrackTangent(this.band, c, 1, ux, uy);
        prevUx = ux;
        prevUy = uy;
      }
    }
    return d;
  }
  static worldStrokes(calls: Parameters<StrokeBuilder["add"]>[]): Strokes<Float64Array> {
    const b = new StrokeBuilder();
    b.seg = new Float64Array(0);
    for (const call of calls) b.add(...call);
    return b.finish(b.seg);
  }
  build(): Strokes {
    return this.finish(this.seg as Float32Array);
  }
  private finish<P extends Pts>(seg: P): Strokes<P> {
    const n = this.count;
    return {
      seg: seg.slice(0, n * 4) as P,
      colour: this.colour.slice(0, n),
      edge: this.edge.slice(0, n),
      level: this.level.slice(0, n),
      flags: this.flags.slice(0, n),
      dist: this.dist.slice(0, n),
      lane: this.lane.slice(0, n * 2),
      ...(this.withStretch ? { bends: Float32Array.from(this.bends), stretch: this.stretch.slice(0, n), knot: this.knot.slice(0, n * 2) } : {}),
      ...(this.places ? { places: Int16Array.from(this.places) } : {}),
      ...(this.banded ? { band: this.band.slice(0, n * BAND_STRIDE) } : {}),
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
    const strokes = this.pack() as TrackStrokes, { dist } = strokes;
    return { strokes, speed: new Float32Array(dist.buffer, dist.byteOffset + dist.byteLength, this.count) };
  }
  private pack(): TrackStrokes | LineStrokes {
    const n = this.count, line = this.withStretch, track = this.track, colours = !this.oneColour, banded = this.banded;
    // (8-byte numbers first, then 4-byte, then the bands' 2-byte, then the lanes' bytes, each view on its own size's boundary)
    const buf = new ArrayBuffer(2 * (this.places?.length ?? 0) + 4 * this.bends.length + 4 * n * (track ? 11 : (line ? 15 : 8) + (colours ? 1 : 0)) + (banded ? 2 * BAND_STRIDE * n : 0) + 2 * n);
    let at = 0;
    const take = <T extends Pts | Uint32Array | Int16Array | Uint8Array>(src: T, len: number): T => {
      const v = new (src.constructor as new (b: ArrayBuffer, o: number, l: number) => T)(buf, at, len);
      v.set(src.subarray(0, len) as never);
      at += len * src.BYTES_PER_ELEMENT;
      return v;
    };
    if (track) {
      const seg = take(this.seg as Float64Array, n * 4);
      const level = take(this.level, n), dist = take(this.dist, n);
      // (the room for its speeds, `keepTrack`)
      at += 4 * n;
      const band = banded ? { band: take(this.band, n * BAND_STRIDE) } : {};
      return { seg, level, dist, ...band, lane: take(this.lane, n * 2), count: n };
    }
    const seg = take(this.seg as Float64Array, n * 4);
    const colour = colours ? { colour: take(this.colour, n) } : {}, edge = take(this.edge, n), level = take(this.level, n), flags = take(this.flags, n), dist = take(this.dist, n);
    const stretch = line ? take(this.stretch, n) : undefined, knot = line ? take(this.knot, n * 2) : undefined;
    const bends = line ? new Float32Array(buf, at, this.bends.length) : undefined;
    bends?.set(this.bends);
    at += this.bends.length * 4;
    const places = this.places && new Int16Array(buf, at, this.places.length);
    if (places) {
      places.set(this.places!);
      at += places.byteLength;
    }
    const band = line ? take(this.band, n * BAND_STRIDE) : undefined;
    return { seg, ...colour, edge, level, flags, dist, lane: take(this.lane, n * 2), ...(line ? { stretch, band, bends, knot, places } : {}), count: n };
  }
}

export function movedTriples(p: ArrayLike<number>, dx: number, dy: number): Float32Array {
  const q = new Float32Array(p.length);
  for (let k = 0; k + 2 < q.length; k += 3) { q[k] = p[k] + dx; q[k + 1] = p[k + 1] + dy; q[k + 2] = p[k + 2]; }
  return q;
}

export function movedStrokes<S extends Strokes>(s: S, dx: number, dy: number): S {
  // Repack so the moved segments do not keep the old ones alive in the piece's buffer.
  const t = repacked(s), seg = t.seg;
  for (let k = 0; k + 1 < seg.length; k += 2) { seg[k] += dx; seg[k + 1] += dy; }
  return t;
}

/** T-4187: a copy of kept strokes, every array a view of one new buffer as `StrokeBuilder` keeps them */
export function repacked<S extends Strokes>(s: S): S {
  const out = { ...s } as Record<string, unknown>;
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

const strokeLooks: Record<number, number> = {
  [TRACK_SPECS.regular.id]: 0,
  [TRACK_SPECS.highSpeed.id]: F_HSR,
  [TRACK_SPECS.streetTram.id]: F_TRAM,
  [TRACK_SPECS.tram.id]: F_TRAM,
  [TRACK_SPECS.busway.id]: BUSWAY_LOOK,
  [TRACK_SPECS.monorail.id]: F_MONORAIL,
  [TRACK_SPECS.rubberTyred.id]: F_RUBBER,
  [TRACK_SPECS.cable.id]: 0,
} satisfies Record<TrackSpec["id"], number>;
export const strokeLook = (kind: number) => strokeLooks[kind];

/** Preview strokes from a route preview polyline, with geometry speed per segment. `placement`
 * marks live-placement track; `member`: its tracks are drawn one by one, the members of a 3+ or
 * wide/spread double piece (T-5171), so its ramp marks are at their centre. */
export function strokesFromPreview(pts: Float32Array, bad: boolean, speed?: Float32Array, placement = false, simMarks?: ArrayLike<number>, lane: number | ArrayLike<number> = 255, look = 0, member = false): Strokes {
  const b = new StrokeBuilder();
  const flags = F_BLUEPRINT | (bad ? F_BAD : 0) | (placement ? F_PLACEMENT : 0) | look;
  // a negative speed is a step with no track (between parallel tracks, parted pieces, quad pairs, or flyover legs): not drawn
  const spans: [number, number][] = [];
  let from = 0;
  if (speed) {
    for (let k = 0; k < speed.length; k++) {
      if (speed[k] >= 0) continue;
      spans.push([from, k]);
      from = k + 1;
    }
    if (from > 0) speed = speed.filter((v) => v >= 0);
  }
  spans.push([from, pts.length / 3 - 1]);
  const parts = spans.map(([a, z]) => pts.subarray(a * 3, (z + 1) * 3));
  // the points `from` to `to` with their lanes: each point takes its own segment's, the last its segment before
  spans.forEach(([a, z], i) => {
    const p = parts[i];
    const encode = (v: number) => Math.round(v * LANE_ONE / 255);
    if (typeof lane === "number" || !lane.length) return b.add(p, TRACK, 0xffffffff, flags, false, 0, undefined, typeof lane === "number" ? encode(lane) : LANE_ONE);
    const l = Uint8Array.from({ length: z - a + 1 }, (_, i) => encode(lane[Math.min(a + i, z - 1, lane.length - 1)]));
    return b.add(p, TRACK, 0xffffffff, flags, false, 0, undefined, l);
  });
  const strokes = b.build();
  // T-5171, T-5247: compute ramp marks per contiguous part (never across `-1.0` breaks); parallel `member` tracks share one profile so mark their centre
  strokes.marks = previewMarks(member ? centerOfParts(parts) ?? parts[0] : parts, simMarks);
  if (speed) {
    if (speed.length !== strokes.count) throw new Error("Preview speed/segment length mismatch");
    strokes.speed = speed;
  }
  return strokes;
}

/** One stroke set from a node/pick drag preview, red when it cannot be built; `hsr`: drawn as high-speed track (T-1949) */
export function previewStrokes(a: PreviewAnswer, hsr = false): Strokes | null {
  if (a.pts.length < 6) return null;
  return strokesFromPreview(a.pts, !a.ok, a.speeds, false, a.marks, a.lanes ?? 255, hsr ? F_HSR : 0, !!a.member);
}

/** Parts as a placement preview, red when it cannot be built. */
export function strokesFromParts(parts: Float32Array[], bad: boolean, placement = true, lane = LANE_ONE, singles = 0): Strokes {
  const b = new StrokeBuilder();
  // (the first `singles` parts are one track each, drawn single width)
  parts.forEach((pts, i) => b.add(pts, TRACK, 0xffffffff, F_BLUEPRINT | (placement ? F_PLACEMENT : 0) | (bad ? F_BAD : 0), false, 0, undefined, i < singles ? 0 : lane));
  return b.build();
}

export function pieceStrokes(n: NetworkBuffers, edges: Iterable<number>, bad: boolean, placement: boolean): Strokes | null {
  const strokes: { pts: Float32Array; lane: number | Uint8Array }[] = [];
  for (const edge of edges) {
    const d = n.edgeDraw?.get(edge);
    if (d) {
      const lines = drawnLines(d);
      const lane = lines.length === 1 ? d.lane : 0;
      for (const l of lines) if (l.length >= 6) strokes.push({ pts: l, lane });
    } else {
      const pts = n.edgePts.get(edge);
      if (pts && pts.length >= 6) strokes.push({ pts, lane: 0 });
    }
  }
  return strokes.length ? strokesFromDrawn(strokes, bad, placement) : null;
}

/** T-5146: rendered track polylines with their per-piece (or per-vertex) lane widths as a preview stroke set */
export function strokesFromDrawn(parts: readonly { pts: Float32Array; lane: number | Uint8Array }[], bad: boolean, placement = false): Strokes {
  const b = new StrokeBuilder();
  const flags = F_BLUEPRINT | (placement ? F_PLACEMENT : 0) | (bad ? F_BAD : 0);
  for (const p of parts) b.add(p.pts, TRACK, 0xffffffff, flags, false, 0, undefined, p.lane);
  return b.build();
}

/** T-5858: draw one piece into `b` from its sim rails (`d`), or as one stroke on `pts` when none have arrived yet. */
export function addDrawn(
  b: StrokeBuilder,
  pts: Float32Array,
  edge: number,
  flags: number,
  tracks: number,
  kind: number,
  d: DrawnEdge | null | undefined,
) {
  if (!d || kind === 4) {
    b.add(pts, TRACK, edge, flags, false, 0, undefined, tracks >= 2 && kind !== 4 ? LANE_ONE : 0);
    return;
  }
  if (oneStroke(d)) {
    b.add(midOf(d), TRACK, edge, flags, false, 0, undefined, d.lane);
    return;
  }
  for (const r of d.rails) b.add(r, TRACK, edge, flags, false, 0, undefined, 0);
}

/** T-5858: one piece drawn from its sim rails (`d`), or on `pts` when none have arrived yet, as a standalone stroke set. */
export function strokesFromDrawnPiece(
  pts: Float32Array,
  edge: number,
  flags: number,
  tracks: number,
  kind: number,
  d: DrawnEdge | null | undefined,
): Strokes {
  const b = new StrokeBuilder(false, MIN_SEG_M);
  addDrawn(b, pts, edge, flags, tracks, kind, d);
  return b.build();
}

/** Pending edits and the move plan draw their pieces with the look network.ts lays an edge with (built or blueprint, switched off,
 * track kind and count); `pts` are local units, x, y, z each, and `drawn` its sim rails (`addDrawn`). Its
 * junction tapers and single-track splits wait for the network. */
export function strokesFromRows(
  pieces: readonly {
    pts: Float32Array;
    row: { id: number; built: boolean; off?: boolean; hsr?: boolean; kind?: number; tracks: number };
    drawn?: DrawnEdge | null;
  }[],
): Strokes {
  const b = new StrokeBuilder(false, MIN_SEG_M);
  for (const { pts, row: e, drawn } of pieces) {
    const flags = (e.built ? 0 : F_BLUEPRINT | (e.off ? F_OFF : 0)) | strokeLook(kindOf(e));
    addDrawn(b, pts, e.id, flags, e.tracks, e.kind ?? 0, drawn);
  }
  return b.build();
}

/** Several edges' local polylines (x, y, z triples) as one stroke set, for the drag-selected
 * blueprint's highlight band (T-333) */
export function strokesFromEdges(lines: Float32Array[], singles = 0): Strokes {
  const b = new StrokeBuilder();
  // T-3956: the first `singles` lines are one track each, drawn single width
  lines.forEach((pts, i) => b.add(pts, TRACK, 0xffffffff, F_PLACEMENT, false, 0, undefined, i < singles ? 0 : LANE_ONE));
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
export let PAIR_COVER_M = 7;

/** T-5171: sync the app's rail-drawing constants from WASM (`TrackApi.draw_params()`: pitch, ease, taper, ...). */
export function setDrawParams(p: ArrayLike<number>) {
  if (p.length < 3) return;
  HALF_GAP_M = p[0] / 2;
  TAPER_M = p[2];
  if (p.length >= 6) PAIR_COVER_M = p[5];
}

/** An edge's points as drawn, with their `Strokes.lane` values; `src`, when points were added: per
 * segment, the edge's own segment it lies on. `more`: a piece of more than two tracks' further tracks, each its own
 * single-track points (T-3955). */
export interface LanePoints<P extends Pts = Float32Array> { across?: Float32Array; mid?: Float32Array; lpts: P; lane: number | Uint8Array; src: number[] | null; more?: { pts: P; src: number[] }[] }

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

/** T-5121: whether a single-track piece eases as one full-length smooth S (crossover or parting S): both ends sit on
 * opposite sides of its base offset `offs[0]`. */
export const isFullS = (offs: readonly number[]) => offs.length === 3 && (offs[1] - offs[0]) * (offs[2] - offs[0]) < -1e-6;

/** A polyline's length, m (x, y, z triples in local units). */
export function drawnLenM(pts: ArrayLike<number>): number {
  let at = 0;
  for (let k = 3; k + 2 < pts.length; k += 3) at += Math.hypot(pts[k] - pts[k - 3], pts[k + 1] - pts[k - 2]);
  return at / kAtY(pts[1]);
}

const centreLens = new WeakMap<Pts, Float64Array>();
/** cumulative local arc-length at each vertex of polyline `pts`, cached per array */
function arcLens(pts: Pts): Float64Array {
  let at = centreLens.get(pts);
  if (!at) {
    const n = pts.length / 3;
    at = new Float64Array(n);
    for (let i = 1; i < n; i++) at[i] = at[i - 1] + Math.hypot(pts[i * 3] - pts[i * 3 - 3], pts[i * 3 + 1] - pts[i * 3 - 2]);
    centreLens.set(pts, at);
  }
  return at;
}

/** Signed lateral offset (ground m, left looking a to b) of local point (x, y) from centre line `pts` at `s` m along it.
 * Stateful monotonic walker: O(1) amortized as `s` increases across calls (resets if `s` steps back). */
export function centreOffsetWalker(pts: Pts): (s: number, x: number, y: number) => number {
  const n = pts.length / 3;
  if (n < 2) return () => 0;
  const at = arcLens(pts), k0 = kAtY(pts[1], WORLD_ANCHOR), last = n - 2;
  let segK = 0;
  return (s: number, x: number, y: number) => {
    const target = Math.max(0, s * k0);
    if (target < at[segK]) segK = 0;
    while (segK < last && at[segK + 1] < target) segK++;
    const seg = at[segK + 1] - at[segK];
    const f = seg > 1e-9 ? Math.max(0, Math.min(1, (target - at[segK]) / seg)) : 0;
    const ax = pts[segK * 3], ay = pts[segK * 3 + 1];
    const dx = pts[(segK + 1) * 3] - ax, dy = pts[(segK + 1) * 3 + 1] - ay;
    const d = seg || 1;
    // (local y runs south, so left of (dx, dy) on the ground is (+dy / d, -dx / d))
    return ((x - ax - dx * f) * (dy / d) - (y - ay - dy * f) * (dx / d)) / kAtY(y, WORLD_ANCHOR);
  };
}

/** each point's share of the way along polyline `pts`, then (last) its length in m */
export function drawnLenFrac(pts: Pts): Float64Array {
  const n = pts.length / 3, out = new Float64Array(n + 1);
  for (let k = 1; k < n; k++) out[k] = out[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const len = n > 1 ? out[n - 1] : 0;
  for (let k = 0; k < n; k++) out[k] = len > 0 ? out[k] / len : 0;
  out[n] = len / kAtY(pts[1], WORLD_ANCHOR);
  return out;
}

/** T-5473: per point of `rail`, one track of a piece, how far it lies off the piece's centre line `centre` (m, left
 * looking a to b), each point matched to the centre line by its share of the way along */
export function railOffsetsM(rail: Pts, centre: Pts, rf = drawnLenFrac(rail)): Float64Array {
  const n = rail.length / 3, out = new Float64Array(n);
  if (rail === centre) return out;
  const cl = drawnLenFrac(centre), centreOff = centreOffsetWalker(centre), len = cl[cl.length - 1];
  for (let i = 0; i < n; i++) out[i] = centreOff(rf[i] * len, rail[i * 3], rail[i * 3 + 1]);
  return out;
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

/** T-5247: centre polyline of parallel `member` preview parts (midpoint of all tracks), undefined unless they are laid
 * point for point. */
function centerOfParts(parts: readonly Float32Array[]): Float32Array | undefined {
  if (!parts.length) return undefined;
  if (parts.length === 1) return parts[0];
  const n = parts[0].length;
  if (n < 6 || parts.some((p) => p.length !== n)) return undefined;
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

/** Whether a piece's drawn per-slot offsets are a standard unshifted single or symmetric `2 * HALF_GAP_M` double. */
export function standardLayout(offs: readonly number[]): boolean {
  if (offs.length === 1) return Math.abs(offs[0]) <= LAYOUT_EPS_M;
  if (offs.length === 2) {
    return Math.abs(offs[0] + offs[1]) <= LAYOUT_EPS_M && Math.abs(Math.abs(offs[0] - offs[1]) - 2 * HALF_GAP_M) <= LAYOUT_EPS_M;
  }
  return false;
}

/** T-4857, T-5063: where an anchor's box(es) lie across its piece (`platformSpans`), one per contiguous run of `slots`
 * (`ClockNode.slots`) using the sim's drawn per-slot offsets (`ClockNode.slotOffs`); empty for a standard 1-track or
 * symmetric 4 m 2-track layout (which uses the standard station box / one-track bar) unless `force` is set or a track
 * beside it (`room`) holds a side back. */
export function anchorSpans(
  offs: readonly number[] | undefined,
  slots: readonly number[] | undefined,
  force = false,
  table?: Float32Array,
  faces?: readonly number[],
  room?: BoxRoom,
): PlatformSpan[] {
  if (!offs?.length || !slots?.length) return [];
  const plain = !force && !table && standardLayout(offs);
  if (plain && (!room?.beside || slots.length < offs.length)) return [];
  const spans = platformSpans(offs, slots, table, faces, room);
  return plain && spans.every((s) => s.open === 3) ? [] : spans;
}

/** T-5429: `anchorSpans` of a station's `slots` using its sim per-slot offsets `offs`. `end`, for a station at a track
 * end of its `slotsOn` piece: the way its box is laid out along from there (`platformShape`'s first) against `pts`;
 * where that runs against the piece its spans mirror. */
export function stationSpans(
  offs: readonly number[] | undefined,
  slots: readonly number[] | undefined,
  force: boolean,
  end?: { first: ArrayLike<number>; pts: ArrayLike<number>; atA: boolean },
  table?: Float32Array,
  faces?: readonly number[],
  room?: BoxRoom,
): PlatformSpan[] {
  const spans = anchorSpans(offs, slots, force, table, faces, room);
  return end && spans.length && runsAgainst(end.first, end.pts, end.atA) ? spans.map(mirrorSpan) : spans;
}

/** Whether piece `e` is drawn track by track rather than as one stroke: 3+ tracks, station spread, or a double whose
 * drawn edge (`DrawnEdge.lane`) draws its two rails apart (`lane === 0`). The drawn edge decides for doubles. */
export const drawnEach = (e: Pick<ClockEdge, "tracks" | "spread">, d?: Pick<DrawnEdge, "lane">): boolean =>
  e.tracks > 2 || !!e.spread?.length || (e.tracks === 2 && d?.lane === 0);

/** T-5473: the network the page draws, and (T-5837) a reader for `clickMap`'s patched view when edits are ahead of it */
let shownNet: Pick<NetworkBuffers, "edgePts" | "edgeDraw"> | undefined;
let patchedNetOf: (() => Pick<NetworkBuffers, "edgePts" | "edgeDraw"> | null | undefined) | undefined;
export function putShownNet(n: Pick<NetworkBuffers, "edgePts" | "edgeDraw">) { shownNet = n; }
export function setPatchedNetReader(fn: (() => Pick<NetworkBuffers, "edgePts" | "edgeDraw"> | null | undefined) | undefined) { patchedNetOf = fn; }

const plannedRails = new WeakMap<Float32Array, DrawnEdge>();
/** The rails along `pts`, a piece's planned line, which no drawn network holds. */
export function putPlannedRails(pts: Float32Array, d: DrawnEdge) { plannedRails.set(pts, d); }

/** T-5836, T-5837: piece `e`'s sim rails along `pts` (`NetworkBuffers.edgeDraw`), undefined for plain singles/busways
 * or another network */
const drawnAs = (pts: Float32Array, e: Pick<ClockEdge, "id">): DrawnEdge | undefined => {
  const planned = plannedRails.get(pts);
  if (planned) return planned;
  const p = patchedNetOf?.();
  if (p?.edgePts.get(e.id) === pts) return p.edgeDraw?.get(e.id);
  return shownNet?.edgePts.get(e.id) === pts ? shownNet.edgeDraw?.get(e.id) : undefined;
};

/** T-6016: piece `id`'s drawn centre line and sim rails (in slot order, or `[line]` when it has no `DrawnEdge`), from
 * the patched view when it holds the piece, else `shownNet`. */
export function pieceDrawn(id: number): { line: Float32Array; rails: readonly Float32Array[] } | undefined {
  const p = patchedNetOf?.();
  const net = p?.edgePts.has(id) ? p : shownNet;
  const line = net?.edgePts.get(id);
  if (!line) return undefined;
  const rails = net?.edgeDraw?.get(id)?.rails;
  return { line, rails: rails?.length ? rails : [line] };
}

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
 * Tracks are the sim's rails as drawn (`slotLines`); a double drawn as one stroke has its two `lane/LANE_ONE × laneOffPx`
 * CSS px either side of the stroke on screen, where the shader puts them (`rnd.laneOffPx`); a piece drawn track by track
 * has them at their true places, as stored. */
export function railHit(pts: Float32Array, e: Pick<ClockEdge, "id" | "offsets" | "tracks" | "spread">, x: number, y: number, perPx: number, laneOffPx: number): RailHit | null {
  if (pts.length < 6 || !(perPx > 0 && Number.isFinite(perPx))) return null;
  const d = drawnAs(pts, e);
  if (e.tracks === 2 && oneStroke(d)) {
    const p = drawnLines(d)[0], laneOf = d!.lane;
    const [cx, cy, , k] = nearestPoint(p, x, y);
    const dx = p[k + 3] - p[k], dy = p[k + 4] - p[k + 1], l = Math.hypot(dx, dy) || 1;
    const f = Math.min(1, Math.hypot(cx - p[k], cy - p[k + 1]) / l), i = k / 3;
    const [a, b] = d!.rails;
    const shift = (j: number) => {
      const t = j * 3;
      const axis = acrossDirection(axisAngle(a[t] - b[t], a[t + 1] - b[t + 1]), dx, dy);
      const off = (typeof laneOf === "number" ? laneOf : laneOf[j]) / LANE_ONE * laneOffPx * perPx;
      return { x: axis.x * off, y: axis.y * off };
    };
    const u = shift(i), v = shift(i + 1);
    const ox = u.x + f * (v.x - u.x), oy = u.y + f * (v.y - u.y);
    const d0 = Math.hypot(x - cx - ox, y - cy - oy), d1 = Math.hypot(x - cx + ox, y - cy + oy), slot = d0 <= d1 ? 0 : 1;
    const s = slot === 0 ? 1 : -1;
    return { x: cx + s * ox, y: cy + s * oy, slot, px: Math.min(d0, d1) / perPx, same: 2 * Math.hypot(ox, oy) < perPx };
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

/** T-5891: a one-platform station's box, in its own frame (`stationSpans`'s mirror applied): its span, its platform's
 * side of its axis (1 the + side, right looking along it, as ST_ONE; -1 the other, ST_ONE_NEG), its track's offset
 * left of its axis, m, and its platform edge's use (`ClockNode.faces` bits 2-3 or 4-5) */
export interface OneBox { span: PlatformSpan; side: 1 | -1; trackOff: number; use: number }

/** What `oneBox` reads of a station's row (`ClockNode`, `TrackNode`); without `lat` the next track doesn't bound its box. */
export interface OneRow extends Partial<Pick<BoxRoom, "lat" | "beside">> { lineOffs?: Float32Array; slotOffs?: readonly number[]; slots?: readonly number[]; faces?: readonly number[] }

/** T-5891: the one track a station's platforms are on (`OneRow.slots`) and its laid faces there (`OneRow.faces`); null
 * with platforms on more than one track or edges laid both sides of it (an island: a plain box). A track whose way
 * splits round a loop at the station (T-3564) is the caller's to rule out. */
export function oneTrack(n: OneRow): { slot: number; face: number } | null {
  const slot = n.slots?.length === 1 ? n.slots[0] : -1;
  if (slot < 0 || n.slotOffs?.[slot] === undefined) return null;
  let face = 0;
  for (let k = 0; n.faces && k + 1 < n.faces.length; k += 2) if (n.faces[k] === slot) face = n.faces[k + 1];
  return (face & 3) === 3 ? null : { slot, face };
}

/** T-5891: the one box of a one-platform station (`oneTrack`) over the piece its tracks lie on (`OneRow.slotOffs`, m
 * left of its centre line): `spanForRun` over its track. A track with no laid face (a legacy single-track stop) takes the drawn
 * `outside()`, a side of the box's axis (0: none, no box). `end`: as `stationSpans`. Every one-platform box drawn (the
 * map, the station tool's ghost and placed box, a box drawn ahead, a move's plan) comes from here. */
export function oneBox(n: OneRow, outside: () => number, tram: boolean, end?: { first: ArrayLike<number>; pts: ArrayLike<number>; atA: boolean }): OneBox | null {
  const t = oneTrack(n);
  if (!t) return null;
  const { slot, face } = t, offs = n.slotOffs!;
  const back = !!end && runsAgainst(end.first, end.pts, end.atA), flip = back ? -1 : 1;
  let sides = face & 3;
  const use = sides === 1 ? (face >> 2) & 3 : sides === 2 ? (face >> 4) & 3 : ((face >> 2) & 3) || ((face >> 4) & 3);
  if (!sides) {
    const o = outside();
    if (!o) return null;
    sides = o * flip < 0 ? 1 : 2;
  }
  const s = spanForRun(offs, slot, slot, sides, n.lineOffs, tram ? TRAM_BOX : 1, n.lat === undefined ? undefined : { lat: n.lat, beside: n.beside, tram });
  return { span: back ? mirrorSpan(s) : s, side: (sides === 1 ? -flip : flip) as 1 | -1, trackOff: flip * offs[slot], use };
}
