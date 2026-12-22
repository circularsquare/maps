import { PLACE_STRIDE, placesOn } from "./linePlace";
// The track and line strokes as the clock worker posts them (T-1381). Each edit used to lay both
// stroke sets end to end into new arrays (about 70 MB on Japan) to transfer them whole. Now a set
// is posted as one of three:
//   "whole": new arrays, with room after the last segment for later edits;
//   "same":  no arrays, the segments are exactly the last network's;
//   "patch": the segments that did not change, kept in the page's arrays, and only the ranges of new
//            ones (`ranges`: start, count pairs), which the page writes over what was there. Runs
//            that moved (a segment inserted or removed before them, T-1509) are copied within the
//            page's arrays (`moves`: from, to, count triples, in an order that overwrites no run
//            before it is moved), so a line gaining or losing a segment posts only its own.
// The page has to hold the whole arrays (picking, the pick grids, the renderer all read them), so
// posting only the new runs and rebuilding the rest there would move the copy to the main thread.
// A patch writes only where the last network has segments that the new one does not, and the new
// network's arrays are views of the same buffers: so the write waits until the page draws the new
// network (`netIn`, map/network.ts), and the last network is not read after that (`planStrokes`).

import { LANE_ONE } from "./networkTypes";
import { BAND_STRIDE, BEND_FLOATS, copyBands } from "./bandConstants";
import { writeLocal } from "./geo";
import type { Strokes, TrackStrokes, LineStrokes } from "./networkTypes";

export type StrokeKind = "track" | "lines";
export type StrokeMode = "whole" | "same" | "patch";

/** values per segment of each array of a set */
const WIDTH = { seg: 4, colour: 1, edge: 1, level: 1, flags: 1, dist: 1, lane: 2, stretch: 1, band: BAND_STRIDE, knot: 2, speed: 1, trainSpeed: 1 } as const;
type Field = keyof typeof WIDTH;
type TypedArray = Float32Array | Uint32Array | Uint8Array | Int16Array;
const FIELDS: Record<StrokeKind, readonly Field[]> = {
  // (`band`: T-6137's vertex tangents)
  track: ["seg", "colour", "edge", "level", "flags", "dist", "lane", "band", "speed", "trainSpeed"],
  lines: ["seg", "colour", "edge", "level", "flags", "dist", "lane", "stretch", "band", "knot"],
};
const make = (f: Field, n: number): TypedArray => (f === "colour" || f === "edge" ? new Uint32Array(n) : f === "lane" ? new Uint8Array(n) : f === "band" ? new Int16Array(n) : new Float32Array(n));

/** One edge's or line's piece of a set: its strokes, and for track the speed limit and fastest train
 * speed of each of its segments (`train` empty: -1 at each). T-4187: strokes with no `colour`, `edge` or `flags` (a kept
 * piece of track or line, map/network.ts `TrackStrokes`, `LineStrokes`) have the piece's one value at every segment. */
export interface StrokePiece {
  strokes: TrackStrokes | LineStrokes | Strokes;
  speed?: Float32Array;
  train?: Float32Array;
  colour?: number;
  edge?: number;
  flags?: number;
}
const arrayOf = (p: StrokePiece, f: Field): TypedArray | undefined => (f === "speed" ? p.speed : f === "trainSpeed" ? p.train : (p.strokes as Partial<Strokes>)[f]);

/** Arrays for `cap` segments, the first `count` of them in the Strokes returned: views of the
 * arrays, so those on the page keep the room for later edits. */
function allocate(kind: StrokeKind, count: number, cap: number): { s: Strokes; whole: Record<string, TypedArray> } {
  const whole: Record<string, TypedArray> = {}, view: Record<string, TypedArray> = {};
  for (const f of FIELDS[kind]) {
    const a = make(f, cap * WIDTH[f]);
    whole[f] = a;
    view[f] = cap === count ? a : a.subarray(0, count * WIDTH[f]);
  }
  return { s: { ...view, count } as unknown as Strokes, whole };
}

/** One piece's segments into `out` at segment `to`. */
function put(kind: StrokeKind, out: Record<string, TypedArray>, p: StrokePiece, to: number, bendStart: number) {
  const n = p.strokes.count;
  for (const f of FIELDS[kind]) {
    if (f === "seg" && p.strokes.seg instanceof Float64Array) {
      writeLocal(out.seg as Float32Array, to * WIDTH.seg, p.strokes.seg, 2);
      continue;
    }
    const a = arrayOf(p, f);
    if (f === "trainSpeed" && a?.length === 0) out[f].fill(-1, to, to + n);
    else if (f === "band" && a) copyBands(out.band as Int16Array, to, a as Int16Array, 0, n, bendStart);
    else if (a) out[f].set(a, to * WIDTH[f]);
    else if (f === "lane") out[f].fill(LANE_ONE, to * 2, (to + n) * 2);
    else if (f === "knot") out[f].fill(-1, to * 2, (to + n) * 2);
    else if (f === "colour" || f === "edge" || f === "flags") out[f].fill(p[f] ?? 0, to, to + n);
  }
}

const PLACES = { field: "places", stride: PLACE_STRIDE, Ctor: Int16Array } as const;
const BENDS = { field: "bends", stride: BEND_FLOATS, Ctor: Float32Array } as const;
/** The table line strokes' `band` ends index: places where any of `sets` has them, else bends. */
export const tableOf = (sets: readonly Pick<Strokes, "places">[]) => sets.some((s) => s.places) ? PLACES : BENDS;
function bendCount(pieces: readonly StrokePiece[]) {
  const { field, stride } = placesOn ? PLACES : BENDS;
  return pieces.reduce((n, p) => n + (p.strokes.count ? p.strokes[field]?.length ?? 0 : 0), 0) / stride;
}

function lay(kind: StrokeKind, pieces: readonly StrokePiece[], n: number, cap: number, start = 0, room = bendCount(pieces)) {
  const { s, whole } = allocate(kind, n, cap);
  const { field, stride, Ctor } = placesOn ? PLACES : BENDS;
  const table = kind === "lines" ? new Ctor(room * stride) : undefined;
  let at = 0, end = 0;
  for (const p of pieces) if (p.strokes.count) {
    put(kind, whole, p, at, start + end / stride);
    const rows = table && p.strokes[field];
    if (table && rows) {
      table.set(rows, end);
      end += rows.length;
    }
    at += p.strokes.count;
  }
  if (table instanceof Int16Array) {
    s.places = table.subarray(0, end);
    s.bends = new Float32Array();
  } else if (table) s.bends = table.subarray(0, end);
  return s;
}

export function strokesOfPieces(kind: StrokeKind, pieces: readonly StrokePiece[]): Strokes {
  const n = pieces.reduce((sum, p) => sum + p.strokes.count, 0);
  return lay(kind, pieces, n, n);
}

export interface BendRange { start: number; generation: number }
const buffersOf = (s: Strokes) => Object.values(s).filter(ArrayBuffer.isView).map(v => v.buffer);

/** Strokes with a count and no segments, for a set that is not posted whole. */
function bare(kind: StrokeKind, count: number): Strokes {
  const s: Record<string, unknown> = { count };
  for (const f of FIELDS[kind]) s[f] = make(f, 0);
  return s as unknown as Strokes;
}

/** Segments of room left after the last in a whole post: an eighth, and at least this many. */
const MIN_ROOM = 2048;

export interface StrokePost {
  mode: StrokeMode;
  bendRange?: BendRange;
  /** what to post: the arrays whole, none, or (patch) those of the new segments laid end to end, `count` the set's */
  strokes: Strokes;
  buffers: ArrayBufferLike[];
  /** patch: start, count pairs of the new segments */
  ranges: Int32Array;
  /** patch: from, to, count triples of the old segments that moved, to be copied in this order */
  moves: Int32Array;
}

/** The worker's side: what the page holds, and what to post of a set so that it ends with the pieces. */
export class StrokeSender {
  /** segments the page's arrays of each set have room for; 0 until a set is posted whole */
  private room: Record<StrokeKind, number> = { track: 0, lines: 0 };
  private bendEnd = 0;
  private bendRoom = 0;
  private generation = 0;
  forget() { this.room = { track: 0, lines: 0 }; }

  /**
   * `runs`, `oldCount`: how the set differs from the one last posted (`NetPatch`: start, count, old
   * start or -1), or null for none (a whole network).
   */
  post(kind: StrokeKind, pieces: readonly StrokePiece[], count: number, runs: Int32Array | null, oldCount: number): StrokePost {
    const none = new Int32Array(0);
    if (runs && this.room[kind] > 0) {
      if (count === oldCount && (count === 0 || (runs.length === 3 && runs[0] === 0 && runs[1] === count && runs[2] === 0)))
        return { mode: "same", strokes: bare(kind, count), buffers: [], ranges: none, moves: none };
      // a segment kept is where it was or moved as a run; the rest is new
      let kept = 0, fresh = 0;
      const right: number[][] = [], left: number[][] = [];
      // the safe order of moves below holds while the kept runs keep their order
      let ordered = true, behind = -1;
      for (let k = 0; k < runs.length; k += 3) {
        if (runs[k + 2] < 0) fresh += runs[k + 1];
        else {
          if (runs[k + 2] < behind) ordered = false;
          behind = runs[k + 2] + runs[k + 1];
          kept += runs[k + 1];
          if (runs[k + 2] < runs[k]) right.push([runs[k + 2], runs[k], runs[k + 1]]);
          else if (runs[k + 2] > runs[k]) left.push([runs[k + 2], runs[k], runs[k + 1]]);
        }
      }
      if (ordered && count <= this.room[kind] && kept > 0) {
        // runs keep their order, so moving the ones that go right from the last, and those that go
        // left from the first, overwrites no run still to be moved
        const moves = Int32Array.from([...right.reverse(), ...left].flat());
        const ranges: number[] = [];
        for (let k = 0; k < runs.length; k += 3) if (runs[k + 2] < 0) ranges.push(runs[k], runs[k + 1]);
        const added: StrokePiece[] = [];
        let at = 0, r = 0;
        for (const p of pieces) {
          const n = p.strokes.count;
          if (!n) continue;
          while (runs[r * 3] + runs[r * 3 + 1] <= at) r++;
          if (runs[r * 3 + 2] < 0) added.push(p);
          at += n;
        }
        const start = kind === "lines" ? this.bendEnd : 0, size = bendCount(added);
        if (start + size <= this.bendRoom) {
          const s = lay(kind, added, fresh, fresh, start, size);
          s.count = count;
          if (kind === "lines") this.bendEnd += size;
          const bendRange = kind === "lines" ? { start, generation: this.generation } : undefined;
          return { mode: "patch", strokes: s, buffers: buffersOf(s), ranges: Int32Array.from(ranges), moves, bendRange };
        }
      }
    }
    const cap = count + Math.max(count >> 3, MIN_ROOM);
    if (kind === "lines") {
      this.bendEnd = bendCount(pieces);
      this.bendRoom = this.bendEnd + Math.max(this.bendEnd >> 3, 4096);
      this.generation++;
    }
    const s = lay(kind, pieces, count, cap, 0, this.bendRoom);
    if (kind === "lines") s.bendGeneration = this.generation;
    this.room[kind] = cap;
    return { mode: "whole", strokes: s, buffers: buffersOf(s), ranges: none, moves: none };
  }
}

/** A set made whole from the one before it (`planStrokes`): `write` puts a patch's new segments into
 * the page's arrays, and is called only once every set of the network can be merged and it is drawn. */
export interface StrokeMerge {
  strokes: Strokes;
  write: () => void;
}

/**
 * The page's side: the set made whole from the one before it, `prev`, and what was posted, `msg` in
 * `mode` (`ranges`: see `StrokePost`). "patch" is views of `prev`'s own buffers, longer or shorter,
 * with the new segments written by `write`. Null when it cannot be (the page then asks for the whole
 * state): nothing has been written then.
 */
export function planStrokes(kind: StrokeKind, prev: Strokes | undefined, msg: Strokes, mode: StrokeMode, ranges: Int32Array, moves: Int32Array = new Int32Array(0), range?: BendRange): StrokeMerge | null {
  if (mode === "whole") return { strokes: msg, write() {} };
  if (!prev) return null;
  if (mode === "same") return msg.count === prev.count ? { strokes: { ...prev }, write() {} } : null;
  const count = msg.count;
  let fresh = 0, reach = 0;
  for (let k = 0; k + 1 < ranges.length; k += 2) {
    if (ranges[k] < reach || ranges[k + 1] <= 0 || ranges[k] + ranges[k + 1] > count) return null;
    reach = ranges[k] + ranges[k + 1];
    fresh += ranges[k + 1];
  }
  let kept = 0;
  for (let k = 0; k + 2 < moves.length; k += 3) {
    if (moves[k] < 0 || moves[k + 2] <= 0 || moves[k] + moves[k + 2] > prev.count || moves[k + 1] < 0 || moves[k + 1] + moves[k + 2] > count) return null;
    kept += moves[k + 2];
  }
  // without moves, segments past the page's own are all new
  if (!kept && count > prev.count && !(ranges.length && ranges[ranges.length - 2] <= prev.count && reach === count)) return null;
  const out: Record<string, unknown> = { count };
  const writes: (() => void)[] = [];
  if (kind === "lines") {
    const { field, stride, Ctor } = tableOf([prev, msg]);
    const old = prev[field], tail = msg[field];
    if (!old || !tail || old.length % stride || tail.length % stride || old.byteOffset || old.byteLength + tail.byteLength > old.buffer.byteLength) return null;
    if (range ? range.start * stride !== old.length || range.generation !== prev.bendGeneration : tail.length || old.length) return null;
    const View: new (buffer: ArrayBufferLike, offset: number, length: number) => TypedArray = Ctor;
    const table = new View(old.buffer, 0, old.length + tail.length);
    out.bends = prev.bends;
    out[field] = table;
    out.bendGeneration = prev.bendGeneration;
    writes.push(() => table.set(tail, old.length));
  }
  for (const f of FIELDS[kind]) {
    const a = prev[f] as TypedArray | undefined, tail = msg[f] as TypedArray | undefined, w = WIDTH[f];
    if (!a || !tail || a.byteOffset !== 0 || a.length !== prev.count * w || tail.length !== fresh * w || a.buffer.byteLength < count * w * a.BYTES_PER_ELEMENT) return null;
    const Ctor = a.constructor as new (b: ArrayBufferLike, o: number, n: number) => TypedArray;
    const v = new Ctor(a.buffer, 0, count * w);
    out[f] = v;
    // the moves read and write beyond `v` when the set shrinks or grows
    const big = moves.length ? new Ctor(a.buffer, 0, Math.max(count, prev.count) * w) : v;
    writes.push(() => {
      for (let k = 0; k + 2 < moves.length; k += 3) big.copyWithin(moves[k + 1] * w, moves[k] * w, (moves[k] + moves[k + 2]) * w);
      for (let k = 0, from = 0; k < ranges.length; from += ranges[k + 1], k += 2) v.set(tail.subarray(from * w, (from + ranges[k + 1]) * w), ranges[k] * w);
    });
  }
  return { strokes: out as unknown as Strokes, write: () => writes.forEach((x) => x()) };
}

/** `planStrokes`, then its write. */
export function mergeStrokes(kind: StrokeKind, prev: Strokes | undefined, msg: Strokes, mode: StrokeMode, ranges: Int32Array = new Int32Array(0), moves: Int32Array = new Int32Array(0), range?: BendRange): Strokes | null {
  const m = planStrokes(kind, prev, msg, mode, ranges, moves, range);
  m?.write();
  return m?.strokes ?? null;
}
