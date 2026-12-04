// Worker-only track edge piece builder, edge diffing/patching, single-lead crossover strokes,
// and shared network build diagnostics (`netWork`, `netLaps`). Extracted from `network.ts`.

import type { ClockEdge, ClockState } from "../workers/protocol";
import { kAtY } from "./geo";
import { rampMarks } from "./markData";
import {
  F_BLUEPRINT,
  F_BUSWAY,
  F_FADED,
  F_HSR,
  F_OFF,
  F_SPLIT,
  F_TRAM,
  F_TURNBACK,
  MIN_SEG_M,
  TRACK,
  type DrawnEdge,
  type TrackStrokes,
} from "./networkTypes";
import { F_MEMBER } from "./strokeSlots";
import { singleSplitEnds, splitValue, type SplitEnd, type SplitState } from "./terminalBays";
import {
  HALF_GAP_M,
  LEG_REACH_M,
  NO_TRACKS,
  StrokeBuilder,
  TAPER_M,
  centerLineOf,
  isFullS,
  isWideDouble,
  offsetsOf,
  ownAt,
  slotOrder,
  trackPoints,
  type Held,
  type LanePoints,
} from "./trackStrokes";

export const sameArray = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  if (a === b) return true;
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};

/** Bit for bit, so a NaN height matches itself. */
export const sameFloats = (a: Float32Array, b: Float32Array) => {
  if (a.length !== b.length) return false;
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  return true;
};

/** checks/t4153-net.mjs --self-test strokes: a line's entries copied whatever their band's knots, which its check must catch */
export let netTrust = false;
export function netSelfTest(on: boolean) { netTrust = on; }
/** checks/t4153-net.mjs --self-test=stations: a station's numbers kept unless its own node's row changed, which its check
 * must catch (a copy of a line changes the stops it serves) */
export let stationTrust = false;
export function stationSelfTest(on: boolean) { stationTrust = on; }
/** `?patch=check` (T-4153 stage 10): the network's kept work that nothing drawn shows yet (`innerStops`' and the passing
 * places along the lines) also worked out whole and compared */
export function setNetCheck(_on: boolean) {}
/** T-4153: per part of the last build, ms (for measuring the parts an edit's build still pays for) */
export const netLaps: Record<string, number> = {};
/** T-4153: per build, the pieces of track, lines, line samples, stations and line speeds worked out again (counts) */
export const netWork = { edges: 0, lines: 0, entries: 0, samples: 0, kept: 0, stations: 0, speeds: 0, side: "", entriesAll: 0, keptAll: 0, passMade: 0, passKept: 0, tables: 0, passMadeAll: 0, passKeptAll: 0, tablesAll: 0, laidAll: 0, speedsKept: 0, speedsMade: 0 };

/**
 * A track edge's piece of a build: its strokes, ramps and speeds. A new object whenever any of them
 * changes, so its identity says whether its segments are as in the build before (T-1028).
 */
export interface EdgeEntry extends LanePoints {
  /** the points as given (the clock worker's own array, the same object while the edge is unchanged) */
  given: Float32Array;
  /** the points it was made from, kept while later given arrays hold the same points: T-4187: `given` as it was (the clock
   * worker never changes such an array), or a copy when the piece is made again from the array it was made from */
  pts: Float32Array;
  /** T-4187: its id, and TRACK: the edge and colour of each of its strokes' segments, whose flags are `flags` */
  edge: number;
  colour: number;
  a: number;
  b: number;
  flags: number;
  /** T-3955: its tracks' offsets as drawn (`offsetsOf`) */
  offs: number[];
  /** T-4038: a double drawn track by track (`ClockEdge.ways`) */
  apart: boolean;
  /** T-4828: its tracks pushed apart at stations (`ClockEdge.spread`); NO_TRACKS for none */
  spread: readonly number[];
  /** T-5401: stored split-invariant end-tapers/eases (`ClockEdge.eases`); NO_TRACKS for none */
  eases: readonly number[];
  /** T-4085: its tracks drawn as blueprint on constructed track (`ClockEdge.planned`) as a key, "" for none */
  planned: string;
  /** T-3120: `heldKey` of what holds its shifted ends off its line */
  held: string;
  /** T-3212: its `SplitEnd`s and length as a key, "" for none */
  split: string;
  /** T-4677: a double drawn as one stroke, each track's points as `sideLane` made them, made when first asked */
  sides?: LanePoints[];
  strokes: TrackStrokes;
  ramps: number[];
  /** the edge speeds given, and per segment of `strokes` its speed limit (`Strokes.speed`) */
  speedGiven: ArrayLike<number> | undefined;
  vmin: number;
  speed: Float32Array;
  /** per segment, `Strokes.trainSpeed`; `NO_TRAIN` for -1 at every one (no running line's train on it) */
  train: Float32Array;
}

/** T-5146: an `EdgeEntry`'s rendered track polylines for `NetworkBuffers.edgeDraw`, or null when plain (`edgePts`
 * itself with uniform lane 0 or 255). */
export function drawnOf(c: EdgeEntry): DrawnEdge | null {
  if (c.more?.length) {
    const order = slotOrder(c.offs);
    return { pts: order.map((t) => (t === 0 ? c.lpts : c.more![t - 1].pts)), lane: 0 };
  }
  if (c.lpts === c.pts && typeof c.lane === "number") return null;
  return { pts: [c.lpts], lane: c.lane };
}

/** T-4187: `EdgeEntry.train` of a piece no train runs over, and `ramps` of one with none, shared */
export const NO_TRAIN = new Float32Array(0);
export const NO_RAMPS = Object.freeze([]) as unknown as number[];

/** T-4677: track `t` (0 or 1) of a double drawn as one stroke, as a line's ribbon is drawn along it alone */
export function sideLane(ec: EdgeEntry, t: number): LanePoints {
  const got = (ec.sides ??= [])[t];
  if (got) return got;
  // Pass full `ec.offs` with `apart = true` so end easing uses the double's TAPER_M linear taper rather than a 1-track EASE_M smoothstep.
  const lp = trackPoints(ec.pts, ec.offs, undefined, true, ec.spread, ec.eases);
  const s = (ec.sides ??= []);
  s[0] = { lpts: lp.lpts, lane: 0, src: null };
  if (lp.more?.[0]) s[1] = { lpts: lp.more[0].pts, lane: 0, src: null };
  return s[t] ?? s[0];
}

/** T-4750: a piece's tracks as a line's ribbon is drawn along them where its trains take a single-lead crossover at an end
 * (`offs`, the piece's `offsetsOf` with that track's end moved onto the joined track, `lineLeads`): track `t` alone,
 * or -1 both tracks of a double as one stroke; the ends eased as a piece of more than one track's are (`offsetAlong`), so
 * the track crosses over along the crossover `leadStrokes` draws. */
export function leadLane(ec: EdgeEntry, offs: readonly number[], t: number): LanePoints {
  if (t < 0 && !ec.spread.length && !ec.eases.length) return trackPoints(ec.pts, offs);
  const lp = trackPoints(ec.pts, offs, undefined, true, ec.spread, ec.eases);
  if (t < 0) return { lpts: lp.lpts, lane: 0, src: null };
  return { lpts: t === 0 ? lp.lpts : lp.more?.[t - 1]?.pts ?? lp.lpts, lane: 0, src: null };
}

/**
 * T-3120, T-3955: the tracks a single track's shifted ends are held off (`Held`): at each end the sim moved off its
 * line, the other pieces leaving that node within 60 degrees of it on the side it moves away from. `at`: per node,
 * each piece end there (its index in `edges`, whether it is the piece's a), and each piece's index by id. Null when
 * nothing holds it. T-5418b: a piece of a longer run (`ClockEdge.run`) is held at the run's ends, as `drawn.rs::held_for`.
 */
export function heldAt(i: number, edges: readonly ClockEdge[], parts: readonly ArrayLike<number>[], at: { get(node: number): readonly { i: number; fromA: boolean }[] | undefined; index?(id: number): number | undefined }): Held | null {
  const e = edges[i];
  if (e.tracks !== 1) return null;
  // each end of the run: its piece's index and end there, and its shift (a piece running against `e` sees left as its right)
  const ends = ([0, 1] as const).map((k) => {
    const j = e.run ? at.index?.(e.run[2 + 2 * k]) : i, pend = e.run ? e.run[3 + 2 * k] : k;
    if (j === undefined || !edges[j]) return { j: i, pend: k, shift: 0 };
    const o = offsetsOf(edges[j]), shift = o[1 + pend] - o[0];
    return { j, pend, shift: pend === k ? shift : -shift };
  });
  if (ends.every((x) => Math.abs(x.shift) <= 1e-9) || isFullS([0, ends[0].shift, ends[1].shift])) return null;
  const out: Held = [[], []];
  if (e.run) out.run = { start: e.run[0], len: e.run[1], shift: [ends[0].shift, ends[1].shift] };
  let any = false;
  const dir = (pts: ArrayLike<number>, fromA: boolean) => {
    const n = pts.length / 3;
    if (n < 2) return null;
    const x0 = fromA ? pts[0] : pts[(n - 1) * 3], y0 = fromA ? pts[1] : pts[(n - 1) * 3 + 1], reach = 20 * kAtY(y0);
    let x1 = x0, y1 = y0;
    for (let k = 1; k < n; k++) {
      const j = fromA ? k : n - 1 - k;
      [x1, y1] = [pts[j * 3], pts[j * 3 + 1]];
      if (Math.hypot(x1 - x0, y1 - y0) >= reach) break;
    }
    const d = Math.hypot(x1 - x0, y1 - y0);
    return d > 1e-9 ? { dx: (x1 - x0) / d, dy: (y1 - y0) / d } : null;
  };
  const fromNode = (pts: ArrayLike<number>, fromA: boolean) => {
    const n = pts.length / 3, xy: number[] = [], reach = 1.5 * LEG_REACH_M * kAtY(pts[1]);
    let run = 0;
    for (let k = 0; k < n; k++) {
      const j = fromA ? k : n - 1 - k;
      if (k > 0) run += Math.hypot(pts[j * 3] - xy[xy.length - 2], pts[j * 3 + 1] - xy[xy.length - 1]);
      xy.push(pts[j * 3], pts[j * 3 + 1]);
      if (run > reach) break;
    }
    return xy;
  };
  for (const end of [0, 1] as const) {
    const { j, pend, shift } = ends[end];
    if (Math.abs(shift) <= 1e-9) continue;
    const me = dir(parts[j], pend === 0);
    if (!me) continue;
    // whether it moves to the ground's left looking out from the node
    const outLeft = (end === 0 ? shift : -shift) > 0;
    for (const x of at.get(pend === 0 ? edges[j].a : edges[j].b) ?? []) {
      if (x.i === j) continue;
      const d = dir(parts[x.i], x.fromA);
      if (!d || d.dx * me.dx + d.dy * me.dy <= Math.cos(Math.PI / 3)) continue;
      // on the ground's right of the way out (local y runs south); strictly non-collinear and only on the side it moves away from (T-5171)
      const cross = me.dx * d.dy - me.dy * d.dx;
      if (outLeft ? cross <= 1e-6 : cross >= -1e-6) continue;
      out[end].push({ pts: fromNode(parts[x.i], x.fromA), tracks: edges[x.i].tracks });
      any = true;
    }
  }
  return any ? out : null;
}

/** `Held` as a cache key. */
export const heldKey = (h: Held | null) => (h ? h.map((n) => n.map((q) => `${q.tracks}:${q.pts.length}:${q.pts[2]}:${q.pts[3]}:${q.pts[q.pts.length - 2]}`).join(";")).join("|") + (h.run ? `|${h.run.start}:${h.run.len}:${h.run.shift}` : "") : "");

/**
 * T-3212: single track's points with its splits at stations (`singleSplitEnds`), the edge `lenM`
 * m long: a point at each split's platform end and every ~10 m along its ease, so the drawn ease
 * is smooth (the stroke shader takes lanes straight between points).
 */
export function splitPoints(pts: Float32Array, split: readonly SplitEnd[], lenM: number): LanePoints {
  const n = pts.length / 3;
  if (n < 2 || !(lenM > 0)) return { lpts: pts, lane: 0, src: null };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const len = at[n - 1];
  if (!(len > 0)) return { lpts: pts, lane: 0, src: null };
  // cuts in metres from a, as shares of the edge's length so they fall where the trains' samples do
  const cutM: number[] = [];
  for (const s of split) {
    if (!Number.isFinite(s.p)) continue;
    const steps = Math.max(1, Math.ceil(s.lead / 10));
    for (let i = 0; i <= steps; i++) {
      const x = s.p + (s.lead * i) / steps, m = s.a ? x : lenM - x;
      if (m > 0 && m < lenM) cutM.push(m);
    }
  }
  const value = (d: number) => Math.round(255 * splitValue(split, (d / len) * lenM, lenM));
  const cuts = cutM.map((m) => (m / lenM) * len).sort((x, y) => x - y);
  const out: number[] = [pts[0], pts[1], pts[2]], lane: number[] = [value(0)], src: number[] = [];
  let c = 0;
  for (let k = 0; k < n - 1; k++) {
    for (; c < cuts.length && cuts[c] < at[k + 1] - 1e-6; c++) {
      if (cuts[c] <= at[k] + 1e-6 || (c > 0 && cuts[c] - cuts[c - 1] < 1e-6)) continue;
      const f = (cuts[c] - at[k]) / (at[k + 1] - at[k]);
      for (let j = 0; j < 3; j++) out.push(pts[k * 3 + j] + (pts[k * 3 + 3 + j] - pts[k * 3 + j]) * f);
      lane.push(value(cuts[c]));
      src.push(k);
    }
    out.push(pts[k * 3 + 3], pts[k * 3 + 4], pts[k * 3 + 5]);
    lane.push(value(at[k + 1]));
    src.push(k);
  }
  if (lane.every((v) => v === lane[0])) return { lpts: pts, lane: lane[0], src: null };
  return { lpts: new Float32Array(out), lane: new Uint8Array(lane), src };
}

/** One `StrokeBuilder.add` call, kept to make again. */
export type StrokeAdd = Parameters<StrokeBuilder["add"]>;
/** A builder that keeps the calls made to it (`StrokeAdd`), for strokes whose inputs stay while the edges do. */
export class StrokeLog {
  calls: StrokeAdd[] = [];
  add(...a: StrokeAdd): number { this.calls.push(a); return 0; }
}

/** T-4153: two lists of stroke calls alike, number for number */
export function sameCalls(a: readonly StrokeAdd[], b: readonly StrokeAdd[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] as unknown[], y = b[i] as unknown[];
    if (x.length !== y.length) return false;
    for (let j = 0; j < x.length; j++) {
      const u = x[j], v = y[j];
      if (u === v) continue;
      if (!u || !v || typeof u !== "object" || typeof v !== "object" || !sameArray(u as ArrayLike<number>, v as ArrayLike<number>)) return false;
    }
  }
  return true;
}

/**
 * T-3161, T-3955: where single track that runs both ways is drawn onto one track of double track at a junction, the
 * move the compile also gives it to the double's other track, crossing the one it joins (a single-lead junction,
 * track-and-service.md 6.2), as the sim lists them (`ClockState.leads`, `TrackApi::track_rows`): a crossover along
 * the double from the joined track at the node to the other track TAPER_M out (half the piece where shorter, as
 * `offsetAlong` eases a track's end, so a line taking it is drawn along it, T-4750), drawn close in only
 * (`F_TURNBACK`). `way(node, edge)`: the edge's points from the node out.
 */
export function leadStrokes(b: StrokeBuilder, leads: ArrayLike<number> | undefined, edges: ReadonlyMap<number, ClockEdge>, way: (node: number, edge: number) => Float32Array) {
  for (let i = 0; leads && i + 5 < leads.length; i += 6) {
    const node = leads[i], d = edges.get(leads[i + 1]);
    if (!d) continue;
    const p = way(node, d.id), n = p.length / 3;
    if (n < 2) continue;
    let len = 0;
    for (let k = 1; k < n; k++) len += Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
    const T = Math.min(TAPER_M * kAtY(p[1]), 0.5 * len);
    // the lane: -1 the track left of the way out along the piece, +1 the right (`F_TURNBACK`); an offset is left
    // looking from a to b, so out from b it is the right
    const lv = (off: number) => (leads[i + 2] === 0 ? -1 : 1) * Math.max(-1, Math.min(1, off / HALF_GAP_M));
    const v0 = lv(leads[i + 3]), v1 = lv(leads[i + 4]);
    const pts: number[] = [p[0], p[1], 0], lane: number[] = [Math.round(127.5 * (1 + v0))];
    let run = 0;
    for (let k = 1; k < n && run < T; k++) {
      const seg = Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
      const f = run + seg > T ? (T - run) / seg : 1;
      run += seg * f;
      pts.push(p[k * 3 - 3] + (p[k * 3] - p[k * 3 - 3]) * f, p[k * 3 - 2] + (p[k * 3 + 1] - p[k * 3 - 2]) * f, 0);
      lane.push(Math.round(127.5 * (1 + v0 + (v1 - v0) * run / T)));
    }
    const built = d.built && edges.get(leads[i + 5])?.built;
    if (pts.length >= 6) b.add(pts, TRACK, d.id, (built ? 0 : F_FADED) | F_TURNBACK, false, 0, undefined, lane);
  }
}

/** T-4153: a node's edges (ids and rows, in edge order, an edge ending there twice listed twice) and what they make it */
export interface NodeEnds {
  ids: number[];
  /** the last of its edges in edge order (the one its place is taken from) */
  last: ClockEdge;
  single: number;
  double: number;
  joined: boolean;
  /** its place (local), from the last of its edges' points (the same numbers while this is kept), once asked for */
  xy?: readonly [number, number];
}
export function nodeEnds(node: number, ids: number[], rows: ReadonlyMap<number, ClockEdge>): NodeEnds {
  let single = 0, double = 0, joined = false;
  for (const id of ids) {
    const e = rows.get(id)!;
    if (e.tracks === 1) {
      single++;
      if ((e.a === node && (e.join & 3)) || (e.b === node && ((e.join >> 2) & 3))) joined = true;
    } else if (e.tracks === 2) double++;
  }
  return { ids, last: rows.get(ids[ids.length - 1])!, single, double, joined };
}

/** T-4153: what a build reads of the edges alone (their rows and given points). Rows are kept by identity while
 * unchanged (workers/stateRows.ts), so it is kept while every row and points are, and patched at the nodes of an edge
 * that changed (`patchSide`). */
export interface EdgeSide {
  /** each edge's row, by id */
  edgeEnds: Map<number, ClockEdge>;
  /** each node's edges */
  at: Map<number, NodeEnds>;
  /** `leadStrokes`' calls (T-3955, the sim's single-lead links), once a build made them */
  leads: StrokeAdd[] | null;
  /** the last build's edges as given (rows, points, speeds), and each id's index in them; the current build's once it
   * finishes */
  input: { rows: readonly ClockEdge[]; parts: readonly Float32Array[]; speedParts: readonly (ArrayLike<number> | undefined)[] | undefined; idx: Int32Array };
  /** patched from this side, at these nodes */
  from?: EdgeSide;
  touched?: Set<number>;
}
const noInput: EdgeSide["input"] = { rows: [], parts: [], speedParts: undefined, idx: new Int32Array(0) };
export function edgeSide(edges: readonly ClockEdge[]): EdgeSide {
  const edgeEnds = new Map<number, ClockEdge>(), ids = new Map<number, number[]>();
  for (const e of edges) {
    edgeEnds.set(e.id, e);
    for (const x of [e.a, e.b]) {
      const v = ids.get(x);
      if (v) v.push(e.id);
      else ids.set(x, [e.id]);
    }
  }
  const at = new Map<number, NodeEnds>();
  for (const [n, v] of ids) at.set(n, nodeEnds(n, v, edgeEnds));
  return { edgeEnds, at, leads: null, input: noInput };
}
/** `prev` made the side of `edges` again at the nodes of the edges `diff` names */
export function patchSide(prev: EdgeSide, edges: readonly ClockEdge[], diff: EdgeDiff): EdgeSide {
  const edgeEnds = new Map(prev.edgeEnds), touched = new Set<number>(), gone = new Set<number>();
  for (const e of diff.removed) { edgeEnds.delete(e.id); touched.add(e.a).add(e.b); gone.add(e.id); }
  for (const id of diff.rows) {
    const was = prev.edgeEnds.get(id), e = edges[diff.idx[id]];
    if (was) touched.add(was.a).add(was.b);
    edgeEnds.set(id, e);
    touched.add(e.a).add(e.b);
    gone.add(id);
  }
  const at = new Map(prev.at);
  for (const n of touched) {
    const ids = (prev.at.get(n)?.ids ?? []).filter((id) => !gone.has(id));
    for (const id of diff.rows) {
      const e = edgeEnds.get(id)!;
      if (e.a === n) ids.push(id);
      if (e.b === n) ids.push(id);
    }
    if (!ids.length) { at.delete(n); continue; }
    ids.sort((x, y) => diff.idx[x] - diff.idx[y]);
    at.set(n, nodeEnds(n, ids, edgeEnds));
  }
  return { edgeEnds, at, leads: null, input: noInput, from: prev, touched };
}

/** T-4153: how the edges differ from the last build's: `rows`, ids whose row is new or whose points' numbers changed;
 * `removed`, the last build's rows of ids gone; `moved`, ids whose points or speeds are new arrays (perhaps of the
 * same numbers), rows the same; `idx`, each id's index now. Null when so many changed that a whole build is quicker. */
export interface EdgeDiff { rows: number[]; removed: ClockEdge[]; moved: number[]; idx: Int32Array }
export function edgeDiff(prev: EdgeSide, edges: readonly ClockEdge[], parts: readonly Float32Array[], speedParts: readonly (ArrayLike<number> | undefined)[] | undefined): EdgeDiff | null {
  // (mostly the same rows in the same places: told apart by index)
  const was = prev.input;
  if (was.rows.length === edges.length) {
    const rows: number[] = [], moved: number[] = [];
    let same = true;
    for (let i = 0; i < edges.length && same; i++) {
      const e = edges[i], w = was.rows[i];
      if (w !== e) {
        if (w.id !== e.id) same = false;
        else rows.push(e.id);
        continue;
      }
      if (was.parts[i] !== parts[i]) (sameFloats(was.parts[i], parts[i]) ? moved : rows).push(e.id);
      else if (was.speedParts?.[i] !== speedParts?.[i]) moved.push(e.id);
    }
    if (same) return rows.length > edges.length / 4 ? null : { rows, removed: [], moved, idx: was.idx };
  }
  let top = -1;
  for (const e of edges) if (e.id > top) top = e.id;
  const idx = new Int32Array(top + 1).fill(-1), rows: number[] = [], moved: number[] = [];
  let matched = 0;
  for (let i = 0; i < edges.length; i++) {
    const e = edges[i], j = e.id < was.idx.length ? was.idx[e.id] : -1, w = j >= 0 ? was.rows[j] : undefined;
    idx[e.id] = i;
    if (w) matched++;
    if (w !== e) { rows.push(e.id); continue; }
    if (was.parts[j] !== parts[i]) (sameFloats(was.parts[j], parts[i]) ? moved : rows).push(e.id);
    else if (was.speedParts?.[j] !== speedParts?.[i]) moved.push(e.id);
  }
  const removed: ClockEdge[] = [];
  if (matched < was.rows.length) for (const e of was.rows) if (e.id > top || idx[e.id] < 0) removed.push(e);
  if (rows.length + removed.length > edges.length / 4 || moved.length > edges.length / 2) return null;
  return { rows, removed, moved, idx };
}

/** T-4153: the edges whose piece of track may differ from the last build's: those that changed, those at a node whose
 * edges changed (T-3120: what holds a single track's shifted end off its line is there, `heldAt`), and those whose single
 * track's split changed; T-5418b: and every piece of a run (`ClockEdge.run`) whose end piece is one of those, as what
 * holds it is at the run's ends */
export function edgePieceDirty(diff: EdgeDiff, side: EdgeSide, wasSplits: ReturnType<typeof singleSplitEnds>, splits: ReturnType<typeof singleSplitEnds>, edges: readonly ClockEdge[]): Set<number> {
  const out = new Set<number>(diff.rows);
  for (const id of diff.moved) out.add(id);
  const atNode = (n: number) => { for (const id of side.at.get(n)?.ids ?? []) out.add(id); };
  if (side.touched) for (const n of side.touched) atNode(n);
  if (splits !== wasSplits) {
    for (const [id, v] of splits.ends) {
      const w = wasSplits.ends.get(id);
      if (!w || w.length !== v.length || v.some((x, k) => x.a !== w[k].a || x.p !== w[k].p || x.lead !== w[k].lead)) out.add(id);
    }
    for (const id of wasSplits.ends.keys()) if (!splits.ends.has(id)) out.add(id);
    for (const [a, b] of [[splits.stations, wasSplits.stations], [wasSplits.stations, splits.stations], [splits.full, wasSplits.full], [wasSplits.full, splits.full]]) for (const n of a) if (!b.has(n)) atNode(n);
  }
  // (a run's end pieces are dirty by the rules above whenever what holds the run changes: one pass is enough)
  if (out.size) for (const e of edges) if (e.run && (out.has(e.run[2]) || out.has(e.run[4]))) out.add(e.id);
  return out;
}

/** Each edge id's index in `edges`, -1 for none. */
export function edgeIndex(edges: readonly ClockEdge[]): Int32Array {
  let top = -1;
  for (const e of edges) if (e.id > top) top = e.id;
  const idx = new Int32Array(top + 1).fill(-1);
  edges.forEach((e, i) => { idx[e.id] = i; });
  return idx;
}

/** The edges' ids in drawing order: built track first, then blueprint, each in edge order (T-695). */
export function drawOrder(edges: readonly ClockEdge[]): number[] {
  const out: number[] = [];
  for (const e of edges) if (e.built) out.push(e.id);
  for (const e of edges) if (!e.built) out.push(e.id);
  return out;
}

/** T-4291: an edges' points map (`NetworkBuffers.edgePts`) made from an earlier build's, `base`, with only `ids` set again
 * (each map is new once anything in it changes, and never changed after), so the post finds the points that changed since
 * the map it last posted by these links (`pointsSetSince`) */
export const ptsFrom = new WeakMap<ReadonlyMap<number, Float32Array>, { base: ReadonlyMap<number, Float32Array>; ids: number[] }>();
/** the ids whose points may differ between `pts` and the earlier `was`, or null when `pts` is not made from `was` by
 * links (a whole build, an anchor move) */
export function pointsSetSince(pts: ReadonlyMap<number, Float32Array>, was: ReadonlyMap<number, Float32Array>): number[] | null {
  const out: number[] = [];
  for (let m = pts, k = 0; m !== was; k++) {
    const f = ptsFrom.get(m);
    if (!f || k > 64) return null;
    for (const id of f.ids) out.push(id);
    m = f.base;
  }
  return out;
}

/** T-5146: `edgeDraw` lineage for O(|dirty|) incremental posting, mirroring `ptsFrom`/`pointsSetSince`. */
export const drawFrom = new WeakMap<ReadonlyMap<number, DrawnEdge>, { base: ReadonlyMap<number, DrawnEdge>; ids: number[] }>();
export function drawSetSince(draw: ReadonlyMap<number, DrawnEdge>, was: ReadonlyMap<number, DrawnEdge>): number[] | null {
  const out: number[] = [];
  for (let m = draw, k = 0; m !== was; k++) {
    const f = drawFrom.get(m);
    if (!f || k > 64) return null;
    for (const id of f.ids) out.push(id);
    m = f.base;
  }
  return out;
}

export interface LoopKept {
  side: EdgeSide;
  splits: ReturnType<typeof singleSplitEnds>;
  split?: SplitState;
  edgePts: Map<number, Float32Array>;
  edgeDraw: Map<number, DrawnEdge>;
  splitEdge: Set<number>;
  trackOrder: number[];
  ramps: number[];
}

export interface EdgesBuildResult {
  dirty: Set<number> | null;
  loopSame: boolean;
  edgePts: Map<number, Float32Array>;
  edgeDraw: Map<number, DrawnEdge>;
  splitEdge: Set<number>;
  trackOrder: number[];
  ramps: number[];
  fresh: Set<number>;
  gone: Set<number>;
  rowsNew: Set<number>;
  edgesSeen: Map<number, EdgeEntry>;
  keptEdge: (id: number) => boolean;
  sameEdge: (id: number) => boolean;
}

/** Build or incrementally patch track edge pieces (`networkSteps` edges stage). */
export function buildEdges(
  s: ClockState,
  parts: readonly Float32Array[],
  speedParts: readonly (ArrayLike<number> | undefined)[] | undefined,
  cacheEdges: Map<number, EdgeEntry>,
  kept0: LoopKept | null,
  diff: EdgeDiff | null,
  side: EdgeSide,
  splits: ReturnType<typeof singleSplitEnds>,
  endsAt: { get(n: number): { i: number; fromA: boolean }[] | undefined; index?(id: number): number | undefined },
): EdgesBuildResult {
  // the pieces of track: worked out again only where an edge, its ends' tracks, its splits or its legs' shifts changed
  // (`edgePieceDirty`), the rest as the last build left them; all of them as they were, points, order and marks too,
  // when none did (`loopSame`)
  const dirty = diff && kept0 ? edgePieceDirty(diff, side, kept0.splits, splits, s.edges) : null;
  const loopSame = !!dirty && !dirty.size && !diff!.removed.length;
  let edgePts: Map<number, Float32Array>, edgeDraw: Map<number, DrawnEdge>, splitEdge: Set<number>, trackOrder: number[], ramps: number[];
  /** the pieces of track made again (every one not in it is the last build's) */
  const fresh = new Set<number>();
  const gone = new Set(diff?.removed.map((e) => e.id));
  const keptEdge = (id: number) => !fresh.has(id) && (diff ? !gone.has(id) : edgesSeen.has(id));
  /** an edge whose row (its length, whether built) is as in the last build, and its piece of track too */
  const rowsNew = new Set(diff?.rows);
  const sameEdge = (id: number) => !!diff && keptEdge(id) && !rowsNew.has(id);
  /** per edge id: its piece (`EdgeEntry`, whose points and lanes its track and lines are drawn with); copied before
   * any piece is replaced, while it is the cache's own */
  let edgesSeen: Map<number, EdgeEntry>;
  let seenOwn = !loopSame;
  /** `edgesSeen` with `id`'s piece replaced (copied first while the cache's own) */
  const putEdge = (id: number, c: EdgeEntry) => {
    if (!seenOwn) { edgesSeen = new Map(edgesSeen); seenOwn = true; }
    edgesSeen.set(id, c);
  };
  /** the piece of the edge at index `i` */
  const piece = (i: number): EdgeEntry => {
    const e = s.edges[i];
    const given = parts[i];
    const sg: ArrayLike<number> | undefined = speedParts?.[i];
    const planned = e.planned ?? NO_TRACKS, plannedKey = planned.join(",");
    // T-4828, T-4865, T-5343: tracks pushed apart at a station or wider than 4 m (base or tapered end) draw a double track by track
    const spread = e.kind === 4 ? NO_TRACKS : e.spread ?? NO_TRACKS;
    const eases = e.kind === 4 ? NO_TRACKS : e.eases ?? NO_TRACKS;
    // each track at its own offset (T-3955); a busway is one road, never two tracks parting
    const split = e.tracks === 1 ? splits.ends.get(e.id) ?? null : null;
    const own = [e.a, e.b].flatMap((x, k) => (e.tracks > 1 && (splits.stations.has(x) || splits.full.has(x)) ? [k] : []));
    const offs = e.kind === 4 ? [0, 0, 0] : own.length ? ownAt(offsetsOf(e), own) : offsetsOf(e);
    const apart = e.tracks === 2 && (!!e.ways || planned.length > 0 || spread.length > 0 || eases.length > 0 || isWideDouble(e.tracks, offs)) && e.kind !== 4;
    const flags = (e.built ? 0 : F_BLUEPRINT | (e.off ? F_OFF : 0)) | (e.hsr ? F_HSR : 0) | (e.kind ? F_TRAM : 0) | (e.kind === 4 ? F_BUSWAY : 0) | (e.tracks === 1 && splits.ends.has(e.id) ? F_SPLIT : 0) | ((e.tracks > 2 || apart) && e.kind !== 4 ? F_MEMBER : 0);
    const held = e.kind !== 4 ? heldAt(i, s.edges, parts, endsAt) : null, hk = heldKey(held);
    const splitKey = split ? `${e.lengthM}|` + split.map((x) => `${+x.a},${x.p},${x.lead}`).join("|") : "";
    // T-4085: a track still in the blueprint on constructed track is drawn on its own, as blueprint
    const flagsOf = (t: number) => (planned.includes(t) ? flags | F_BLUEPRINT : flags);
    let c = cacheEdges.get(e.id);
    if (c && c.a === e.a && c.b === e.b && c.flags === flags && c.apart === apart && c.planned === plannedKey && sameArray(c.offs, offs) && sameArray(c.spread, spread) && sameArray(c.eases, eases) && c.held === hk && c.split === splitKey && (c.given === given || sameFloats(c.pts, given))) {
      if (c.given !== given) c = { ...c, given };
    } else {
      netWork.edges++;
      fresh.add(e.id);
      // T-4187: the clock worker's own points, kept as they are when the piece is first made, but a new array whenever it is
      // made again (as when each piece copied them), so what reads them by identity (the bands, the facilities) sees the
      // piece changed, and never an array it saw before (review23: one a dropped build had)
      const ownPts = c ? given.slice() : given;
      const tp = trackPoints(ownPts, offs, held ?? undefined, apart, spread, eases);
      const sp = split ? splitPoints(tp.lpts, split, e.lengthM) : null;
      // `lp.src` per segment of `lp.lpts`: the segment of the given points it lies on
      const lp: LanePoints = sp ? { ...sp, src: tp.src || sp.src ? Array.from({ length: sp.lpts.length / 3 - 1 }, (_, j) => { const k = sp.src ? sp.src[j] : j; return tp.src ? tp.src[k] ?? 0 : k; }) : null } : tp;
      const b = new StrokeBuilder(false, MIN_SEG_M, true), from: number[] = [];
      b.add(lp.lpts, TRACK, e.id, flagsOf(0), false, 0, undefined, lp.lane, undefined, undefined, from);
      // (T-4085: a track still in the blueprint has its own flags, so the piece keeps them per segment, `TrackStrokes.flags`)
      const segFlags: number[] | null = planned.length ? new Array(b.count).fill(flagsOf(0)) : null;
      // each stroke segment's segment of the edge's given points, for its speed
      const src = from.length === lp.lpts.length / 3 - 1 && !lp.more ? lp.src : from.map((k) => (lp.src ? lp.src[k] : k));
      for (const [j, m] of (lp.more ?? []).entries()) {
        const f: number[] = [];
        b.add(m.pts, TRACK, e.id, flagsOf(j + 1), false, 0, undefined, 0, undefined, undefined, f);
        src!.push(...f.map((k) => m.src[k] ?? 0));
        if (segFlags) while (segFlags.length < b.count) segFlags.push(flagsOf(j + 1));
      }
      const ramps: number[] = [];
      rampMarks(centerLineOf(tp, offs), e.built ? 0 : 1, ramps, e.tracks >= 2 ? 2 : 1, e.kind ? 1 : e.hsr ? 2 : 0);
      const kt = b.keepTrack(), strokes: TrackStrokes = segFlags ? { ...kt.strokes, flags: Float32Array.from(segFlags) } : kt.strokes;
      c = { given, pts: ownPts, edge: e.id, colour: TRACK, a: e.a, b: e.b, flags, offs, apart, spread, eases, planned: plannedKey, held: hk, split: splitKey, ...lp, src, strokes, ramps: ramps.length ? ramps : NO_RAMPS, speedGiven: sg, vmin: e.vminKmh, speed: speedsOf(src, kt.speed), train: NO_TRAIN };
    }
    if (c.speedGiven !== sg || (!sg && c.vmin !== e.vminKmh) || c.speed.length !== c.strokes.count) {
      const speed = speedsOf(c.src, new Float32Array(c.strokes.count));
      c = sameFloats(speed, c.speed) ? { ...c, speedGiven: sg, vmin: e.vminKmh } : { ...c, speedGiven: sg, vmin: e.vminKmh, speed };
    }
    return c;
    /** per segment of a piece's strokes (`src`: the segment of the given points each is on), its speed limit */
    function speedsOf(src: number[] | null, into: Float32Array): Float32Array {
      for (let j = 0; j < into.length; j++) {
        const k = src ? src[j] : j;
        into[j] = sg ? (sg[k] ?? 0) : e.vminKmh;
      }
      return into;
    }
  };
  if (loopSame) {
    ({ edgePts, edgeDraw, splitEdge, trackOrder, ramps } = kept0!);
    edgesSeen = cacheEdges;
  } else if (dirty) {
    seenOwn = false;
    // (each of the last build's maps copied only once something in it changes)
    edgesSeen = cacheEdges;
    ({ edgePts, edgeDraw, splitEdge } = kept0!);
    let ptsOwn = false, drawOwn = false, splitOwn = false;
    // (T-4153: with rows changed the points map is laid out again in drawing order below, so it is not copied first)
    const reorder = diff!.rows.length > 0 || diff!.removed.length > 0;
    const ownPts = () => { if (!ptsOwn) { edgePts = new Map(edgePts); ptsOwn = true; } return edgePts; };
    const ownDraw = () => { if (!drawOwn) { edgeDraw = new Map(edgeDraw); drawOwn = true; } return edgeDraw; };
    const ownSplit = () => { if (!splitOwn) { splitEdge = new Set(splitEdge); splitOwn = true; } return splitEdge; };
    for (const e of diff!.removed) {
      if (!seenOwn) { edgesSeen = new Map(edgesSeen); seenOwn = true; }
      edgesSeen.delete(e.id);
      if (edgeDraw.has(e.id)) ownDraw().delete(e.id);
      if (splitEdge.has(e.id)) ownSplit().delete(e.id);
    }
    let rampsSame = !diff!.removed.length;
    for (const id of dirty) {
      const i = diff!.idx[id];
      if (i === undefined || i < 0) continue;
      const was = cacheEdges.get(id), c = piece(i);
      if (c.ramps !== was?.ramps) rampsSame = false;
      if (c !== was) putEdge(id, c);
      if (c.lpts !== was?.lpts || c.more !== was?.more || c.lane !== was?.lane || c.offs !== was?.offs) {
        const d = drawnOf(c);
        if (d) ownDraw().set(id, d);
        else if (edgeDraw.has(id)) ownDraw().delete(id);
      }
      if (!reorder && c.pts !== edgePts.get(id)) ownPts().set(id, c.pts);
      if (splitEdge.has(id) !== ((c.flags & F_SPLIT) !== 0)) {
        if (c.flags & F_SPLIT) ownSplit().add(id);
        else ownSplit().delete(id);
      }
    }
    // (the drawing order is the edges' own, built first, so it holds while no row did)
    trackOrder = reorder ? drawOrder(s.edges) : kept0!.trackOrder;
    // (T-4153: rows changed in place, none came, went or was built: the same order)
    if (trackOrder !== kept0!.trackOrder && sameArray(trackOrder, kept0!.trackOrder)) trackOrder = kept0!.trackOrder;
    // (in drawing order, as a whole build makes it)
    if (trackOrder !== kept0!.trackOrder) {
      const m = new Map<number, Float32Array>();
      for (let k = 0; k < trackOrder.length; k++) { const id = trackOrder[k]; m.set(id, edgesSeen.get(id)!.pts); }
      edgePts = m;
    } else if (reorder) {
      // (the same order: the kept map with the pieces made again)
      for (const id of dirty) { const c = edgesSeen.get(id); if (c && c.pts !== edgePts.get(id)) ownPts().set(id, c.pts); }
    }
    // (T-4291: a map made from the last build's names the only ids whose points can differ, for the post)
    if (edgePts !== kept0!.edgePts) ptsFrom.set(edgePts, { base: kept0!.edgePts, ids: [...dirty] });
    if (edgeDraw !== kept0!.edgeDraw) drawFrom.set(edgeDraw, { base: kept0!.edgeDraw, ids: [...dirty, ...diff!.removed.map((e) => e.id)] });
    if (rampsSame && trackOrder === kept0!.trackOrder) ramps = kept0!.ramps;
    else {
      ramps = [];
      for (let k = 0; k < trackOrder.length; k++) {
        const r = edgesSeen.get(trackOrder[k])!.ramps;
        for (let q = 0; q < r.length; q++) ramps.push(r[q]);
      }
    }
  } else {
    edgePts = new Map();
    edgeDraw = new Map();
    splitEdge = new Set();
    trackOrder = drawOrder(s.edges);
    ramps = [];
    edgesSeen = new Map();
    // (built track first, so blueprint is drawn over it and picked first where they overlap, as the station tool
    // prefers it, T-695)
    for (const built of [true, false]) s.edges.forEach((e, i) => {
      if (e.built !== built) return;
      const c = piece(i);
      if (c.flags & F_SPLIT) splitEdge.add(e.id);
      edgesSeen.set(e.id, c);
      edgePts.set(e.id, c.pts);
      const d = drawnOf(c);
      if (d) edgeDraw.set(e.id, d);
      for (const v of c.ramps) ramps.push(v);
    });
  }
  return { dirty, loopSame, edgePts, edgeDraw, splitEdge, trackOrder, ramps, fresh, gone, rowsNew, edgesSeen, keptEdge, sameEdge };
}
