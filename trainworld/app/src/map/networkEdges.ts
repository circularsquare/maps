// Worker-only track edge piece builder, edge diffing/patching,
// and shared network build diagnostics (`netWork`, `netLaps`). Extracted from `network.ts`.

import { kindOf, trackLook as kindLook } from "../game/trackKinds";
import { LANE_ONE } from "./networkTypes";
import type { ClockEdge, ClockState, EdgeRails } from "../workers/protocol";
import { axisAngle } from "./bandConstants";
import { anchor, kAtY, WORLD_ANCHOR, type Anchor, type Pts } from "./geo";
import { rampMarks } from "./markData";
import {
  DrawMap,
  patchEdgeMap,
  F_BLUEPRINT,
  F_FADED,
  F_OFF,
  F_SPLIT,
  LOOK_MASK, RAIL_MASK, railFlags,
  MIN_SEG_M,
  TRACK,
  lookFlags,
  pairLook,
  type DrawnEdge,
  type TrackStrokes,
} from "./networkTypes";
import { trackLook } from "../game/trackShare";
import { singleSplitEnds, splitValue, type SplitEnd, type SplitState } from "./terminalBays";
import {
  HALF_GAP_M,
  strokeLook,
  NO_TRACKS,
  StrokeBuilder,
  offsetsOf,
  type LanePoints,
} from "./trackStrokes";
import { sameBytes, sameNumbers } from "../same";
import { reversed } from "./stationGeometry";
import { fractionAlong } from "./stationSnap";

/** checks/t4153-net.mjs --self-test=stations: a station's numbers kept unless its own node's row changed, which its check
 * must catch (a copy of a line changes the stops it serves) */
export let stationTrust = false;
export function stationSelfTest(on: boolean) { stationTrust = on; }
/** T-4153: per part of the last build, ms (for measuring the parts an edit's build still pays for) */
export const netLaps: Record<string, number> = {};
/** T-4153: per build, the pieces of track, lines, line samples, stations and line speeds worked out again (counts) */
export const netWork = { edges: 0, lines: 0, entries: 0, samples: 0, stations: 0, speeds: 0, side: "", entriesAll: 0, passMade: 0, passKept: 0, tables: 0, passMadeAll: 0, passKeptAll: 0, tablesAll: 0, laidAll: 0, speedsKept: 0, speedsMade: 0 };

/**
 * A track edge's piece of a build: its strokes, ramps and speeds. A new object whenever any of them
 * changes, so its identity says whether its segments are as in the build before (T-1028).
 */
export interface EdgeEntry extends LanePoints<Float64Array> {
  /** the points as given (the clock worker's own array, the same object while the edge is unchanged) */
  given: Float64Array;
  /** the points it was made from, kept while later given arrays hold the same points: T-4187: `given` as it was (the clock
   * worker never changes such an array), or a copy when the piece is made again from the array it was made from */
  pts: Float64Array;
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
  /** Whether this piece's strokes are drawn track by track (with per-rail flags). */
  trackByTrack: boolean;
  /** T-4828: its tracks pushed apart at stations (`ClockEdge.spread`); NO_TRACKS for none */
  spread: readonly number[];
  /** T-5473, T-5837: the sim's rails it was made from (`ClockRender.edgeRails`), each track's points in id order, and
   * `order`: per slot from the left looking a to b, its index in `rails` */
  railsGiven: EdgeRails | undefined;
  rails: Float64Array[];
  order: number[];
  /** T-4085: its tracks drawn as blueprint on constructed track (`ClockEdge.planned`) as a key, "" for none */
  planned: string;
  /** T-6137: each slot's Direction-view look (`trackLook`) as a key, "" for busways */
  looks: string;
  /** T-3212: its `SplitEnd`s and length as a key, "" for none */
  split: string;
  /** T-4677: a double drawn as one stroke, each track alone as `railLane` gives it, made when first asked */
  sides?: LanePoints<Float64Array>[];
  strokes: TrackStrokes;
  ramps: number[];
  /** the edge speeds given, and per segment of `strokes` its speed limit (`Strokes.speed`) */
  speedGiven: ArrayLike<number> | undefined;
  vmin: number;
  speed: Float32Array;
  /** per segment, `Strokes.trainSpeed`; `NO_TRAIN` for -1 at every one (no running line's train on it) */
  train: Float32Array;
}

/** T-5146, T-5837: an `EdgeEntry`'s sim rails in slot order for `NetworkBuffers.edgeDraw`, or null for a plain single
 * track on its centre line or a busway (`edgePts` alone). */
export function drawnOf(c: EdgeEntry): DrawnEdge<Float64Array> | null {
  if (c.rails.length === 1 && c.lane !== 0) return { rails: [c.lpts], order: [0], lane: c.lane };
  return drawnEdge(c.apart, c.pts, c.rails, c.order, c.more?.length ? 0 : c.lane, WORLD_ANCHOR);
}

/** T-4187: `EdgeEntry.train` of a piece no train runs over, and `ramps` of one with none, shared */
export const NO_TRAIN = new Float32Array(0);
export const NO_RAMPS = Object.freeze([]) as unknown as number[];

/** T-4677, T-5473: track `t` of piece `ec` alone as the sim draws it, as a line's ribbon is drawn along it alone (a
 * double drawn as one stroke, a stub's own track) */
export function railLane(ec: EdgeEntry, t: number): LanePoints<Float64Array> {
  const s = (ec.sides ??= []);
  return (s[t] ??= { lpts: ec.rails[t] ?? ec.rails[0] ?? ec.lpts, lane: 0, src: null });
}

/** T-4034, T-5473: track `t` of a piece drawn track by track (`LanePoints.more`) as the sim draws it, or null where the
 * piece is drawn as one stroke. */
export function ownRail(ec: EdgeEntry | undefined, t: number | undefined): LanePoints<Float64Array> | null {
  return ec?.more?.length && t !== undefined && t >= 0 && t <= ec.more.length ? railLane(ec, t) : null;
}

export type SlotRails = Pick<ReadonlyMap<number, { pts: Pts; rails: Pts[] }>, "get">;
/** T-5473: per segment of `pts` (a polyline along centre line `given`, a to b), the segment of `given` it lies on, found
 * walking both along together; null where `pts` is `given` */
function segsOn(given: Pts, pts: Pts): number[] | null {
  if (pts === given) return null;
  const n = given.length / 3, m = pts.length / 3, out: number[] = [];
  let k = 0;
  const d2 = (j: number, x: number, y: number) => {
    const ax = given[j * 3], ay = given[j * 3 + 1], dx = given[j * 3 + 3] - ax, dy = given[j * 3 + 4] - ay, l2 = dx * dx + dy * dy;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / l2)) : 0;
    return (ax + dx * t - x) ** 2 + (ay + dy * t - y) ** 2;
  };
  for (let i = 0; i + 1 < m; i++) {
    const x = (pts[i * 3] + pts[i * 3 + 3]) / 2, y = (pts[i * 3 + 1] + pts[i * 3 + 4]) / 2;
    while (k + 2 < n && d2(k + 1, x, y) <= d2(k, x, y)) k++;
    out.push(k);
  }
  return out;
}

/** Whether polylines `a` and `b` (x, y, z triples) lie within `tol` local units of each other point by point. */
const near = (a: Pts, b: Pts, tol: number) => {
  if (a.length !== b.length) return false;
  for (let k = 0; k < a.length; k += 3) if (Math.abs(a[k] - b[k]) > tol || Math.abs(a[k + 1] - b[k + 1]) > tol) return false;
  return true;
};

/** Whether a 2-track piece is drawn track by track instead of as one double stroke for its ways, planned tracks or
 * station pushes; two rails too far apart for one stroke are refused by `pairLane` alone. */
export function isApart(e: Pick<ClockEdge, "tracks" | "kind" | "ways" | "planned" | "spread">): boolean {
  return e.tracks === 2 && e.kind !== 4 && (!!e.ways || (e.planned?.length ?? 0) > 0 || (e.spread?.length ?? 0) > 0);
}

/** Per-vertex or uniform lane width (0..255) for two paired rails, optionally filling their midpoint into `mid`; null
 * when the two rails cannot be paired as one double stroke (different vertex counts or gap wider than 4 m). */
function pairLane(p: Pts, q: Pts, frame: Anchor, mid?: Pts, across?: Float32Array): number | Uint8Array | null {
  if (p.length !== q.length) return null;
  const n = p.length / 3, lane = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const my = (p[i * 3 + 1] + q[i * 3 + 1]) / 2;
    if (mid) for (let c = 0; c < 3; c++) mid[i * 3 + c] = (p[i * 3 + c] + q[i * 3 + c]) / 2;
    const dx = p[i * 3] - q[i * 3], dy = p[i * 3 + 1] - q[i * 3 + 1];
    if (across) across[i] = axisAngle(dx, dy);
    const gap = Math.hypot(dx, dy) / kAtY(my, frame);
    // (vertices not across from each other are on different chainages: averaging them would cut corners)
    if (gap > 2 * HALF_GAP_M + 0.05) return null;
    lane[i] = Math.round(LANE_ONE * Math.max(0, Math.min(1, gap / (2 * HALF_GAP_M))));
  }
  return lane.every((v) => v === lane[0]) ? lane[0] : lane;
}

/** T-5837: build a piece's `DrawnEdge` from its sim rails (one rule shared by `drawnOf` and `clockPatch.ts`). */
export function drawnEdge<P extends Pts>(
  apart: boolean,
  given: P,
  rails: P[],
  order: number[],
  knownLane?: number | Uint8Array,
  frame = anchor(),
): DrawnEdge<P> | null {
  if (!rails.length) return null;
  if (rails.length === 1) {
    if (rails[0] === given) return null;
    const tol = 1e-3 * kAtY(given[1] ?? 0, frame);
    return near(rails[0], given, tol) ? null : { rails: [rails[0]], order: [0], lane: 0 };
  }
  const lane = knownLane !== undefined ? knownLane : (rails.length === 2 && !apart ? (pairLane(rails[0], rails[1], frame) ?? 0) : 0);
  return { rails: order.map((t) => rails[t]), order, lane };
}

/**
 * T-5473: a piece's points as drawn from its tracks as the sim draws them (`rails`, `ClockRender.edgeRails`): one track
 * on its rail, two as one stroke at their middle with their gap as its `Strokes.lane` (unless `apart`, or the sim's two
 * rails are not laid point for point), more each on its own (`LanePoints.more`). The points as given where the rails
 * lie on them (single on its centre line, double 2 m either side all along).
 */
function railPoints(given: Float64Array, tracks: Float64Array[], apart: boolean): LanePoints<Float64Array> {
  const tol = 1e-3 * kAtY(given[1] ?? 0, WORLD_ANCHOR);
  if (tracks.length === 1) return near(tracks[0], given, tol) ? { lpts: given, lane: 0, src: null } : { lpts: tracks[0], lane: 0, src: segsOn(given, tracks[0]) };
  if (tracks.length === 2 && !apart && tracks[0].length === tracks[1].length) {
    const mid = new Float64Array(tracks[0].length), across = new Float32Array(mid.length / 3);
    const lane = pairLane(tracks[0], tracks[1], WORLD_ANCHOR, mid, across);
    if (lane !== null) {
      if (near(mid, given, tol) && lane === LANE_ONE) return { lpts: given, lane, across, src: null };
      return { lpts: mid, lane, across, src: segsOn(given, mid) };
    }
  }
  return { lpts: tracks[0], lane: 0, src: segsOn(given, tracks[0]), more: tracks.slice(1).map((pts) => ({ pts, src: segsOn(given, pts) ?? Array.from({ length: pts.length / 3 - 1 }, (_, k) => k) })) };
}

/** T-5247: the middle of a piece's outermost tracks as drawn, for its ramp marks; its stroke where it is one */
function middleOf(lp: LanePoints<Float64Array>, order: readonly number[]): Float64Array {
  if (!lp.more?.length) return lp.lpts;
  const at = (t: number) => (t === 0 ? lp.lpts : lp.more![t - 1].pts);
  const a = at(order[0]), b = at(order[order.length - 1]);
  if (a === b || a.length !== b.length) return a;
  const out = new Float64Array(a.length);
  for (let k = 0; k < a.length; k += 3) (out[k] = (a[k] + b[k]) / 2), (out[k + 1] = (a[k + 1] + b[k + 1]) / 2), (out[k + 2] = a[k + 2]);
  return out;
}

/**
 * T-3212: single track's points with its splits at stations (`singleSplitEnds`), the edge `lenM`
 * m long: a point at each split's platform end and every ~10 m along its ease, so the drawn ease
 * is smooth (the stroke shader takes lanes straight between points).
 */
export function splitPoints(pts: Float64Array, split: readonly SplitEnd[], lenM: number): LanePoints<Float64Array> {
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
  const value = (d: number) => Math.round(LANE_ONE * splitValue(split, (d / len) * lenM, lenM));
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
  return { lpts: new Float64Array(out), lane: new Uint8Array(lane), src };
}

/** Cut polyline `pts` (x, y, z triples) and optional per-point `lane` to fraction `[w0, w1]` of its length. */
function cutPoints(pts: Float64Array, w0: number, w1: number, lane: number | Uint8Array = 0): { pts: Float64Array; lane: number | Uint8Array } {
  const n = pts.length / 3;
  if ((w0 <= 0 && w1 >= 1) || n < 2) return { pts, lane };
  if (w0 >= w1 - 1e-6) return { pts: new Float64Array(0), lane: typeof lane === "number" ? lane : new Uint8Array(0) };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const s0 = Math.max(0, w0) * at[n - 1], s1 = Math.max(s0, Math.min(1, w1) * at[n - 1]);
  const out: number[] = [], ln: number[] = [];
  const put = (k: number, f: number) => {
    const j = k + 1;
    for (let c = 0; c < 3; c++) out.push(pts[k * 3 + c] + (pts[j * 3 + c] - pts[k * 3 + c]) * f);
    if (typeof lane !== "number") ln.push(Math.round(lane[k] + (lane[j] - lane[k]) * f));
  };
  const fOn = (k: number, s: number) => (at[k + 1] > at[k] ? Math.min(1, Math.max(0, (s - at[k]) / (at[k + 1] - at[k]))) : 0);
  let k = 0;
  while (k < n - 2 && at[k + 1] <= s0) k++;
  put(k, fOn(k, s0));
  for (; k < n - 2 && at[k + 1] < s1; k++) put(k, 1);
  put(k, fOn(k, s1));
  return { pts: Float64Array.from(out), lane: typeof lane === "number" ? lane : Uint8Array.from(ln) };
}

/** T-4153: a node's edges (ids and rows, in edge order, an edge ending there twice listed twice) and what they make it */
export interface NodeEnds {
  ids: number[];
  /** the edges its place is taken from: the last built one in edge order (the last where none is), and the last not
   * built, which a pending move puts elsewhere */
  last: ClockEdge;
  lastPlan: ClockEdge;
  single: number;
  double: number;
  joined: boolean;
}
export function nodeEnds(node: number, ids: number[], rows: ReadonlyMap<number, ClockEdge>): NodeEnds {
  let single = 0, double = 0, joined = false, built: ClockEdge | undefined, plan: ClockEdge | undefined;
  for (const id of ids) {
    const e = rows.get(id)!;
    if (e.built) built = e; else plan = e;
    if (e.tracks === 1) {
      single++;
      if ((e.a === node && (e.join & 3)) || (e.b === node && ((e.join >> 2) & 3))) joined = true;
    } else if (e.tracks === 2) double++;
  }
  return { ids, last: (built ?? plan)!, lastPlan: (plan ?? built)!, single, double, joined };
}

/** T-4153: what a build reads of the edges alone (their rows and given points). Rows are kept by identity while
 * unchanged (workers/stateRows.ts), so it is kept while every row and points are, and patched at the nodes of an edge
 * that changed (`patchSide`). */
export interface EdgeSide {
  /** each edge's row, by id */
  edgeEnds: Map<number, ClockEdge>;
  /** each node's edges */
  at: Map<number, NodeEnds>;
  /** the last build's edges as given (rows, points, speeds), and each id's index in them; the current build's once it
   * finishes */
  input: { rows: readonly ClockEdge[]; parts: readonly Float64Array[]; speedParts: readonly (ArrayLike<number> | undefined)[] | undefined; rails: readonly (EdgeRails | undefined)[] | undefined; idx: Int32Array };
  /** the nodes it was patched at, from the build before's side; none when made whole */
  touched?: Set<number>;
}
const noInput: EdgeSide["input"] = { rows: [], parts: [], speedParts: undefined, rails: undefined, idx: new Int32Array(0) };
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
  return { edgeEnds, at, input: noInput };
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
  return { edgeEnds, at, input: noInput, touched };
}

/** T-4153: how the edges differ from the last build's: `rows`, ids whose row is new or whose points' numbers changed;
 * `removed`, the last build's rows of ids gone; `moved`, ids whose points, speeds or (T-5473) rails are new arrays
 * (perhaps of the same numbers), rows the same; `idx`, each id's index now. Null when so many changed that a whole
 * build is quicker. */
export interface EdgeDiff { rows: number[]; removed: ClockEdge[]; moved: number[]; idx: Int32Array }
export function edgeDiff(prev: EdgeSide, edges: readonly ClockEdge[], parts: readonly Float64Array[], speedParts: readonly (ArrayLike<number> | undefined)[] | undefined, rails?: readonly (EdgeRails | undefined)[]): EdgeDiff | null {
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
      if (was.parts[i] !== parts[i]) (sameBytes(was.parts[i], parts[i]) ? moved : rows).push(e.id);
      else if (was.speedParts?.[i] !== speedParts?.[i] || was.rails?.[i] !== rails?.[i]) moved.push(e.id);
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
    if (was.parts[j] !== parts[i]) (sameBytes(was.parts[j], parts[i]) ? moved : rows).push(e.id);
    else if (was.speedParts?.[j] !== speedParts?.[i] || was.rails?.[j] !== rails?.[i]) moved.push(e.id);
  }
  const removed: ClockEdge[] = [];
  if (matched < was.rows.length) for (const e of was.rows) if (e.id > top || idx[e.id] < 0) removed.push(e);
  if (rows.length + removed.length > edges.length / 4 || moved.length > edges.length / 2) return null;
  return { rows, removed, moved, idx };
}

/** T-4153: the edges whose piece of track may differ from the last build's: those that changed (T-5473: their rails
 * too), those at a node whose edges changed, and those whose single track's split changed */
export function edgePieceDirty(diff: EdgeDiff, side: EdgeSide, wasSplits: ReturnType<typeof singleSplitEnds>, splits: ReturnType<typeof singleSplitEnds>): Set<number> {
  const out = new Set<number>(diff.rows);
  for (const id of diff.moved) out.add(id);
  const atNode = (n: number) => { for (const id of side.at.get(n)?.ids ?? []) out.add(id); };
  if ((diff.rows.length || diff.removed.length) && side.touched) for (const n of side.touched) atNode(n);
  if (splits !== wasSplits) {
    for (const [id, v] of splits.ends) {
      const w = wasSplits.ends.get(id);
      if (!w || w.length !== v.length || v.some((x, k) => x.a !== w[k].a || x.p !== w[k].p || x.lead !== w[k].lead)) out.add(id);
    }
    for (const id of wasSplits.ends.keys()) if (!splits.ends.has(id)) out.add(id);
    for (const [a, b] of [[splits.stations, wasSplits.stations], [wasSplits.stations, splits.stations], [splits.full, wasSplits.full], [wasSplits.full, splits.full]]) for (const n of a) if (!b.has(n)) atNode(n);
  }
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

/** The edges' ids in drawing order: built busways, so other track draws over them, then the rest of the built track,
 * then blueprints (T-695). */
export function drawOrder(edges: readonly ClockEdge[]): number[] {
  const out: number[] = [];
  for (const e of edges) if (e.built && e.kind === 4) out.push(e.id);
  for (const e of edges) if (e.built && e.kind !== 4) out.push(e.id);
  for (const e of edges) if (!e.built) out.push(e.id);
  return out;
}

/** T-4291: an edges' points map (`NetworkBuffers.edgePts`) made from an earlier build's, `base`, with only `ids` set again
 * (each map is new once anything in it changes, and never changed after), so the post finds the points that changed since
 * the map it last posted by these links (`pointsSetSince`) */
export const ptsFrom = new WeakMap<ReadonlyMap<number, Float64Array>, { base: ReadonlyMap<number, Float64Array>; ids: number[] }>();
/** the ids whose points may differ between `pts` and the earlier `was`, or null when `pts` is not made from `was` by
 * links (a whole build) */
export function pointsSetSince(pts: ReadonlyMap<number, Float64Array>, was: ReadonlyMap<number, Float64Array>): number[] | null {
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
export const drawFrom = new WeakMap<ReadonlyMap<number, DrawnEdge<Float64Array>>, { base: ReadonlyMap<number, DrawnEdge<Float64Array>>; ids: number[] }>();
export function drawSetSince(draw: ReadonlyMap<number, DrawnEdge<Float64Array>>, was: ReadonlyMap<number, DrawnEdge<Float64Array>>): number[] | null {
  const out: number[] = [];
  for (let m = draw, k = 0; m !== was; k++) {
    const f = drawFrom.get(m);
    if (!f || k > 64) return null;
    for (const id of f.ids) out.push(id);
    m = f.base;
  }
  return out;
}
/** `pts` and `draw` were posted, so no later post walks back past them: their own links go, and with them the older maps,
 * which each map's link would otherwise keep, one an edit */
export function cutEdgeLinks(pts: ReadonlyMap<number, Float64Array>, draw: ReadonlyMap<number, DrawnEdge<Float64Array>> | undefined) {
  ptsFrom.delete(pts);
  if (draw) drawFrom.delete(draw);
}

export interface LoopKept extends Pick<EdgesBuildResult, "edgePts" | "edgeDraw" | "ramps"> {
  side: EdgeSide;
  splits: ReturnType<typeof singleSplitEnds>;
  split?: SplitState;
  rightHand: boolean;
  splitEdge: Set<number>;
  trackOrder: number[];
}

export interface EdgesBuildResult {
  dirty: Set<number> | null;
  /** the edges whose piece may differ from the last build's or is gone, and the points that build had; undefined when built whole */
  changed?: { pts: ReadonlyMap<number, Float64Array>; edges: ReadonlySet<number> };
  loopSame: boolean;
  edgePts: Map<number, Float64Array>;
  edgeDraw: ReadonlyMap<number, DrawnEdge<Float64Array>>;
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
  parts: readonly Float64Array[],
  speedParts: readonly (ArrayLike<number> | undefined)[] | undefined,
  cacheEdges: Map<number, EdgeEntry>,
  kept0: LoopKept | null,
  diff: EdgeDiff | null,
  side: EdgeSide,
  splits: ReturnType<typeof singleSplitEnds>,
): EdgesBuildResult {
  // the pieces of track: worked out again only where an edge, its ends' tracks, its splits or its rails changed
  // (`edgePieceDirty`), the rest as the last build left them; all of them as they were, points, order and marks too,
  // when none did (`loopSame`)
  const railParts = s.render.edgeRails;
  const rightHand = s.rightHand !== false;
  const dirty = diff && kept0 && kept0.rightHand === rightHand ? edgePieceDirty(diff, side, kept0.splits, splits) : null;
  const loopSame = !!dirty && !dirty.size && !diff!.removed.length;
  let edgePts: Map<number, Float64Array>, edgeDraw: ReadonlyMap<number, DrawnEdge<Float64Array>>, splitEdge: Set<number>, trackOrder: number[], ramps: number[];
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
    // T-4828: tracks pushed apart at a station draw a double track by track (as do rails wider apart than one stroke, `pairLane`)
    const spread = e.kind === 4 ? NO_TRACKS : e.spread ?? NO_TRACKS;
    // each track as the sim draws it (T-5473); a busway is one road, never two tracks parting
    const split = e.tracks === 1 ? splits.ends.get(e.id) ?? null : null;
    const offs = e.kind === 4 ? [0, 0, 0] : offsetsOf(e);
    const railsGiven = e.kind === 4 ? undefined : railParts?.[i];
    const apart = isApart(e);
    const looks: number[] = [];
    if (e.kind !== 4) for (let slot = 0; slot < e.tracks; slot++) looks.push(trackLook(e, slot, rightHand));
    const looksKey = looks.join(",");
    const look = kindLook(e);
    const baseFlags = (e.built ? 0 : F_BLUEPRINT | (e.off ? F_OFF : 0)) | strokeLook(kindOf(e)) | (e.tracks === 1 && splits.ends.has(e.id) ? F_SPLIT : 0);
    const baseFlags0 = baseFlags | (planned.includes(0) ? F_BLUEPRINT : 0);
    const splitKey = split ? `${e.lengthM}|` + split.map((x) => `${+x.a},${x.p},${x.lead}`).join("|") : "";
    let c = cacheEdges.get(e.id);
    if (c && c.a === e.a && c.b === e.b && (c.flags & ~(LOOK_MASK | RAIL_MASK)) === baseFlags0 && c.apart === apart && c.planned === plannedKey && c.looks === looksKey && sameNumbers(c.offs, offs) && sameNumbers(c.spread, spread) && c.railsGiven === railsGiven && c.split === splitKey && (c.given === given || sameBytes(c.pts, given))) {
      if (c.given !== given) c = { ...c, given };
    } else {
      netWork.edges++;
      fresh.add(e.id);
      // T-4187: the clock worker's own points, kept as they are when the piece is first made, but a new array whenever it is
      // made again (as when each piece copied them), so what reads them by identity (the bands, the facilities) sees the
      // piece changed, and never an array it saw before (review23: one a dropped build had)
      const ownPts = c ? given.slice() : given;
      let rails: Float64Array[], order: number[];
      if (e.kind === 4) {
        rails = [ownPts];
        order = [0];
      } else if (railsGiven && railsGiven.tracks.length === e.tracks) {
        rails = railsGiven.tracks;
        order = railsGiven.order;
      } else {
        if (import.meta.env.DEV) console.error(`T-5837: piece ${e.id} missing sim rails (got ${railsGiven?.tracks.length ?? "none"}, expected ${e.tracks})`); // i18n-ignore: dev only
        rails = [ownPts];
        order = [0];
      }
      const tp = railPoints(ownPts, rails, apart);
      const sp = split ? splitPoints(tp.lpts, split, e.lengthM) : null;
      // `lp.src` per segment of `lp.lpts`: the segment of the given points it lies on
      const lp: LanePoints<Float64Array> = sp ? { ...sp, src: tp.src || sp.src ? Array.from({ length: sp.lpts.length / 3 - 1 }, (_, j) => { const k = sp.src ? sp.src[j] : j; return tp.src ? tp.src[k] ?? 0 : k; }) : null } : tp;
      const leads = railsGiven?.leads ?? [];
      const hasLeads = leads.some((p) => p.length >= 6);
      const closeWin: [number, number][] = rails.map(() => [0, 1]);
      let anyClosed = false;
      if (railsGiven && hasLeads) {
        for (let k = 0; k < leads.length; k++) {
          const p = leads[k], closeKey = railsGiven.leadClose[k];
          if (p.length < 6 || closeKey < 0) continue;
          const t = railsGiven.keys.indexOf(closeKey);
          if (t < 0 || t >= rails.length) continue;
          const f = fractionAlong(rails[t], p[p.length - 3], p[p.length - 2]);
          if (railsGiven.leadEnd[k] === 0) closeWin[t][0] = Math.max(closeWin[t][0], f);
          else closeWin[t][1] = Math.min(closeWin[t][1], f);
          anyClosed = true;
        }
      }
      // Keep `lp` whole for picks and `edgeDraw`; cut only the drawn strokes of closed track ends.
      let strokeLp = lp;
      if (anyClosed) {
        if (rails.length === 1) {
          const cut = cutPoints(lp.lpts, closeWin[0][0], closeWin[0][1], lp.lane);
          strokeLp = { lpts: cut.pts, lane: cut.lane, src: segsOn(ownPts, cut.pts) };
        } else {
          const cutRails = rails.map((r, t) => cutPoints(r, closeWin[t][0], closeWin[t][1]).pts);
          strokeLp = {
            lpts: cutRails[0],
            lane: 0,
            src: segsOn(ownPts, cutRails[0]),
            more: cutRails.slice(1).map((pts) => ({ pts, src: segsOn(ownPts, pts) ?? Array.from({ length: Math.max(0, pts.length / 3 - 1) }, (_, k) => k) })),
          };
        }
      }
      const trackByTrack = !!strokeLp.more?.length;
      let allLook = looks[0] ?? 0;
      for (let slot = 1; slot < looks.length; slot++) allLook = pairLook(allLook, looks[slot]);
      const railLook = (t: number) => {
        if (!looks.length) return 0;
        if (!trackByTrack) return looks.length === 2 ? lookFlags(looks[0], looks[1]) : lookFlags(allLook, allLook);
        const slot = order.indexOf(t);
        return lookFlags(allLook, slot >= 0 ? looks[slot] : allLook) | railFlags(slot + 1);
      };
      // T-4085, T-6137: per-rail flags (blueprint status and Direction-view look)
      const flagsOf = (t: number) => baseFlags | (planned.includes(t) ? F_BLUEPRINT : 0) | railLook(t);
      const f0 = flagsOf(0);
      const b = new StrokeBuilder(false, MIN_SEG_M, true), from: number[] = [];
      let wholeLen = 0;
      if (anyClosed || hasLeads) {
        for (let k = 3; k < lp.lpts.length; k += 3) wholeLen += Math.hypot(lp.lpts[k] - lp.lpts[k - 3], lp.lpts[k + 1] - lp.lpts[k - 2]);
      }
      if (strokeLp.lpts.length >= 6) {
        const dist0 = anyClosed ? fractionAlong(lp.lpts, strokeLp.lpts[0], strokeLp.lpts[1]) * wholeLen : 0;
        b.add(strokeLp.lpts, TRACK, e.id, f0, false, dist0, undefined, strokeLp.lane, from, strokeLp.across);
      }
      // per-segment flags kept whenever any rail's flags differ from rail 0's (`TrackStrokes.flags`)
      let segFlags: number[] | null = null;
      // each stroke segment's segment of the edge's given points, for its speed
      const src = from.length === strokeLp.lpts.length / 3 - 1 && !strokeLp.more && !hasLeads ? strokeLp.src : from.map((k) => (strokeLp.src ? strokeLp.src[k] : k));
      // (T-6169: every rail's `dist` from the piece's end a, a split's other lane starting where it leaves the first)
      const lptsLen = anyClosed || hasLeads ? wholeLen : strokeLp.more?.length && b.count ? b.dist[b.count - 1] + Math.hypot(b.seg[b.count * 4 - 2] - b.seg[b.count * 4 - 4], b.seg[b.count * 4 - 1] - b.seg[b.count * 4 - 3]) : 0;
      for (const [j, m] of (strokeLp.more ?? []).entries()) {
        if (m.pts.length < 6) continue;
        const f: number[] = [], fj = flagsOf(j + 1);
        if (fj !== f0 && !segFlags) segFlags = new Array(b.count).fill(f0);
        b.add(m.pts, TRACK, e.id, fj, false, fractionAlong(lp.lpts, m.pts[0], m.pts[1]) * lptsLen, undefined, 0, f);
        src!.push(...f.map((k) => m.src[k] ?? 0));
        if (segFlags) while (segFlags.length < b.count) segFlags.push(fj);
      }
      if (railsGiven && hasLeads) {
        for (let k = 0; k < leads.length; k++) {
          const p = leads[k];
          if (p.length < 6) continue;
          // A b-end lead runs b to a; reverse it so `segsOn` walks a to b with `ownPts`.
          const pts = railsGiven.leadEnd[k] === 1 ? reversed(p) : p;
          const leadSrc = segsOn(ownPts, pts);
          const f: number[] = [], fl = baseFlags | (railsGiven.leadBuilt[k] ? 0 : F_FADED);
          if (fl !== f0 && !segFlags) segFlags = new Array(b.count).fill(f0);
          b.add(pts, TRACK, e.id, fl, false, fractionAlong(lp.lpts, pts[0], pts[1]) * lptsLen, undefined, 0, f);
          src!.push(...f.map((j) => (leadSrc ? leadSrc[j] ?? 0 : j)));
          if (segFlags) while (segFlags.length < b.count) segFlags.push(fl);
        }
      }
      const ramps: number[] = [];
      rampMarks(middleOf(tp, order), e.built ? 0 : 1, ramps, e.tracks >= 2 ? 2 : 1, look === "tram" ? 1 : e.hsr ? 2 : 0);
      const kt = b.keepTrack(), strokes: TrackStrokes = segFlags ? { ...kt.strokes, flags: Float32Array.from(segFlags) } : kt.strokes;
      c = { given, pts: ownPts, edge: e.id, colour: TRACK, a: e.a, b: e.b, flags: f0, offs, apart, trackByTrack, spread, railsGiven, rails, order, planned: plannedKey, looks: looksKey, split: splitKey, ...lp, src, strokes, ramps: ramps.length ? ramps : NO_RAMPS, speedGiven: sg, vmin: e.vminKmh, speed: speedsOf(src, kt.speed), train: NO_TRAIN };
    }
    if (c.speedGiven !== sg || (!sg && c.vmin !== e.vminKmh) || c.speed.length !== c.strokes.count) {
      const speed = speedsOf(c.src, new Float32Array(c.strokes.count));
      c = sameBytes(speed, c.speed) ? { ...c, speedGiven: sg, vmin: e.vminKmh } : { ...c, speedGiven: sg, vmin: e.vminKmh, speed };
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
  const rampsInOrder = () => {
    const out: number[] = [];
    for (const id of trackOrder) {
      for (const v of edgesSeen.get(id)!.ramps) out.push(v);
    }
    return out;
  };
  if (loopSame) {
    ({ edgePts, edgeDraw, ramps, splitEdge, trackOrder } = kept0!);
    edgesSeen = cacheEdges;
  } else if (dirty && kept0) {
    seenOwn = false;
    // (each of the last build's maps copied only once something in it changes)
    edgesSeen = cacheEdges;
    ({ edgePts, edgeDraw } = kept0);
    splitEdge = kept0!.splitEdge;
    let splitOwn = false;
    const ptsDelta = new Map<number, Float64Array>();
    // T-5837: O(|dirty|) overlay over the last build's `edgeDraw` (folded into its base `Map` after `netForPost` diffs)
    const drawDelta = new Map<number, DrawnEdge<Float64Array> | undefined>();
    const ownSplit = () => { if (!splitOwn) { splitEdge = new Set(splitEdge); splitOwn = true; } return splitEdge; };
    for (const e of diff!.removed) {
      if (!seenOwn) { edgesSeen = new Map(edgesSeen); seenOwn = true; }
      edgesSeen.delete(e.id);
      if (edgeDraw.has(e.id)) drawDelta.set(e.id, undefined);
      if (splitEdge.has(e.id)) ownSplit().delete(e.id);
    }
    let rampsSame = !diff!.removed.length;
    for (const id of dirty) {
      const i = diff!.idx[id];
      if (i === undefined || i < 0) continue;
      const was = cacheEdges.get(id), c = piece(i);
      if (c.ramps !== was?.ramps) rampsSame = false;
      if (c !== was) putEdge(id, c);
      if (c.lpts !== was?.lpts || c.more !== was?.more || c.lane !== was?.lane || c.rails !== was?.rails || c.order !== was?.order) {
        const d = drawnOf(c);
        if (d) drawDelta.set(id, d);
        else if (edgeDraw.has(id)) drawDelta.set(id, undefined);
      }
      if (c.pts !== edgePts.get(id)) ptsDelta.set(id, c.pts);
      if (splitEdge.has(id) !== ((c.flags & F_SPLIT) !== 0)) {
        if (c.flags & F_SPLIT) ownSplit().add(id);
        else ownSplit().delete(id);
      }
    }
    if (drawDelta.size) {
      const baseDraw = edgeDraw instanceof DrawMap && !edgeDraw.hasDelta ? edgeDraw.base : edgeDraw;
      edgeDraw = new DrawMap(baseDraw, drawDelta);
    }
    // (the drawing order is the edges' own, built first, so it holds while no row did)
    const reorder = diff!.rows.length > 0 || diff!.removed.length > 0;
    trackOrder = reorder ? drawOrder(s.edges) : kept0!.trackOrder;
    // (T-4153: rows changed in place, none came, went or was built: the same order)
    if (trackOrder !== kept0!.trackOrder && sameNumbers(trackOrder, kept0!.trackOrder)) trackOrder = kept0!.trackOrder;
    edgePts = patchEdgeMap(edgePts, ptsDelta, gone);
    // (T-4291: a map made from the last build's names the only ids whose points can differ, for the post)
    if (edgePts !== kept0.edgePts) ptsFrom.set(edgePts, { base: kept0.edgePts, ids: [...dirty] });
    if (edgeDraw !== kept0.edgeDraw) drawFrom.set(edgeDraw, { base: kept0.edgeDraw, ids: [...drawDelta.keys()] });
    ramps = rampsSame && trackOrder === kept0.trackOrder ? kept0.ramps : rampsInOrder();
  } else {
    const fullDraw = new Map<number, DrawnEdge<Float64Array>>();
    edgePts = new Map();
    splitEdge = new Set();
    trackOrder = drawOrder(s.edges);
    edgesSeen = new Map();
    s.edges.forEach((e, i) => {
      const c = piece(i);
      if (c.flags & F_SPLIT) splitEdge.add(e.id);
      edgesSeen.set(e.id, c);
      edgePts.set(e.id, c.pts);
      const d = drawnOf(c);
      if (d) fullDraw.set(e.id, d);
    });
    ramps = rampsInOrder();
    edgeDraw = fullDraw;
  }
  const changed = dirty && kept0 ? { pts: kept0.edgePts, edges: gone.size ? new Set([...dirty, ...gone]) : dirty } : undefined;
  return { dirty, changed, loopSame, edgePts, edgeDraw, splitEdge, trackOrder, ramps, fresh, gone, rowsNew, edgesSeen, keptEdge, sameEdge };
}
