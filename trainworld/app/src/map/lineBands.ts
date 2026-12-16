// Lines sharing track drawn side by side (T-1799, notes/T-1799.md): each edge's lines in an order,
// left to right, and the ribbon at each place along a track, which the lines' slots read (ribbonSlots.ts).
//
// The order is the pairwise rule of metro-line crossing minimisation: of two lines on an edge, follow
// both ahead to the node where they part and put the one turning more to the left on the left; if
// they never part ahead, the same looking back; same route both ways, by line id. "Ahead" is the lower
// id line's way out (on its return leg turned, T-6117), whichever way each edge was drawn. One parting decides
// every edge of a stretch they share, so bands cross only at a node where their routes make them.
//
// Side by side is decided per place, not per edge (T-1848): each edge is sampled (corridors.ts), and the
// ribbon at a sample is every line on the edges beside it there, tracks beside each other for less than
// CORRIDOR_MIN_M dropped (`steadyBeside`), so edges cut at different places on two tracks do not make a
// line step sideways.

import { FIT_UNITS, CORRIDORS, SPAN_M, type BandEdge } from "./bandConstants";
import { BACK_KEY, expandRuns, ordersByTrack, outWay, turnedAt, type BandLine, type BandRun } from "./bandRuns";
import { besideSamples, newBesideState, shiftBeside, steadyBeside, type Beside, type BesideState, type EdgeSamples } from "./corridors";
import { kAtY } from "./geo";
import type { SlotRails } from "./networkEdges";
import type { RibbonPlace, RibbonRead } from "./ribbonSlots";

/** T-6163 (notes/T-6163-design.md): a walk's lines packed side by side only where they would overlap, in ribbonSlots.ts
 * (`placeAt`), in place of `fitGroups` here. Her 12-11 call: on in dev builds and on 8800, off in a published build
 * (beta included) until she says it goes on; off draws as before. The one place the switch is read. */
const PACK_LINES = Boolean(import.meta.env?.DEV) || (typeof location !== "undefined" && location.port === "8800");
/** at most this many tracks side by side in one ribbon, against runaway work (the Long Island Rail
 * Road's main line on the real New York save is thirteen branches' edges on top of each other, and
 * with the Port Washington branch beside seventeen); SPAN_M is what keeps yards out */
const MAX_TRACKS = 32;
/** edges whose centre lines are closer than this (m, averaged along) are one bundle of single
 * tracks or lie on top of each other (the real New York save's lines each on their own edge, 4 m
 * apart or less, swapping sides at interlockings), not the double-track edges of a four-track trunk
 * (8 m apart): their order on the ground is not kept */
const COINCIDE_M = 6;
/** the pair rule's metres are summed in parts of a metre this fine (T-4153) */
const PAIR_FIX = 1024;

export type { BandLine };

export interface LineBands {
  /** per edge with two or more lines: their ids left to right in its a to b direction */
  order: Map<number, number[]>;
  /** the pairwise rule on an edge between two of its lines (checks/t1799-bands.mjs): < 0 the first on the left in a to b */
  rule: (edge: number, x: number, y: number) => number;
  /** T-6077: the ribbon at each place, which the lines' slots read */
  ribbon: RibbonRead;
}

/** how far along an edge its leaving direction is measured, m, so a short first segment does not decide it */
const BEARING_M = 60;

/** T-4310: packed pair key for two line ids `l < m` (exact in Float64 for ids < 2^26) */
const PAIR_BASE = 67108864;
const pairKey = (l: number, m: number) => l * PAIR_BASE + m;

/** The order and ribbons of every line. `pts`: each edge's local polyline (x, y, z triples, a to b). A later call compares
 * its maps with this call's, so a caller does not change a map it has passed. `changed` (T-4153): the edges whose row or
 * points may differ from those in the maps given (the network's last finished build), so a call made right after one on
 * those maps follows only them and the lines whose paths changed. */
export function lineBands(lines: readonly BandLine[], edges: readonly BandEdge[], pts: ReadonlyMap<number, Float32Array>, opts?: { corridors?: boolean; within?: number; state?: BandState; ends?: Map<number, BandEdge>; changed?: BandChanges; pack?: boolean; rails?: SlotRails }): LineBands {
  const st = useBands(opts?.state), beside = st.beside;
  const o = { ...opts, beside, pack: opts?.pack ?? PACK_LINES };
  const ends = opts?.ends ?? new Map(edges.map((e) => [e.id, e]));
  for (const k in bandLaps) delete bandLaps[k];
  bandT = performance.now();
  bandWork.orders = 0; bandWork.pairs = 0; bandWork.passed = 0; bandWork.whole = 0;
  const rail = expandRuns(lines, ends);
  const mode = `${opts?.corridors ?? CORRIDORS},${opts?.within ?? ""},${o.pack}`;
  // (a fresh pass, for `rule` and the check, lays every path out again)
  const fresh = () => linesOn(rail);
  // T-4153: the lines on each edge kept, changed only where a line's path did
  const kept = (st.on ??= { on: new Map(), rows: new Map() });
  const moved = patchOn(kept, rail);
  const on = kept.on;
  /** the edges whose row or points may differ from the last call's, when the network says (null: any may) */
  const delta = last && last.mode === mode && opts?.changed && opts.changed.pts === last.pts && opts.changed.ends === last.ends ? opts.changed.edges : null;
  // the same paths, and the same points and ends of every edge they use: the same bands, known without laying out a path
  if (last && last.mode === mode && !moved.lines.size && sameUsed(on, pts, ends, last, delta, o.rails)) {
    let whole: LineBands | null = null;
    const rule = (edge: number, x: number, y: number) => (whole ??= bands(fresh(), ends, pts, { ...o, fresh: true })).rule(edge, x, y);
    const ribbon = { ...last.out.ribbon, rails: o.rails, changed: new Set<number>() };
    const out = { ...last.out, rule, ribbon };
    last = { ...last, pts, ends, rail, out };
    return out;
  }
  // (T-3939: `rule` is asked of a kept result by one whole pass, on this call's points)
  let whole: LineBands | null = null;
  const rule = (edge: number, x: number, y: number) => (whole ??= bands(fresh(), ends, pts, { ...o, fresh: true })).rule(edge, x, y);
  const follow = !!delta && memo?.mode === mode;
  if (follow) bandWork.followed++;
  const out = bands(on, ends, pts, { ...o, delta: follow ? { edges: delta!, moved } : undefined });
  if (bandCheck) {
    // (T-4153: the corridors and the lines on each edge from scratch too, or a slip in what is kept is in both)
    const bad = bandsDiffer(out, bands(fresh(), ends, pts, { ...o, fresh: true, beside: newBesideState() }));
    if (bad) console.error(`T-2238 check: bands worked out again for an edit differ from a whole pass: ${bad}`);
  }
  // T-3939: kept without `bands`' own `rule`, whose closure holds the whole of its working set (18 MB on a 13-zone Tokyo game)
  last = { pts, ends, rail, mode, out: { order: out.order, rule, ribbon: out.ribbon } };
  return out;
}

/** T-4153: the edges whose row or points may differ from those of the maps given (`pts`, `ends`) */
export interface BandChanges { pts: ReadonlyMap<number, Float32Array>; ends: ReadonlyMap<number, BandEdge>; edges: ReadonlySet<number> }

/** every edge the lines use has the same points and ends as at the last call (only those `delta` names may not) */
function sameUsed(on: ReadonlyMap<number, unknown>, pts: ReadonlyMap<number, Float32Array>, ends: ReadonlyMap<number, BandEdge>, was: LastBands, delta: ReadonlySet<number> | null, rails?: SlotRails): boolean {
  const same = (e: number) => rails?.get(e)?.rails === was.out.ribbon.rails?.get(e)?.rails && pts.get(e) === was.pts.get(e) && ends.get(e)?.a === was.ends.get(e)?.a && ends.get(e)?.b === was.ends.get(e)?.b;
  if (delta) {
    for (const e of delta) if (on.has(e) && !same(e)) return false;
    return true;
  }
  for (const e of on.keys()) if (!same(e)) return false;
  return true;
}

/** T-4153: two rail runs the bands read alike (their key, path, tracks and T-6117 retraced entries) */
const sameBandRun = (a: BandRun, b: BandRun) => a === b || (a.key === b.key && (a.path === b.path || (a.path.length === b.path.length && a.path.every((p, k) => p === b.path[k]))) && sameTracks(a.tracks, b.tracks) && a.retrace?.[0] === b.retrace?.[0] && a.retrace?.[1] === b.retrace?.[1]);
/** The same track offsets per path entry (NaN where unknown), or both none. */
const sameTracks = (a: ArrayLike<number> | undefined, b: ArrayLike<number> | undefined) => {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false;
  return true;
};
/** the offset of the track a line's entry on an edge runs on, NaN for none (`BandLine.tracks`) */
const trackAt = (x: { line: BandRun; k: number }) => x.line.tracks?.[x.k] ?? NaN;

/** `?patch=check` (T-2238): every build's bands also worked out whole and compared */
let bandCheck = false;
export function setBandCheck(on: boolean): void {
  bandCheck = on;
}
export const bandChecking = () => bandCheck;

/** How two lots of bands differ, "" for not at all: the edges' orders (T-6077: the lines' slots check their own) */
function bandsDiffer(a: LineBands, b: LineBands): string {
  const order = [...b.order].filter(([e, v]) => a.order.get(e)?.join() !== v.join()).length + (a.order.size === b.order.size ? 0 : 1);
  return order ? `edges' orders ${order}` : "";
}

/** the last call: the maps it was given, its lines and what it gave */
interface LastBands { pts: ReadonlyMap<number, Float32Array>; ends: ReadonlyMap<number, BandEdge>; rail: readonly BandRun[]; mode: string; out: LineBands }
type OnEdge = { line: BandRun; k: number };
/** T-4153: per edge the lines on it, as `linesOn` lays them out, and the runs they are of, by run key */
interface KeptOn { on: Map<number, OnEdge[]>; rows: Map<number, BandRun> }
/** what `patchOn` changed: the runs whose paths changed, came or went, and the edges on their paths as they were and are */
interface OnMoved { lines: Set<number>; edges: Set<number> }
/** `kept` brought to `rail`: a line on a new path (or return run) taken off the edges of its last runs and put on those of
 * its new ones (run 0 first, then run 1 only on edges run 0 does not use, in id order on each), a run on the same path given
 * its new row */
function patchOn(kept: KeptOn, rail: readonly BandRun[]): OnMoved {
  const out: OnMoved = { lines: new Set(), edges: new Set() };
  const { on, rows } = kept;
  const drop = (l: BandRun) => {
    for (const p of l.path) {
      const e = p >> 1, v = on.get(e);
      out.edges.add(e);
      if (!v) continue;
      const i = v.findIndex((x) => x.line.id === l.id);
      if (i < 0) continue;
      v.splice(i, 1);
      if (!v.length) on.delete(e);
    }
  };
  const put = (l: BandRun) => {
    l.path.forEach((p, k) => {
      const e = p >> 1;
      let v = on.get(e);
      if (!v) on.set(e, (v = []));
      out.edges.add(e);
      let i = 0;
      while (i < v.length && v[i].line.id < l.id) i++;
      if (i < v.length && v[i].line.id === l.id) return;
      v.splice(i, 0, { line: l, k });
    });
  };
  // group by line id so run 0 always takes precedence over run 1 on shared edges, matching `linesOn`
  const nowBy = new Map<number, [BandRun | undefined, BandRun | undefined]>();
  for (const r of rail) {
    let pair = nowBy.get(r.id);
    if (!pair) nowBy.set(r.id, (pair = [undefined, undefined]));
    pair[r.key < BACK_KEY ? 0 : 1] = r;
  }
  const seen = new Set<number>();
  for (const [id, [r0, r1]] of nowBy) {
    const w0 = rows.get(id), w1 = rows.get(BACK_KEY + id);
    if (r0) seen.add(id);
    if (r1) seen.add(BACK_KEY + id);
    const same0 = (!w0 && !r0) || (!!w0 && !!r0 && sameBandRun(w0, r0));
    const same1 = (!w1 && !r1) || (!!w1 && !!r1 && sameBandRun(w1, r1));
    if (same0 && same1) {
      if (r0 && w0 !== r0) {
        for (const p of r0.path) for (const x of on.get(p >> 1) ?? []) if (x.line.key === r0.key) x.line = r0;
        rows.set(r0.key, r0);
      }
      if (r1 && w1 !== r1) {
        for (const p of r1.path) for (const x of on.get(p >> 1) ?? []) if (x.line.key === r1.key) x.line = r1;
        rows.set(r1.key, r1);
      }
      continue;
    }
    if (w0) drop(w0);
    if (w1) drop(w1);
    if (r0) { put(r0); rows.set(r0.key, r0); } else rows.delete(id);
    if (r1) { put(r1); rows.set(r1.key, r1); } else rows.delete(BACK_KEY + id);
    if (!same0) out.lines.add(id);
    if (!same1 || !same0) out.lines.add(BACK_KEY + id);
  }
  if (seen.size < rows.size) {
    for (const [key, r] of [...rows]) if (!seen.has(key)) { drop(r); rows.delete(key); out.lines.add(key); }
  }
  return out;
}

/** per edge: the lines on it, each with its first entry in its path (run 0 before run 1, so run 1 only claims edges run 0 does not use) */
function linesOn(rail: readonly BandRun[]): Map<number, { line: BandRun; k: number }[]> {
  const on = new Map<number, { line: BandRun; k: number }[]>();
  for (const l of [...rail].sort((a, b) => a.id - b.id || a.key - b.key)) {
    l.path.forEach((p, k) => {
      const e = p >> 1;
      let v = on.get(e);
      if (!v) on.set(e, (v = []));
      if (!v.some((x) => x.line.id === l.id)) v.push({ line: l, k });
    });
  }
  return on;
}
let last: LastBands | null = null;

/** T-4153: what `lineBands` keeps between calls (the last result, the bands' memo, the kept orders, the corridors'
 * samples), one per network cache (map/network.ts `NetCache`), so a build from scratch beside the kept one
 * (`?patch=check`) neither reads nor moves it; the module's variables hold the one in use */
export interface BandState { last: LastBands | null; memo: BandMemo | null; orders: ReturnType<typeof newOrders>; beside: BesideState; on?: KeptOn }
export const newBandState = (): BandState => ({ last: null, memo: null, orders: newOrders(), beside: newBesideState() });
let sharedBands: BandState | null = null;
let bandsInUse: BandState | null = null;
function useBands(st: BandState | undefined): BandState {
  const inUse: BandState = (bandsInUse ??= sharedBands ??= { last, memo, orders, beside: newBesideState() });
  const want = st ?? sharedBands!;
  if (want === inUse) return want;
  Object.assign(inUse, { last, memo, orders });
  ({ last, memo, orders } = want);
  bandsInUse = want;
  return want;
}

/** T-4103: the view's anchor moved (`shiftNetCache`): the kept bands (by line and edge, in metres) and corridors carry
 * over to each edge's points in the moved frame (`moved`, old array to new), as if worked out on them. */
export function shiftKept(moved: ReadonlyMap<Float32Array, Float32Array>, state?: BandState) {
  const st = useBands(state);
  if (last) last = { ...last, pts: new Map([...last.pts].map(([e, p]) => [e, moved.get(p) ?? p])) };
  shiftBeside(moved, st.beside);
}

/** T-4310: a growable typed column (the pools' offsets, ids, edges and pair keys) */
class Column<T extends Int32Array | Float64Array> {
  length = 0;
  constructor(public a: T, private readonly grown: (n: number) => T) {}
  push(x: number) {
    if (this.length === this.a.length) {
      const b = this.grown(2 * this.a.length);
      b.set(this.a);
      this.a = b;
    }
    this.a[this.length++] = x;
  }
}
type Ints = Column<Int32Array>;
const ints = (n: number): Ints => new Column(new Int32Array(n), (m) => new Int32Array(m));
/** T-4310: interned ribbon shapes across `BandMemo` as flat typed columns; never renumbered while the memo lasts.
 * A ribbon at a sample is `(shapeId << 1) | (flip ? 1 : 0)`. */
interface ShapePool {
  count: number;
  off: Ints;
  ids: Ints;
  edges: Ints;
  /** the pair rules each shape's order read (packed `pairKey(l, m)`) */
  relOff: Ints;
  relFlat: Column<Float64Array>;
}
function newShapePool(): ShapePool {
  const off = ints(256), relOff = ints(256);
  off.push(0);
  relOff.push(0);
  return { count: 0, off, ids: ints(512), edges: ints(512), relOff, relFlat: new Column(new Float64Array(64), (m) => new Float64Array(m)) };
}
function addShape(pool: ShapePool, ids: readonly number[], edges: readonly number[], rels: readonly number[]): number {
  const s = pool.count++;
  for (let i = 0; i < ids.length; i++) {
    pool.ids.push(ids[i]);
    pool.edges.push(edges[i]);
  }
  pool.off.push(pool.ids.length);
  for (let i = 0; i < rels.length; i++) pool.relFlat.push(rels[i]);
  pool.relOff.push(pool.relFlat.length);
  return s;
}
/** T-4310: flat pool of the walks that set the ribbon at a place, shared across its tracks: each walk's tracks (`flat`, what
 * the ribbon depends on), and per track its sample there (`at`) and, T-6147, its metres left of the ribbon's frame (`mid`,
 * what the ribbon's one middle there is worked out from; 0 where the ribbon is each track's own) and which of the walk's
 * ribbons it is in (`grp`: the walk splits where its lines fit on their own tracks, `fitGroups`; a group's tracks are
 * next to each other in `flat`) */
interface DepPool { count: number; off: Ints; flat: Ints; at: Ints; grp: Ints; mid: Column<Float64Array> }
function newDepPool(): DepPool {
  const off = ints(256);
  off.push(0);
  return { count: 0, off, flat: ints(512), at: ints(512), grp: ints(512), mid: new Column(new Float64Array(512), (m) => new Float64Array(m)) };
}
function addDep(pool: DepPool, all: readonly { e: number; i: number }[], mid: ArrayLike<number> | null, grp?: ArrayLike<number>): number {
  const d = pool.count++;
  for (let k = 0; k < all.length; k++) {
    pool.flat.push(all[k].e);
    pool.at.push(all[k].i);
    pool.grp.push(grp ? grp[k] : k);
    pool.mid.push(mid ? mid[k] : 0);
  }
  pool.off.push(pool.flat.length);
  return d;
}
/** T-4310: per-edge cached sample ribbons in one flat column table, compacted when dead slots exceed 3 * live + 4096 */
interface RibbonPool {
  byEdge: Map<number, { at: number; off: number; n: number }>;
  used: number;
  live: number;
  /** -1 when unset, else `(shapeId << 1) | flip` */
  shape: Int32Array;
  at: Int32Array;
  dep: Int32Array;
}
function newRibbonPool(cap = 1024): RibbonPool {
  return { byEdge: new Map(), used: 0, live: 0, shape: new Int32Array(cap), at: new Int32Array(cap), dep: new Int32Array(cap) };
}
function allocRibbonSlots(pool: RibbonPool, n: number): number {
  if (pool.used + n > pool.shape.length) {
    const cap = Math.max(pool.shape.length * 2, pool.used + n);
    const shape = new Int32Array(cap), at = new Int32Array(cap), dep = new Int32Array(cap);
    shape.set(pool.shape.subarray(0, pool.used));
    at.set(pool.at.subarray(0, pool.used));
    dep.set(pool.dep.subarray(0, pool.used));
    pool.shape = shape; pool.at = at; pool.dep = dep;
  }
  const off = pool.used;
  pool.shape.fill(-1, off, off + n);
  pool.used += n;
  pool.live += n;
  return off;
}
function compactRibbons(pool: RibbonPool): void {
  const cap = Math.max(1024, pool.live + 256);
  const shape = new Int32Array(cap), at = new Int32Array(cap), dep = new Int32Array(cap);
  let u = 0;
  for (const e of pool.byEdge.values()) {
    shape.set(pool.shape.subarray(e.off, e.off + e.n), u);
    at.set(pool.at.subarray(e.off, e.off + e.n), u);
    dep.set(pool.dep.subarray(e.off, e.off + e.n), u);
    e.off = u;
    u += e.n;
  }
  pool.shape = shape; pool.at = at; pool.dep = dep;
  pool.used = u;
}
/** per edge, what the ribbons read of it: its ends, its lines in order and their ways out (`dirBits` when <= 30 lines,
 * else `dirs`), track offsets (`null` when all NaN), points and samples */
interface EdgeFp {
  rails?: Float32Array[];
  a: number;
  b: number;
  nv: number;
  ids: number[];
  dirBits: number;
  dirs: Uint8Array | null;
  tracks: Float64Array | null;
  pts: Float32Array | undefined;
  samples: EdgeSamples | undefined;
}
/** What the last call worked out (T-2238), so an edit works out again only the ribbons it can change: per edge, what
 * they read of it (`fp`, its points and samples), the ribbon at each sample (`ribbons`, `shapes`, `deps`) and the
 * network-wide pair rule's answers (`rel`). */
interface BandMemo {
  mode: string;
  fp: Map<number, EdgeFp>;
  ribbons: RibbonPool;
  shapes: ShapePool;
  deps: DepPool;
  /** per unchanged edge: its `ownRibbon` shape id in `shapes`, cleared when the edge changes */
  ownShape: Map<number, number>;
  rel: Map<number, number>;
  /** the calls so far, and per edge the last one it changed in: a ribbon from before any of its
   * edges changed holds */
  serial: number;
  changedAt: Map<number, number>;
}
function newBandMemo(mode: string): BandMemo {
  return { mode, fp: new Map(), ribbons: newRibbonPool(), shapes: newShapePool(), deps: newDepPool(), ownShape: new Map(), rel: new Map(), serial: 0, changedAt: new Map() };
}
let memo: BandMemo | null = null;
/** T-4153: one edge's order of its lines (`LineBands.order`), with what it was worked out from: its lines (each
 * with its first entry on it and its path), per pair of them the rule's answer and the steps its walks ended at, and
 * the edges read where they ended (their ends and points) */
interface OrderMemo {
  lines: BandRun[];
  ks: number[];
  paths: number[][];
  /** per pair of lines i < j, row by row: the rule's sign, and the step its walk ahead ended at and its walk back's (-1
   * when not walked); 0 for a walk that cannot be kept */
  sign: Int8Array;
  walks: Int32Array;
  reads: Int32Array;
  order: number[];
}
/** the kept orders; per edge the orders that read it; each edge's row and points at the last call */
/** (`readBy` only grows, so it can name an order that no longer reads an edge, which is then worked out again for
 * nothing; it is laid out again from the kept orders once it holds three times what they read, `live`) */
const newOrders = () => ({ memo: new Map<number, OrderMemo>(), readBy: new Map<number, number[]>(), entries: 0, live: 0, rows: new Map<number, BandEdge>(), pts: new Map<number, Float32Array | undefined>(), order: new Map<number, number[]>() });
let orders = newOrders();
/** (`added`: the reads `m` has that the edge's last order did not) */
function setOrder(edge: number, m: OrderMemo | null, added: ArrayLike<number> = m?.reads ?? []) {
  const old = orders.memo.get(edge);
  if (old) orders.live -= old.reads.length;
  if (!m) { orders.memo.delete(edge); return; }
  orders.memo.set(edge, m);
  orders.live += m.reads.length;
  addReads(edge, added);
  if (orders.entries > 3 * orders.live + 1024) {
    orders.readBy.clear();
    orders.entries = 0;
    for (const [e, k] of orders.memo) addReads(e, k.reads);
  }
}
function addReads(edge: number, reads: ArrayLike<number>) {
  for (let i = 0; i < reads.length; i++) {
    const r = reads[i], v = orders.readBy.get(r);
    if (v) v.push(edge);
    else orders.readBy.set(r, [edge]);
  }
  orders.entries += reads.length;
}
/** the edges whose kept order read an edge whose row or points changed since the last call; `gone` gets the edges
 * gone since */
function staleOrders(ends: ReadonlyMap<number, BandEdge>, pts: ReadonlyMap<number, Float32Array>, gone: number[], only?: ReadonlySet<number>): Set<number> {
  const out = new Set<number>();
  const moved = (e: number) => { for (const x of orders.readBy.get(e) ?? []) out.add(x); };
  const look = (e: number, row: BandEdge) => {
    const p = pts.get(e);
    if (orders.rows.get(e) === row && orders.pts.get(e) === p) return;
    moved(e);
    orders.rows.set(e, row);
    orders.pts.set(e, p);
  };
  const lost = (e: number) => { moved(e); gone.push(e); orders.rows.delete(e); orders.pts.delete(e); };
  // (T-4153: only the edges that may have changed, when the network says which)
  if (only) {
    for (const e of only) {
      const row = ends.get(e);
      if (row) look(e, row);
      else if (orders.rows.has(e)) lost(e);
    }
    return out;
  }
  for (const [e, row] of ends) look(e, row);
  if (orders.rows.size > ends.size) for (const e of [...orders.rows.keys()]) if (!ends.has(e)) lost(e);
  return out;
}
/** checks/t4153-net.mjs --self-test: every kept order trusted, which its check must catch */
let selfTest = false;
export function bandSelfTest(on: boolean) { selfTest = on; }
/** T-4153: per stage of the last call, ms (for measuring what an edit's bands still pay for) */
export const bandLaps: Record<string, number> = {};
let bandT = 0;
const blap = (k: string) => { const t = performance.now(); bandLaps[k] = (bandLaps[k] ?? 0) + t - bandT; bandT = t; };
/** T-4153: what the last call worked out again (counts, for the network build's work line): orders with any pair of
 * lines walked again, those pairs, pairs kept whose lines' paths changed within their walks, and edges whose record
 * changed; and over every call, those pairs kept and the calls that followed the network's changed edges */
export const bandWork = { orders: 0, pairs: 0, passed: 0, whole: 0, passedAll: 0, followed: 0 };
const pairIndex = (i: number, j: number, m: number) => (i * (2 * m - i - 1)) / 2 + j - i - 1;
function sameOrderLines(m: OrderMemo, v: readonly { line: BandRun; k: number }[], diffOf: (q: number[], p: number[]) => PathDiff | null): boolean {
  if (m.lines.length !== v.length) return false;
  for (let i = 0; i < v.length; i++) {
    const x = v[i];
    if (x.line.key !== m.lines[i].key || x.k !== m.ks[i] || diffOf(m.paths[i], x.line.path) || !sameTracks(m.lines[i].tracks, x.line.tracks) || turnedAt(m.lines[i], m.ks[i]) !== turnedAt(x.line, x.k)) return false;
  }
  return true;
}
/** T-4153: how a line's path changed since a kept order read it: old entries [pre, `was` - suf) became new entries
 * [pre, p.length - suf), the rest alike; null when not at all */
interface PathDiff { p: number[]; pre: number; suf: number; was: number }
function pathDiff(q: ArrayLike<number>, p: number[]): PathDiff | null {
  if (q === p) return null;
  const n = Math.min(q.length, p.length);
  let pre = 0, suf = 0;
  while (pre < n && q[pre] === p[pre]) pre++;
  if (pre === n && q.length === p.length) return null;
  while (suf < n - pre && q[q.length - 1 - suf] === p[p.length - 1 - suf]) suf++;
  return { p, pre, suf, was: q.length };
}
/** the changed part of a line's path in the steps of a walk from its entry k (forwards or back in its path): the first
 * step of it and the step past it, in the old path, and how many new entries took its place */
function stepsOf(d: PathDiff, k: number, fwd: boolean): [number, number, number] {
  const w0 = d.pre, w1 = d.was - d.suf, n = d.p.length - d.suf - d.pre;
  return fwd ? [w0 - k, w1 - k, n] : [k - w1 + 1, k - w0 + 1, n];
}
/** T-6117: which way `compare` walks the paths of two lines on an edge first (true: forwards), the lead `x` (the lower id)
 * at its entry k and the other at its entry `py`: the lead its way out, the other the same way along the edge */
function leadWalk(x: BandRun, k: number, py: number): [boolean, boolean] {
  const fx = !turnedAt(x, k);
  return [fx, ((py & 1) === (x.path[k] & 1)) === fx];
}
/** T-4153: the kept orders' pairs' walks worked out in place */
let pairScratch = new Int32Array(64);
/** past this many edges changed, every ribbon is worked out again */
const MEMO_EDGES = 400;

/** `delta` (T-4153): the edges whose row or points may differ from the last call's and the lines `patchOn` moved, so the
 * passes over every edge follow those alone */
function bands(on:Map<number, OnEdge[]>, ends: Map<number, BandEdge>, pts: ReadonlyMap<number, Float32Array>, opts: { corridors?: boolean; within?: number; fresh?: boolean; beside?: BesideState; delta?: { edges: ReadonlySet<number>; moved: OnMoved }; pack: boolean; rails?: SlotRails }): LineBands {
  const pack = opts.pack;
  // the unit direction an edge leaves a node in, y up (local y points south)
  const leave = new Map<number, [number, number]>();
  /** T-4153: the edges an edge's order read (their ends and points), while it is worked out */
  let orderReads: number[] | null = null;
  const dirAt = (edge: number, node: number): [number, number] => {
    orderReads?.push(edge);
    const key = edge * 2 + (ends.get(edge)?.a === node ? 0 : 1);
    let v = leave.get(key);
    if (v) return v;
    const p = pts.get(edge), e = ends.get(edge);
    v = [1, 0];
    if (p && e && p.length >= 6) {
      const n = p.length / 3, fromA = e.a === node;
      const at = (i: number) => (fromA ? i : n - 1 - i);
      const x0 = p[at(0) * 3], y0 = p[at(0) * 3 + 1];
      let x = x0, y = y0, d = 0;
      const reach = BEARING_M * kAtY(y0);
      for (let i = 1; i < n && d < reach; i++) {
        const nx = p[at(i) * 3], ny = p[at(i) * 3 + 1];
        d += Math.hypot(nx - x, ny - y);
        x = nx;
        y = ny;
      }
      const l = Math.hypot(x - x0, y - y0);
      if (l > 0) v = [(x - x0) / l, -(y - y0) / l];
    }
    leave.set(key, v);
    return v;
  };
  /** how far left (rad) leaving along `out` turns from arriving along `inEdge`, at `node` */
  const turn = (inEdge: number, out: number, node: number) => {
    const [ax, ay] = dirAt(inEdge, node), [bx, by] = dirAt(out, node);
    // arriving is the reverse of leaving along the edge in
    return Math.atan2(-ax * by + ay * bx, -ax * bx - ay * by);
  };
  /** line `l`'s entries walked from entry k in direction `fwd` of its path: the edge and the node it
   * is entered from, step by step; null past the path's end */
  const step = (l: BandRun, k: number, fwd: boolean, j: number): [number, number] | null => {
    const i = fwd ? k + j : k - j;
    if (i < 0 || i >= l.path.length) return null;
    const p = l.path[i], e = ends.get(p >> 1);
    if (!e) return null;
    // entered from a when run forwards a to b (low bit clear), or walked backwards b to a
    const fromA = ((p & 1) === 0) === fwd;
    return [p >> 1, fromA ? e.a : e.b];
  };
  /** T-4153: the step the last walk of `part` ended at (where the two lines part or a path ends); 0 when it cannot be
   * kept, having passed two entries that differ but read alike (both ways along an edge from a node to itself) */
  let walkEnd = 0;
  /** a line's entry `j` steps from entry k, as the way it is walked (forwards, or back with its direction turned) */
  const entryAt = (x: { line: BandRun; k: number }, fwd: boolean, j: number) => (fwd ? x.line.path[x.k + j] : x.line.path[x.k - j] ^ 1);
  const partOffset = (e: number, line: BandRun, k: number) => {
    const rails = opts.rails?.get(e);
    return rails && !ordersByTrack(rails.rails.length) ? NaN : line.tracks?.[k] ?? NaN;
  };
  /** of two lines on `edge`, walking towards `toB` (its b end) or away: < 0 when `x` turns left of
   * `y` where they part, > 0 right, 0 if they never part */
  const part = (edge: number, x: { line: BandRun; k: number }, y: { line: BandRun; k: number }, toB: boolean): number => {
    // each line's own direction on this edge: walk its path forwards when it runs the way we walk
    const fx = ((x.line.path[x.k] & 1) === 0) === toB, fy = ((y.line.path[y.k] & 1) === 0) === toB;
    let prev = edge, odd = false;
    const max = Math.min(x.line.path.length, y.line.path.length);
    for (let j = 1; j <= max; j++) {
      const a = step(x.line, x.k, fx, j), b = step(y.line, y.k, fy, j);
      if (!a || !b || a[0] !== b[0] || a[1] !== b[1]) {
        walkEnd = odd ? 0 : j;
        // (T-4153: what a kept walk depends on beyond the two paths: the rows and points of the edges where it ends,
        // and of the one before, which `turn` reads)
        if (orderReads) {
          const ix = fx ? x.k + j : x.k - j, iy = fy ? y.k + j : y.k - j;
          if (ix >= 0 && ix < x.line.path.length) orderReads.push(x.line.path[ix] >> 1);
          if (iy >= 0 && iy < y.line.path.length) orderReads.push(y.line.path[iy] >> 1);
        }
        if (!a || !b || a[1] !== b[1]) return 0;
        const ta = turn(prev, a[0], a[1]), tb = turn(prev, b[0], b[1]);
        return ta > tb ? -1 : ta < tb ? 1 : 0;
      }
      if (orderReads && entryAt(x, fx, j) !== entryAt(y, fy, j)) odd = true;
      // on different tracks of a piece drawn track by track the two have parted already, the one on the track further
      // left of the walk on the left, so their bands do not cross where the tracks begin
      const tx = partOffset(a[0], x.line, fx ? x.k + j : x.k - j), ty = partOffset(a[0], y.line, fy ? y.k + j : y.k - j);
      if (tx === tx && ty === ty && tx !== ty) {
        walkEnd = odd ? 0 : j;
        orderReads?.push(a[0]);
        const s = ends.get(a[0])!.a === a[1] ? 1 : -1;
        return tx * s > ty * s ? -1 : 1;
      }
      prev = a[0];
    }
    walkEnd = 0;
    return 0;
  };
  // (T-4153: the kept orders' own map, set and deleted where an edge's order is worked out)
  const order = !opts?.fresh ? orders.order : new Map<number, number[]>();
  /** T-4153: the steps the last `compare`'s walks ended at (`walkEnd`), the second -1 when not walked */
  let walk1 = 0, walk2 = -1;
  /** < 0: `x` left of `y` in the edge's a to b direction. Looked at first ahead in the lower-id
   * line's way out, so every edge of a stretch the two share asks the same parting node
   * whatever way each edge was drawn and whichever of its runs is on it; a walk towards a sees left of travel as right of
   * a to b. (`leadWalk` is the ways this walks each path first.) */
  const compare = (edge: number, x: { line: BandRun; k: number }, y: { line: BandRun; k: number }) => {
    // T-4034: on different tracks of a piece drawn track by track, the line on the track further left on the left
    const tx = partOffset(edge, x.line, x.k), ty = partOffset(edge, y.line, y.k);
    if (tx !== ty && tx === tx && ty === ty) return ty - tx;
    const lead = x.line.id < y.line.id ? x : y;
    const toB = outWay(lead.line, lead.k) > 0;
    const first = part(edge, x, y, toB);
    walk1 = walkEnd;
    walk2 = -1;
    const second = first ? 0 : part(edge, x, y, !toB);
    if (!first) walk2 = walkEnd;
    // never parting: the lower id on the left of the lead line's way out
    return (toB ? first : -first) || (toB ? -second : second) || (toB ? 1 : -1) * (x.line.id - y.line.id);
  };
  // T-4153: an edge's order kept while its lines, their paths and every edge the comparisons read are as last time;
  // and where some changed, each pair's answer kept while its walks read the same of their paths (`walkNow`)
  const keepOrders = !opts?.fresh;
  const delta = keepOrders ? opts?.delta : undefined;
  const gone: number[] = [];
  const stale = keepOrders ? staleOrders(ends, pts, gone, delta?.edges) : null;
  // (the lines on an edge gone that their paths still name: a walk along it would now end there)
  const broken = new Set<number>(), brokenPaths: number[][] = [];
  for (const e of gone) for (const x of on.get(e) ?? []) if (!broken.has(x.line.key)) (broken.add(x.line.key), brokenPaths.push(x.line.path));
  const diffs = new Map<number[], { p: number[]; d: PathDiff | null }>();
  const diffOf = (q: number[], p: number[]) => {
    let x = diffs.get(q);
    if (!x || x.p !== p) diffs.set(q, (x = { p, d: pathDiff(q, p) }));
    return x.d;
  };
  /** a kept walk of two lines (x the lead) that ended at step J, as their paths are now: the step it ends at, 0 when it
   * is to be walked again. It is the same where neither path changed within it, and where both changed alike within the
   * stretch they walk together (a piece of track they share cut in two), short of its last two steps (where they part,
   * and the one before, whose way off the node the parting reads) */
  const walkNow = (J: number, dx: PathDiff | null, kx: number, fx: boolean, dy: PathDiff | null, ky: number, fy: boolean): number => {
    if (J < 1) return 0;
    const wx = dx && stepsOf(dx, kx, fx), wy = dy && stepsOf(dy, ky, fy);
    const ax = !!wx && wx[1] > 0 && wx[0] <= J, ay = !!wy && wy[1] > 0 && wy[0] <= J;
    if (!ax && !ay) return J;
    if (!ax || !ay || wx![0] !== wy![0] || wx![1] !== wy![1] || wx![2] !== wy![2] || wx![0] < 1 || wx![1] > J - 1) return 0;
    const n = wx![2];
    for (let t = 0; t < n; t++) {
      const ex = fx ? dx!.p[dx!.pre + t] : dx!.p[dx!.pre + n - 1 - t] ^ 1, ey = fy ? dy!.p[dy!.pre + t] : dy!.p[dy!.pre + n - 1 - t] ^ 1;
      if (ex !== ey || !ends.has(ex >> 1)) return 0;
    }
    return J + n - (wx![1] - wx![0]);
  };
  // T-4153: with `delta`, only the edges whose order can differ: those whose lines or their paths changed (`patchOn`), those
  // whose kept order read an edge that changed, and those of a line on an edge gone
  let visit: Iterable<number> = on.keys();
  if (delta) {
    const v = new Set(delta.moved.edges);
    for (const e of stale!) v.add(e);
    for (const p of brokenPaths) for (const q of p) v.add(q >> 1);
    visit = v;
  }
  const visited = new Set<number>();
  for (const edge of visit) {
    const v = on.get(edge);
    if (!v || v.length < 2) {
      if (delta) {
        order.delete(edge);
        if (orders.memo.has(edge)) setOrder(edge, null);
      }
      continue;
    }
    visited.add(edge);
    const was = stale ? orders.memo.get(edge) : undefined;
    const fresh = !was || stale!.has(edge);
    if (was && (selfTest || (!fresh && sameOrderLines(was, v, diffOf)))) {
      order.set(edge, was.order);
      continue;
    }
    // (T-4187: the two in one buffer, as most edges have a few pairs and an array of its own costs more than its numbers)
    const m = v.length, nPairs = (m * (m - 1)) / 2;
    // per line, where it is in the kept order (-1: not there, or its pairs walked again) and how its path changed
    const from = new Int32Array(m).fill(-1), dif: (PathDiff | null)[] = new Array(m).fill(null);
    if (!fresh) for (let i = 0, o = 0; i < m; i++) {
      const id = v[i].line.id, key = v[i].line.key;
      while (o < was!.lines.length && was!.lines[o].id < id) o++;
      // (a line whose tracks, run key or way out here changed has its pairs walked again: `walkNow` follows only path changes)
      if (o === was!.lines.length || was!.lines[o].key !== key || broken.has(key) || !sameTracks(was!.lines[o].tracks, v[i].line.tracks)) continue;
      const k = was!.ks[o], d = diffOf(was!.paths[o], v[i].line.path);
      // (its entry on this edge where it was, moved by what changed before it)
      if ((!d ? k : k < d.pre ? k : k >= d.was - d.suf ? k + d.p.length - d.was : -1) !== v[i].k || turnedAt(was!.lines[o], k) !== turnedAt(v[i].line, v[i].k)) continue;
      from[i] = o;
      dif[i] = d;
    }
    const om = was?.lines.length ?? 0;
    // (T-4153: the same lines, each pair's answer kept: the same order, the kept one changed in place to the paths now,
    // with no arrays made, as most edges along a cut line are)
    if (!fresh && m === om && keepOrders) {
      let same = true;
      for (let i = 0; i < m && same; i++) same = from[i] === i;
      if (same) {
        if (pairScratch.length < 2 * nPairs) pairScratch = new Int32Array(4 * nPairs);
        let passed = 0;
        for (let i = 0, p = 0; i < m && same; i++) for (let j = i + 1; j < m; j++, p++) {
          let n1 = was!.walks[2 * p], n2 = was!.walks[2 * p + 1];
          if (dif[i] || dif[j]) {
            const ki = was!.ks[i], kj = was!.ks[j], [fx, fy] = leadWalk(was!.lines[i], ki, was!.paths[j][kj]);
            n1 = walkNow(n1, dif[i], ki, fx, dif[j], kj, fy);
            n2 = n2 < 0 || !n1 ? n2 : walkNow(n2, dif[i], ki, !fx, dif[j], kj, !fy);
            if (n1 && n2) passed++;
          }
          if (!n1 || !n2) { same = false; break; }
          pairScratch[2 * p] = n1;
          pairScratch[2 * p + 1] = n2;
        }
        if (same) {
          for (let i = 0; i < m; i++) { was!.lines[i] = v[i].line; was!.ks[i] = v[i].k; was!.paths[i] = v[i].line.path; }
          was!.walks.set(pairScratch.subarray(0, 2 * nPairs));
          bandWork.passed += passed;
          bandWork.passedAll += passed;
          order.set(edge, was!.order);
          continue;
        }
      }
    }
    let walked = 0;
    if (keepOrders) orderReads = [];
    const pairBuf = new ArrayBuffer(9 * nPairs), walks = new Int32Array(pairBuf, 0, 2 * nPairs), sign = new Int8Array(pairBuf, 8 * nPairs, nPairs);
    for (let i = 0, p = 0; i < m; i++) for (let j = i + 1; j < m; j++, p++) {
      const oi = from[i], oj = from[j];
      if (oi >= 0 && oj >= 0) {
        const op = pairIndex(oi, oj, om), J1 = was!.walks[2 * op], J2 = was!.walks[2 * op + 1];
        let n1 = J1, n2 = J2;
        if (dif[i] || dif[j]) {
          const ki = was!.ks[oi], kj = was!.ks[oj], [fx, fy] = leadWalk(was!.lines[oi], ki, was!.paths[oj][kj]);
          n1 = walkNow(J1, dif[i], ki, fx, dif[j], kj, fy);
          n2 = J2 < 0 || !n1 ? J2 : walkNow(J2, dif[i], ki, !fx, dif[j], kj, !fy);
          if (n1 && n2 && keepOrders) bandWork.passed++, bandWork.passedAll++;
        }
        if (n1 && n2) {
          sign[p] = was!.sign[op];
          walks[2 * p] = n1;
          walks[2 * p + 1] = n2;
          continue;
        }
      }
      walked++;
      sign[p] = Math.sign(compare(edge, v[i], v[j]));
      walks[2 * p] = walk1;
      walks[2 * p + 1] = walk2;
    }
    if (keepOrders && walked) {
      bandWork.orders++;
      bandWork.pairs += walked;
    }
    const wins = new Int32Array(m);
    for (let i = 0, p = 0; i < m; i++) for (let j = i + 1; j < m; j++, p++) {
      const r = sign[p];
      if (r < 0) wins[i]++;
      else if (r > 0) wins[j]++;
    }
    // Tied lines can beat one another in a cycle. Insert in line-id order so the engine's
    // choice of comparisons cannot change the result between the cached and whole builds.
    const idx: number[] = [];
    for (let i = 0; i < m; i++) {
      let k = i;
      while (k > 0) {
        const j = idx[k - 1];
        if (wins[j] > wins[i] || (wins[j] === wins[i] && sign[pairIndex(j, i, m)] <= 0)) break;
        idx[k--] = j;
      }
      idx[k] = i;
    }
    let ids = idx.map((i) => v[i].line.id);
    if (was && ids.length === was.order.length && ids.every((x, k) => x === was.order[k])) ids = was.order;
    order.set(edge, ids);
    if (orderReads) {
      // (the edges where every walk kept ended were read by the kept order: those, with what the walks made now read)
      const add = Int32Array.from(new Set(orderReads));
      const reads = walked === nPairs ? add : add.length ? Int32Array.from(new Set([...was!.reads, ...add])) : was!.reads;
      setOrder(edge, { lines: v.map((x) => x.line), ks: v.map((x) => x.k), paths: v.map((x) => x.line.path), sign, walks, reads, order: ids }, add);
      orderReads = null;
    }
  }
  if (keepOrders && !delta) {
    for (const edge of [...orders.memo.keys()]) if (!visited.has(edge)) setOrder(edge, null);
    for (const edge of [...order.keys()]) if (!visited.has(edge)) order.delete(edge);
  }
  const rule = (edge: number, x: number, y: number) => {
    const v = on.get(edge), a = v?.find((s) => s.line.id === x), b = v?.find((s) => s.line.id === y);
    return a && b ? compare(edge, a, b) : 0;
  };
  const linesOf = (e: number) => order.get(e) ?? on.get(e)!.map((x) => x.line.id);

  blap("orders");
  // ---- the ribbon at each place
  const useCorridors = (opts?.corridors ?? CORRIDORS) && on.size > 1;
  // (T-4153: with `delta`, the corridors look again only at the edges that changed or whose lines did; T-6079: steadied once)
  const besideIn = delta && { edges: [delta.edges, delta.moved.edges], has: (e: number) => on.has(e) };
  const rawBeside = useCorridors ? besideSamples(on, pts, ends, opts?.within, opts?.beside, besideIn || undefined) : null;
  blap("beside");
  const beside: Beside = rawBeside ? steadyBeside(rawBeside, pts, ends, opts?.beside, pack ? SPAN_M : 0) : { edges: new Map(), pair: new Map() };
  blap("steady");
  const samples = beside.edges;
  const lowest = (e: number) => {
    const od = order.get(e);
    let m = Infinity;
    if (od) for (const id of od) m = Math.min(m, id);
    else for (const x of on.get(e)!) m = Math.min(m, x.line.id);
    return m;
  };
  const entryOn = (e: number, id: number) => on.get(e)!.find((x) => x.line.id === id)!;
  /** +1 a to b along edge e for line id on its way out, -1 b to a */
  const dirOn = (e: number, id: number) => {
    const x = entryOn(e, id);
    return outWay(x.line, x.k);
  };
  // T-2058 "order": which of two tracks' lines is on the left, decided once for the whole network.
  // Per pair of lines `l,m` (l < m, each the lowest line of a track): metres m's track is left of l's
  // along l's way out, summed over every place the two are beside, and the places; then +1: line l is left
  // of line m along l's way out (ties within COINCIDE_M: +1, the lower number on the left of its way out,
  // wherever the two meet), -1 right, none: never beside
  // (T-4153: the metres summed as whole PAIR_FIX parts, so the sums are the same whatever order the corridors' records
  // come in, which they keep from call to call)
  const meanRail = (e: number, id: number) => pack ? trackAt(entryOn(e, id)) || 0 : 0;
  const pairSums = new Map<number, [number, number]>();
  for (const [e, nb] of beside.pair) {
    if (!on.has(e)) continue;
    const le = lowest(e);
    for (const [f, x] of nb) {
      if (!on.has(f)) continue;
      const lf = lowest(f);
      if (le >= lf) continue;
      const key = pairKey(le, lf), s = pairSums.get(key) ?? [0, 0];
      const gap = x[0] + x[1] * meanRail(f, lf) - meanRail(e, le);
      s[0] += Math.round(gap * x[2] * PAIR_FIX) * dirOn(e, le);
      s[1] += x[2];
      pairSums.set(key, s);
    }
  }
  const rel = new Map<number, number>();
  for (const [key, s] of pairSums) rel.set(key, Math.abs(s[0] / s[1]) < COINCIDE_M * PAIR_FIX ? 1 : s[0] > 0 ? -1 : 1);
  /** the pair rules read since `relReads` was set (what a ribbon's order depends on) */
  let relReads: number[] | null = null;
  const relOf = (l: number, m: number): number => {
    const key = pairKey(l, m);
    relReads?.push(key);
    return rel.get(key) ?? 0;
  };

  blap("pairs");
  // ---- T-2238: what changed since the last call, and so the ribbons to work out again
  const mode = `${useCorridors},${opts?.within ?? ""},${pack}`;
  const mmKept = keepOrders && !!memo && memo.mode === mode;
  const mm: BandMemo = mmKept ? memo! : newBandMemo(mode);
  if (keepOrders) memo = mm;
  /** edges whose part in any ribbon may differ: their points, samples, lines or those lines' ways out */
  const changedEdges = new Set<number>();
  /** 1 where a line's way out along an edge is b to a (what `dirOn` and the ribbon's frame read of it) */
  const wayBit = (x: OnEdge) => (outWay(x.line, x.k) < 0 ? 1 : 0);
  // (T-4153: each edge's record changed in place, no text made of it)
  const record = (e: number, v: readonly OnEdge[]) => {
    // (an edge's lines in order, or as `on` lists them where it has no order, read in place)
    const ed = ends.get(e), od = order.get(e), n = od ? od.length : v.length, p = pts.get(e), sm = samples.get(e);
    let f = mm.fp.get(e);
    if (!f) mm.fp.set(e, (f = { a: -1, b: -1, nv: -1, ids: [], dirBits: 0, dirs: null, tracks: null, pts: undefined, samples: undefined }));
    const rails = opts.rails?.get(e)?.rails;
    let same = f.rails === rails && f.a === (ed?.a ?? -1) && f.b === (ed?.b ?? -1) && f.pts === p && f.samples === sm && f.ids.length === n && f.nv === v.length;
    for (let i = 0; same && i < n; i++) same = f.ids[i] === (od ? od[i] : v[i].line.id);
    if (same) {
      if (v.length <= 30) {
        let bits = 0;
        for (let i = 0; i < v.length; i++) bits |= wayBit(v[i]) << i;
        same = f.dirBits === bits;
      } else {
        same = !!f.dirs && f.dirs.length === v.length;
        for (let i = 0; same && i < v.length; i++) same = f.dirs![i] === wayBit(v[i]);
      }
      if (same) {
        if (!f.tracks) {
          for (let i = 0; same && i < v.length; i++) { const t = trackAt(v[i]); same = t !== t; }
        } else {
          for (let i = 0; same && i < v.length; i++) same = Object.is(f.tracks[i], trackAt(v[i]));
        }
      }
    }
    if (same) return;
    changedEdges.add(e);
    mm.ownShape.delete(e);
    f.a = ed?.a ?? -1; f.b = ed?.b ?? -1; f.nv = v.length; f.rails = rails; f.pts = p; f.samples = sm;
    f.ids = od ?? v.map((x) => x.line.id);
    if (v.length <= 30) {
      let bits = 0;
      for (let i = 0; i < v.length; i++) bits |= wayBit(v[i]) << i;
      f.dirBits = bits;
      f.dirs = null;
    } else {
      const ds = new Uint8Array(v.length);
      for (let i = 0; i < v.length; i++) ds[i] = wayBit(v[i]);
      f.dirBits = 0;
      f.dirs = ds;
    }
    let anyTr = false;
    for (let i = 0; i < v.length; i++) { const t = trackAt(v[i]); if (t === t) { anyTr = true; break; } }
    if (anyTr) {
      const tr = new Float64Array(v.length);
      for (let i = 0; i < v.length; i++) tr[i] = trackAt(v[i]);
      f.tracks = tr;
    } else f.tracks = null;
  };
  const dropRecord = (e: number) => {
    const f = mm.fp.get(e);
    if (!f) return;
    changedEdges.add(e);
    mm.fp.delete(e);
    mm.ownShape.delete(e);
    const rb = mm.ribbons.byEdge.get(e);
    if (rb) { mm.ribbons.live -= rb.n; mm.ribbons.byEdge.delete(e); }
  };
  if (delta && beside.remade && mmKept) {
    // T-4153: only the edges whose record can differ: those whose row or points may have, whose lines did, whose order was
    // worked out again, and whose samples the corridors made again
    const look = new Set<number>(delta.edges);
    for (const e of delta.moved.edges) look.add(e);
    for (const e of visit) look.add(e);
    for (const e of beside.remade) look.add(e);
    for (const e of look) {
      const v = on.get(e);
      if (v) record(e, v);
      else dropRecord(e);
    }
  } else {
    for (const [e, v] of on) record(e, v);
    for (const e of [...mm.fp.keys()]) if (!on.has(e)) dropRecord(e);
  }
  blap("records");
  // a pair rule that is new, gone or changed: only what read it is worked out again
  const relChanged = new Set<number>();
  for (const [k, v] of rel) if (mm.rel.get(k) !== v) relChanged.add(k);
  for (const k of mm.rel.keys()) if (!rel.has(k)) relChanged.add(k);
  if (keepOrders) bandWork.whole = changedEdges.size;
  if (changedEdges.size > MEMO_EDGES) {
    mm.ribbons = newRibbonPool();
    mm.shapes = newShapePool();
    mm.deps = newDepPool();
    mm.ownShape.clear();
    mm.changedAt.clear();
  } else if (mm.ribbons.used > 3 * mm.ribbons.live + 4096) {
    compactRibbons(mm.ribbons);
  }
  const serial = ++mm.serial;
  for (const e of changedEdges) mm.changedAt.set(e, serial);
  mm.rel = rel;
  const shPool = mm.shapes, depPool = mm.deps, ribPool = mm.ribbons;
  const ownRibbon = (e: number): number => {
    let sh = mm.ownShape.get(e);
    if (sh === undefined) {
      const ids = linesOf(e);
      sh = addShape(shPool, ids, ids.map(() => e), []);
      mm.ownShape.set(e, sh);
    }
    return sh;
  };
  /** whether a ribbon kept from an earlier call holds: none of its walk's edges changed since (the tracks of one place
   * share one depId; 0 = unknown, 1 = false, 2 = true), and none of the pair rules its own shape read did (T-6147: a
   * walk split by `fitGroups` holds several shapes, so that is asked per shape) */
  const oldDepCount = depPool.count;
  const holding = new Int8Array(oldDepCount), shapeHolds = new Map<number, boolean>();
  const holds = (slotIdx: number): boolean => {
    const code = ribPool.shape[slotIdx];
    if (code < 0) return false;
    const at = ribPool.at[slotIdx];
    if (at === serial) return true;
    const depId = ribPool.dep[slotIdx];
    let h = holding[depId];
    if (h === 0) {
      let ok = true;
      const da = depPool.off.a[depId], db = depPool.off.a[depId + 1], df = depPool.flat.a;
      for (let i = da; i < db; i++) if ((mm.changedAt.get(df[i]) ?? -1) > at) { ok = false; break; }
      holding[depId] = h = ok ? 2 : 1;
    }
    if (h !== 2 || !relChanged.size) return h === 2;
    const sh = code >> 1;
    let s = shapeHolds.get(sh);
    if (s === undefined) {
      s = true;
      const ra = shPool.relOff.a[sh], rb = shPool.relOff.a[sh + 1], rf = shPool.relFlat.a;
      for (let i = ra; i < rb; i++) if (relChanged.has(rf[i])) { s = false; break; }
      shapeHolds.set(sh, s);
    }
    return s;
  };
  /** edge e's ribbon slots offset in `ribPool`, none kept from before it changed */
  const ribbonsOf = (e: number): number => {
    let m = ribPool.byEdge.get(e);
    if (!m || (mm.changedAt.get(e) ?? -1) > m.at) {
      if (m) ribPool.live -= m.n;
      const n = samples.get(e)?.n ?? 1;
      m = { at: serial, off: allocRibbonSlots(ribPool, n), n };
      ribPool.byEdge.set(e, m);
    }
    return m.off;
  };
  /** ribbon `code` for sample i of edge e, unless it has one */
  const put = (e: number, i: number, code: number, depId: number) => {
    const idx = ribbonsOf(e) + i;
    if (!holds(idx)) {
      ribPool.shape[idx] = code;
      ribPool.at[idx] = serial;
      ribPool.dep[idx] = depId;
    }
  };
  /** the ribbon shape code `(shapeId << 1) | flip` at sample i of edge e: the tracks side by side there, passed on from track to track */
  const ribbonAt = (e: number, i: number): number => {
    const S = samples.get(e);
    if (!S || S.first[i] === S.first[i + 1]) return ownRibbon(e) << 1;
    const idx = ribbonsOf(e) + i;
    if (holds(idx)) return ribPool.shape[idx];
    const all = [{ e, i, off: 0, rel: 1 }];
    const seen = new Set([e]);
    let big = false;
    for (let q = 0; q < all.length && !big; q++) {
      const M = all[q], T = samples.get(M.e)!;
      for (let j = T.first[M.i]; j < T.first[M.i + 1]; j++) {
        const f = T.edge[j];
        if (seen.has(f) || !on.has(f)) continue;
        seen.add(f);
        all.push({ e: f, i: T.at[j], off: M.off + M.rel * T.off[j], rel: M.rel * T.rel[j] });
        if (all.length > 2 * MAX_TRACKS) big = true;
      }
    }
    if (big || all.length > MAX_TRACKS || all.length < 2) {
      // the same for each track of it at this place, which need not work it out again
      const depId = addDep(depPool, all, null);
      for (const m of all) put(m.e, m.i, ownRibbon(m.e) << 1, depId);
      const selfCode = ownRibbon(e) << 1, selfIdx = ribbonsOf(e) + i;
      ribPool.shape[selfIdx] = selfCode;
      ribPool.at[selfIdx] = serial;
      ribPool.dep[selfIdx] = depId;
      return selfCode;
    }
    // every track linked here is in, a track whose lines are all in already too (a line out on one track of a double
    // and back on the other): the lines' slots take each line once (ribbonSlots.ts). T-6147: split into the ribbons that
    // hold together because their lines would not fit on their own tracks (`fitGroups`), the walk's tracks by group then
    // number, all of them kept with the walk's record so a change to any of them works the place out again. T-6163, with
    // `pack`: a split at the span limit is a walk step, so it eases like any other departure
    const pos = walkOffsets(all, 1), grp = fitGroups(all, pos);
    const ord = all.map((_, k) => k).sort((x, y) => grp[x] - grp[y] || all[x].e - all[y].e);
    const mem = ord.map((k) => all[k]), mg = ord.map((k) => grp[k]), mids = new Float64Array(mem.length), codes = new Int32Array(mem.length);
    for (let a = 0, b = 0; a < mem.length; a = b) {
      while (b < mem.length && mg[b] === mg[a]) b++;
      let lo = Infinity, hi = -Infinity;
      for (let k = a; k < b; k++) (lo = Math.min(lo, pos[ord[k]])), (hi = Math.max(hi, pos[ord[k]]));
      if (b - a < 2 || (!pack && hi - lo > SPAN_M)) {
        for (let k = a; k < b; k++) codes[k] = ownRibbon(mem[k].e) << 1;
        continue;
      }
      // worked out along the way out of the ribbon's lowest id line, the same from whichever
      // track and along the line from one edge to the next
      const g = mem.slice(a, b);
      let c = g[0], low = Infinity;
      for (const m of g) {
        const x = lowest(m.e);
        if (x < low) (low = x), (c = m);
      }
      const lead = on.get(c.e)!.find((x) => x.line.id === low)!;
      const cw = c.rel * outWay(lead.line, lead.k);
      let sig = "";
      for (const m of g) sig += `${m.e}${m.rel * cw > 0 ? "+" : "-"}`;
      let sh = shapes.get(sig);
      if (sh === undefined) {
        relReads = [];
        sh = shapeOf(g.map((m) => [m.e, m.rel * cw]), relReads);
        relReads = null;
        shapes.set(sig, sh);
      }
      // the ribbon seen from each of its tracks there, in that track's frame
      for (let k = a; k < b; k++) (codes[k] = (sh << 1) | (mem[k].rel * cw > 0 ? 0 : 1)), (mids[k] = pos[ord[k]] * cw);
    }
    const depId = addDep(depPool, mem, mids, mg);
    let selfCode = 0;
    for (let k = 0; k < mem.length; k++) {
      if (mem[k].e === e) selfCode = codes[k];
      else put(mem[k].e, mem[k].i, codes[k], depId);
    }
    const selfIdx = ribbonsOf(e) + i;
    ribPool.shape[selfIdx] = selfCode;
    ribPool.at[selfIdx] = serial;
    ribPool.dep[selfIdx] = depId;
    return selfCode;
  };
  /** T-6147: the walk's tracks' metres left of the ribbon's frame (`cw` times the asking track's a to b), chained track to
   * track from its lowest numbered one, the others in number order, so the same from whichever track asked: a link read
   * from either end (a track's place along the other is the walk's sample of it) */
  const walkOffsets = (all: readonly { e: number; i: number; rel: number }[], cw: number): Float64Array => {
    const n = all.length, pos = new Float64Array(n), dir = new Int8Array(n), by = all.map((_, k) => k).sort((x, y) => all[x].e - all[y].e);
    const link = (from: number, to: number): [number, number] | null => {
      const T = samples.get(all[from].e)!, i = all[from].i;
      for (let j = T.first[i]; j < T.first[i + 1]; j++) if (T.edge[j] === all[to].e) return [T.off[j], T.rel[j]];
      return null;
    };
    const root = by[0], queue = [root];
    dir[root] = 1;
    for (let q = 0; q < queue.length; q++) {
      const a = queue[q];
      for (const f of by) {
        if (dir[f]) continue;
        const fw = link(a, f), bw = fw ? null : link(f, a);
        if (!fw && !bw) continue;
        // (read from f's end, a sits off[f→a] left of f: f sits that much right of a, turned into a's way)
        const [o, r] = fw ?? [-bw![0] * bw![1], bw![1]];
        pos[f] = pos[a] + dir[a] * o;
        dir[f] = dir[a] * r;
        queue.push(f);
      }
    }
    const s = cw * all[root].rel;
    for (let k = 0; k < n; k++) pos[k] *= s;
    return pos;
  };
  /** T-6147, Anita's rule (12-11): "lines sitting 20 m off their tracks is fine and desired as long as there are other
   * lines that are drawn in the way that prevent the line from sitting on their tracks". The walk's tracks at `pos` (m
   * across) split into ribbons where their lines fit on their own tracks: a ribbon of n lines is drawn n band pitches
   * wide round the mean of its lines' tracks, and two ribbons that would overlap are one. Left to right, each track a
   * ribbon of its own lines, merged with the one before while they overlap (a merged ribbon covers both of its parts, so
   * it may then reach the one before that). Per track its group, numbered left to right; the same from whichever track
   * asked (`pos` from `walkOffsets`, the pitch at the lowest numbered track's place). */
  const fitGroups = (all: readonly { e: number }[], pos: ArrayLike<number>): Int32Array => {
    const n = all.length, by = all.map((_, k) => k).sort((x, y) => pos[x] - pos[y] || all[x].e - all[y].e), grp = new Int32Array(n);
    if (pack) {
      // Start at the same physical end whichever track asked for the walk.
      if (all[by[0]].e > all[by[n - 1]].e) by.reverse();
      let start = 0;
      for (let j = 0; j < n; j++) {
        if (Math.abs(pos[by[j]] - pos[by[start]]) > SPAN_M) start = j;
        grp[by[j]] = start;
      }
      return grp;
    }
    let root = 0;
    for (let k = 1; k < n; k++) if (all[k].e < all[root].e) root = k;
    const half = FIT_UNITS / kAtY(pts.get(all[root].e)?.[1] ?? 0) / 2;
    // (per ribbon on the stack: its first track in `by`, its lines, and the sum of its lines' tracks' places)
    const first: number[] = [], lines: number[] = [], sum: number[] = [];
    const reach = (r: number, side: number) => sum[r] / lines[r] + side * lines[r] * half;
    for (let j = 0; j < n; j++) {
      const c = Math.max(1, linesOf(all[by[j]].e).length);
      first.push(j), lines.push(c), sum.push(c * pos[by[j]]);
      for (let t = first.length - 1; t > 0 && reach(t - 1, 1) > reach(t, -1); t--) {
        lines[t - 1] += lines[t];
        sum[t - 1] += sum[t];
        first.pop(), lines.pop(), sum.pop();
      }
    }
    for (let r = 0; r < first.length; r++) for (let j = first[r]; j < (r + 1 < first.length ? first[r + 1] : n); j++) grp[by[j]] = r;
    return grp;
  };
  const shapes = new Map<string, number>();
  /** a ribbon's tracks left to right of its frame by the network-wide pairs (Copeland: by how many of the others
   * each is left of), one vote per lowest numbered line: `rel` is keyed by it, so a track drawn on two pieces (near a
   * joint, or a line out on one track and back on another) counted twice only turns a tie. Tracks sharing a lowest
   * line go in ground order, left first, then edge id. Where two lowest lines have no rule, the ground's order (mean
   * of their tracks) */
  const networkOrder = (mem: [number, number][], pos: Map<number, number>): [number, number][] => {
    const fr = mem[0][1] < 0 ? -1 : 1, at = (m: [number, number]) => (pos.get(m[0]) ?? 0) * fr;
    const groups = new Map<number, [number, number][]>();
    for (const m of mem) {
      const g = groups.get(lowest(m[0]));
      if (g) g.push(m);
      else groups.set(lowest(m[0]), [m]);
    }
    const los = [...groups.keys()], k = los.length, wins = new Int32Array(k);
    const mean = (g: [number, number][]) => g.reduce((t, m) => t + at(m), 0) / g.length;
    for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) {
      const a = los[i] < los[j] ? i : j, b = a === i ? j : i, r = relOf(los[a], los[b]);
      const sa = groups.get(los[a])![0], sgA = sa[1] * dirOn(sa[0], los[a]);
      let left: boolean;
      if (r) left = (r * sgA > 0) === (a === i);
      else {
        const d = mean(groups.get(los[i])!) - mean(groups.get(los[j])!);
        left = Math.abs(d) >= COINCIDE_M ? d > 0 : (sgA > 0) === (a === i);
      }
      if (left) wins[i]++;
      else wins[j]++;
    }
    const out: [number, number][] = [];
    for (const i of los.map((_, x) => x).sort((x, y) => wins[y] - wins[x] || los[x] - los[y]))
      out.push(...groups.get(los[i])!.sort((x, y) => at(y) - at(x) || x[0] - y[0]));
    return out;
  };
  /** a ribbon's tracks (edge, direction against the frame) in order left to right of the frame (the
   * way out of its lowest id line): each track's place from every pair's offset averaged over all the
   * places the two are side by side, so the order holds along the ribbon. Tracks within COINCIDE_M
   * of each other (as on the real New York save, where each line has its own edge) have no order on
   * the ground worth keeping: by line id. */
  const shapeOf = (mem: [number, number][], rels: number[]): number => {
    const pos = new Map<number, number>([[mem[0][0], 0]]), way = new Map<number, number>([[mem[0][0], 1]]);
    const queue = [mem[0][0]], inMem = new Set(mem.map((m) => m[0]));
    for (let q = 0; q < queue.length; q++) {
      const a = queue[q], pa = pos.get(a)!, ra = way.get(a)!;
      const nb = beside.pair.get(a);
      if (!nb) continue;
      for (const f of [...inMem].sort((x, y) => x - y)) {
        const x = nb.get(f);
        if (!x || pos.has(f)) continue;
        pos.set(f, pa + ra * x[0]);
        way.set(f, ra * x[1]);
        queue.push(f);
      }
    }
    const ids: number[] = [], edges: number[] = [];
    for (const [f, rel] of networkOrder(mem, pos)) for (const id of rel > 0 ? linesOf(f) : [...linesOf(f)].reverse()) {
      ids.push(id);
      edges.push(f);
    }
    return addShape(shPool, ids, edges, rels);
  };
  // (a pair rule that changed changes the ribbons of the tracks whose lowest line it is of)
  const lows = new Set<number>();
  for (const k of relChanged) lows.add(Math.floor(k / PAIR_BASE)).add(k % PAIR_BASE);
  if (lows.size) for (const e of on.keys()) if (lows.has(lowest(e))) changedEdges.add(e);
  const view = (f: Ints, sh: number) => f.a.subarray(shPool.off.a[sh], shPool.off.a[sh + 1]);
  const place = (e: number, i: number): RibbonPlace => {
    const code = on.has(e) ? ribbonAt(e, i) : -1, m = ribPool.byEdge.get(e);
    if (code < 0 || !m || code >> 1 === mm.ownShape.get(e)) return { edges: [e], at: [i], off: [0] };
    const d = ribPool.dep[m.off + i], mid = depPool.mid.a, gp = depPool.grp.a;
    let da = depPool.off.a[d], db = depPool.off.a[d + 1], self = da;
    while (self < db && depPool.flat.a[self] !== e) self++;
    // (the walk's tracks in e's ribbon there, next to each other)
    while (da < self && gp[da] !== gp[self]) da++;
    while (db > self + 1 && gp[db - 1] !== gp[self]) db--;
    const s = code & 1 ? -1 : 1, off = new Float64Array(db - da), own = mid[self];
    for (let k = da; k < db; k++) off[k - da] = s * (mid[k] - own);
    // A walk can split into several ribbons. Each group starts at its own pool index.
    return { walk: da, edges: depPool.flat.a.subarray(da, db), at: depPool.at.a.subarray(da, db), off };
  };
  return { order, rule, ribbon: { samples, pack, rails: opts.rails, place, at: (e, i) => (on.has(e) ? ribbonAt(e, i) : -1), ids: (sh) => view(shPool.ids, sh), edges: (sh) => view(shPool.edges, sh), changed: mmKept ? changedEdges : null } };
}


