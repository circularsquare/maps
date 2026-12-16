// Edges side by side (T-1799 stage 3, T-1848; notes/T-1799.md): every edge that carries lines is sampled
// every SAMPLE_M, and each sample records the other edges running beside it there, within CORRIDOR_M
// and about the same direction. The record is symmetric (a sample that sees an edge is put in that
// edge's sample at the same place), so both tracks see each other at the same places. `steadyBeside`
// (T-6079) then drops brief grazes and holds short gaps, once per pair of tracks, and `lineBands` makes the
// ribbon at each place from what it gives.

import { CORRIDOR_MIN_M, HOLD_M, HOLD_RUN_M } from "./bandConstants";
import { kAtY } from "./geo";
import { fault } from "./selfTest";

/** edges this close (m, centre line to centre line) run side by side */
export const CORRIDOR_M = 20;
/** an edge is sampled about this often, m */
export const SAMPLE_M = 25;
export const sampleCount = (metres: number) => Math.max(1, Math.round(metres / SAMPLE_M));
/** two edges run the same way when their directions agree to within about 25 degrees */
const COS_MIN = 0.9;
/** a track once beside stays beside out to this many times CORRIDOR_M */
const HOLD = 1.5;
/** a sample with nothing beside (shared, never written to) */
const NONE: number[] = [];

export interface EdgeSamples {
  /** samples, at (i + 0.5) / n of the edge's length a to b */
  n: number;
  /** the edge's length, m */
  len: number;
  /** per sample i, its neighbours from first[i] to first[i + 1] */
  first: Int32Array;
  /** per neighbour: the edge */
  edge: Int32Array;
  /** metres from this edge's centre line to the neighbour's, left of this edge's a to b */
  off: Float32Array;
  /** the neighbour's own sample at this place */
  at: Int32Array;
  /** +1 when the neighbour's a to b runs this edge's way, -1 against it */
  rel: Int8Array;
}

export interface Beside {
  edges: Map<number, EdgeSamples>;
  /** per edge, per edge beside it anywhere: [its offset averaged over every sample where they are
   * side by side (m, left of the first's a to b), rel, samples] */
  pair: Map<number, Map<number, [number, number, number]>>;
  /** T-4153: the edges whose samples, pairs, points or ends may differ from the last call's, null when any may (the maps
   * are the last call's, changed in place, when it gives a list) */
  remade?: readonly number[] | null;
}

interface Prep {
  id: number;
  p: Float32Array;
  /** local units per metre */
  k: number;
  /** arc length to each point, local units */
  cum: Float64Array;
  n: number;
  box: [number, number, number, number];
  /** its end nodes, and the unit direction it leaves each in (local units, over CONT_M) */
  a: number;
  b: number;
  da: [number, number];
  db: [number, number];
}

/** how far along an edge the direction it leaves a node in is measured, m */
const CONT_M = 30;

/** per sample `i`, records `first[i]` to `first[i + 1]` of `edge`, `off`, `at`, `rel` (as `EdgeSamples`', with `off`
 * unrounded); `first` null when no sample has any (T-4184: typed arrays, where a JS array a sample took several times
 * the memory) */
interface Recs { first: Int32Array | null; edge: Int32Array; off: Float64Array; at: Int32Array; rel: Int8Array }
/** one edge's raw records, before the mirror ones are added, as the hold kept them; `pre` (T-6261) the records before
 * the hold (the held ones' arrays when it dropped none), which an edit's call splices new samples into before holding
 * the whole edge again, as the hold needs a neighbour's runs along all of it */
interface Raw extends Recs { prep: Prep; pre: Recs }

const NO_EDGE = new Int32Array(0), NO_OFF = new Float64Array(0), NO_REL = new Int8Array(0);
const NO_RECS: Recs = { first: null, edge: NO_EDGE, off: NO_OFF, at: NO_EDGE, rel: NO_REL };
const noRecords = (prep: Prep): Raw => ({ prep, ...NO_RECS, pre: NO_RECS });

/** `rec`: per sample, [edge, off, at, rel] fours */
function packRecs(rec: readonly number[][]): Recs {
  let total = 0;
  for (const v of rec) total += v.length / 4;
  if (!total) return NO_RECS;
  const first = new Int32Array(rec.length + 1), edge = new Int32Array(total), off = new Float64Array(total), at = new Int32Array(total), rel = new Int8Array(total);
  let o = 0;
  rec.forEach((v, i) => {
    first[i] = o;
    for (let q = 0; q < v.length; q += 4, o++) {
      edge[o] = v[q];
      off[o] = v[q + 1];
      at[o] = v[q + 2];
      rel[o] = v[q + 3];
    }
  });
  first[rec.length] = o;
  return { first, edge, off, at, rel };
}
/** `held` the records the hold kept of `pre`; `dropped` whether it dropped any */
function packRaw(prep: Prep, held: readonly number[][], pre: readonly number[][], dropped: boolean): Raw {
  const h = packRecs(held);
  return { prep, ...h, pre: dropped ? packRecs(pre) : h };
}
const sameRecs = (a: Recs, b: Recs) => (a.first && b.first ? sameArr(a.first, b.first) && sameArr(a.edge, b.edge) && sameArr(a.off, b.off) && sameArr(a.at, b.at) && sameArr(a.rel, b.rel) : a.first === b.first);
/** whether two records of the same edge (the same prep) are the same, held and before the hold */
const sameRaw = (a: Raw, b: Raw) => a.prep === b.prep && sameRecs(a, b) && sameRecs(a.pre, b.pre);
/** whether an edge's points and ends are those `prep` was made from: the same values, not only the same array, as the
 * network hands a new array for a piece remade with the same centre line (T-6261) */
const samePoints = (prep: Prep, p: Float32Array, ed: { a: number; b: number }) => prep.a === ed.a && prep.b === ed.b && (prep.p === p || sameArr(prep.p, p));
/** `r` taking edge points `p` of the same values (so `shiftBeside` finds it by them) */
const withPoints = (r: Raw, p: Float32Array): Raw => (r.prep.p === p ? r : { ...r, prep: { ...r.prep, p } });

/** the last call's records by edge, kept while an edge and everything near it is as it was */
let cache = new Map<number, Raw>();
let cacheWithin = 0;
/** what the last call gave, handed back while nothing has changed */
let lastOut: Beside | null = null;
/** per edge, its samples as last given (the same object while unchanged) and its pair sums */
let made = new Map<number, { samples: EdgeSamples; sums: Map<number, [number, number, number]> }>();
/** per edge, the edges whose own records see it */
let seenBy = new Map<number, Set<number>>();
/** T-4153: `cache`'s edges' boxes in square cells of `size` local units (ids in no set order; one over more than IX_WIDE
 * cells in `wide`), and the most local units a metre of any of them (`kTop`, NaN when to be found again) and how many
 * have it, so an edit's call looks only near what changed */
interface BoxIx { size: number; cells: Map<number, number[]>; wide: Set<number>; kTop: number; kTopN: number }
let boxIx: BoxIx | null = null;
const IX_M = 2000, IX_WIDE = 64;
function ixCells(ix: BoxIx, b: Prep["box"], pad: number, f: (k: number) => void) {
  const s = ix.size;
  for (let cx = Math.floor((b[0] - pad) / s); cx <= Math.floor((b[2] + pad) / s); cx++)
    for (let cy = Math.floor((b[1] - pad) / s); cy <= Math.floor((b[3] + pad) / s); cy++) f(cx * 1_000_003 + cy);
}
const ixWide = (ix: BoxIx, b: Prep["box"]) => !((Math.floor(b[2] / ix.size) - Math.floor(b[0] / ix.size) + 1) * (Math.floor(b[3] / ix.size) - Math.floor(b[1] / ix.size) + 1) <= IX_WIDE);
function ixAdd(ix: BoxIx, e: Prep) {
  if (e.k > ix.kTop) (ix.kTop = e.k), (ix.kTopN = 1);
  else if (e.k === ix.kTop) ix.kTopN++;
  if (ixWide(ix, e.box)) { ix.wide.add(e.id); return; }
  ixCells(ix, e.box, 0, (k) => { const v = ix.cells.get(k); if (v) v.push(e.id); else ix.cells.set(k, [e.id]); });
}
function ixDrop(ix: BoxIx, e: Prep) {
  if (e.k === ix.kTop && --ix.kTopN === 0) ix.kTop = NaN;
  if (ix.wide.delete(e.id)) return;
  ixCells(ix, e.box, 0, (k) => {
    const v = ix.cells.get(k), at = v ? v.indexOf(e.id) : -1;
    if (at < 0) return;
    v![at] = v![v!.length - 1];
    v!.pop();
    if (!v!.length) ix.cells.delete(k);
  });
}
/** the index of `cache`, made once after a whole call */
function ixOf(): BoxIx {
  if (boxIx) return boxIx;
  let k = 1;
  for (const r of cache.values()) if (r.prep.k > k) k = r.prep.k;
  const ix: BoxIx = { size: IX_M * k, cells: new Map(), wide: new Set(), kTop: -Infinity, kTopN: 0 };
  for (const r of cache.values()) ixAdd(ix, r.prep);
  return (boxIx = ix);
}
/** the most local units a metre of `cache`'s edges */
function ixTop(ix: BoxIx): number {
  if (Number.isNaN(ix.kTop)) {
    ix.kTop = -Infinity;
    ix.kTopN = 0;
    for (const r of cache.values()) {
      if (r.prep.k > ix.kTop) (ix.kTop = r.prep.k), (ix.kTopN = 1);
      else if (r.prep.k === ix.kTop) ix.kTopN++;
    }
  }
  return ix.kTop;
}
/** the ids of `cache`'s edges whose boxes may come within `pad` of box `b` (each once) */
function ixNear(ix: BoxIx, b: Prep["box"], pad: number, out: Set<number>) {
  const s = ix.size, w = Math.floor((b[2] + pad) / s) - Math.floor((b[0] - pad) / s) + 1, h = Math.floor((b[3] + pad) / s) - Math.floor((b[1] - pad) / s) + 1;
  // (a box over more cells than there are edges, a long edge's or two far-apart changes': the edges' own boxes are tested instead)
  if (w * h > cache.size) {
    for (const [id, r] of cache) if (overlaps(r.prep.box, b, pad)) out.add(id);
    return;
  }
  for (const id of ix.wide) out.add(id);
  ixCells(ix, b, pad, (k) => { for (const id of ix.cells.get(k) ?? []) out.add(id); });
}

/** T-4103: the view's anchor moved (`shiftNetCache`): each edge in `moved` is the same track in the moved frame, so its
 * records (metres along and across edges) carry over to its new points, and a next call that finds them unchanged
 * gives what it gave before. Without this a far jump of the view worked every edge out again. */
/** T-4153: what `besideSamples` keeps between calls, one per network cache (map/network.ts), so a build from scratch
 * beside the kept one (`?patch=check`) neither reads nor moves it; the module's variables hold the one in use */
export interface BesideState { cache: Map<number, Raw>; within: number; lastOut: Beside | null; made: typeof made; seenBy: Map<number, Set<number>>; boxIx: BoxIx | null; steady: Steady | null }
export const newBesideState = (): BesideState => ({ cache: new Map(), within: 0, lastOut: null, made: new Map(), seenBy: new Map(), boxIx: null, steady: null });
const sharedBeside: BesideState = { cache, within: cacheWithin, lastOut, made, seenBy, boxIx, steady: null };
let inUse = sharedBeside;
function useBeside(st: BesideState) {
  if (st === inUse) return;
  Object.assign(inUse, { cache, within: cacheWithin, lastOut, made, seenBy, boxIx });
  ({ cache, within: cacheWithin, lastOut, made, seenBy, boxIx } = st);
  inUse = st;
}
export function shiftBeside(moved: ReadonlyMap<Float32Array, Float32Array>, st: BesideState = sharedBeside) {
  useBeside(st);
  boxIx = null;
  for (const [id, r] of cache) {
    const p = moved.get(r.prep.p);
    if (!p || p.length !== r.prep.p.length) continue;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < p.length; i += 3) {
      if (p[i] < x0) x0 = p[i];
      if (p[i] > x1) x1 = p[i];
      if (p[i + 1] < y0) y0 = p[i + 1];
      if (p[i + 1] > y1) y1 = p[i + 1];
    }
    cache.set(id, { ...r, prep: { ...r.prep, p, k: kAtY((y0 + y1) / 2), box: [x0, y0, x1, y1] } });
  }
}

function prepOf(id: number, p: Float32Array, a: number, b: number): Prep | null {
  const m = p.length / 3;
  if (m < 2) return null;
  const cum = new Float64Array(m);
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < m; i++) {
    const x = p[i * 3], y = p[i * 3 + 1];
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
    if (i) cum[i] = cum[i - 1] + Math.hypot(x - p[i * 3 - 3], y - p[i * 3 - 2]);
  }
  const k = kAtY((y0 + y1) / 2);
  const len = cum[m - 1] / k;
  if (!(len > 0)) return null;
  const leave = (fromA: boolean): [number, number] => {
    const at = (i: number) => (fromA ? i : m - 1 - i), x0 = p[at(0) * 3], y0 = p[at(0) * 3 + 1];
    let i = 1;
    while (i < m - 1 && Math.abs(cum[at(i)] - cum[at(0)]) < CONT_M * k) i++;
    const dx = p[at(i) * 3] - x0, dy = p[at(i) * 3 + 1] - y0, d = Math.hypot(dx, dy) || 1;
    return [dx / d, dy / d];
  };
  return { id, p, k, cum, n: sampleCount(len), box: [x0, y0, x1, y1], a, b, da: leave(true), db: leave(false) };
}

/** whether `f` carries on from `e` through a node they share (the next stretch of the same track,
 * which is beside `e` only where they meet), rather than leaving it side by side */
function carriesOn(e: Prep, f: Prep): boolean {
  for (const [n, d] of [[e.a, e.da], [e.b, e.db]] as const) {
    const g = f.a === n ? f.da : f.b === n ? f.db : null;
    // arriving along e is the reverse of leaving along it
    if (g && -(d[0] * g[0] + d[1] * g[1]) > 0.5) return true;
  }
  return false;
}

const sameArr = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false;
  return true;
};

/** box tests past which every edge is worked out again (a few ms of tests; an edit that changes that much is mostly redone) */
const MANY_TESTS = 4e6;

const overlaps = (a: Prep["box"], b: Prep["box"], pad: number) => !(a[2] + pad < b[0] || b[2] + pad < a[0] || a[3] + pad < b[1] || b[3] + pad < a[1]);

/**
 * Per edge of `ids` (edges that carry lines), its samples and what runs beside each. `pts`: each
 * edge's local polyline (x, y, z triples, a to b); `ends` its nodes. `within`: CORRIDOR_M unless a
 * check asks otherwise. `changes` (T-4153): the edges whose points, ends or place in `ids` may differ from the last
 * call's, so the call looks again only at those and the edges near them, and changes the last call's maps in place.
 */
export function besideSamples(ids: readonly number[] | ReadonlyMap<number, unknown>, pts: ReadonlyMap<number, Float32Array>, ends: ReadonlyMap<number, { a: number; b: number }>, within = CORRIDOR_M, st: BesideState = sharedBeside, changes?: { edges: Iterable<number>[]; has: (id: number) => boolean }): Beside {
  useBeside(st);
  if (within !== cacheWithin) (cache = new Map()), (lastOut = null), (boxIx = null);
  cacheWithin = within;
  if (changes && lastOut) {
    const out = besideChanged(changes, pts, ends, within);
    if (out) return out;
  }
  const list: Prep[] = [];
  let raw = new Map<number, Raw>();
  const changed: Prep["box"][] = [];
  const seen = new Set<number>();
  let kMax = 1;
  // (T-4153: the edges in id order, which no edit moves, so the order of each sample's records, and the ribbons walked
  // from them, is the same as from scratch whatever order the lines name the edges in)
  const byId = (Array.isArray(ids) ? [...ids] : [...(ids as ReadonlyMap<number, unknown>).keys()]).sort((a, b) => a - b);
  for (const id of byId) {
    const p = pts.get(id), ed = ends.get(id);
    if (!p || !ed) continue;
    seen.add(id);
    let old = cache.get(id);
    if (old && samePoints(old.prep, p, ed)) {
      // (the cache takes it too, so the check below finds it unchanged)
      if (old.prep.p !== p) cache.set(id, (old = withPoints(old, p)));
      list.push(old.prep);
      raw.set(id, old);
      if (old.prep.k > kMax) kMax = old.prep.k;
      continue;
    }
    if (old) changed.push(old.prep.box);
    const e = prepOf(id, p, ed.a, ed.b);
    if (!e) continue;
    list.push(e);
    changed.push(e.box);
    if (e.k > kMax) kMax = e.k;
  }
  for (const [id, old] of cache) if (!seen.has(id)) changed.push(old.prep.box);
  const reach = HOLD * within * kMax;
  // edges to work out again: new or moved ones, and any near where something changed (T-4153: each edge tested against
  // every change, past MANY_TESTS all worked out again; a long line removed costs the edges near its track)
  const redo: Prep[] = [];
  const many = changed.length * list.length > MANY_TESTS;
  const all = boxOfAll(changed);
  for (const e of list) {
    const r = raw.get(e.id);
    if (!r || many || (changed.length && overlaps(all, e.box, reach) && changed.some((b) => overlaps(b, e.box, reach)))) redo.push(e);
  }
  if (!redo.length && !changed.length && lastOut && raw.size === cache.size) {
    lastOut.remade = [];
    return lastOut;
  }
  if (redo.length) {
    const area = boxOfAll(redo.map((e) => e.box));
    // (every edge near those, whose segments they are looked for among)
    const near = redo.length === list.length ? list : list.filter((e) => overlaps(e.box, area, reach));
    for (const [id, r] of recordsOf(redo, near, reach, within)) raw.set(id, r);
    // (those new since the last call came last)
    const sorted = new Map<number, Raw>();
    for (const id of byId) {
      const r = raw.get(id);
      if (r) sorted.set(id, r);
    }
    raw = sorted;
  }
  // T-2238: an edge's samples as given (its own records and the mirrors of others') are made again only
  // where its own records or those of an edge seeing it were, so an edit's call costs what it touched
  const whole = !lastOut || many || redo.length === list.length;
  const redone: number[] = [];
  for (const id of raw.keys()) if (whole || raw.get(id) !== cache.get(id)) redone.push(id);
  for (const id of cache.keys()) if (!raw.has(id)) redone.push(id);
  if (whole) seenBy = new Map();
  const remake = seersMoved(redone, (g) => (whole ? undefined : cache.get(g)), (g) => raw.get(g));
  cache = raw;
  // (T-4153: the index an edit's call looks near what changed by, made now so the first edit does not wait for it)
  boxIx = null;
  ixOf();
  for (const id of [...made.keys()]) if (!raw.has(id)) (made.delete(id), seenBy.delete(id));
  remakeSamples(remake);
  const out: Beside = { edges: new Map(), pair: new Map(), remade: null };
  for (const id of raw.keys()) {
    const m = made.get(id)!;
    out.edges.set(id, m.samples);
    for (const [f, x] of m.sums) putPair(out, id, f, x);
  }
  return (lastOut = out);
}

const boxOfAll = (boxes: readonly Prep["box"][]): Prep["box"] => {
  const all: Prep["box"] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const b of boxes) (all[0] = Math.min(all[0], b[0])), (all[1] = Math.min(all[1], b[1])), (all[2] = Math.max(all[2], b[2])), (all[3] = Math.max(all[3], b[3]));
  return all;
};

/** the pair of edges `id` and `f` (f the higher id) side by side: [offset sum, rel, samples], put both ways */
function putPair(out: Beside, id: number, f: number, [sum, rel, n]: [number, number, number]) {
  const side = (a: number, b: number, x: [number, number, number]) => {
    let m = out.pair.get(a);
    if (!m) out.pair.set(a, (m = new Map()));
    m.set(b, x);
  };
  side(id, f, [sum / n, rel, n]);
  side(f, id, [(-sum / n) * rel, rel, n]);
}
/** `putPair` undone, an edge with no pair left losing its map (as a whole call never makes one) */
function unpair(out: Beside, f: number, g: number) {
  for (const [a, b] of [[f, g], [g, f]]) {
    const m = out.pair.get(a);
    if (m && m.delete(b) && !m.size) out.pair.delete(a);
  }
}

/**
 * T-4153: the last call's samples and pairs brought up to date in place where `changes` say edges may differ: those
 * whose points, ends or place among the edges with lines changed are prepared again, and the edges near them worked out
 * again as a whole call would (in id order where order counts). Null when so much changed that a whole call is quicker.
 */
function besideChanged(changes: { edges: Iterable<number>[]; has: (id: number) => boolean }, pts: ReadonlyMap<number, Float32Array>, ends: ReadonlyMap<number, { a: number; b: number }>, within: number): Beside | null {
  const out = lastOut!;
  const changed: Prep["box"][] = [], fresh = new Map<number, Prep>(), gone: number[] = [];
  const looked = new Set<number>();
  for (const list of changes.edges) for (const id of list) {
    if (looked.has(id)) continue;
    looked.add(id);
    const old = cache.get(id), p = pts.get(id), ed = ends.get(id), carries = !!p && !!ed && changes.has(id);
    if (carries && old && samePoints(old.prep, p!, ed!)) {
      cache.set(id, withPoints(old, p!));
      continue;
    }
    if (old) changed.push(old.prep.box);
    const e = carries ? prepOf(id, p!, ed!.a, ed!.b) : null;
    if (e) {
      fresh.set(id, e);
      changed.push(e.box);
    } else if (old) gone.push(id);
  }
  if (!changed.length) {
    out.remade = [];
    return out;
  }
  // (the most local units a metre of any edge, as a whole call takes it: T-4153, the index's most, unless every edge with
  // it is made again here)
  const ix = ixOf();
  let kMax = 1, n = fresh.size, topFresh = 0;
  const top = ixTop(ix);
  for (const id of fresh.keys()) {
    const r = cache.get(id);
    if (r) { if (r.prep.k === top) topFresh++; } else n++;
  }
  n += cache.size - fresh.size;
  if (topFresh < ix.kTopN) kMax = Math.max(kMax, top);
  else for (const [id, r] of cache) if (!fresh.has(id) && r.prep.k > kMax) kMax = r.prep.k;
  for (const e of fresh.values()) if (e.k > kMax) kMax = e.k;
  if (changed.length * n > MANY_TESTS) return null;
  const reach = HOLD * within * kMax, all = boxOfAll(changed);
  const goneSet = new Set(gone);
  // edges to work out again: the fresh ones whole, and each kept one whose box comes within reach of a changed box at its
  // samples within reach of one (T-6261: only those can see a changed edge); the edges those samples may see are within
  // twice that of a changed box
  const redo: Prep[] = [], near: Prep[] = [], masked = new Map<number, Raw>(), ids = new Set<number>();
  for (const b of changed) ixNear(ix, b, 2 * reach, ids);
  for (const id of ids) {
    const r = cache.get(id);
    if (!r || fresh.has(id) || goneSet.has(id) || !overlaps(all, r.prep.box, 2 * reach) || !changed.some((b) => overlaps(b, r.prep.box, 2 * reach))) continue;
    near.push(r.prep);
    if (changed.some((b) => overlaps(b, r.prep.box, reach))) (redo.push(r.prep), masked.set(id, r));
  }
  for (const e of fresh.values()) (redo.push(e), near.push(e));
  // (in id order, as a whole call works them out)
  redo.sort((a, b) => a.id - b.id);
  near.sort((a, b) => a.id - b.id);
  const named = new Map<number, Set<number>>();
  const got = recordsOf(redo, near, reach, within, { masked, changed, named });
  // (an edge whose records came out the same kept its object)
  const redone = [...[...got].filter(([id, r]) => r !== cache.get(id)).map(([id]) => id), ...gone];
  const was = new Map<number, Raw | undefined>();
  for (const g of redone) was.set(g, cache.get(g));
  for (const [id, r] of got) cache.set(id, r);
  for (const id of gone) cache.delete(id);
  for (const g of redone) {
    const o = was.get(g)?.prep, p = cache.get(g)?.prep;
    if (o === p) continue;
    if (o) ixDrop(ix, o);
    if (p && fault !== "corridors") ixAdd(ix, p);
  }
  const remake = seersMoved(redone, (g) => was.get(g), (g) => cache.get(g), (g) => named.get(g));
  const oldSums = new Map<number, Map<number, [number, number, number]> | undefined>();
  for (const id of gone) {
    oldSums.set(id, made.get(id)?.sums);
    made.delete(id);
    seenBy.delete(id);
  }
  for (const f of remake) if (!oldSums.has(f)) oldSums.set(f, made.get(f)?.sums);
  const remade = remakeSamples(remake);
  // the samples and pairs of the edges whose own changed, in the last call's maps
  const touched = [...gone, ...remade];
  for (const f of touched) {
    for (const g of oldSums.get(f)?.keys() ?? []) unpair(out, f, g);
    const m = made.get(f);
    if (!m) {
      out.edges.delete(f);
      continue;
    }
    out.edges.set(f, m.samples);
  }
  for (const f of remade) for (const [g, x] of made.get(f)!.sums) putPair(out, f, g, x);
  // (a fresh edge whose samples came out the same is named too, as its points or ends differ; not in `touched` above,
  // whose unpairing only `remade`'s pairs put back)
  out.remade = [...new Set([...touched, ...fresh.keys()])];
  return out;
}

/** sample `i`'s records of `r`, as fours */
function recsAt(r: Recs, i: number): number[] {
  if (!r.first || r.first[i] === r.first[i + 1]) return NONE;
  const v: number[] = [];
  for (let x = r.first[i]; x < r.first[i + 1]; x++) v.push(r.edge[x], r.off[x], r.at[x], r.rel[x]);
  return v;
}

/**
 * each sample's records of the edges `redo` (in id order): the other edges of `near` beside it there. T-6261, an edge of
 * `mask.masked` (its last records by id): only its samples within `reach` of a `mask.changed` box are looked at again
 * (no other can see a changed edge), the rest keep their records before the hold, and the hold runs over the whole edge;
 * it keeps its last records object when they come out the same, and `mask.named` gets the edges its looked-at samples
 * named before or name now (the only ones its held records of may have changed)
 */
function recordsOf(redo: readonly Prep[], near: readonly Prep[], reach: number, within: number, mask?: { masked: ReadonlyMap<number, Raw>; changed: readonly Prep["box"][]; named: Map<number, Set<number>> }): Map<number, Raw> {
  const raw = new Map<number, Raw>();
  const cell = 3 * reach;
  // a grid of the segments of every edge near those, cells several reaches wide
  const grid = new Map<number, number[]>();
  // (a small integer, wrapping every 32768 cells: cells that share one are only looked at twice)
  const key = (ix: number, iy: number) => ((ix & 32767) << 15) | (iy & 32767);
  near.forEach((e, ei) => {
    const P = e.p;
    for (let j = 0; j + 1 < P.length / 3; j++) {
      const ax = P[j * 3], ay = P[j * 3 + 1], bx = P[j * 3 + 3], by = P[j * 3 + 4];
      const cx0 = Math.floor(Math.min(ax, bx) / cell), cx1 = Math.floor(Math.max(ax, bx) / cell);
      const cy0 = Math.floor(Math.min(ay, by) / cell), cy1 = Math.floor(Math.max(ay, by) / cell);
      for (let cx = cx0; cx <= cx1; cx++) for (let cy = cy0; cy <= cy1; cy++) {
        const c = key(cx, cy);
        const v = grid.get(c);
        if (v) v.push(ei * 1048576 + j);
        else grid.set(c, [ei * 1048576 + j]);
      }
    }
  });
  const bestD = new Float64Array(near.length).fill(Infinity), bestJ = new Int32Array(near.length), bestT = new Float64Array(near.length);
  const touched: number[] = [];
  const index = new Map(near.map((e, i) => [e.id, i]));
  for (const e of redo) {
    const me = index.get(e.id)!, P = e.p, m = P.length / 3, total = e.cum[m - 1];
    const rec: number[][] = [];
    const carry = new Map<number, boolean>();
    const old = mask?.masked.get(e.id), names = old && new Set<number>();
    // the other edges in or next to its cells: none (most track in the country) and every sample
    // is empty; else a sample is only looked at near one of their boxes (a masked edge's `near` holds only the edges
    // near its looked-at samples, so it looks those up instead)
    const boxes: Prep["box"][] = [];
    if (!old) {
      const cells = new Set<number>(), cand = new Set<number>();
      for (let j = 0; j + 1 < m; j++) {
        const cx0 = Math.floor(Math.min(P[j * 3], P[j * 3 + 3]) / cell) - 1, cx1 = Math.floor(Math.max(P[j * 3], P[j * 3 + 3]) / cell) + 1;
        const cy0 = Math.floor(Math.min(P[j * 3 + 1], P[j * 3 + 4]) / cell) - 1, cy1 = Math.floor(Math.max(P[j * 3 + 1], P[j * 3 + 4]) / cell) + 1;
        for (let cx = cx0; cx <= cx1; cx++) for (let cy = cy0; cy <= cy1; cy++) cells.add(key(cx, cy));
      }
      for (const c of cells) for (const code of grid.get(c) ?? []) {
        const fi = Math.floor(code / 1048576);
        if (fi !== me) cand.add(fi);
      }
      for (const fi of cand) if (!carriesOn(e, near[fi]) && overlaps(e.box, near[fi].box, reach)) boxes.push(near[fi].box);
      if (!boxes.length) {
        raw.set(e.id, noRecords(e));
        continue;
      }
    }
    let seg = 0, looked = false;
    for (let i = 0; i < e.n; i++) {
      const want = ((i + 0.5) / e.n) * total;
      while (seg < m - 2 && e.cum[seg + 1] < want) seg++;
      const sl = e.cum[seg + 1] - e.cum[seg], f = sl > 0 ? (want - e.cum[seg]) / sl : 0;
      const dx = P[seg * 3 + 3] - P[seg * 3], dy = P[seg * 3 + 4] - P[seg * 3 + 1], dl = Math.hypot(dx, dy) || 1;
      const px = P[seg * 3] + dx * f, py = P[seg * 3 + 1] + dy * f, tx = dx / dl, ty = dy / dl;
      const r = HOLD * within * e.k;
      if (old) {
        const was = recsAt(old.pre, i);
        if (!mask!.changed.some((b) => px >= b[0] - reach && px <= b[2] + reach && py >= b[1] - reach && py <= b[3] + reach)) {
          rec.push(was);
          continue;
        }
        for (let q = 0; q < was.length; q += 4) names!.add(was[q]);
        looked = true;
      } else {
        let inBox = false;
        for (let q = 0; q < boxes.length && !inBox; q++) {
          const b = boxes[q];
          inBox = px > b[0] - r && px < b[2] + r && py > b[1] - r && py < b[3] + r;
        }
        if (!inBox) {
          rec.push(NONE);
          continue;
        }
      }
      const found: number[] = [];
      for (let cx = Math.floor((px - r) / cell); cx <= Math.floor((px + r) / cell); cx++) for (let cy = Math.floor((py - r) / cell); cy <= Math.floor((py + r) / cell); cy++) {
        const v = grid.get(key(cx, cy));
        if (!v) continue;
        for (const code of v) {
          const fi = Math.floor(code / 1048576);
          if (fi === me) continue;
          let on = carry.get(fi);
          if (on === undefined) carry.set(fi, (on = carriesOn(e, near[fi])));
          if (on) continue;
          const j = code - fi * 1048576, Q = near[fi].p;
          const ax = Q[j * 3], ay = Q[j * 3 + 1], ex = Q[j * 3 + 3] - ax, ey = Q[j * 3 + 4] - ay, l2 = ex * ex + ey * ey;
          const t = l2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * ex + (py - ay) * ey) / l2)) : 0;
          const d = (ax + ex * t - px) ** 2 + (ay + ey * t - py) ** 2;
          if (d > r * r) continue;
          if (bestD[fi] === Infinity) touched.push(fi);
          if (d < bestD[fi]) {
            bestD[fi] = d;
            bestJ[fi] = j;
            bestT[fi] = t;
          }
        }
      }
      for (const fi of touched) {
        const F = near[fi], Q = F.p, j = bestJ[fi], t = bestT[fi];
        const ex = Q[j * 3 + 3] - Q[j * 3], ey = Q[j * 3 + 4] - Q[j * 3 + 1], el = Math.hypot(ex, ey) || 1;
        const c = (tx * ex + ty * ey) / el;
        if (Math.abs(c) >= COS_MIN) {
          const qx = Q[j * 3] + ex * t, qy = Q[j * 3 + 1] + ey * t;
          // left of the direction (tx, ty), local y pointing south, is (ty, -tx)
          const off = ((qx - px) * ty - (qy - py) * tx) / e.k;
          const u = (F.cum[j] + t * el) / F.cum[F.cum.length - 1];
          found.push(F.id, off, Math.min(F.n - 1, Math.floor(u * F.n)), c > 0 ? 1 : -1);
        }
        bestD[fi] = Infinity;
      }
      touched.length = 0;
      if (names) for (let q = 0; q < found.length; q += 4) names.add(found[q]);
      rec.push(found);
    }
    if (old && !looked) {
      raw.set(e.id, old);
      continue;
    }
    // past `within` (up to HOLD times it) a neighbour stays beside only along from where it was
    // within, so a track at about `within` does not come and go
    const held = new Map<number, Uint8Array>();
    rec.forEach((v, i) => {
      for (let q = 0; q < v.length; q += 4) {
        let h = held.get(v[q]);
        if (!h) held.set(v[q], (h = new Uint8Array(e.n)));
        h[i] = Math.abs(v[q + 1]) <= within ? 2 : 1;
      }
    });
    for (const h of held.values()) {
      for (let i = 1; i < h.length; i++) if (h[i] === 1 && h[i - 1] === 2) h[i] = 2;
      for (let i = h.length - 2; i >= 0; i--) if (h[i] === 1 && h[i + 1] === 2) h[i] = 2;
    }
    let dropped = false;
    const kept = rec.map((v, i) => {
      if (!v.length) return v;
      const keep: number[] = [];
      for (let q = 0; q < v.length; q += 4) if (held.get(v[q])![i] === 2) keep.push(v[q], v[q + 1], v[q + 2], v[q + 3]);
      if (keep.length < v.length) dropped = true;
      return keep;
    });
    const now = packRaw(e, kept, rec, dropped);
    raw.set(e.id, old && sameRaw(old, now) ? old : now);
    if (names) mask!.named.set(e.id, names);
  }
  return raw;
}

/** the edges whose samples are to be made again: each edge redone, and every edge its records named before (`was`) or
 * name now (`now`), of those `only` names for it when it gives a set (the only ones its records of may have changed);
 * `seenBy` brought up to date */
function seersMoved(redone: readonly number[], was: (g: number) => Raw | undefined, now: (g: number) => Raw | undefined, only: (g: number) => ReadonlySet<number> | undefined = () => undefined): Set<number> {
  const targets = (r: Raw | undefined, f: (t: number) => void) => { if (r) for (let x = 0; x < r.edge.length; x++) f(r.edge[x]); };
  const remake = new Set<number>();
  for (const g of redone) {
    if (now(g)) remake.add(g);
    const o = only(g);
    targets(was(g), (t) => { seenBy.get(t)?.delete(g); if (!o || o.has(t)) remake.add(t); });
    targets(now(g), (t) => {
      let s = seenBy.get(t);
      if (!s) seenBy.set(t, (s = new Set()));
      s.add(g);
      if (!o || o.has(t)) remake.add(t);
    });
  }
  return remake;
}

/** the samples (`made`) of the edges `remake` made again from `cache`; those whose samples changed */
function remakeSamples(remake: ReadonlySet<number>): number[] {
  // per edge to make again, the records of the edges seeing it (sample, place in it), in id order of the edges seeing
  // it, each seeing edge's records read once
  const seers = new Set<number>();
  for (const f of remake) if (cache.has(f)) for (const g of seenBy.get(f) ?? []) if (cache.has(g)) seers.add(g);
  const seenAt = new Map<number, number[]>();
  for (const g of [...seers].sort((a, b) => a - b)) {
    const { first, edge } = cache.get(g)!;
    if (first) for (let i = 0; i + 1 < first.length; i++) for (let x = first[i]; x < first[i + 1]; x++) {
      if (!remake.has(edge[x])) continue;
      let s = seenAt.get(edge[x]);
      if (!s) seenAt.set(edge[x], (s = []));
      s.push(g, i, x);
    }
  }
  const changed: number[] = [];
  for (const f of remake) {
    const r = cache.get(f);
    if (!r) continue;
    // the mirror of each record of an edge seeing f, where f's sample there did not see that edge
    // itself, after that sample's own records
    // (per sample the edges it lists, kept once a mirror comes to it, rather than its list looked
    // through for each: a sample in a bundle of thirty tracks takes hundreds)
    const nS = r.prep.n, F0 = r.first, extra = new Map<number, number[]>(), lists = new Map<number, Set<number>>(), by = seenAt.get(f) ?? [];
    for (let t = 0; t < by.length; t += 3) {
      const g = by[t], i = by[t + 1], U = cache.get(g)!, x = by[t + 2], s = U.at[x];
      let has = lists.get(s);
      if (!has) {
        has = new Set();
        if (F0) for (let y = F0[s]; y < F0[s + 1]; y++) has.add(r.edge[y]);
        lists.set(s, has);
      }
      if (has.has(g)) continue;
      has.add(g);
      let e = extra.get(s);
      if (!e) extra.set(s, (e = []));
      e.push(g, -U.off[x] * U.rel[x], i, U.rel[x]);
    }
    const own = (s: number, each: (edge: number, off: number, at: number, rel: number) => void) => {
      if (F0) for (let y = F0[s]; y < F0[s + 1]; y++) each(r.edge[y], r.off[y], r.at[y], r.rel[y]);
      const e = extra.get(s);
      if (e) for (let y = 0; y < e.length; y += 4) each(e[y], e[y + 1], e[y + 2], e[y + 3]);
    };
    // each pair's offset over all the places it is side by side, from the lower id edge
    const sums = new Map<number, [number, number, number]>();
    let total = 0;
    for (let s = 0; s < nS; s++) own(s, (g, d, _at, rl) => {
      total++;
      if (g < f) return;
      const old = sums.get(g);
      if (old) {
        old[0] += d;
        old[2]++;
      } else sums.set(g, [d, rl, 1]);
    });
    const first = new Int32Array(nS + 1), edge = new Int32Array(total), off = new Float32Array(total), at = new Int32Array(total), rel = new Int8Array(total);
    let o = 0;
    for (let s = 0; s < nS; s++) {
      first[s] = o;
      own(s, (g, d, a, rl) => {
        edge[o] = g;
        off[o] = d;
        at[o] = a;
        rel[o] = rl;
        o++;
      });
    }
    first[nS] = o;
    const len = r.prep.cum[r.prep.cum.length - 1] / r.prep.k, was = made.get(f)?.samples;
    // the same samples as before stay the same object, which tells `lineBands` nothing changed there
    if (was && was.n === r.prep.n && Object.is(was.len, len) && sameArr(was.first, first) && sameArr(was.edge, edge) && sameArr(was.off, off) && sameArr(was.at, at) && sameArr(was.rel, rel)) continue;
    made.set(f, { samples: { n: r.prep.n, len, first, edge, off, at, rel }, sums });
    changed.push(f);
  }
  return changed;
}

/** an edge's samples' pair sums, from the lower id edge of each pair (as `remakeSamples` makes them) */
function sumsOf(f: number, s: EdgeSamples): Map<number, [number, number, number]> {
  const sums = new Map<number, [number, number, number]>();
  for (let x = 0; x < s.edge.length; x++) {
    const g = s.edge[x];
    if (g < f) continue;
    const old = sums.get(g);
    if (old) (old[0] += s.off[x]), old[2]++;
    else sums.set(g, [s.off[x], s.rel[x], 1]);
  }
  return sums;
}

/** T-6079: what `steadyBeside` decided for an edge from its own place: which raw records belong to a brief graze (`drop`,
 * 1 each, null when none), the records a held gap adds (sample, edge, off, at, rel fives), and the partner pieces its gaps
 * were measured against */
interface Own { drop: Uint8Array | null; fills: number[]; consulted: readonly number[] }
/** what `steadyBeside` keeps between calls, on its `BesideState` (so a check's fresh state never reads it) */
interface Steady {
  /** per edge, the raw samples last read, and its ends */
  raw: Map<number, EdgeSamples>;
  ends: Map<number, { a: number; b: number }>;
  /** per node, the edges with lines ending there */
  at: Map<number, number[]>;
  own: Map<number, Own>;
  /** per edge, the edges whose gaps were measured against it, and the edges whose fills name it */
  consultedBy: Map<number, Set<number>>;
  fillTo: Map<number, Set<number>>;
  made: Map<number, { samples: EdgeSamples; sums: Map<number, [number, number, number]> }>;
  out: Beside;
  /** the hold reach (m) it was made with */
  reach: number;
}
const FILL = 5;
/** how far along a partner's track (through plain joints) `steadyBeside` takes its pieces as one track: twice a gap, so
 * a gap's far end is among them however the gap sits against the partner's pieces, and as far as an edit's change
 * is followed to the gaps that may join or split over it */
const TRACK_M = 2 * HOLD_RUN_M;
/** record keys: edge times this plus record or sample index */
const KEY_M = 2 ** 21;

/**
 * T-6079 (notes/draw-redesign-design.md L2): `besideSamples`' records steadied once per pair of tracks, for every drawing
 * reader. A brief graze goes: the records of a stretch where two tracks are beside each other for under CORRIDOR_MIN_M,
 * followed along each track through every joint onto the piece carrying it on (so a junction graze goes but a pair that
 * runs on past a junction stays).
 * A short gap is held: where a pair parts for at most HOLD_RUN_M along a track (through joints of exactly two lined
 * edges) and every sample of the gap is within HOLD_M of the other track's pieces, the gap's samples see the nearest
 * piece, mirrored onto it. T-6181, with a `reach` (m): a pair held where it parts, from each end of where it is beside,
 * along either track through plain joints while each sample is beside the other track's pieces (not past its end)
 * within `reach` and within 25 degrees of their way, up to HOLD_RUN_M (a pack never spans more than SPAN_M, so the
 * pack's caller holds out to it). Both tracks of a pair come out alike. Its input is `beside` and the points and ends
 * of its edges, so an edit's call looks again only where `beside.remade` names; an edge whose result is the same keeps
 * the same samples object.
 */
export function steadyBeside(beside: Beside, pts: ReadonlyMap<number, Float32Array>, ends: ReadonlyMap<number, { a: number; b: number }>, st: BesideState = sharedBeside, reach = 0): Beside {
  const raw = beside.edges, old = st.steady, whole = !old || !beside.remade || old.reach !== reach;
  const S: Steady = whole ? { raw: new Map(), ends: new Map(), at: new Map(), own: new Map(), consultedBy: new Map(), fillTo: new Map(), made: new Map(), out: { edges: new Map(), pair: new Map(), remade: null }, reach } : old;
  st.steady = S;
  const C = new Set<number>(whole ? raw.keys() : beside.remade);
  if (!C.size) {
    S.out.remade = whole ? null : [];
    return S.out;
  }
  useBeside(st);
  const link = (e: number, ed: { a: number; b: number } | undefined, add: boolean) => {
    if (ed) for (const n of ed.a === ed.b ? [ed.a] : [ed.a, ed.b]) {
      const v = S.at.get(n);
      if (add) { if (v) v.push(e); else S.at.set(n, [e]); }
      else if (v) {
        const i = v.indexOf(e);
        if (i >= 0) v.splice(i, 1);
        if (!v.length) S.at.delete(n);
      }
    }
  };
  // the edges changed, and those meeting them (a joint's count of edges may have changed)
  const C1 = new Set(C);
  const meeting = (ed: { a: number; b: number } | undefined) => { if (ed) for (const n of [ed.a, ed.b]) for (const g of S.at.get(n) ?? []) C1.add(g); };
  if (!whole) for (const e of C) meeting(S.ends.get(e));
  for (const e of C) {
    link(e, S.ends.get(e), false);
    const ed = raw.has(e) ? ends.get(e) : undefined;
    if (ed) {
      const c = { a: ed.a, b: ed.b };
      S.ends.set(e, c);
      link(e, c, true);
    } else S.ends.delete(e);
  }
  if (!whole) for (const e of C) meeting(S.ends.get(e));
  /** the edges on from edge e through node n while each joint has exactly two edges with lines, each with whether it is
   * walked b to a, until `bound` metres */
  const onFrom = (e: number, n: number, bound: number): [number, boolean][] => {
    const out: [number, boolean][] = [], seen = new Set([e]);
    let g = e, d = 0;
    while (d < bound) {
      const v = S.at.get(n);
      if (!v || v.length !== 2) break;
      const h = v[0] === g ? v[1] : v[0], he = S.ends.get(h)!;
      if (seen.has(h) || he.a === he.b) break;
      seen.add(h);
      const rev = he.b === n;
      out.push([h, rev]);
      d += raw.get(h)!.len;
      n = rev ? he.a : he.b;
      g = h;
    }
    return out;
  };
  // and every edge any of those saw, was held against, or had its gaps measured against, and those the rest of their
  // track within a held gap sees (a piece changed in a gap can join two partners into one track)
  const N = new Set(C1);
  const names = (s: EdgeSamples | undefined) => { if (s) for (let x = 0; x < s.edge.length; x++) N.add(s.edge[x]); };
  if (!whole) for (const e of C1) {
    names(S.raw.get(e));
    names(raw.get(e));
    names(S.made.get(e)?.samples);
    for (const g of S.consultedBy.get(e) ?? []) N.add(g);
    const ed = S.ends.get(e);
    if (ed) for (const [g] of [...onFrom(e, ed.a, TRACK_M), ...onFrom(e, ed.b, TRACK_M)]) names(raw.get(g));
  }
  const remade: number[] = [];
  const index = (m: Map<number, Set<number>>, keys: Iterable<number>, e: number, add: boolean) => {
    for (const g of keys) {
      let v = m.get(g);
      if (add) { if (!v) m.set(g, (v = new Set())); v.add(e); }
      else if (v) { v.delete(e); if (!v.size) m.delete(g); }
    }
  };
  const fillEdges = (o: Own | undefined) => { const v: number[] = []; if (o) for (let q = 0; q < o.fills.length; q += FILL) v.push(o.fills[q + 1]); return v; };
  const dropPairs = (f: number) => { for (const g of S.made.get(f)?.sums.keys() ?? []) unpair(S.out, f, g); };
  for (const e of C) {
    if (raw.has(e)) { S.raw.set(e, raw.get(e)!); continue; }
    S.raw.delete(e);
    const o = S.own.get(e);
    if (o) (index(S.consultedBy, o.consulted, e, false), index(S.fillTo, fillEdges(o), e, false));
    S.own.delete(e);
    dropPairs(e);
    S.made.delete(e);
    S.out.edges.delete(e);
    remade.push(e);
  }
  // the edges whose own result may differ: those within a graze of those (through any joint), and the edges whose
  // window along their track (as `ownOf` walks it) reaches one of those
  const R = new Set<number>();
  if (whole) for (const e of raw.keys()) R.add(e);
  else {
    const near = new Map<number, number>(), queue: number[] = [];
    for (const e of N) if (raw.has(e) && !near.has(e)) (near.set(e, 0), queue.push(e));
    for (let q = 0; q < queue.length; q++) {
      const e = queue[q], d = N.has(e) ? 0 : near.get(e)! + raw.get(e)!.len, ed = S.ends.get(e)!;
      if (d > 2 * CORRIDOR_MIN_M) continue;
      for (const n of [ed.a, ed.b]) for (const g of S.at.get(n) ?? []) if (g !== e && (near.get(g) ?? Infinity) > d) (near.set(g, d), queue.push(g));
    }
    for (const e of near.keys()) {
      R.add(e);
      const ed = S.ends.get(e)!;
      for (const [g] of [...onFrom(e, ed.a, HOLD_RUN_M), ...onFrom(e, ed.b, HOLD_RUN_M)]) R.add(g);
    }
  }

  // ---- brief grazes: per raw record 1 kept, 2 dropped (0 not yet known); a record's stretch is every record reached by
  // stepping to the next sample of its track beside the same track, and across to the record mirroring it. A track
  // goes on through a joint (any, not only plain) only onto a piece carrying it on, so a stretch is one pair of tracks:
  // a branch's graze with the track beside its trunk, or the pieces of a station throat beside each other, stay apart
  const fate = new Map<number, Uint8Array>();
  const fateOf = (g: number) => {
    let v = fate.get(g);
    if (!v) fate.set(g, (v = new Uint8Array(raw.get(g)!.edge.length)));
    return v;
  };
  const sameTrack = (g: number, f: number) => g === f || carriesOn(cache.get(g)!.prep, cache.get(f)!.prep);
  const sampleOf = (s: EdgeSamples, x: number) => {
    let lo = 0, hi = s.n - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (s.first[mid] <= x) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  };
  const settle = (e: number, x: number): number => {
    const fe = fateOf(e);
    if (fe[x]) return fe[x];
    const seen = new Set<number>(), smp = new Set<number>(), list: number[] = [];
    let metres = 0, big = false;
    const visit = (g: number, y: number) => {
      const k = g * KEY_M + y;
      if (seen.has(k)) return;
      seen.add(k);
      list.push(g, y);
      if (fateOf(g)[y] === 1) big = true;
    };
    visit(e, x);
    for (let q = 0; q < list.length && !big; q += 2) {
      const g = list[q], y = list[q + 1], s = raw.get(g)!, i = sampleOf(s, y), f = s.edge[y];
      if (!smp.has(g * KEY_M + i)) {
        smp.add(g * KEY_M + i);
        // (both tracks' samples counted: a stretch is as long as half of them)
        if ((metres += s.len / s.n) >= 2 * CORRIDOR_MIN_M) big = true;
      }
      const along = (h: number, j: number) => {
        const t = raw.get(h);
        if (t && j >= 0 && j < t.n) for (let z = t.first[j]; z < t.first[j + 1]; z++) if (sameTrack(t.edge[z], f)) visit(h, z);
      };
      along(g, i - 1);
      along(g, i + 1);
      const ed = S.ends.get(g)!;
      const across = (n: number) => {
        for (const h of S.at.get(n) ?? []) if (h !== g && sameTrack(h, g)) {
          const he = S.ends.get(h)!, t = raw.get(h)!;
          if (he.a === n) along(h, 0);
          if (he.b === n) along(h, t.n - 1);
        }
      };
      if (i === 0) across(ed.a);
      if (i === s.n - 1) across(ed.b);
      const t = raw.get(f);
      if (t) for (let z = t.first[s.at[y]]; z < t.first[s.at[y] + 1]; z++) if (t.edge[z] === g) visit(f, z);
    }
    for (let q = 0; q < list.length; q += 2) fateOf(list[q])[list[q + 1]] = big ? 1 : 2;
    return big ? 1 : 2;
  };

  // ---- held gaps
  const trackMemo = new Map<number, number[]>();
  /** a partner's track: the edges within TRACK_M of it each way */
  const trackOf = (f: number) => {
    let v = trackMemo.get(f);
    if (!v) {
      const ed = S.ends.get(f)!;
      v = [f, ...onFrom(f, ed.a, TRACK_M).map((x) => x[0]), ...onFrom(f, ed.b, TRACK_M).map((x) => x[0])];
      trackMemo.set(f, v);
    }
    return v;
  };
  const geoMemo = new Map<number, { p: Float32Array; cum: Float64Array; box: [number, number, number, number] }>();
  const geoOf = (g: number) => {
    let v = geoMemo.get(g);
    if (!v) {
      const p = pts.get(g)!, m = p.length / 3, cum = new Float64Array(m), box: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity];
      for (let i = 0; i < m; i++) {
        const x = p[i * 3], y = p[i * 3 + 1];
        (box[0] = Math.min(box[0], x)), (box[1] = Math.min(box[1], y)), (box[2] = Math.max(box[2], x)), (box[3] = Math.max(box[3], y));
        if (i) cum[i] = cum[i - 1] + Math.hypot(x - p[i * 3 - 3], y - p[i * 3 - 2]);
      }
      geoMemo.set(g, (v = { p, cum, box }));
    }
    return v;
  };
  type Place = { px: number; py: number; tx: number; ty: number; pieces?: Map<number, { d: number; j: number; t: number }> };
  const places = new Map<number, Place[]>();
  const placeOf = (g: number, i: number): Place => {
    let row = places.get(g);
    if (!row) {
      const { p, cum } = geoOf(g), m = cum.length, n = raw.get(g)!.n;
      row = [];
      for (let q = 0, j = 0; q < n; q++) {
        const want = ((q + 0.5) / n) * cum[m - 1];
        while (j < m - 2 && cum[j + 1] < want) j++;
        const sl = cum[j + 1] - cum[j], f = sl > 0 ? (want - cum[j]) / sl : 0;
        const dx = p[j * 3 + 3] - p[j * 3], dy = p[j * 3 + 4] - p[j * 3 + 1], dl = Math.hypot(dx, dy) || 1;
        row.push({ px: p[j * 3] + dx * f, py: p[j * 3 + 1] + dy * f, tx: dx / dl, ty: dy / dl });
      }
      places.set(g, row);
    }
    return row[i];
  };
  /** the record sample i of edge g would have of the nearest of `track`'s pieces: [edge, off, at, rel], or null past
   * HOLD_M (a gap's), or for a `hold` past its reach, more than COS_MIN off the piece's way, or past the track's end */
  const nearest = (g: number, i: number, track: readonly number[], hold: boolean): [number, number, number, number] | null => {
    const place = placeOf(g, i), { px, py, tx, ty } = place, k = kAtY(py), r = (hold ? reach : HOLD_M) * k;
    let best = r * r, bc = -1, bj = 0, bt = 0;
    for (const c of track) {
      const { p, box } = geoOf(c);
      if (px < box[0] - r || px > box[2] + r || py < box[1] - r || py > box[3] + r) continue;
      // Gaps and holds use different radii but share the last segment tied for closest.
      const pieces = place.pieces ??= new Map();
      let hit = pieces.get(c);
      if (!hit) {
        hit = { d: Infinity, j: 0, t: 0 };
        for (let j = 0; j + 1 < p.length / 3; j++) {
          const ax = p[j * 3], ay = p[j * 3 + 1], ex = p[j * 3 + 3] - ax, ey = p[j * 3 + 4] - ay, l2 = ex * ex + ey * ey;
          const t = l2 > 0 ? Math.max(0, Math.min(1, ((px - ax) * ex + (py - ay) * ey) / l2)) : 0;
          const d = (ax + ex * t - px) ** 2 + (ay + ey * t - py) ** 2;
          if (d <= hit.d) (hit.d = d), (hit.j = j), (hit.t = t);
        }
        pieces.set(c, hit);
      }
      if (hit.d <= best) (best = hit.d), (bc = c), (bj = hit.j), (bt = hit.t);
    }
    if (bc < 0) return null;
    const { p, cum } = geoOf(bc), ex = p[bj * 3 + 3] - p[bj * 3], ey = p[bj * 3 + 4] - p[bj * 3 + 1], el = Math.hypot(ex, ey) || 1;
    if (hold) {
      if (Math.abs(tx * ex + ty * ey) / el < COS_MIN) return null;
      // (a sample past a track's end is near its last point, not beside it)
      const end = bt === 0 && bj === 0 ? S.ends.get(bc)!.a : bt === 1 && bj === p.length / 3 - 2 ? S.ends.get(bc)!.b : -1;
      if (end >= 0 && !track.some((c) => c !== bc && (S.ends.get(c)!.a === end || S.ends.get(c)!.b === end))) return null;
    }
    const qx = p[bj * 3] + ex * bt, qy = p[bj * 3 + 1] + ey * bt, n = raw.get(bc)!.n;
    const u = (cum[bj] + bt * el) / cum[cum.length - 1];
    return [bc, ((qx - px) * ty - (qy - py) * tx) / k, Math.min(n - 1, Math.floor(u * n)), tx * ex + ty * ey >= 0 ? 1 : -1];
  };
  const ownOf = (e: number): Own => {
    const s = raw.get(e)!, ed = S.ends.get(e)!;
    let drop: Uint8Array | null = null;
    for (let x = 0; x < s.edge.length; x++) if (settle(e, x) === 2) (drop ??= new Uint8Array(s.edge.length))[x] = 1;
    // the samples along its track from HOLD_RUN_M before it to HOLD_RUN_M after, in its a to b direction
    const steps: [number, boolean][] = [...onFrom(e, ed.a, HOLD_RUN_M).reverse().map(([h, rev]): [number, boolean] => [h, !rev]), [e, false], ...onFrom(e, ed.b, HOLD_RUN_M)];
    if (steps.every(([g]) => !raw.get(g)!.edge.length)) return { drop, fills: [], consulted: [] };
    const mine = new Set(steps.map((x) => x[0]));
    const wE: number[] = [], wI: number[] = [], wLen: number[] = [];
    const size = steps.reduce((n, [g]) => n + raw.get(g)!.n, 0);
    type Group = { tr: number[]; at: Uint8Array };
    const group = new Map<number, Group>(), tracks: Group[] = [];
    let e0 = 0;
    for (const [g, rev] of steps) {
      const t = raw.get(g)!;
      if (g === e) e0 = wE.length;
      for (let q = 0; q < t.n; q++) {
        const i = rev ? t.n - 1 - q : q;
        // A later stretch can change a graze's fate, so settle only outside partners in window order.
        for (let z = t.first[i]; z < t.first[i + 1]; z++) {
          const f = t.edge[z];
          if (mine.has(f) || settle(g, z) !== 1) continue;
          let track = group.get(f);
          if (!track) {
            const tr = trackOf(f);
            for (const h of tr) if (group.has(h)) { track = group.get(h); break; }
            if (!track) tracks.push(track = { tr: [], at: new Uint8Array(size) });
            for (const h of tr) if (!group.has(h)) (group.set(h, track), track.tr.push(h));
          }
          track.at[wE.length] = 1;
        }
        wE.push(g), wI.push(i), wLen.push(t.len / t.n);
      }
    }
    const e1 = e0 + s.n - 1, fills: number[] = [], consulted = new Set<number>();
    tracks.forEach(({ tr, at }) => {
      if (tr.some((g) => mine.has(g))) return;
      /** from window sample `from`, a step `dir` at a time, the samples holding the track (`nearest`'s hold) up to
       * HOLD_RUN_M, those of e's lo..hi filled; the first sample the other end's walk may still hold */
      const walk = (from: number, dir: number, lo: number, hi: number): number => {
        const first = dir > 0 ? lo : hi;
        let len = 0;
        for (let v = from; v !== first; v += dir) len += wLen[v];
        if (len + wLen[first] > HOLD_RUN_M) return from;
        for (const g of tr) consulted.add(g);
        len = 0;
        let v = from;
        for (; dir > 0 ? v <= hi : v >= lo; v += dir) {
          if ((len += wLen[v]) > HOLD_RUN_M) return v;
          const r = nearest(wE[v], wI[v], tr, true);
          if (!r) return v + dir;
          if (v >= lo && v <= hi) fills.push(wI[v], ...r);
        }
        return v;
      };
      // each stretch of the window not seeing the track that reaches e's samples, after a run seeing it, before one, or both
      for (let w = 0; w < wE.length; ) {
        if (at[w]) { w++; continue; }
        let w1 = w, len = 0;
        while (w1 < wE.length && !at[w1]) len += wLen[w1++];
        const after = w > 0, before = w1 < wE.length, lo = Math.max(w, e0), hi = Math.min(w1 - 1, e1);
        if (lo > hi || (!after && !before)) { w = w1; continue; }
        if (after && before && len <= HOLD_RUN_M) {
          for (const g of tr) consulted.add(g);
          const got: [number, number, number, number][] = [];
          for (let v = w; v < w1; v++) {
            const r = nearest(wE[v], wI[v], tr, false);
            if (!r) break;
            got.push(r);
          }
          if (got.length === w1 - w) {
            for (let v = lo; v <= hi; v++) fills.push(wI[v], ...got[v - w]);
            w = w1;
            continue;
          }
        }
        if (reach > 0) {
          const held = after ? walk(w, 1, lo, hi) : lo;
          if (before && Math.max(held, lo) <= hi) walk(w1 - 1, -1, Math.max(held, lo), hi);
        }
        w = w1;
      }
    });
    return { drop, fills, consulted: [...consulted] };
  };
  const O = new Set<number>();
  for (const e of R.keys()) {
    const was = S.own.get(e), now = ownOf(e);
    if (was) (index(S.consultedBy, was.consulted, e, false), index(S.fillTo, fillEdges(was), e, false));
    index(S.consultedBy, now.consulted, e, true);
    index(S.fillTo, fillEdges(now), e, true);
    S.own.set(e, now);
    O.add(e);
    for (const g of fillEdges(was)) O.add(g);
    for (const g of fillEdges(now)) O.add(g);
  }

  // ---- each edge's samples: its records kept, then its fills and the mirrors of fills naming it, by edge
  const outOf = (f: number): EdgeSamples => {
    const s = raw.get(f)!, o = S.own.get(f)!, extra = new Map<number, number[][]>();
    const add = (i: number, rec: number[]) => { const v = extra.get(i); if (v) v.push(rec); else extra.set(i, [rec]); };
    for (let q = 0; q < o.fills.length; q += FILL) add(o.fills[q], o.fills.slice(q + 1, q + FILL));
    for (const e of [...(S.fillTo.get(f) ?? [])].sort((a, b) => a - b)) {
      const fl = S.own.get(e)!.fills;
      for (let q = 0; q < fl.length; q += FILL) if (fl[q + 1] === f) add(fl[q + 3], [e, -fl[q + 2] * fl[q + 4], fl[q], fl[q + 4]]);
    }
    if (!o.drop && !extra.size) return s;
    const first = new Int32Array(s.n + 1), edge: number[] = [], off: number[] = [], at: number[] = [], rel: number[] = [];
    for (let i = 0; i < s.n; i++) {
      first[i] = edge.length;
      const has = new Set<number>();
      for (let z = s.first[i]; z < s.first[i + 1]; z++) if (!o.drop?.[z]) (edge.push(s.edge[z]), off.push(s.off[z]), at.push(s.at[z]), rel.push(s.rel[z]), has.add(s.edge[z]));
      for (const r of (extra.get(i) ?? []).sort((a, b) => a[0] - b[0] || a[2] - b[2])) if (!has.has(r[0])) (has.add(r[0]), edge.push(r[0]), off.push(r[1]), at.push(r[2]), rel.push(r[3]));
    }
    first[s.n] = edge.length;
    return { n: s.n, len: s.len, first, edge: Int32Array.from(edge), off: Float32Array.from(off), at: Int32Array.from(at), rel: Int8Array.from(rel) };
  };
  const was = whole ? old?.made : undefined;
  const changedOut: number[] = [];
  for (const f of whole ? raw.keys() : O) {
    if (!raw.has(f)) continue;
    let s = outOf(f);
    const w = (whole ? was : S.made)?.get(f)?.samples;
    if (w && w !== s && w.n === s.n && Object.is(w.len, s.len) && sameArr(w.first, s.first) && sameArr(w.edge, s.edge) && sameArr(w.off, s.off) && sameArr(w.at, s.at) && sameArr(w.rel, s.rel)) s = w;
    if (!whole && s === w) continue;
    if (!whole) dropPairs(f);
    S.made.set(f, { samples: s, sums: sumsOf(f, s) });
    S.out.edges.set(f, s);
    changedOut.push(f);
  }
  for (const f of changedOut) for (const [g, x] of S.made.get(f)!.sums) putPair(S.out, f, g, x);
  S.out.remade = whole ? null : [...remade, ...changedOut];
  return S.out;
}
