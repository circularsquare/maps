// Worker-only line strokes, band points, train sample tables, and per-segment train speed
// builders. Extracted from `network.ts`.

import { boatOf } from "../game/boats";
import { rgb } from "../game/palette";
import type { ClockLine, ClockShare, ClockState } from "../workers/protocol";
import { KNOT, bandKnots, profileInto, type BandProfile } from "./bandConstants";
import { kAtY } from "./geo";
import { lineBands, type BandState } from "./lineBands";
import { entryCover, lineRows as rowsOfLine, strokesAlong, type Cover, type EntryRow, type LineRows } from "./lineRows";
import {
  NO_TRAIN,
  leadLane,
  netLaps,
  netTrust,
  netWork,
  sameArray,
  sameFloats,
  sideLane,
  type EdgeDiff,
  type EdgeEntry,
  type EdgeSide,
  type EdgesBuildResult,
  type LoopKept,
} from "./networkEdges";
import { backSlotOf, speedAt } from "./networkEval";
import {
  BOAT_CAR,
  BUS_CAR,
  F_BLUEPRINT,
  F_EASE,
  F_FADED,
  F_HSR,
  F_OFF,
  F_SPLIT,
  F_TRAM,
  MIN_SEG_M,
  SPEED_LEVEL,
  TRAM_MARK,
  lineDrawOrder,
  type LineStrokes,
  type TrackStrokes,
} from "./networkTypes";
import { rowTails, TAIL_ROW, type TailLook } from "./lineTails";
import { ROW_SLOT, profileOf } from "./profiles";
import { ROW, backPathOf, uncoveredSpans } from "./runRows";
import { fault } from "./selfTest";
import {
  NO_TRACKS,
  StrokeBuilder,
  drawnLenM,
  isFullS,
  offsetAlong,
  trackLane,
  type LanePoints,
} from "./trackStrokes";
import { F_MEMBER } from "./strokeSlots";

export type LineRow = ClockState["lines"][number];

/** T-5002: cached expanded `ClockLine` view of a `ClockShare` under its parent, kept by identity while both stay the same */
const shareRowCache = new WeakMap<ClockShare, { parent: ClockLine; row: ClockLine }>();
export function expandShare(parent: ClockLine, sh: ClockShare): ClockLine {
  const had = shareRowCache.get(sh);
  if (had && had.parent === parent) return had.row;
  const row: ClockLine = { ...parent, ...sh, shares: undefined };
  shareRowCache.set(sh, { parent, row });
  return row;
}

/** each line row's edges, once each, over its whole plan as it is drawn (T-3474) */
const edgesOfRow = new WeakMap<object, number[]>();
/** How many lines are on each edge: `was` itself when the same. */
export function lineCounts(lines: readonly ClockState["lines"][number][], was?: Map<number, number>) {
  const on = new Map<number, number>();
  for (const l of lines) {
    if (!l.ok) continue;
    let v = edgesOfRow.get(l);
    if (!v) edgesOfRow.set(l, (v = [...new Set((l.planPath ?? l.path).map((p) => p >> 1))]));
    for (const e of v) on.set(e, (on.get(e) ?? 0) + 1);
  }
  if (was && was.size === on.size) {
    let same = true;
    for (const [e, v] of on) if (was.get(e) !== v) { same = false; break; }
    if (same) return was;
  }
  return on;
}

/** T-4153: the lines whose rows differ from `was`'s (rows are kept by identity while unchanged, workers/stateRows.ts),
 * each as its row in `was` and now, undefined where it came or went */
export function lineChanges(was: readonly LineRow[], now: readonly LineRow[]): [LineRow | undefined, LineRow | undefined][] {
  const out: [LineRow | undefined, LineRow | undefined][] = [];
  if (was === now) return out;
  if (was.length === now.length) {
    let i = 0;
    for (; i < now.length; i++) {
      const w = was[i], n = now[i];
      if (w === n) continue;
      if (w.id !== n.id) break;
      out.push([w, n]);
    }
    if (i === now.length) return out;
    out.length = 0;
  }
  const by = new Map<number, LineRow>();
  for (const l of was) by.set(l.id, l);
  for (const l of now) {
    const w = by.get(l.id);
    if (w !== l) out.push([w, l]);
    by.delete(l.id);
  }
  for (const w of by.values()) out.push([w, undefined]);
  return out;
}

/** each line row's stops, once each, its return run's own too */
const stopsOfRow = new WeakMap<object, number[]>();
const rowStops = (l: LineRow) => {
  let v = stopsOfRow.get(l);
  if (!v) stopsOfRow.set(l, (v = [...new Set([...l.stops, ...(l.backStops ?? [])])]));
  return v;
};
const rowEdgesOnce = (l: LineRow) => {
  let v = edgesOfRow.get(l);
  if (!v) edgesOfRow.set(l, (v = [...new Set((l.planPath ?? l.path).map((p) => p >> 1))]));
  return v;
};

/** how many lines are on each edge (`lineCounts`) and stop at each node, of the rows `rows` */
export interface LineCounts { rows: readonly LineRow[]; counts: Map<number, number>; served: Map<number, number> }

/** T-4153: `LineCounts` of `lines`, patched from `kept` by the lines whose rows changed: `edges` and `stops` the ids whose
 * numbers changed (null: worked out whole); a map whose numbers are the same is `kept`'s own */
export function countsOf(kept: LineCounts | null, lines: readonly LineRow[]): LineCounts & { edges: Set<number> | null; stops: Set<number> | null } {
  if (!kept) {
    const served = new Map<number, number>();
    for (const l of lines) for (const n of rowStops(l)) served.set(n, (served.get(n) ?? 0) + 1);
    return { rows: lines, counts: lineCounts(lines), served, edges: null, stops: null };
  }
  const dc = new Map<number, number>(), ds = new Map<number, number>();
  const bump = (m: Map<number, number>, k: number, d: number) => m.set(k, (m.get(k) ?? 0) + d);
  for (const [w, n] of lineChanges(kept.rows, lines)) {
    if (w?.ok) for (const e of rowEdgesOnce(w)) bump(dc, e, -1);
    if (n?.ok) for (const e of rowEdgesOnce(n)) bump(dc, e, 1);
    if (w) for (const x of rowStops(w)) bump(ds, x, -1);
    if (n) for (const x of rowStops(n)) bump(ds, x, 1);
  }
  const apply = (was: Map<number, number>, d: Map<number, number>, keys: Set<number>) => {
    for (const [k, v] of d) if (v) keys.add(k);
    if (!keys.size) return was;
    const m = new Map(was);
    for (const k of keys) {
      const v = (m.get(k) ?? 0) + d.get(k)!;
      if (v) m.set(k, v);
      else m.delete(k);
    }
    return m;
  };
  const edges = new Set<number>(), stops = new Set<number>();
  return { rows: lines, counts: apply(kept.counts, dc, edges), served: apply(kept.served, ds, stops), edges, stops };
}

/** Two band profiles that draw alike (T-2238): equal bit for bit but for the knots' Traffic recipe
 * ids, which `bandPoints` reads only as none (-1) or the same as the next knot's. Those ids are
 * numbered across the whole network, so a ribbon gained on one line renumbers every line after it. */
const sameBand = (a: Float32Array, b: Float32Array) => {
  if (a.length !== b.length || a[0] !== b[0]) return false;
  const k0 = 2 + a[0];
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  for (let i = 0; i < k0; i++) if (x[i] !== y[i]) return false;
  for (let i = k0; i < x.length; i++) {
    if ((i - k0) % KNOT !== 3) {
      if (x[i] !== y[i]) return false;
    } else if ((a[i] < 0) !== (b[i] < 0) || (i + KNOT < a.length && (a[i] === a[i + KNOT]) !== (b[i] === b[i + KNOT]))) return false;
  }
  return true;
};

/** T-4669: how a cut entry's samples split: the cuts, as `LineEntry.cuts`, the first stroke of each stretch they make, and
 * whether the samples run the entry the other way (a return run on the path's own stroke) */
export interface EntryCuts { at: readonly number[]; stroke: readonly number[]; flip: boolean }
/** T-4037: `ClockLine.windows` of a line on whole pieces; entry `k`'s window, from and to as fractions of its piece from a */
const NO_WINDOWS: number[] = [];
const winFrom = (w: readonly number[], k: number) => w[k * 2] ?? 0;
const winTo = (w: readonly number[], k: number) => w[k * 2 + 1] ?? 1;
/** entry `ka` of windows `a` and `kb` of `b` run over the same stretch of their pieces */
const sameWin = (a: readonly number[], ka: number, b: readonly number[], kb: number) => winFrom(a, ka) === winFrom(b, kb) && winTo(a, ka) === winTo(b, kb);
/** T-4812: entry `ka` of rows `a` and `kb` of `b` run the same stretch of the same track of their pieces (cuts are told apart by the caller) */
const sameEntryRows = (a: LineRows | null, ka: number, b: LineRows | null, kb: number) => {
  if (!a || !b) return a === b;
  const x = a.entries[ka], y = b.entries[kb];
  return x.lo === y.lo && x.hi === y.hi && x.track === y.track && x.pair === y.pair
    && (x.tracks === y.tracks || (!!x.tracks && !!y.tracks && sameArray(x.tracks, y.tracks)));
};

/** T-4187: `lineTrainSpeeds` in one array, entry k's from `idx[2k]`, `idx[2k + 1]` of them (-1: none), as an array an entry
 * cost more than its numbers */
export interface TrainSpeeds { v: Float32Array; idx: Int32Array }
/** T-4153 stage 11: the last numbers of a line's `lineTrainSpeeds` to take where nothing they read has changed: its last
 * `LineSpeeds`, per entry of the new path the old entry it lines up with (-1 none), the old entries' distances along,
 * the old entries taken (`used`) and the new pieces worked out (`fresh`) */
interface SpeedsKeep { old: LineSpeeds; from: Int32Array; offs: Float64Array; used: Uint8Array; fresh: number[]; bad: number[] }
/** T-4153 stage 11: where along a line (metres from its start, as `phaseDelta` gives them) its speeds can differ from the
 * last build's: pairs of ends. An entry from `a` to `b` metres is taken as it was where none of them reaches it. */
const speedsHit = (bad: readonly number[], a: number, b: number) => { for (let i = 0; i < bad.length; i += 2) if (bad[i] <= b + 1e-3 && bad[i + 1] >= a - 1e-3) return true; return false; };
/** The metres along a line's first run where a speed read from `now`'s phases can differ from `was`'s (pairs of ends,
 * a second run's mapped back with `len1`, its length), null when the two tables do not have the same shape or their
 * phases do not start in order. A phase is chosen by where it starts and the next one starts, so a phase that differs
 * can change what is read from where either table has it start to where either table has the next one start. */
function phaseDelta(was: Float32Array, now: Float32Array, len1: number): number[] | null {
  if (was.length !== now.length || was[0] !== now[0] || was[2] !== now[2] || !Object.is(was[1], now[1]) || !Object.is(was[3], now[3])) return null;
  const out: number[] = [];
  let n = 4;
  for (const run of [0, 1]) {
    const count = was[run * 2];
    for (let j = 0; j < count; j++) {
      const o = n + j * 4;
      if (j && !(was[o + 1] >= was[o - 3] && now[o + 1] >= now[o - 3])) return null;
      if (Object.is(was[o + 1], now[o + 1]) && Object.is(was[o + 2], now[o + 2]) && Object.is(was[o + 3], now[o + 3])) continue;
      const lo = j ? Math.min(was[o + 1], now[o + 1]) : -Infinity, hi = j + 1 < count ? Math.max(was[o + 5], now[o + 5]) : Infinity;
      if (run) out.push(len1 - hi, len1 - lo);
      else out.push(lo, hi);
    }
    n += count * 4;
  }
  return out;
}
/** A running line's train speeds (T-1271), per entry of its path: at the middle of each stroke
 * segment of that edge, the faster of its two runs there, km/h; none where the edge is not built.
 * Null for a line with no trains. */
function lineTrainSpeeds(l: ClockState["lines"][number], r: ClockState["render"], strokesOf: (e: number) => TrackStrokes | undefined, lens: number[], built: (e: number) => boolean, windows: readonly number[], keep?: SpeedsKeep): TrainSpeeds | null {
  if (!l.ok || !l.running || Math.max(...l.trains) <= 0) return null;
  const runs = [0, 1].map((run) => {
    const m = profileOf(l.id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    return { first: r.meta[m], count: r.meta[m + 1], len: r.meta[m + 3] };
  });
  if (runs.some((p) => !(p.count > 0))) return null;
  // (T-4153: each run's phases found by stepping from the last one found, as `speedAt` finds them while they are in order)
  const at0 = phaseFinder(r.phases, runs[0].first, runs[0].count), at1 = phaseFinder(r.phases, runs[1].first, runs[1].count);
  const idx = new Int32Array(l.path.length * 2);
  let all = 0;
  // (T-4153 stage 11: an entry on an edge, in a place and from phases as at the last time takes the last numbers: `keep`)
  const kept: number[] = new Array(l.path.length).fill(-1);
  let offAt = 0;
  const sts = l.path.map((p, k) => {
    const raw = strokesOf(p >> 1), b = built(p >> 1), on = !!raw && b;
    idx[k * 2] = all;
    idx[k * 2 + 1] = on ? raw!.count : -1;
    if (on) all += raw!.count;
    const ko = keep ? keep.from[k] : -1;
    if (ko >= 0 && keep!.old.path[ko] === p && sameWin(keep!.old.windows, ko + (keep!.old.row.pathStart ?? 0), windows, k + (l.pathStart ?? 0)) && keep!.old.lens[ko] === lens[k] && (fault === "speeds" || Object.is(keep!.offs[ko], offAt)) && keep!.old.strokes[ko] === raw && keep!.old.built[ko] === b
      && keep!.old.out!.idx[ko * 2 + 1] === idx[k * 2 + 1] && (fault === "speeds" || !speedsHit(keep!.bad, offAt, offAt + lens[k]))) kept[k] = ko;
    offAt += lens[k];
    return on ? raw : undefined;
  });
  const v = new Float32Array(all);
  let off = 0;
  l.path.forEach((p, k) => {
    const len = lens[k], st = sts[k], wk = k + (l.pathStart ?? 0), wa = winFrom(windows, wk), wb = winTo(windows, wk);
    if (kept[k] >= 0) {
      keep!.used[kept[k]] = 1;
      const n = idx[k * 2 + 1];
      if (n > 0) v.set(keep!.old.out!.v.subarray(keep!.old.out!.idx[kept[k] * 2], keep!.old.out!.idx[kept[k] * 2] + n), idx[k * 2]);
      netWork.speedsKept++;
    } else if (keep && st) {
      keep.fresh.push(p >> 1);
      netWork.speedsMade++;
    }
    if (st && kept[k] < 0) {
      const n = st.count, o = idx[k * 2];
      const segLen = (j: number) => Math.hypot(st.seg[j * 4 + 2] - st.seg[j * 4], st.seg[j * 4 + 3] - st.seg[j * 4 + 1]);
      const total = n ? st.dist[n - 1] + segLen(n - 1) : 0;
      for (let j = 0; j < n; j++) {
        const f = total > 0 ? (st.dist[j] + segLen(j) / 2) / total : 0.5;
        // (T-4037: none past a station on its piece where the line ends or turns)
        if (!(f >= wa && f <= wb && wb > wa)) {
          v[o + j] = -1;
          continue;
        }
        const x0 = off + (((p & 1) === 1 ? wb - f : f - wa) / (wb - wa)) * len;
        v[o + j] = Math.max(at0(x0), at1(runs[1].len - x0));
      }
    }
    off += len;
  });
  return { v, idx };
}

/** T-4153: `speedAt` of one run's phases, the phase found by stepping from the last one found where their starts are in
 * order (the same phase the bisection finds), else by bisection */
function phaseFinder(ph: Float32Array, first: number, count: number): (x: number) => number {
  if (count <= 0) return () => 0;
  const last = first + count - 1;
  let sorted = true;
  for (let i = first + 1; i <= last && sorted; i++) if (!(ph[i * 4 + 1] >= ph[i * 4 - 3])) sorted = false;
  if (!sorted) return (x) => speedAt(ph, first, count, x);
  let i = first;
  return (x) => {
    while (i < last && ph[(i + 1) * 4 + 1] <= x) i++;
    while (i > first && !(ph[i * 4 + 1] <= x)) i--;
    const s = ph[i * 4 + 1], v = ph[i * 4 + 2], a = ph[i * 4 + 3];
    return Math.sqrt(Math.max(0, v * v + 2 * a * Math.max(0, x - s))) * 3.6;
  };
}

/** T-4153: the profile meta `speedPhases` reads of a line (first phase, count, seconds and length of each run) */
function metaOf(id: number, r: ClockState["render"]): Float64Array {
  const out = new Float64Array(8);
  for (const run of [0, 1]) {
    const m = profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    for (let j = 0; j < 4; j++) out[run * 4 + j] = r.meta[m + j];
  }
  return out;
}
/** (T-3966: its first phase's place in `phases` aside, which moves when an earlier line's tables change length) */
const sameMetaOf = (kept: Float64Array, id: number, r: ClockState["render"]) => {
  for (const run of [0, 1]) {
    const m = profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    for (let j = 1; j < 4; j++) if (!Object.is(kept[run * 4 + j], r.meta[m + j])) return false;
  }
  return true;
};
/** the length of each of a line's runs as it was (`metaOf`), to the last bit */
const sameRunLens = (kept: Float64Array, id: number, r: ClockState["render"]) => [0, 1].every((run) => Object.is(kept[run * 4 + 3], r.meta[profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4 + 3]));
/** `speedPhases` of a line now is `kept`, bit for bit (`bits`: `r.phases`' own) */
function samePhasesOf(kept: Float32Array, id: number, r: ClockState["render"], bits: Uint32Array): boolean {
  const keptBits = new Uint32Array(kept.buffer, kept.byteOffset, kept.length);
  let n = 4;
  for (const run of [0, 1]) {
    const m = profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    if (!Object.is(kept[run * 2], Math.fround(r.meta[m + 1])) || !Object.is(kept[run * 2 + 1], Math.fround(r.meta[m + 3]))) return false;
    const first = r.meta[m], count = r.meta[m + 1];
    if (!(count > 0)) continue;
    if (n + count * 4 > kept.length) return false;
    for (let j = 0, o = first * 4; j < count * 4; j++) if (keptBits[n + j] !== bits[o + j]) return false;
    n += count * 4;
  }
  return n === kept.length;
}
function speedPhases(id: number, r: ClockState["render"]): Float32Array {
  const parts: number[] = [];
  let n = 0;
  const at: [number, number][] = [];
  for (const run of [0, 1]) {
    const m = profileOf(id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    const first = r.meta[m], count = r.meta[m + 1];
    parts.push(r.meta[m + 1], r.meta[m + 3]);
    at.push([first, count > 0 ? count : 0]);
    n += count > 0 ? count * 4 : 0;
  }
  const out = new Float32Array(4 + n);
  out.set(parts);
  let o = 4;
  for (const [first, count] of at) {
    out.set(r.phases.subarray(first * 4, (first + count) * 4), o);
    o += count * 4;
  }
  return out;
}

/** T-4153: `bandPoints`' working arrays, grown as needed; what it returns lies in them until its next call */
const bpScratch = { at: new Float64Array(64), pts: new Float32Array(192), lane: new Uint8Array(64), band: new Float32Array(192), ease: new Uint8Array(64), cuts: [] as number[], ms: [] as number[] };
/** Signed lateral offset (ground m, left looking a->b) of local point (x, y) from centreline `pts` at distance `s` m along it. */
function centreOffsetAt(pts: Float32Array, s: number, x: number, y: number): number {
  const n = pts.length / 3;
  if (n < 2) return 0;
  const k = kAtY(pts[1]);
  const target = Math.max(0, s * k);
  let run = 0, segK = n - 2, f = 1;
  for (let i = 0; i < n - 1; i++) {
    const seg = Math.hypot(pts[(i + 1) * 3] - pts[i * 3], pts[(i + 1) * 3 + 1] - pts[i * 3 + 1]);
    if (run + seg >= target || i === n - 2) {
      segK = i;
      f = seg > 1e-9 ? Math.max(0, Math.min(1, (target - run) / seg)) : 0;
      break;
    }
    run += seg;
  }
  const ax = pts[segK * 3], ay = pts[segK * 3 + 1];
  const dx = pts[(segK + 1) * 3] - ax, dy = pts[(segK + 1) * 3 + 1] - ay;
  const d = Math.hypot(dx, dy) || 1;
  const cx = ax + dx * f, cy = ay + dy * f;
  // Local y runs south, so left of (dx, dy) on ground is (+dy/d, -dx/d).
  return ((x - cx) * (dy / d) - (y - cy) * (dx / d)) / kAtY(y);
}

/**
 * An edge's drawn points for a line on it (T-1799): with a point added at each knot of its band
 * (`lineBands`), and per point its shift and `1 - width share` (`StrokeBuilder.add`'s `band`). `b`:
 * the line's band profile, `k` the path entry, in its travel direction (`reverse`: b to a). `track` (T-4034, T-5262):
 * whenever `dr` is laterally shifted off its piece's unshifted centreline (track-by-track pieces, `sideLane`, `leadLane`,
 * offset/merged/crossover/held single rails, or asymmetric doubles), subtract its drawn lateral offset so the ribbon's
 * middle—which `lineBands` measures from the unshifted centreline—never jumps across junctions. (T-4153: views of
 * `bpScratch`, read before the next call.)
 */
function bandPoints(dr: LanePoints, reverse: boolean, b: BandProfile, entry: number, track?: { offs: readonly number[]; t: number; len: number; spread: readonly number[]; eases: readonly number[]; centre?: Float32Array }): { pts: Float32Array; lane: number | Uint8Array; band: Float32Array; ease: Uint8Array } {
  const p = dr.lpts, n = p.length / 3, S = bpScratch;
  if (S.at.length < n) S.at = new Float64Array(n * 2);
  const at = S.at;
  at[0] = 0;
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
  const perM = kAtY(p[1]), len = at[n - 1] / perM;
  const [o, c] = bandKnots(b, entry);
  // the knots, m along the edge a to b
  const cuts = S.cuts;
  cuts.length = 0;
  for (let i = 0; i < c; i++) cuts.push((reverse ? 1 - b[o + i * KNOT] : b[o + i * KNOT]) * len);
  cuts.sort((x, y) => x - y);
  // the knots' places are in order, so the knot a place falls after is found by bisection (and a profile
  // out of order is read as `profileAt` reads it)
  let sorted = true;
  for (let i = 1; i < c && sorted; i++) if (!(b[o + i * KNOT] >= b[o + (i - 1) * KNOT])) sorted = false;
  /** the first knot, from the second on, with a place at or after `v`; c when none */
  const firstGE = (v: number) => {
    if (!sorted) {
      let i = 1;
      while (i < c && !(v <= b[o + i * KNOT])) i++;
      return i;
    }
    let lo = 1, hi = c;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (v <= b[o + mid * KNOT]) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  };
  // (at most a point per point and per knot)
  const cap = n + c;
  if (S.lane.length < cap) {
    S.pts = new Float32Array(cap * 6);
    S.lane = new Uint8Array(cap * 2);
    S.band = new Float32Array(cap * 6);
    S.ease = new Uint8Array(cap * 2);
  }
  const out = S.pts, lane = S.lane, band = S.band, ms = S.ms;
  ms.length = 0;
  let np = 0;
  const laneAt = (k: number) => (typeof dr.lane === "number" ? dr.lane : dr.lane[k]);
  const push = (x: number, y: number, z: number, m: number, l: number) => {
    out[np * 3] = x;
    out[np * 3 + 1] = y;
    out[np * 3 + 2] = z;
    lane[np] = l;
    ms.push(m);
    const q3 = np * 3;
    np++;
    // `profileAt(b, entry, f)`
    const f = len > 0 ? (reverse ? len - m : m) / len : 0;
    if (c <= 0) (band[q3] = 0), (band[q3 + 1] = 0), (band[q3 + 2] = 0);
    else if (f <= b[o]) (band[q3] = b[o + 1]), (band[q3 + 1] = b[o + 2]), (band[q3 + 2] = b[o + 4]);
    else {
      const i = firstGE(f);
      if (i < c) {
        const x = o + i * KNOT, q = x - KNOT, d = b[x] - b[q], t = d > 0 ? (f - b[q]) / d : 1;
        band[q3] = b[q + 1] + (b[x + 1] - b[q + 1]) * t;
        band[q3 + 1] = b[q + 2] + (b[x + 2] - b[q + 2]) * t;
        band[q3 + 2] = b[q + 4] + (b[x + 4] - b[q + 4]) * t;
      } else {
        const x = o + (c - 1) * KNOT;
        (band[q3] = b[x + 1]), (band[q3 + 1] = b[x + 2]), (band[q3 + 2] = b[x + 4]);
      }
    }
    // (left of travel)
    if (track) {
      const s = len > 0 ? (m / len) * track.len : 0;
      const off = track.centre
        ? centreOffsetAt(track.centre, s, x, y)
        : track.t < 0
          ? 0.5 * (offsetAlong(track.offs, 0, s, track.len, track.spread, track.eases) + offsetAlong(track.offs, 1, s, track.len, track.spread, track.eases))
          : offsetAlong(track.offs, track.t, s, track.len, track.spread, track.eases);
      band[q3 + 2] -= (reverse ? -1 : 1) * off;
    }
  };
  push(p[0], p[1], p[2], 0, laneAt(0));
  let ci = 0;
  for (let k = 0; k < n - 1; k++) {
    const m0 = at[k] / perM, m1 = at[k + 1] / perM;
    // the cuts strictly inside this segment: those at or before its start are done with
    while (ci < cuts.length && cuts[ci] <= m0 + 1e-3) ci++;
    for (let qi = ci; qi < cuts.length && cuts[qi] < m1 - 1e-3; qi++) {
      const c = cuts[qi];
      const f = (c - m0) / (m1 - m0);
      push(p[k * 3] + (p[k * 3 + 3] - p[k * 3]) * f, p[k * 3 + 1] + (p[k * 3 + 4] - p[k * 3 + 1]) * f, p[k * 3 + 2] + (p[k * 3 + 5] - p[k * 3 + 2]) * f, c, Math.round(laneAt(k) + (laneAt(k + 1) - laneAt(k)) * f));
    }
    push(p[k * 3 + 3], p[k * 3 + 4], p[k * 3 + 5], m1, laneAt(k + 1));
  }
  // per segment, a to b: whether it lies between two knots that differ (in either view)
  const ease = S.ease, ne = Math.max(0, np - 1);
  for (let i = 0; i < ne; i++) {
    const f = len > 0 ? ((ms[i] + ms[i + 1]) / 2) / len : 0, t = reverse ? 1 - f : f;
    const j = c > 1 ? Math.min(firstGE(t), c - 1) : 1;
    const x = o + (j - 1) * KNOT, y = o + j * KNOT;
    ease[i] = (c > 1 && (b[x + 1] !== b[y + 1] || b[x + 2] !== b[y + 2] || b[x + 3] !== b[y + 3] || b[x + 3] < 0 || b[x + 4] !== b[y + 4])) || (track !== undefined && Math.abs(band[i * 3 + 2] - band[(i + 1) * 3 + 2]) > 1e-3) ? 1 : 0;
  }
  const same = np * 3 === p.length;
  return { pts: same ? p : out.subarray(0, np * 3), lane: typeof dr.lane === "number" && same ? dr.lane : lane.subarray(0, np), band: band.subarray(0, np * 3), ease: ease.subarray(0, ne) };
}

/** T-5262: for `bandPoints`, which track of piece `ec` (`len` m as drawn) a line's points drawn off its unshifted centre
 * line are on: `own` track `t`, or a lone single track or a double's middle; `lo` a lead's offsets (`leadLane`) */
export function trackShift(ec: Pick<EdgeEntry, "pts" | "offs" | "spread" | "eases" | "held">, len: number, own: boolean, t: number | undefined, lo?: readonly number[] | null): Parameters<typeof bandPoints>[4] {
  const offs = lo ?? ec.offs;
  const ti = own && t !== undefined ? t : offs.length === 3 ? 0 : offs.length === 6 ? -1 : -2;
  if (ti < -1) return undefined;
  return { offs, t: ti, len, spread: ec.spread, eases: ec.eases, centre: !own && offs.length === 3 && ec.held ? ec.pts : undefined };
}

/** a band profile of one entry with no knots: no shift, a line's width */
const NO_BAND: BandProfile = Float32Array.of(1, 0, 0);

/**
 * T-5265: a line's points on a piece as `bandPoints` gives them, or null where there is nothing to move: its band where it
 * shares track (`prof`, entry `entry`), and wherever `dr` is drawn off its piece's centre line (`track`) its metres back
 * to that line, whether or not it shares track. Until double track's tracks part, a line is one stroke on its ribbon's
 * middle on every shape of piece: on one track of a bundle or of a crossover section, on one rail of a double, on a
 * crossover's S, as on a double drawn as one stroke, so it never widens by its tracks' spacing.
 */
export function linePoints(dr: LanePoints, reverse: boolean, prof: BandProfile | null, entry: number, track?: Parameters<typeof bandPoints>[4]): ReturnType<typeof bandPoints> | null {
  if (!prof && !track) return null;
  return bandPoints(dr, reverse, prof ?? NO_BAND, prof ? entry : 0, track);
}

/**
 * T-4037: a line's points on a piece (x, y, z triples, a to b), with their lanes (per point, or one value), band triples
 * per point and ease per segment (`bandPoints`), cut to the stretch from `w0` to `w1` of the way along (`ClockLine.windows`):
 * a line that ends or turns at a station placed on the piece runs only to it. As given where that is all of it.
 */
function windowPoints(pts: Float32Array, lane: number | Uint8Array, w0: number, w1: number, band?: Float32Array, ease?: Uint8Array): { pts: Float32Array; lane: number | Uint8Array; band?: Float32Array; ease?: Uint8Array } {
  const n = pts.length / 3;
  if ((w0 <= 0 && w1 >= 1) || n < 2) return { pts, lane, band, ease };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const s0 = Math.max(0, w0) * at[n - 1], s1 = Math.max(s0, Math.min(1, w1) * at[n - 1]);
  const out: number[] = [], ln: number[] = [], bd: number[] = [], ez: number[] = [];
  /** the point `f` of the way along segment `k`, ending an output segment on segment `seg` (-1: the first point) */
  const put = (k: number, f: number, seg: number) => {
    const j = k + 1;
    for (let c = 0; c < 3; c++) out.push(pts[k * 3 + c] + (pts[j * 3 + c] - pts[k * 3 + c]) * f);
    if (typeof lane !== "number") ln.push(Math.round(lane[k] + (lane[j] - lane[k]) * f));
    if (band) for (let c = 0; c < 3; c++) bd.push(band[k * 3 + c] + (band[j * 3 + c] - band[k * 3 + c]) * f);
    if (ease && seg >= 0) ez.push(ease[seg]);
  };
  const fOn = (k: number, s: number) => (at[k + 1] > at[k] ? Math.min(1, Math.max(0, (s - at[k]) / (at[k + 1] - at[k]))) : 0);
  let k = 0;
  while (k < n - 2 && at[k + 1] <= s0) k++;
  put(k, fOn(k, s0), -1);
  for (; k < n - 2 && at[k + 1] < s1; k++) put(k, 1, k);
  put(k, fOn(k, s1), k);
  return { pts: Float32Array.from(out), lane: typeof lane === "number" ? lane : Uint8Array.from(ln), band: band && Float32Array.from(bd), ease: ease && Uint8Array.from(ez) };
}

/** T-4153: per drawn points of a piece of track whose lanes change along it, the points' distances along (`laneAlong`) */
const laneCum = new WeakMap<Float32Array, Float64Array>();
/** The lane value (0-1) a fraction `f` of the way along an edge's drawn points. */
function laneAlong(dr: LanePoints, f: number): number {
  if (typeof dr.lane === "number") return dr.lane / 255;
  const p = dr.lpts, n = p.length / 3;
  if (n < 2) return dr.lane[0] / 255;
  let at = laneCum.get(p);
  if (!at) {
    at = new Float64Array(n);
    for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
    laneCum.set(p, at);
  }
  const want = f * at[n - 1];
  // the first point from the second on as far along as `want`, the last if none
  let lo = 1, hi = n - 1;
  if (!(at[n - 1] >= 0)) while (lo < hi && !(at[lo] >= want)) lo++;
  else while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (at[mid] >= want) hi = mid;
    else lo = mid + 1;
  }
  const k = lo, s = Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
  const u = s > 0 ? Math.max(0, Math.min(1, (want - at[k - 1]) / s)) : 0;
  return (dr.lane[k - 1] + (dr.lane[k] - dr.lane[k - 1]) * u) / 255;
}

export interface LineEntry {
  /** its whole plan's path and stops (`ClockLine.planPath` or `path`, T-3474), which its strokes draw */
  path: number[];
  /** T-4677: per entry of `path` then of `back`, the track of a double drawn as one stroke it is drawn on alone (-1 none,
   * `rowSides`), empty for none */
  sides: readonly number[];
  /** T-4750: `lineLeads`' key, empty for none */
  leads: readonly number[];
  /** T-4037: the windows of its entries' pieces (`LineRows.windows`), empty for none */
  windows: number[];
  /** T-4812: the rows its strokes were drawn from, null for none */
  rows: LineRows | null;
  stops: number[];
  /** T-3474: where the part its trains run starts in `path` and `stops` (0 for all of it) */
  pathStart: number;
  stopStart: number;
  running: boolean;
  /** high-speed trains: only such a line is drawn in the high-speed look (T-1494) */
  fast: boolean;
  tram: boolean;
  /** its bands (`LineBands.of`), null on no shared track */
  band: Float32Array | null;
  /** T-4153: `LineBands.own`'s profile it was drawn with (the same array: the same band but for recipes' numbers) */
  bandOwn?: Float32Array;
  /** T-4814: its return run's bands (`LineBands.back`) where it uses legs run 0 does not */
  backBand: Float32Array | null;
  backBandOwn?: Float32Array;
  strokes: LineStrokes;
  /** T-4187: its id, the colour of each of its strokes' segments */
  colour: number;
  /** per entry of `path`, its first stroke segment, -1 none */
  firstStroke: number[];
  /** T-3474: how many of `strokes` the path's entries made (the return run's own follow) */
  forwardCount: number;
  /** T-3250: per entry of `back`, its first stroke segment (the path's own on an edge both use), -1 none */
  backStroke: number[];
  /** T-4812: `LineRows.key` of the rows the strokes were drawn from, empty for none */
  rowsKey: readonly number[];
  /** T-4153: per entry of `path` drawn, how: `BITS_POPPED`, `BITS_ZEROED`, `BITS_BANDED` */
  bits?: Uint8Array;
  /** T-4644: per entry of `path`, where a stop the line passes at a station placed mid-piece cuts it (`cutsAt`), null none */
  cuts: (number[] | null)[];
  /** T-4669: per entry of `path`, the first stroke of each stretch its cuts make */
  cutStroke: (number[] | null)[];
  /** T-4669: per entry of the return run's own path (`back`), how its samples split where it is cut */
  backCut: (EntryCuts | null)[];
  /** T-5119: terminal platform stroke extensions' cache key, empty for none */
  termExt: readonly number[];
}
/** (`LineEntry.bits`) its last segment came back a step (`StrokeBuilder.popped`); its band's width share zeroed (alone on
 * single track); drawn in its band (`bandPoints`) */
const BITS_POPPED = 1, BITS_ZEROED = 2, BITS_BANDED = 4;

/** T-4153: per entry of `p`, the entry of `q` it stands for where the two are alike but for one stretch (-1 inside it) */
function alikeEntries(q: readonly number[], p: readonly number[]): Int32Array {
  const n = Math.min(q.length, p.length), out = new Int32Array(p.length).fill(-1);
  let pre = 0, suf = 0;
  while (pre < n && q[pre] === p[pre]) pre++;
  while (suf < n - pre && q[q.length - 1 - suf] === p[p.length - 1 - suf]) suf++;
  for (let k = 0; k < pre; k++) out[k] = k;
  for (let k = p.length - suf; k < p.length; k++) out[k] = k - p.length + q.length;
  return out;
}
/** T-4153: per entry of a line's path, the stroke segment its strokes end before */
function strokeEnds(c: LineEntry): Int32Array {
  const out = new Int32Array(c.path.length);
  let end = c.forwardCount;
  for (let k = c.path.length - 1; k >= 0; k--) {
    out[k] = end;
    if (c.firstStroke[k] >= 0) end = c.firstStroke[k];
  }
  return out;
}
/** T-4153: entry `ka` of band `a` and `kb` of `b` read alike by `bandPoints`: the same knots (bit for bit), their recipes
 * alike where it reads them (whether one is none, whether two in a row differ) */
function sameKnots(a: BandProfile, ka: number, b: BandProfile, kb: number): boolean {
  const [oa, ca] = bandKnots(a, ka), [ob, cb] = bandKnots(b, kb);
  if (ca !== cb) return false;
  for (let i = 0; i < ca; i++) {
    const x = oa + i * KNOT, y = ob + i * KNOT;
    if (!Object.is(a[x], b[y]) || !Object.is(a[x + 1], b[y + 1]) || !Object.is(a[x + 2], b[y + 2]) || !Object.is(a[x + 4], b[y + 4])) return false;
    if (a[x + 3] < 0 !== b[y + 3] < 0) return false;
    if (i > 0 && (a[x + 3] !== a[x + 3 - KNOT]) !== (b[y + 3] !== b[y + 3 - KNOT])) return false;
  }
  return true;
}

/** A line's `lineTrainSpeeds` and what they were worked out from. */
export interface LineSpeeds {
  /** T-4153: the line's row, the phase tables and its own profile meta (`metaOf`) these were worked out with */
  row: ClockState["lines"][number];
  phases: Float32Array;
  /** T-3966: the line's own table within `phases` (`ClockRender.tables`; null none, undefined not known) */
  table: Float32Array | null | undefined;
  meta: Float64Array;
  path: number[];
  windows: readonly number[];
  lens: number[];
  ph: Float32Array | null;
  strokes: (TrackStrokes | undefined)[];
  built: boolean[];
  out: TrainSpeeds | null;
}

/** A line's train samples' strokes and lanes (`sampleStroke` less its base, `sampleLane`). */
export interface LineSamples {
  c: LineEntry;
  /** the path (the row's own array) they are along */
  path: readonly number[];
  count: number;
  step: number;
  lens: number[];
  rel: Int32Array;
  lane: Float32Array;
  /** `sampleBand`'s, empty for a line on no shared track */
  band: Float32Array;
  /** `sampleTrack`'s, null for a line on no piece drawn track by track */
  track: Float32Array | null;
  /** a bus: its lane is the centre line, so a rail line never takes its samples */
  bus: boolean;
  /** T-4153: per entry of `path` its first sample, and `count` past the last (`entrySamples`) */
  ks: Int32Array;
  /** T-4669: per entry of `path`, whether its samples are on more than one stroke (a cut entry) */
  mixed: boolean[] | null;
}

/** T-4280: whether two runs' samples give other per-sample stretches (1: `sampleStretch`) or lanes or bands (2:
 * `sampleLane`, `sampleBand`) */
function sampleValuesDiffer(a: LineSamples, b: LineSamples): number {
  if (a.count !== b.count) return 3;
  let out = 0;
  if (a.lane.length !== b.lane.length || a.band.length !== b.band.length) out = 2;
  for (let k = 0; !out && k < a.lane.length; k++) if (a.lane[k] !== b.lane[k]) out = 2;
  for (let k = 0; !out && k < a.band.length; k++) if (a.band[k] !== b.band[k]) out = 2;
  const sa = a.c.strokes.stretch, sb = b.c.strokes.stretch;
  for (let k = 0; k < a.count; k++) {
    const fa = a.rel[k], fb = b.rel[k];
    if ((fa < 0 ? -1 : sa?.[fa]) !== (fb < 0 ? -1 : sb?.[fb])) return out | 1;
  }
  return out;
}

/** T-4153: a run's first sample on each entry of its path, and `count` past the last: sample k (k * step metres along)
 * is on the first entry whose end it is not past, or on the last */
function entrySamples(lens: readonly number[], count: number, step: number): Int32Array {
  const n = lens.length, ks = new Int32Array(n + 1);
  let end = 0, k = 0;
  for (let j = 0; j < n - 1; j++) {
    ks[j] = k;
    end += lens[j];
    let e = step > 0 && Number.isFinite(end) ? Math.max(k, Math.min(count, Math.floor(end / step))) : k;
    while (e < count && !(e * step > end)) e++;
    while (e > k && (e - 1) * step > end) e--;
    k = e;
  }
  if (n) ks[n - 1] = k;
  ks[n] = count;
  return ks;
}

/** T-4034: what a run's samples on pieces drawn track by track read: per entry of its path the track it takes (`t0s`) and
 * the return run's where it runs these samples backward (`t1s`), each piece, and a piece's drawn length */
interface TrackRun { t0s: readonly number[]; t1s: readonly number[] | null; piece: (e: number) => EdgeEntry | undefined; len: (e: number, pts: Float32Array) => number }

/** T-4153: a run's samples made again entry by entry: on the first `upTo` entries (alike from the start of `was`'s)
 * copied from it, on an entry whose lane and band are one value all along filled with it (what each sample there works
 * out to, bit for bit), the rest sample by sample. `bandOf`, `flipOf`: a return run's own samples' entry of the path
 * whose band they take (-1 none), and whether turned round there. */
function makeSamples(c: LineEntry, path: readonly number[], lens: number[], count: number, step: number, strokeOf: readonly number[], bus: boolean, drawn: ReadonlyMap<number, LanePoints>, bandOf: ((j: number) => number) | null, flipOf: ((j: number, f: number) => boolean) | null, was: LineSamples | undefined, upTo: number, trk: TrackRun | null = null, wins: readonly number[] = NO_WINDOWS, cutsOf: ((j: number) => EntryCuts | null) | null = null): LineSamples {
  const n = path.length, ks = entrySamples(lens, count, step), B0 = c.band, B1 = bandOf ? c.backBand : null;
  const rel = new Int32Array(count), lane = new Float32Array(count).fill(bus ? 0 : 1), band = new Float32Array(B0 || B1 ? count * 2 : 0);
  let end = 0;
  for (let j = 0; j < n; j++) {
    const len = lens[j] ?? 0;
    end += lens[j];
    const ka = ks[j], kb = ks[j + 1];
    if (ka >= kb) continue;
    rel.fill(strokeOf[j] ?? -1, ka, kb);
    let k = ka;
    if (was && j < upTo) {
      let cb = Math.min(kb, was.count);
      // (a sample past the path's end is on its last entry, which need not be where the last path had it)
      if (j === n - 1 && j !== was.path.length - 1) {
        let e = ka;
        while (e < cb && e * step <= end) e++;
        cb = e;
      }
      if (cb > ka) {
        rel.set(was.rel.subarray(ka, cb), ka);
        lane.set(was.lane.subarray(ka, cb), ka);
        if (band.length) band.set(was.band.subarray(ka * 2, cb * 2), ka * 2);
        netWork.kept += cb - ka;
        netWork.keptAll += cb - ka;
        k = cb;
      }
    }
    if (k >= kb) continue;
    const p = path[j], dr = drawn.get(p >> 1), rev = (p & 1) === 1;
    const f0 = B0 ? (bandOf ? bandOf(j) : j) : -1;
    const B = f0 >= 0 ? B0 : B1;
    const f = f0 >= 0 ? f0 : (B1 ? j : -1);
    const flip = f0 >= 0 && !!flipOf && flipOf(j, f0);
    // how far apart the tracks are (T-658), one value where the drawn piece's lanes are (NaN: they change along it)
    let lv = NaN;
    if (dr) {
      if (typeof dr.lane === "number") lv = dr.lane / 255;
      else if (dr.lpts.length < 6) lv = dr.lane[0] / 255;
      else {
        const L = dr.lane;
        let i = 1;
        while (i < L.length && L[i] === L[0]) i++;
        if (i === L.length) lv = L[0] / 255;
      }
    }
    // its band's shift and metres (T-1799, T-2132), one value where every knot of its entry has the same (NaN: not)
    let bv = NaN, bm = NaN;
    if (f >= 0) {
      const [o, cn] = bandKnots(B!, f);
      if (cn <= 0) (bv = 0), (bm = 0);
      else {
        const v0 = B![o + 1], m0 = B![o + 4];
        let i = Number.isFinite(v0) && Number.isFinite(m0) && !Object.is(v0, -0) && !Object.is(m0, -0) ? 1 : cn + 1;
        while (i < cn && Object.is(B![o + i * KNOT + 1], v0) && Object.is(B![o + i * KNOT + 4], m0)) i++;
        if (i === cn) (bv = flip ? -v0 : v0), (bm = flip ? -m0 : m0);
      }
    }
    const laneOne = !dr || !Number.isNaN(lv), bandOne = f < 0 || !Number.isNaN(bv);
    if (dr && laneOne) lane.fill(lv, k, kb);
    if (f >= 0 && bandOne) for (let q = k; q < kb; q++) (band[q * 2] = bv), (band[q * 2 + 1] = bm);
    if (laneOne && bandOne) continue;
    // (T-4037: `along` its piece in its travel direction, over the window of it the entry runs)
    const wa = winFrom(wins, j), ww = winTo(wins, j) - wa, w0 = rev ? 1 - wa - ww : wa;
    for (; k < kb; k++) {
      const along = w0 + ww * (len > 0 ? Math.max(0, Math.min(1, 1 - (end - k * step) / len)) : 0);
      if (!laneOne) lane[k] = laneAlong(dr!, rev ? 1 - along : along);
      if (!bandOne) profileInto(B!, f, flip ? 1 - along : along, band, k * 2, flip);
    }
  }
  // T-4669: a sample of a cut entry is on the stroke of the stretch it is in
  let mixed: boolean[] | null = null;
  if (cutsOf) {
    let endC = 0;
    for (let j = 0; j < n; j++) {
      const len = lens[j] ?? 0, cu = cutsOf(j);
      endC += len;
      if (!cu) continue;
      for (let k = ks[j]; k < ks[j + 1]; k++) {
        const t = len > 0 ? Math.max(0, Math.min(1, 1 - (endC - k * step) / len)) : 0, f = cu.flip ? 1 - t : t;
        let i = 0;
        while (i < cu.at.length && cu.at[i] <= f) i++;
        rel[k] = cu.stroke[i];
      }
      (mixed ??= [])[j] = true;
    }
  }
  // T-4034: on a piece drawn track by track, where its track is drawn and the return run's, left of this run (a whole
  // pass: `upTo` is 0 for such a run)
  let track: Float32Array | null = null;
  if (trk) {
    let endT = 0;
    for (let j = 0; j < n; j++) {
      const len = lens[j] ?? 0;
      endT += lens[j];
      const p = path[j], ec = trk.piece(p >> 1), t0 = trk.t0s[j];
      if (!ec?.more?.length || t0 === undefined || t0 > ec.more.length) continue;
      const t1 = trk.t1s?.[j] ?? t0, dl = trk.len(p >> 1, ec.pts), rev = (p & 1) === 1, sgn = rev ? -1 : 1;
      const wa = winFrom(wins, j), ww = winTo(wins, j) - wa, w0 = rev ? 1 - wa - ww : wa;
      for (let k = ks[j]; k < ks[j + 1]; k++) {
        const along = w0 + ww * (len > 0 ? Math.max(0, Math.min(1, 1 - (endT - k * step) / len)) : 0), s = (rev ? 1 - along : along) * dl;
        track ??= new Float32Array(count * 4);
        track[k * 4] = sgn * offsetAlong(ec.offs, t0, s, dl, ec.spread, ec.eases);
        track[k * 4 + 1] = t1 <= ec.more.length ? sgn * offsetAlong(ec.offs, t1, s, dl, ec.spread, ec.eases) : track[k * 4];
        // (folded onto its ribbon's middle zoomed out as its line's stroke is, banded or not: `linePoints`)
        track[k * 4 + 2] = 1;
        lane[k] = 0;
      }
    }
  }
  return { c, path, count, step, lens, rel, lane, band, bus, ks, track, mixed };
}

/** T-4153: one of the train samples' tables as a build makes it: new (`kept` false), or the last finished build's, written
 * in place where a slot's values differ (stage 12; the slot's kept record is marked stale before, so the next build compares
 * it again if this one is dropped part way); `wrote`: written in place by this build */
export interface SampleTab<A extends Int32Array | Float32Array> { t: A; kept: boolean; wrote: boolean }
/** T-4153 stage 12: how many builds wrote each kept samples' table in place; the post compares it with the count when it
 * posted that array, since the same array then no longer holds what the page has (workers/clockPost.ts) */
const tableWrites = new WeakMap<ArrayBufferView, number>();
export const writesOf = (v: ArrayBufferView | undefined): number => (v ? tableWrites.get(v) ?? 0 : 0);
const owned = <A extends Int32Array | Float32Array>(x: SampleTab<A>): A => {
  if (x.kept && !x.wrote) { x.wrote = true; tableWrites.set(x.t, writesOf(x.t) + 1); netWork.tables++; }
  return x.t;
};
/** T-4153: a run's samples' strokes (`valueOf` its line's stroke, from its first) or stretches into a samples' table at
 * `first`, a fill per entry (its samples all take its first stroke), -1 off any stroke. `check`: the table holds the last
 * build's values, so each entry's samples are written only where they differ. */
function putEntries(x: SampleTab<Int32Array | Float32Array>, first: number, sm: LineSamples, valueOf: (f: number) => number, check: boolean) {
  const ks = sm.ks, rel = sm.rel, f32 = x.t instanceof Float32Array;
  // (a run on no entries has samples on no stroke: a kept table holds the last line's values there)
  if (ks.length < 2) { if (check) putRange(x, first, sm.count, null, -1, true); return; }
  for (let j = 0; j + 1 < ks.length; j++) {
    const a = first + ks[j], b = first + ks[j + 1];
    if (a >= b) continue;
    if (sm.mixed?.[j]) {
      for (let i = ks[j]; i < ks[j + 1]; i++) {
        const g = rel[i], v = g < 0 ? -1 : f32 ? Math.fround(valueOf(g)) : valueOf(g);
        if (!check) x.t[first + i] = v;
        else if (!Object.is(x.t[first + i], v)) owned(x)[first + i] = v;
      }
      continue;
    }
    const f = rel[ks[j]];
    if (!check) {
      if (f >= 0) x.t.fill(valueOf(f), a, b);
      continue;
    }
    const v = f < 0 ? -1 : f32 ? Math.fround(valueOf(f)) : valueOf(f);
    let q = a;
    while (q < b && Object.is(x.t[q], v)) q++;
    if (q < b) owned(x).fill(v, q, b);
  }
}
/** T-4153 stage 10: a slot's `n` values from `at` in a samples' table made `src` and then `fill` (`check`: the table holds
 * the last build's, so written only where they differ; else it holds `fill` there) */
function putRange(x: SampleTab<Int32Array | Float32Array>, at: number, n: number, src: Float32Array | null, fill: number, check: boolean) {
  const len = src?.length ?? 0;
  if (len && (!check || !sameFloats(x.t.subarray(at, at + len) as Float32Array, src!))) owned(x).set(src!, at);
  if (!check || len >= n) return;
  const v = x.t instanceof Float32Array ? Math.fround(fill) : fill, end = at + n;
  let q = at + len;
  while (q < end && Object.is(x.t[q], v)) q++;
  if (q < end) owned(x).fill(v, q, end);
}
/** T-4153 stage 10: two line tables that give every slot the same first sample and count */
function sameLayout(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let k = 0; k + 1 < a.length; k += 4) if (a[k] !== b[k] || a[k + 1] !== b[k + 1]) return false;
  return true;
}

/** T-4153 stage 10: the train samples' tables of the last finished build (`NetworkBuffers.sampleStroke` and the rest, posted
 * by reference: workers/clockPost.ts `BY_REFERENCE`), a copy of the line table they are laid out by, and per slot what its
 * range was written from (its samples, its line's first stroke and stretches) */
export interface SampleTables { table: Float32Array; stroke: Int32Array; lane: Float32Array; band: Float32Array; stretch: Float32Array; base: Int32Array; slots: Map<number, { first: number; count: number; base: number; sm: LineSamples; stretchOf: ArrayLike<number>; stale?: boolean }> }

export interface LinesCacheView {
  lines: Map<number, LineEntry>;
  samples: Map<number, LineSamples>;
  lineRows: Map<number, ClockState["lines"][number]>;
  counts: LineCounts | null;
  tables: SampleTables | null;
  edgeLines: Map<number, Set<number>>;
  bands: BandState;
}

export interface LinesBuildResult {
  allLines: ClockLine[];
  maxLine: number;
  shareParentOf: Map<number, number>;
  shareParent?: Int32Array;
  shareIndex?: Uint8Array;
  shareSlots?: Map<number, number[]>;
  lineColours: Uint8Array;
  lineCars: Float32Array;
  /** T-5459: per line table row, the track it carries on along past either end (lineTails.ts) */
  lineTail: Float32Array;
  lineParts: LineEntry[];
  lineCount: number;
  linesSeen: Map<number, LineEntry>;
  samplesSeen: Map<number, LineSamples>;
  stretchesNew: Set<number>;
  lanesNew: Set<number>;
  lineIds: string[];
  touched: Set<number>;
  lineRows: Map<number, ClockState["lines"][number]>;
  countsWas: Map<number, number> | undefined;
  counted: LineCounts & { edges: Set<number> | null; stops: Set<number> | null };
  laid: boolean;
  sampleStroke: SampleTab<Int32Array>;
  sampleLane: SampleTab<Float32Array>;
  sampleBand: SampleTab<Float32Array>;
  sampleStretch: SampleTab<Float32Array>;
  sampleStrokeBase: Int32Array;
  slotsSeen: SampleTables["slots"];
  sampleTrack: Float32Array | undefined;
  lrByLine: Map<number, LineRows | null>;
  changed: { pts: ReadonlyMap<number, Float32Array>; ends: ReadonlyMap<number, { id: number; a: number; b: number }>; edges: ReadonlySet<number> } | undefined;
  corridor: Float32Array;
}

/** Build or incrementally patch line strokes, bands, and train sample tables (`networkSteps` lines stage). */
export function buildLines(
  s: ClockState,
  cache: LinesCacheView,
  side: EdgeSide,
  prevSide: EdgeSide | null,
  kept0: LoopKept | null,
  diff: EdgeDiff | null,
  edgesSame: boolean,
  eb: EdgesBuildResult,
  lap: (k: string) => void,
): LinesBuildResult {
  const r = s.render;
  const { at: nodeEnds, edgeEnds } = side;
  const { dirty, loopSame, edgePts, splitEdge, fresh, gone, rowsNew, edgesSeen, keptEdge, sameEdge } = eb;
  const drawn: ReadonlyMap<number, LanePoints> = edgesSeen;
  const edgeLen = { get: (id: number) => edgeEnds.get(id)?.lengthM };
  const builtEdge = { get: (id: number) => edgeEnds.get(id)?.built };
  const offEdge = { has: (id: number) => !!edgeEnds.get(id)?.off };
  const hsrEdge = { has: (id: number) => !!edgeEnds.get(id)?.hsr };
  const tramEdge = { has: (id: number) => !!edgeEnds.get(id)?.kind };

  // T-5002: expand any line's quad shares for strokes, bands, speeds, and sample tables, while tagging their
  // strokes with their parent player line's id and mapping share slots back to their parent.
  const hasShares = s.lines.some((l) => l.shares?.length);
  const shareParentOf = new Map<number, number>();
  let shareSlots: Map<number, number[]> | undefined;
  const allLines: ClockLine[] = hasShares
    ? s.lines.flatMap((l) => {
        if (!l.shares?.length) return [l];
        shareSlots ??= new Map();
        const slots: number[] = [];
        const rows: ClockLine[] = [l];
        for (const sh of l.shares) {
          shareParentOf.set(sh.id, l.id);
          slots.push(sh.id);
          rows.push(expandShare(l, sh));
        }
        shareSlots.set(l.id, slots);
        return rows;
      })
    : s.lines;
  const maxLine = allLines.reduce((m, l) => Math.max(m, l.id), -1);
  let shareParent: Int32Array | undefined;
  let shareIndex: Uint8Array | undefined;
  if (hasShares) {
    const nSlots = Math.max(1, maxLine + 1, r.lineTable.length / 4);
    shareParent = new Int32Array(nSlots);
    for (let k = 0; k < nSlots; k++) shareParent[k] = k;
    shareIndex = new Uint8Array(nSlots);
    for (const l of s.lines) {
      if (!l.shares?.length) continue;
      l.shares.forEach((sh, idx) => {
        if (sh.id < nSlots) {
          shareParent![sh.id] = l.id;
          shareIndex![sh.id] = idx + 1;
        }
      });
    }
  }
  const lineColours = new Uint8Array(Math.max(1, maxLine + 1) * 4);
  const lineCars = new Float32Array(r.lineTable.length / 4).fill(8);
  for (const l of allLines) lineCars[l.id] = l.bus?.ferry ? BOAT_CAR[boatOf(l.bus)] : l.bus ? BUS_CAR : l.tram ? Math.max(1, l.cars) + TRAM_MARK : Math.max(1, l.cars);
  const lineTail = new Float32Array(r.lineTable.length / 4 * TAIL_ROW * 2);
  const lineParts: LineEntry[] = [];
  let lineCount = 0;
  const linesSeen = new Map<number, LineEntry>();
  const samplesSeen = new Map<number, LineSamples>();
  /** T-4280: `NetPatch.stretches` and `lanes` */
  const stretchesNew = new Set<number>(), lanesNew = new Set<number>();
  const lineIds: string[] = [];
  // T-4153: the lines (by the last finished build's rows) on an edge whose row or piece of track changed: only those and
  // lines whose rows changed look along their paths for what changed
  const touched = new Set<number>();
  if (diff) {
    const mark = (e: number) => { const v = cache.edgeLines.get(e); if (v) for (const id of v) touched.add(id); };
    for (const e of fresh) mark(e);
    for (const e of gone) mark(e);
    for (const e of rowsNew) mark(e);
  }
  /** the row each line's piece stands for now */
  const lineRows = new Map<number, ClockState["lines"][number]>();
  // how many lines are on each edge, over their whole plans, as they are drawn (T-3474)
  // (T-4153: patched from the lines whose rows changed, with the stops each serves; `countsWas` the last finished build's)
  const countsWas = cache.counts?.counts;
  const counted = countsOf(cache.counts, allLines);
  lap("lines.setup");
  const nSamples = r.samples.length / 2;
  // T-4153 stage 10: laid out as the last finished build's (each slot's first sample and count as then), the samples' tables
  // are that build's, written in place where a slot's values differ (stage 12), and the slots written then and not now put
  // back to the fill values after the lines
  const tk = cache.tables;
  const laid = !!tk && tk.stroke.length === nSamples && sameLayout(tk.table, r.lineTable);
  const tab = <A extends Int32Array | Float32Array>(kept: A | undefined, make: () => A): SampleTab<A> => (laid ? { t: kept!, kept: true, wrote: false } : { t: make(), kept: false, wrote: false });
  const sampleStroke = tab(tk?.stroke, () => new Int32Array(nSamples).fill(-1));
  const sampleLane = tab(tk?.lane, () => new Float32Array(nSamples).fill(1));
  const sampleBand = tab(tk?.band, () => new Float32Array(nSamples * 2));
  const sampleStretch = tab(tk?.stretch, () => new Float32Array(Math.max(1, nSamples)).fill(-1));
  const sampleStrokeBase = new Int32Array(r.lineTable.length / 4);
  const slotsSeen: SampleTables["slots"] = new Map();
  // T-4034: only where some line runs on a piece drawn track by track
  let sampleTrack: Float32Array | undefined;
  const lenOf = new Map<number, number>();
  const drawnLen = (e: number, pts: Float32Array) => lenOf.get(e) ?? lenOf.set(e, drawnLenM(pts)).get(e)!;
  for (const l of allLines) lineColours.set([...rgb(l.colour), 255], l.id * 4);
  /** T-4034 / T-4814 / T-5235: per entry of `path`, its mean track offset (m, left looking a to b) on 3+ track pieces
   * drawn track by track, else NaN. Two-way lines average all tracks they take on the piece (so nested outer/inner pairs
   * share center 0 and don't invert at turnback crossovers), and single-track turnback stubs return NaN to keep corridor order. */
  const rowOffsets = (path: readonly number[], entries: readonly EntryRow[], at: number, lr: LineRows, twoWay: boolean, mirror: boolean): number[] | undefined => {
    let any = false;
    for (let k = 0; k < path.length; k++) {
      const e = edgesSeen.get(path[k] >> 1);
      if (e?.more?.length && e.offs.length > 6) { any = true; break; }
    }
    if (!any) return undefined;
    return path.map((p, k) => {
      const id = p >> 1, e = edgesSeen.get(id), en = entries[k + at], t = en?.track;
      if (!e?.more?.length || e.offs.length <= 6 || t === undefined || t > e.more.length) return NaN;
      if (!twoWay) return e.offs[t * 3];
      if (mirror) return en.pair >= 0 && en.pair <= e.more.length && en.pair !== t ? (e.offs[t * 3] + e.offs[en.pair * 3]) * 0.5 : NaN;
      const nt = e.offs.length / 3;
      let sum = 0, cnt = 0;
      for (let ti = 0; ti < nt; ti++) {
        if (lr.taken.has((id * 64 + ti) * 2) || lr.taken.has((id * 64 + ti) * 2 + 1)) {
          sum += e.offs[ti * 3];
          cnt++;
        }
      }
      return cnt >= 2 ? sum / cnt : NaN;
    });
  };
  // T-4814: match each line's rows once before `lineBands`, so both `lineBands` (tracks and return-run legs) and the line
  // loop read the same `LineRows` and `backPath`
  const lrByLine = new Map<number, LineRows | null>();
  for (const l of allLines) {
    if (!l.ok) continue;
    const planPath = l.planPath ?? l.path, runStart = l.pathStart ?? 0;
    lrByLine.set(l.id, rowsOfLine(l.runRows, planPath, runStart, runStart + l.path.length, backPathOf(l.runRows)));
  }
  lap("lines.arrays");
  // lines sharing track side by side (T-1799); T-4034: on different tracks of a piece drawn track by track, in their
  // tracks' order; T-4814: return-run legs included
  // (T-4153: the edges whose row or points may differ from the last finished build's, which the bands' last call most
  // likely had, so the bands look at those alone)
  const changed = dirty && kept0 && prevSide ? { pts: kept0.edgePts, ends: prevSide.edgeEnds, edges: diff!.removed.length ? new Set([...dirty, ...diff!.removed.map((e) => e.id)]) : dirty } : undefined;
  const bandIn = allLines.map((l) => {
    if (!l.ok || l.bus) return l;
    const lr = lrByLine.get(l.id) ?? null, back = backPathOf(l.runRows);
    const twoWay = !l.oneWay && !l.oneWayByTrack, mirror = !!l.runRows?.mirror;
    const tracks = lr ? rowOffsets(l.path, lr.entries, l.pathStart ?? 0, lr, twoWay, mirror) : undefined;
    const backTracks = lr && back.length ? rowOffsets(back, lr.back, 0, lr, twoWay, mirror) : undefined;
    if (!tracks && !back.length) return l;
    return { ...l, ...(tracks ? { tracks } : {}), ...(back.length ? { back } : {}), ...(backTracks ? { backTracks } : {}) };
  });
  lap("lines.bandRows");
  const bands = lineBands(bandIn, s.edges, edgePts, { state: cache.bands, ends: edgeEnds, changed });
  lap("lines.bands");
  /** T-4677: per entry of the plan's path then of the return run's own, the track of a double drawn as one stroke the entry is
   * drawn on alone, -1 for the whole piece: where no run of the line takes the pair's other track the other way (a loop run one
   * way round, a return run of its own), its trains keep to the one track, and so does its ribbon; empty for none */
  const rowSides = (l: ClockState["lines"][number], lr: LineRows | null, planPath: readonly number[], runStart: number, runEnd: number, back: readonly number[]): readonly number[] => {
    const rr = l.runRows;
    if (!lr || !rr || rr.mirror || (!rr.back.length && !l.oneWay && !l.oneWayByTrack)) return NO_TRACKS;
    let any = false;
    const sideOf = (p: number, en: EntryRow, served: boolean) => {
      const e = p >> 1, ec = served && en.pair >= 0 && edgeEnds.get(e)?.tracks === 2 ? edgesSeen.get(e) : undefined;
      if (!ec || ec.more?.length || ec.offs.length !== 6 || ec.lane === 0) return -1;
      // (some run takes its partner the other way: the pair is drawn as one; one track used both ways alone stays on that track)
      const way = (p & 1) ^ 1;
      if (lr.taken.has((e * 64 + 1 - en.track) * 2 + way)) return -1;
      any = true;
      return en.track;
    };
    const out = [...planPath.map((p, k) => sideOf(p, lr.entries[k], k >= runStart && k < runEnd)), ...back.map((p, j) => sideOf(p, lr.back[j], true))];
    return any ? out : NO_TRACKS;
  };
  // T-4750: the sim's single-lead crossovers (`ClockState.leads`) by the end of the double they run along (piece * 2 + end):
  // per crossover the joined track's offset at the node, the other track's, and the single track's piece
  const leadsAt = new Map<number, number[]>();
  for (let i = 0; s.leads && i + 5 < s.leads.length; i += 6) {
    const key = s.leads[i + 1] * 2 + s.leads[i + 2], v = leadsAt.get(key);
    if (v) v.push(s.leads[i + 3], s.leads[i + 4], s.leads[i + 5]);
    else leadsAt.set(key, [s.leads[i + 3], s.leads[i + 4], s.leads[i + 5]]);
  }
  /** T-4750: piece `e`'s offsets as a run on its track `t` takes it, coming from or going on to piece `na` across its a end
   * and `nb` across its b (-1 none): where that piece is a single-lead crossover's single track and `t` the track the
   * crossover reaches, the sim runs the train over the crossover, so `t`'s end there is moved onto the joined track;
   * `into` the offsets moved so far, null for none */
  const leadOffs = (e: number, t: number | undefined, na: number, nb: number, into: number[] | null): number[] | null => {
    const ec = edgesSeen.get(e);
    if (!ec || t === undefined || t < 0 || t * 3 + 2 >= ec.offs.length) return into;
    for (const end of [0, 1] as const) {
      const v = leadsAt.get(e * 2 + end), nbr = end === 0 ? na : nb;
      const offEnd = ec.offs[t * 3 + 1 + end], offMid = ec.offs[t * 3];
      for (let i = 0; v && nbr >= 0 && i < v.length; i += 3) {
        if (v[i + 2] === nbr && (Math.abs(v[i + 1] - offEnd) < 0.5 || Math.abs(v[i + 1] - offMid) < 0.5)) {
          (into ??= ec.offs.slice())[t * 3 + 1 + end] = v[i];
        }
      }
    }
    return into;
  };
  /** the pieces across the a and b ends of entry `k` of `path`, -1 none (wrapping across `wrapPrev`/`wrapNext` on loops) */
  const acrossOf = (path: readonly number[], k: number, wrapPrev = -1, wrapNext = -1): [number, number] => {
    const prev = k > 0 ? path[k - 1] >> 1 : wrapPrev, next = k + 1 < path.length ? path[k + 1] >> 1 : wrapNext;
    return (path[k] & 1) === 0 ? [prev, next] : [next, prev];
  };
  /** T-4750: where a line's trains take a single-lead crossover (`leadOffs`), the offsets its entries are drawn with (`leadLane`),
   * null for an entry without: `fwd` per entry of the plan's path, its own track or tracks as the rows have them (`sides`, else
   * both tracks of a double, the other with the neighbours of the return run on it); `back` per entry of the return run's own
   * path. `key` the moved ends, for the caches. Null for none. */
  const lineLeads = (planPath: readonly number[], back: readonly number[], lr: LineRows | null, sides: readonly number[], runsOn?: readonly [boolean, boolean], mirror = false) => {
    if (!leadsAt.size || !lr) return null;
    const fwdWrapPrev = runsOn?.[1] ? (back.length ? back[back.length - 1] >> 1 : planPath.length ? planPath[planPath.length - 1] >> 1 : -1) : -1;
    const fwdWrapNext = runsOn?.[0] ? (back.length ? back[0] >> 1 : planPath.length ? planPath[0] >> 1 : -1) : -1;
    const bkWrapPrev = runsOn?.[0] && planPath.length ? planPath[planPath.length - 1] >> 1 : -1;
    const bkWrapNext = runsOn?.[1] && planPath.length ? planPath[0] >> 1 : -1;
    let backAt: Map<number, number[]> | null = null;
    const fwd = planPath.map((p, k) => {
      const e = p >> 1, ec = edgesSeen.get(e), side = sides.length ? sides[k] : -1, en = lr.entries[k];
      if (!ec || ec.offs.length < 6) return null;
      const [na, nb] = acrossOf(planPath, k, fwdWrapPrev, fwdWrapNext);
      const o = leadOffs(e, en.track, na, nb, null);
      if (en.pair < 0) return o;
      if (!back.length && (mirror || !ec.more?.length)) {
        const partner = en.pair === en.track ? en.track + 1 : en.pair;
        return leadOffs(e, partner, na, nb, o);
      }
      if (side >= 0 || ec.more?.length) return o;
      if (!backAt) {
        backAt = new Map();
        back.forEach((q, j) => {
          const id = q >> 1, v = backAt!.get(id);
          if (v) v.push(j);
          else backAt!.set(id, [j]);
        });
      }
      const js = backAt.get(e);
      if (!js) return o;
      let out = o;
      for (const j of js) out = leadOffs(e, lr.back[j].track, ...acrossOf(back, j, bkWrapPrev, bkWrapNext), out);
      return out;
    });
    const bk = back.map((p, j) => {
      const e = p >> 1, ec = edgesSeen.get(e), en = lr.back[j];
      if (!ec || ec.offs.length < 6 || !en) return null;
      const [na, nb] = acrossOf(back, j, bkWrapPrev, bkWrapNext);
      return leadOffs(e, en.track, na, nb, null);
    });
    const all = [...fwd, ...bk];
    if (!all.some((o) => o)) return null;
    const keyOf = (o: number[] | null, p: number) => {
      if (!o) return 0;
      const was = edgesSeen.get(p >> 1)!.offs;
      let m = 0;
      for (let i = 0; i < o.length; i++) if (i % 3 && o[i] !== was[i]) m |= 1 << (((i / 3) | 0) * 2 + (i % 3) - 1);
      return m;
    };
    return { fwd, back: bk, key: [...fwd.map((o, k) => keyOf(o, planPath[k])), ...bk.map((o, j) => keyOf(o, back[j]))] };
  };
  // T-5119: stations by id, and helpers to extend a line's stroke across the full length of a through terminal platform
  const stationById = new Map<number, ClockState["nodes"][number]>();
  for (const n of s.nodes) if (n.platform > 0) stationById.set(n.id, n);
  const edgeHeadingOut = (id: number, node: number): [number, number] | null => {
    const pts = edgePts.get(id), ends = edgeEnds.get(id);
    if (!pts || !ends || pts.length < 6) return null;
    const n = pts.length / 3;
    if (ends.a === node) {
      for (let k = 0; k + 1 < n; k++) {
        const dx = pts[(k + 1) * 3] - pts[k * 3], dy = pts[(k + 1) * 3 + 1] - pts[k * 3 + 1], len = Math.hypot(dx, dy);
        if (len > 1e-9) return [dx / len, dy / len];
      }
    } else if (ends.b === node) {
      for (let k = n - 1; k > 0; k--) {
        const dx = pts[(k - 1) * 3] - pts[k * 3], dy = pts[(k - 1) * 3 + 1] - pts[k * 3 + 1], len = Math.hypot(dx, dy);
        if (len > 1e-9) return [dx / len, dy / len];
      }
    }
    return null;
  };
  const continuingEdge = (node: number, fromEdge: number): number => {
    const ids = nodeEnds.get(node)?.ids;
    if (!ids || ids.length < 2) return -1;
    const ha = edgeHeadingOut(fromEdge, node);
    if (!ha) return -1;
    let best = -0.5, pick = -1;
    for (const id of ids) {
      if (id === fromEdge) continue;
      const h = edgeHeadingOut(id, node);
      if (!h) continue;
      const dot = h[0] * ha[0] + h[1] * ha[1];
      if (dot < best) [best, pick] = [dot, id];
    }
    return pick;
  };
  const tailLook: TailLook = { pts: (id) => edgePts.get(id), ends: (id) => edgeEnds.get(id), onward: continuingEdge };
  interface TermExt { extLo: number; extHi: number; stubEdge: number; stubLo: number; stubHi: number; stubRev: boolean; stubNode: number; fromEdge: number }
  const termEndFor = (nodeId: number, entry: number, winLo: number, winHi: number, isStart: boolean): TermExt | null => {
    const node = stationById.get(nodeId);
    if (!node || !(node.platform > 0)) return null;
    const e = entry >> 1, rev = (entry & 1) === 1, halfM = node.platform / 2;
    const extendLo = isStart !== rev;
    if (node.anchor === e) {
      const len = edgeLen.get(e) ?? 0;
      if (!(len > 0)) return null;
      const df = halfM / len;
      const extLo = extendLo ? winLo - Math.max(0, winLo - df) : 0;
      const extHi = extendLo ? 0 : Math.min(1, winHi + df) - winHi;
      if (extLo <= 1e-6 && extHi <= 1e-6) return null;
      return { extLo, extHi, stubEdge: -1, stubLo: 0, stubHi: 0, stubRev: false, stubNode: -1, fromEdge: e };
    }
    if (node.anchor !== undefined) return null;
    const e2 = continuingEdge(node.id, e);
    if (e2 < 0) return null;
    const ends2 = edgeEnds.get(e2), len2 = edgeLen.get(e2) ?? 0;
    if (!ends2 || !(len2 > 0)) return null;
    const fromA = ends2.a === node.id, f = Math.min(1, halfM / len2);
    return { extLo: 0, extHi: 0, stubEdge: e2, stubLo: fromA ? 0 : 1 - f, stubHi: fromA ? f : 1, stubRev: isStart ? fromA : !fromA, stubNode: node.id, fromEdge: e };
  };
  const stubLanes = (fromEdge: number, stubEdge: number, stubNode: number, trackIdx: number | undefined, isOwn: boolean): LanePoints[] => {
    const piece2 = drawn.get(stubEdge), ec2 = edgesSeen.get(stubEdge), ec1 = edgesSeen.get(fromEdge);
    if (!piece2 || piece2.lpts.length < 6) return [];
    if (!isOwn && !ec2?.more?.length) return [piece2];
    const ends1 = edgeEnds.get(fromEdge), ends2 = edgeEnds.get(stubEdge);
    if (!ec1 || !ec2 || !ends1 || !ends2) return [piece2];
    const matchTracks = isOwn && trackIdx !== undefined && trackIdx * 3 + 2 < ec1.offs.length ? [trackIdx] : !isOwn && ec1.offs.length >= 6 ? [0, 1] : [];
    const n2 = Math.floor(ec2.offs.length / 3), out: LanePoints[] = [];
    for (const t1 of matchTracks) {
      const off1 = ends1.a === stubNode ? ec1.offs[t1 * 3 + 1] : -ec1.offs[t1 * 3 + 2];
      const target = -off1;
      let best = Infinity, pick = -1;
      for (let t2 = 0; t2 < n2; t2++) {
        const off2 = ends2.a === stubNode ? ec2.offs[t2 * 3 + 1] : -ec2.offs[t2 * 3 + 2];
        const d = Math.abs(off2 - target);
        if (d < best) [best, pick] = [d, t2];
      }
      if (pick >= 0 && best <= 2.5) {
        const lane = trackLane(piece2, pick) ?? sideLane(ec2, pick);
        if (lane) out.push(lane);
      }
    }
    return out.length ? out : [piece2];
  };
  for (const l of lineDrawOrder(allLines)) {
    if (!l.ok) continue;
    const drawId = shareParentOf.get(l.id) ?? l.id;
    if (drawId === l.id) lineIds.push(String(l.id));
    let c = cache.lines.get(l.id);
    const band = bands.of.get(l.id) ?? null, backBand = bands.back.get(l.id) ?? null;
    // T-3474: the whole plan is drawn, faded where its trains do not run (an unbuilt extension, or beyond a gap)
    const planPath = l.planPath ?? l.path, planStops = l.planStops ?? l.stops;
    const runStart = l.pathStart ?? 0, runEnd = runStart + l.path.length, stopStart = l.stopStart ?? 0;
    const backPath = backPathOf(l.runRows);
    // T-4812: the strokes are drawn from the runs' rows: each entry's window, track, stops inside it and stretch; a line with no
    // rows (a bus, a ferry) or that they do not follow is drawn on whole pieces
    const lr = lrByLine.get(l.id) ?? null;
    const windows = lr?.windows ?? NO_WINDOWS;
    const sides = rowSides(l, lr, planPath, runStart, runEnd, backPath);
    // (where run 1 is no mirror of run 0, the stretches it takes that run 0's strokes do not cover are drawn as well)
    const rr = lr && l.runRows && !l.runRows.mirror && l.runRows.back.length ? l.runRows : null;
    const rowsKey = lr?.key ?? (l.runRows ? [...l.runRows.own, -1, ...l.runRows.back, -1, ...l.runRows.faded, -1, l.runRows.mirror ? 1 : 0] : NO_TRACKS);
    const lk = lineLeads(planPath, backPath, lr, sides, l.runRows?.runsOn, !!l.runRows?.mirror), leadKey = lk?.key ?? NO_TRACKS;
    // T-5119: extend non-loop rail line strokes across the full terminal platform at through/anchor termini
    const canExt = !l.bus && planPath.length >= 1 && planStops.length >= 2 && planStops[0] !== planStops[planStops.length - 1];
    const te0 = canExt && !l.runRows?.runsOn[1] ? termEndFor(planStops[0], planPath[0], winFrom(windows, 0), winTo(windows, 0), true) : null;
    const lastK = planPath.length - 1;
    const te1 = canExt && !l.runRows?.runsOn[0] ? termEndFor(planStops[planStops.length - 1], planPath[lastK], winFrom(windows, lastK), winTo(windows, lastK), false) : null;
    const termKey: readonly number[] = te0 || te1 ? [te0?.extLo ?? 0, te0?.extHi ?? 0, te0?.stubEdge ?? -1, te0?.stubLo ?? 0, te0?.stubHi ?? 0, te1?.extLo ?? 0, te1?.extHi ?? 0, te1?.stubEdge ?? -1, te1?.stubLo ?? 0, te1?.stubHi ?? 0] : NO_TRACKS;
    const stubsKept = (!te0 || te0.stubEdge < 0 || keptEdge(te0.stubEdge)) && (!te1 || te1.stubEdge < 0 || keptEdge(te1.stubEdge));
    // (T-4153: a line whose row is the one its piece was made for, over the same pieces of track, is as it was)
    const sameRow = cache.lineRows.get(l.id) === l;
    const bandMoved = (oldB: Float32Array | null, oldOwn: Float32Array | undefined, curB: Float32Array | null, curOwn: Float32Array | undefined) => oldB === null ? curB !== null : curB === null || (oldB !== curB && oldOwn !== curOwn && !sameBand(oldB, curB));
    if (!c || c.colour !== drawId || !sameArray(c.sides, sides) || !sameArray(c.leads, leadKey) || !sameArray(c.termExt, termKey) || !stubsKept || (!sameRow && (c.running !== l.running || c.fast !== l.fast || c.tram !== l.tram || c.pathStart !== runStart || c.stopStart !== stopStart || !sameArray(c.path, planPath) || !sameArray(c.stops, planStops) || !sameArray(c.rowsKey, rowsKey))) || (!loopSame && !(diff && sameRow && !touched.has(l.id)) && (!planPath.every((p) => keptEdge(p >> 1)) || !backPath.every((p) => keptEdge(p >> 1)))) || bandMoved(c.band, c.bandOwn, band, bands.own.get(l.id)) || bandMoved(c.backBand, c.backBandOwn, backBand, bands.backOwn.get(l.id))) {
      netWork.lines++;
      const lines = new StrokeBuilder(true, MIN_SEG_M, false, true);
      // (room for about as many segments as the line's last strokes, rather than doubling up to them)
      if (c) lines.reserve(c.strokes.count + 64);
      let d = 0;
      // the first stroke segment of each path entry (in this line's strokes), and the stop-to-stop
      // stretch it is on (T-084), numbered as the part its trains run
      const firstStroke = planPath.map(() => -1);
      // T-4153: an entry as the line's last strokes drew it (the same piece of track, knots of its band and flags) is copied
      // from them, its stretch and distances along worked out again (`LineEntry.bits`)
      const old = c, bits = new Uint8Array(planPath.length);
      const was = old?.bits ? alikeEntries(old.path, planPath) : null, oldEnd = was ? strokeEnds(old!) : null;
      let stretch = 0, next = 1;
      const isCrossoverEdge = (e: number) => {
        const ec = edgesSeen.get(e);
        return !!ec && isFullS(ec.offs);
      };
      const lineFlags = (e: number, served: boolean) =>
        (l.running && served ? 0 : F_FADED | (builtEdge.get(e) ? 0 : F_BLUEPRINT | (offEdge.has(e) ? F_OFF : 0)))
        | (l.fast && hsrEdge.has(e) ? F_HSR : 0)
        | (l.tram && tramEdge.has(e) ? F_TRAM : 0)
        | (splitEdge.has(e) ? F_SPLIT : 0)
        | ((edgeEnds.get(e)?.tracks ?? 0) >= 2 || isCrossoverEdge(e) ? F_MEMBER : 0);
      const trackShiftOf = (e: number, dr: LanePoints, own: boolean, t: number | undefined, lo: readonly number[] | null | undefined) => {
        const ec = edgesSeen.get(e);
        return ec && dr.lpts !== ec.pts ? trackShift(ec, drawnLen(e, ec.pts), own, t, lo) : undefined;
      };
      /** one stroke of the line along `dr` on piece `e` (window w0..w1), through `linePoints`: `prof`'s entry `entry` where
       * it shares track; `own`, `t`, `lead` which of the piece's tracks `dr` is (`trackShiftOf`); the next distance */
      const addAlong = (e: number, dr: LanePoints, own: boolean, t: number | undefined, lead: readonly number[] | null | undefined, rev: boolean, prof: BandProfile | null, entry: number, w0: number, w1: number, flags: number, at: number, stretchOf: number): number => {
        const bp = dr.lpts.length >= 6 ? linePoints(dr, rev, prof, entry, trackShiftOf(e, dr, own, t, lead)) : null;
        if (!bp) {
          const wp = windowPoints(dr.lpts, dr.lane, w0, w1);
          return lines.add(wp.pts, drawId, e, flags, rev, at, stretchOf, wp.lane);
        }
        // T-3158: a line alone on single track keeps a line's width; a ribbon beside it (a flyover's leg by
        // its main) only moves it sideways, as its return leg, which has no band, is drawn; T-4034: and alone
        // on a piece drawn track by track. T-5235: crossovers sit inside the bundle's ribbon, so keep ribbon width.
        if (((edgeEnds.get(e)?.tracks === 1 && !isCrossoverEdge(e)) || own) && (bands.order.get(e)?.length ?? 0) < 2) for (let q = 1; q < bp.band.length; q += 3) bp.band[q] = 0;
        const wp = windowPoints(bp.pts, bp.lane, w0, w1, bp.band, bp.ease);
        return lines.add(wp.pts, drawId, e, flags, rev, at, stretchOf, wp.lane, wp.band, wp.ease);
      };
      /** plan entry `k`'s stroke along `dr`, its piece's points or (T-4034, `own`) track `t` of a piece drawn track by
       * track; `at` its distance along; the next distance */
      const addEntry = (k: number, dr: LanePoints, own: boolean, t: number | undefined, at: number, stretchOf: number, win?: readonly [number, number], lo?: readonly number[] | null): number => {
        const p = planPath[k], e = p >> 1;
        let w0 = win ? win[0] : winFrom(windows, k), w1 = win ? win[1] : winTo(windows, k);
        if (!win) {
          if (k === 0 && te0) (w0 -= te0.extLo), (w1 += te0.extHi);
          if (k === lastK && te1) (w0 -= te1.extLo), (w1 += te1.extHi);
        }
        const served = k >= runStart && k < runEnd;
        return addAlong(e, dr, own, t, lo, (p & 1) === 1, band && served ? band : null, k - runStart, w0, w1, lineFlags(e, served), at, stretchOf);
      };
      // T-5349: track-exact coverage emitted so far per `(piece, track)` so return-run emission never drops
      // uncovered windows or partner tracks when `sideLane` drew only one rail of a double-track piece.
      const emitted = new Map<string, number[]>();
      const recordSpan = (e: number, t: number, lo0: number, hi0: number) => {
        const k = `${e}/${t}`, v = emitted.get(k);
        if (v) v.push(lo0, hi0);
        else emitted.set(k, [lo0, hi0]);
      };
      const recordEmitted = (e: number, isOwn: boolean, t: number | undefined, lo0: number, hi0: number) => {
        if (!isOwn && !edgesSeen.get(e)?.more?.length && (edgeEnds.get(e)?.tracks ?? 0) === 2) {
          recordSpan(e, 0, lo0, hi0);
          recordSpan(e, 1, lo0, hi0);
        } else {
          recordSpan(e, t ?? 0, lo0, hi0);
        }
      };
      const laneFor = (e: number, piece: LanePoints | undefined, side: number, t: number | undefined, lo: readonly number[] | null | undefined) => {
        const own0 = piece ? (side >= 0 ? sideLane(edgesSeen.get(e)!, side) : trackLane(piece, t)) : null;
        const ec = lo ? edgesSeen.get(e) : undefined;
        const own = own0 && ec ? leadLane(ec, lo!, t!) : own0;
        return { own0, own, dr: own ?? (piece && ec ? leadLane(ec, lo!, -1) : piece) };
      };
      // T-4644: stops the line passes through at a station placed mid-piece (an anchor), per entry, as fractions of the way
      // along the entry's window in its travel direction; the entry is drawn as one stroke per stretch
      const cutsAt: (number[] | null)[] = planPath.map(() => null);
      const lastStretch = Math.max(0, l.stops.length - 2);
      const cutStrokes: (number[] | null)[] = planPath.map(() => null);
      const addCut = (k: number, dr: LanePoints, own: boolean, t: number | undefined, at: number, stretches: readonly number[], cuts: readonly number[], strokes?: number[], lo?: readonly number[] | null, partTracks?: readonly number[] | null): number => {
        const p = planPath[k], e = p >> 1, piece = drawn.get(e), side = sides.length ? sides[k] : -1;
        const a = winFrom(windows, k), b = winTo(windows, k), rev = (p & 1) === 1, span = b - a;
        const f = [0, ...cuts, 1];
        for (let i = 0; i + 1 < f.length; i++) {
          let lo0 = rev ? b - f[i + 1] * span : a + f[i] * span, hi = rev ? b - f[i] * span : a + f[i + 1] * span;
          if (i === 0 && k === 0 && te0) (lo0 -= te0.extLo), (hi += te0.extHi);
          if (i === f.length - 2 && k === lastK && te1) (lo0 -= te1.extLo), (hi += te1.extHi);
          let pDr = dr, pOwn = own, pT = t;
          if (partTracks && partTracks[i] !== t) {
            pT = partTracks[i];
            const res = laneFor(e, piece, side >= 0 ? pT : -1, pT, lo);
            if (res.dr) (pDr = res.dr), (pOwn = !!res.own);
          }
          at = (strokes?.push(lines.count), addEntry(k, pDr, pOwn, pT, at, stretches[i], [lo0, hi], lo));
          recordEmitted(e, pOwn, pT, lo0, hi);
        }
        return at;
      };
      // per entry, the stretch of each stroke it makes (-1 off the part its trains run)
      const stretchAt: number[][] = planPath.map(() => [-1]);
      planPath.forEach((p, k) => {
        const e = p >> 1, ends = edgeEnds.get(e), piece = drawn.get(e);
        // T-4034: on its own track of a piece drawn track by track; T-4677: or of a double its runs take one way only
        const en = lr?.entries[k], side = sides.length ? sides[k] : -1, t = side >= 0 ? side : en?.track;
        // T-4750: where its trains take a single-lead crossover, its track or tracks drawn over it
        const lo = lk?.fwd[k];
        const { own, dr } = laneFor(e, piece, side, t, lo);
        // a path entry runs a -> b, or b -> a when its low bit is set
        const to = ends ? ((p & 1) === 1 ? ends.a : ends.b) : -1;
        const served = k >= runStart && k < runEnd;
        if (k === runStart) { stretch = stopStart; next = stopStart + 1; }
        // T-4644: where a stop inside the entry's window cuts it, as the rows part it (stretch per part, from the run's first stop)
        const cuts = served && en ? en.cuts : null;
        const parts = en && served ? en.stretch.map((x) => Math.max(0, Math.min(x, lastStretch))) : null;
        if (dr) {
          // (-1 off the part its trains run: no riders' stretch there)
          const flags = lineFlags(e, served);
          // (a line with no rows counts the stops it reaches at the ends of its entries)
          const stretchOf = parts ? parts[0] : served ? Math.max(0, Math.min(stretch - stopStart, lastStretch)) : -1;
          stretchAt[k] = parts ?? [stretchOf];
          cutsAt[k] = cuts;
          if (dr.lpts.length >= 6) {
            firstStroke[k] = lines.count;
            const banded = !!band && served;
            // T-3158: a line alone on single track keeps a line's width (`addEntry`); T-4034: and alone on a piece drawn track by track
            const zero = banded && ((ends?.tracks === 1 && !isCrossoverEdge(e)) || !!own) && (bands.order.get(e)?.length ?? 0) < 2;
            const how = (banded ? BITS_BANDED : 0) | (zero ? BITS_ZEROED : 0), ko = was ? was[k] : -1;
            const a0 = ko >= 0 ? old!.firstStroke[ko] : -1;
            const mirrorPartner = served && !!l.runRows?.mirror && !!edgesSeen.get(e)?.more?.length && en && en.pair >= 0 ? (en.pair === en.track ? en.track + 1 : en.pair) : -1;
            const termTouch = (k === 0 || k === lastK) && (termKey.length > 0 || (old?.termExt.length ?? 0) > 0);
            if (!termTouch && a0 >= 0 && (old!.bits![ko] & ~BITS_POPPED) === how && keptEdge(e) && sameEntryRows(old!.rows, ko, lr, k) && (old!.sides[ko] ?? -1) === side && (old!.leads[ko] ?? 0) === (leadKey[k] ?? 0) && !cuts && !old!.cuts[ko] && (old!.strokes.flags[a0] & ~F_EASE) === flags && (!banded || netTrust || sameKnots(old!.band!, ko - old!.pathStart, band!, k - runStart))) {
              d = lines.copy(old!.strokes, a0, oldEnd![ko], d, (old!.bits![ko] & BITS_POPPED) !== 0, stretchOf);
              bits[k] = old!.bits![ko];
              netWork.entries++;
              netWork.entriesAll++;
              if (served) {
                recordEmitted(e, !!own, t, winFrom(windows, k), winTo(windows, k));
                if (mirrorPartner >= 0) recordEmitted(e, true, mirrorPartner, winFrom(windows, k), winTo(windows, k));
              }
            } else {
              d = cuts ? addCut(k, dr, !!own, t, d, parts!, cuts, (cutStrokes[k] = []), lo, en?.tracks) : addEntry(k, dr, !!own, t, d, stretchOf, undefined, lo);
              bits[k] = how | (lines.popped ? BITS_POPPED : 0);
              if (!cuts && served) recordEmitted(e, !!own, t, winFrom(windows, k), winTo(windows, k));
              // Mirrored run 1 on a track-by-track 2-track piece (e.g. `isWideDouble` taper) traverses the partner track.
              if (mirrorPartner >= 0) {
                const pRes = laneFor(e, piece, -1, mirrorPartner, lo);
                if (pRes.dr && pRes.dr.lpts.length >= 6) {
                  if (cuts) addCut(k, pRes.dr, true, mirrorPartner, d, parts!, cuts, undefined, lo);
                  else {
                    addEntry(k, pRes.dr, true, mirrorPartner, d, stretchOf, undefined, lo);
                    recordEmitted(e, true, mirrorPartner, winFrom(windows, k), winTo(windows, k));
                  }
                }
              }
            }
          } else {
            d = lines.add(dr.lpts, drawId, e, flags, (p & 1) === 1, d, stretchOf, dr.lane);
            if (served) recordEmitted(e, !!own, t, winFrom(windows, k), winTo(windows, k));
          }
        }
        if (!en && to === planStops[next]) {
          stretch++;
          next++;
        }
      });
      const forwardCount = lines.count;
      // T-3117 / T-4814: track only the return run takes (a flyover's other leg, a one-way loop, or another track of a
      // by-track piece), its stretch counted from the far end, banded on its own legs with `backBand`
      const addBackEntry = (j: number, dr: LanePoints, own: boolean, t: number | undefined, at: number, stretchOf: number, lo: number, hi: number, leadOff?: readonly number[] | null): number => {
        const p = backPath[j], e = p >> 1;
        return addAlong(e, dr, own, t, leadOff, (p & 1) === 1, backBand, j, lo, hi, lineFlags(e, true), at, stretchOf);
      };
      const backStroke = backPath.map(() => -1), backCut: (EntryCuts | null)[] = backPath.map(() => null);
      if (backPath.length) {
        // Pieces where any entry used `sideLane` must distinguish tracks in `keyOf` just like `drawn_by_track` pieces.
        const sidePieces = new Set<number>();
        if (sides.length) {
          planPath.forEach((p, k) => { if (sides[k] >= 0) sidePieces.add(p >> 1); });
          backPath.forEach((p, j) => { if (sides[planPath.length + j] >= 0) sidePieces.add(p >> 1); });
        }
        /** what the line's stroke on a piece is told apart by: the piece, or its track where drawn track by track or via `sideLane` */
        const keyOf = (e: number, t: number | undefined): number | string => {
          const dr = drawn.get(e);
          return t !== undefined && (sidePieces.has(e) || (dr && trackLane(dr, t))) ? `${e}/${t}` : e;
        };
        const own = new Map<number | string, number>();
        l.path.forEach((p, k) => { const key = keyOf(p >> 1, lr?.entries[k + runStart]?.track); if (!own.has(key)) own.set(key, k + runStart); });
        const last = Math.max(0, l.stops.length - 2);
        const fwdEntry = new Map<number, number>();
        l.path.forEach((p, k) => { if (!fwdEntry.has(p >> 1)) fwdEntry.set(p >> 1, k + runStart); });
        // (a return run with no rows counts the stops it reaches at the ends of its entries)
        let bd = 0, back = 0, nextBack = l.stops.length - 2;
        // T-4813: per piece (by its stroke's key), the parts of its window the strokes drawn so far cover: run 0's entries, then
        // the parts only run 1 takes; the return run's samples take the stroke under where they run
        const cover = rr ? new Map<number | string, Cover[]>() : null;
        if (cover) l.path.forEach((p, k) => {
          const kk = k + runStart, en = lr!.entries[kk];
          if (firstStroke[kk] < 0) return;
          const key = keyOf(p >> 1, en.track), v = cover.get(key) ?? [];
          v.push(...entryCover(en.lo, en.hi, (p & 1) === 1, cutsAt[kk], cutStrokes[kk], firstStroke[kk]));
          cover.set(key, v);
        });
        for (const [j, p] of backPath.entries()) {
          const side = sides.length ? sides[planPath.length + j] : -1;
          const enB = lr?.back[j], bcuts = enB?.cuts ?? null, bt = enB?.track;
          const e = p >> 1, piece = drawn.get(e), ends = edgeEnds.get(e), key = keyOf(e, bt);
          const lo = lk?.back[j];
          const { own0, dr } = laneFor(e, piece, side, side >= 0 ? side : bt, lo);
          const fk = fwdEntry.get(e);
          const to = ends ? ((p & 1) === 1 ? ends.a : ends.b) : -1;
          // T-4669: the stops the return run passes inside the piece, as its rows part it (counted from its first stop, which is
          // the line's last)
          const stretchB = (i: number) => Math.max(0, Math.min(last, last - (enB ? enB.stretch[i] : back + i)));
          const ok = own.get(key);
          const trackKey = `${e}/${bt ?? 0}`;
          const a = enB?.lo ?? 0, b = enB?.hi ?? 1;
          if (ok !== undefined && !enB?.tracks) {
            backStroke[j] = firstStroke[ok];
            // (a return run on its path's own stroke takes its cuts)
            if (cutsAt[ok] && cutStrokes[ok] && winFrom(windows, ok) === 0 && winTo(windows, ok) === 1) backCut[j] = { at: cutsAt[ok]!, stroke: cutStrokes[ok]!, flip: (p & 1) !== (planPath[ok] & 1) };
            // T-4812 / T-4814 / T-5349: emit every part of this return entry's window not yet covered on `(e, bt)`
            const gaps = rr && dr && dr.lpts.length >= 6 ? uncoveredSpans(emitted.get(trackKey), a, b) : [];
            for (const [glo, ghi] of gaps) {
              const v = cover!.get(key) ?? [];
              v.push({ lo: glo, hi: ghi, stroke: lines.count });
              cover!.set(key, v);
              bd = addEntry(ok, dr!, !!own0, bt, bd, stretchB(0), [glo, ghi], lo);
              recordEmitted(e, !!own0, bt, glo, ghi);
            }
            // T-4813: the strokes under run 1's window of the piece, not run 0's stroke by piece alone
            const cv = enB && cover ? cover.get(key) : undefined;
            if (cv && firstStroke[ok] >= 0) {
              const s = strokesAlong(cv, enB!.lo, enB!.hi, (p & 1) === 1, firstStroke[ok]);
              backStroke[j] = s.stroke[0];
              backCut[j] = s.at.length ? { at: s.at, stroke: s.stroke, flip: false } : null;
            }
          } else if (band && dr && own0 && fk !== undefined && !enB?.tracks && a <= 1e-3 && b >= 1 - 1e-3 && winFrom(windows, fk) === 0 && winTo(windows, fk) === 1 && dr.lpts.length >= 6) {
            // T-3967 / T-4951: on another track of a piece drawn track by track that its path runs too, drawn as the path's entry
            // there (its band, its direction), so it folds into its path's ribbon zoomed out as its trains do
            backStroke[j] = lines.count;
            if (cutsAt[fk]) {
              const strokes: number[] = [];
              bd = addCut(fk, dr, true, bt, bd, stretchAt[fk], cutsAt[fk]!, strokes, lo);
              backCut[j] = { at: cutsAt[fk]!, stroke: strokes, flip: (p & 1) !== (planPath[fk] & 1) };
            } else {
              bd = addEntry(fk, dr, true, bt, bd, stretchB(0), undefined, lo);
              recordEmitted(e, true, bt, 0, 1);
            }
          } else if (dr) {
            if (dr.lpts.length >= 6) backStroke[j] = lines.count;
            // (the window of the piece its row has, parted at the stops inside it)
            const rev = (p & 1) === 1, span = b - a;
            // T-5119: extend return-run terminal entries at anchor termini to fill the full platform
            const bte0 = canExt && j === 0 && runEnd === planPath.length && !l.runRows?.runsOn[0] ? termEndFor(planStops[planStops.length - 1], p, a, b, true) : null;
            const bte1 = canExt && j === backPath.length - 1 && runStart === 0 && !l.runRows?.runsOn[1] ? termEndFor(planStops[0], p, a, b, false) : null;
            if (bcuts && dr.lpts.length >= 6) {
              const f = [0, ...bcuts, 1], strokes: number[] = [];
              for (let i = 0; i + 1 < f.length; i++) {
                strokes.push(lines.count);
                let lo0 = rev ? b - f[i + 1] * span : a + f[i] * span, hi = rev ? b - f[i] * span : a + f[i + 1] * span;
                if (i === 0 && bte0) (lo0 -= bte0.extLo), (hi += bte0.extHi);
                if (i === f.length - 2 && bte1) (lo0 -= bte1.extLo), (hi += bte1.extHi);
                let pDr = dr, pOwn = !!own0, pT = bt;
                if (enB?.tracks && enB.tracks[i] !== bt) {
                  pT = enB.tracks[i];
                  const res = laneFor(e, piece, side >= 0 ? pT : -1, pT, lo);
                  if (res.dr) (pDr = res.dr), (pOwn = !!res.own0);
                }
                bd = addBackEntry(j, pDr, pOwn, pT, bd, stretchB(i), lo0, hi, lo);
                recordEmitted(e, pOwn, pT, lo0, hi);
              }
              backCut[j] = { at: bcuts, stroke: strokes, flip: false };
            } else {
              const lo0 = a - (bte0?.extLo ?? 0) - (bte1?.extLo ?? 0), hi = b + (bte0?.extHi ?? 0) + (bte1?.extHi ?? 0);
              bd = addBackEntry(j, dr, !!own0, bt, bd, stretchB(0), lo0, hi, lo);
              recordEmitted(e, !!own0, bt, lo0, hi);
            }
          }
          if (!enB && nextBack >= 0 && to === l.stops[nextBack]) {
            back++;
            nextBack--;
          }
        }
      }
      // T-5349: structural guarantee — every traversed `(piece, track, w0..w1)` in `runRows.own`, `runRows.back`,
      // and mirrored partner tracks (when `runRows.mirror` is true on `apart` pieces) is covered by an emitted stroke.
      if (l.runRows) {
        const blocks: [readonly number[], boolean][] = [[l.runRows.own, false], [l.runRows.back, false]];
        if (l.runRows.mirror) blocks.push([l.runRows.own, true]);
        for (const [rows, asMirror] of blocks) {
          for (let i = 0; i + ROW <= rows.length; i += ROW) {
            const e = rows[i], rawTr = rows[i + 1], pair = rows[i + 6];
            if (asMirror && pair < 0) continue;
            const tr = asMirror ? (pair === rawTr ? rawTr + 1 : pair) : rawTr;
            const w0 = rows[i + 2], w1 = rows[i + 3];
            const gaps = uncoveredSpans(emitted.get(`${e}/${tr}`), w0, w1);
            if (!gaps.length) continue;
            const piece = drawn.get(e), ec = edgesSeen.get(e);
            if (!piece || !ec) continue;
            const dir = asMirror ? rows[i + 4] ^ 1 : rows[i + 4];
            const prevE = i >= ROW ? rows[i - ROW] : -1, nextE = i + ROW < rows.length ? rows[i + ROW] : -1;
            const [na, nb] = dir === 0 ? [prevE, nextE] : [nextE, prevE];
            const lo = leadOffs(e, tr, na, nb, null);
            const { own, dr } = laneFor(e, piece, !ec.more?.length && ec.offs.length === 6 && ec.lane !== 0 ? tr : -1, tr, lo);
            if (!dr || dr.lpts.length < 6) continue;
            const flags = lineFlags(e, true), rev = dir === 1;
            const stOf = Math.max(0, Math.min(lastStretch, rows[i + 5]));
            for (const [glo, ghi] of gaps) {
              d = addAlong(e, dr, !!own, tr, lo, rev, null, 0, glo, ghi, flags, d, stOf);
              recordEmitted(e, !!own || !!ec.more?.length, tr, glo, ghi);
            }
          }
        }
      }
      // T-5119: at a through node terminus, draw the continuing half-platform stub onto the edge past the node
      const addTermStub = (te: TermExt | null, k: number, isStart: boolean) => {
        if (!te || te.stubEdge < 0) return;
        const served = k >= runStart && k < runEnd;
        const e2 = te.stubEdge;
        const flags = lineFlags(e2, served);
        const stOf = isStart ? stretchAt[k][0] : stretchAt[k][stretchAt[k].length - 1];
        const piece1 = drawn.get(te.fromEdge), side = sides.length ? sides[k] : -1, t = side >= 0 ? side : lr?.entries[k]?.track;
        const isOwn = side >= 0 || !!(piece1 && trackLane(piece1, t));
        const seenLanes = new Set<LanePoints>();
        const drawLanes = (lanes: LanePoints[]) => {
          for (const dr2 of lanes) {
            if (seenLanes.has(dr2)) continue;
            seenLanes.add(dr2);
            const wp = windowPoints(dr2.lpts, dr2.lane, te.stubLo, te.stubHi);
            lines.add(wp.pts, drawId, e2, flags, te.stubRev, 0, stOf, wp.lane);
          }
        };
        drawLanes(stubLanes(te.fromEdge, e2, te.stubNode, t, isOwn));
        // if a return run uses another track at this terminus, extend that track too
        if (backPath.length && lr?.back.length) {
          const bj = isStart ? backPath.length - 1 : 0;
          if ((backPath[bj] >> 1) === te.fromEdge) {
            const bt = lr.back[bj]?.track;
            if (bt !== undefined && bt !== t) drawLanes(stubLanes(te.fromEdge, e2, te.stubNode, bt, true));
          }
        }
      };
      addTermStub(te0, 0, true);
      addTermStub(te1, lastK, false);
      c = { path: planPath.slice(), sides, leads: leadKey, windows: windows.slice(), rows: lr, stops: planStops.slice(), pathStart: runStart, stopStart, running: l.running, fast: l.fast, tram: l.tram, band, backBand, strokes: lines.keepLine(), colour: drawId, firstStroke, cuts: cutsAt, cutStroke: cutStrokes, backCut, forwardCount, backStroke, rowsKey, bits, bandOwn: bands.own.get(l.id), backBandOwn: bands.backOwn.get(l.id), termExt: termKey };
    }
    linesSeen.set(l.id, c);
    lineRows.set(l.id, l);
    lineParts.push(c);
    const base = lineCount;
    lineCount += c.strokes.count;
    // each train sample's stroke segment (run 0 resampled every `step` m) and lane, per line (T-1029);
    // and a return run's own samples, where it takes its own way back (T-3250, `backSlot`)
    let fwdAt: Map<number, number> | null = null;
    const fwdOf = (e: number) => {
      if (!fwdAt) {
        fwdAt = new Map();
        l.path.forEach((p, k) => { if (!fwdAt!.has(p >> 1)) fwdAt!.set(p >> 1, k); });
      }
      return fwdAt.get(e);
    };
    // T-4814: the band of run 0's entry on a piece, for a return run's samples (now including parts drawn by `rowsLeft`); -1 for
    // return-only pieces, which take `c.backBand` in `makeSamples`
    const bandEntry = (e: number): number => fwdOf(e) ?? -1;
    const alikeSamples = (sm: LineSamples, path: readonly number[]) => {
      const o = sm.c, n = Math.min(path.length, sm.path.length), band = c!.band;
      if (!o.bits || !band !== !o.band || sm.bus !== !!l.bus) return 0;
      let j = 0;
      while (j < n && path[j] === sm.path[j] && sameEdge(path[j] >> 1) && c!.firstStroke[j + runStart] === o.firstStroke[j + o.pathStart] && !c!.cuts[j + runStart] && !o.cuts[j + o.pathStart] && sameWin(c!.windows, j + runStart, o.windows, j + o.pathStart) && (!band || sameKnots(o.band!, j, band, j))) j++;
      return j;
    };
    // (T-4153: a line on no edge that changed, by the last build's rows, which are its own)
    const untouched = !!diff && sameRow && !touched.has(l.id);
    // (T-4285: a run's kept samples and passing places by its row key, line id times 2 plus 1 for a return run's own way
    // back, trainSlots.ts `rowKey`; its line table slot moves when a line is made or the top one goes)
    /** `trk` (T-4034): the tracks the run takes where its samples are on pieces drawn track by track */
    const runSamples = (slot: number, key: number, path: readonly number[], strokeOf: readonly number[], back: boolean, trk: TrackRun | null, wins: readonly number[]) => {
      const first = r.lineTable[slot * 4], count = r.lineTable[slot * 4 + 1], step = r.lineTable[slot * 4 + 3];
      let sm = cache.samples.get(key);
      // (T-4153: the same path over the same edges has the same lengths)
      const kept = !!sm && sm.c === c && sm.count === count && sm.step === step && sm.path === path && (edgesSame || untouched || path.every((p) => sameEdge(p >> 1)));
      const lens = kept ? sm!.lens : path.map((p, j) => (edgeLen.get(p >> 1) ?? 0) * (winTo(wins, j) - winFrom(wins, j)));
      if (sm && !kept && sm.c === c && sm.count === count && sm.step === step && sameArray(sm.lens, lens)) sm = { ...sm, path };
      else if (!kept) {
        netWork.samples++;
        // T-4153: the samples on the entries before the first unlike those the last ones were made from are those
        // (T-4034: a run on its own tracks has its samples made whole: `alikeSamples` does not compare tracks)
        const upTo = sm && !back && !trk && sm.step === step ? alikeSamples(sm, path) : 0, was = sm;
        // a return run's own samples take the path's band on an edge both use, turned round where it runs the other way,
        // and `backBand` on legs only the return run uses
        sm = makeSamples(c!, path, lens, count, step, strokeOf, !!l.bus, drawn, back ? (j) => bandEntry(path[j] >> 1) : null, back ? (j, f) => (l.path[f] & 1) !== (path[j] & 1) : null, was, upTo, trk, wins, back ? (j) => c!.backCut[j] : (j) => (c!.cuts[j + runStart] && c!.cutStroke[j + runStart] ? { at: c!.cuts[j + runStart]!, stroke: c!.cutStroke[j + runStart]!, flip: false } : null));
        // T-4280: named for the renderer where the values it draws with differ (most made again are the same)
        const differ = was ? sampleValuesDiffer(was, sm) : 3;
        if (differ & 1) stretchesNew.add(l.id);
        if (differ & 2) lanesNew.add(l.id);
      }
      samplesSeen.set(key, sm!);
      // (T-4153 stage 10: a slot's range in each table written only when what it was written from at the last build differs,
      // and then only where the values do; stage 12: its strokes are its line's own, so a line before it in drawing order
      // whose stroke count changed moves only its base)
      const stretchOf = c!.strokes.stretch!, w = laid ? tk!.slots.get(slot) : undefined, at = !!w && !w.stale && w.first === first && w.count === count;
      sampleStrokeBase[slot] = fault === "tables" && at && w!.sm === sm ? tk!.base[slot] : base;
      // (before a kept table is written in place, the slot's kept record is marked stale)
      let marked = !laid || fault === "tables-drop";
      const touch = () => {
        if (marked) return;
        marked = true;
        if (w) w.stale = true;
        else tk!.slots.set(slot, { first, count, base, sm: sm!, stretchOf, stale: true });
      };
      if (!(at && w!.sm === sm)) {
        touch();
        putEntries(sampleStroke, first, sm!, (f) => f, laid);
        putRange(sampleLane, first, count, sm!.lane, 1, laid);
        putRange(sampleBand, first * 2, count * 2, sm!.band.length ? sm!.band : null, 0, laid);
      }
      if (sm!.track) (sampleTrack ??= new Float32Array(nSamples * 4)).set(sm!.track, first * 4);
      if (!(at && w!.sm === sm && w!.stretchOf === stretchOf)) {
        touch();
        putEntries(sampleStretch, first, sm!, (f) => stretchOf[f], laid);
      }
      slotsSeen.set(slot, { first, count, base, sm: sm!, stretchOf });
    };
    const rowTracks = (path: readonly number[], entries: readonly EntryRow[], at: number): number[] | null => {
      if (!entries.length) return null;
      let any = false;
      for (let k = 0; k < path.length; k++) if (edgesSeen.get(path[k] >> 1)?.more?.length) { any = true; break; }
      return any ? path.map((_, k) => entries[k + at]?.track ?? 0) : null;
    };
    const t0s = lr ? rowTracks(l.path, lr.entries, runStart) : null;
    const trkOf = (t0s: readonly number[] | null): TrackRun | null => (t0s ? { t0s, t1s: null, piece: (e) => edgesSeen.get(e), len: drawnLen } : null);
    const ts0 = performance.now();
    const runWins = windows.length ? windows.slice(runStart * 2, runEnd * 2) : NO_WINDOWS;
    runSamples(l.id, l.id * 2, l.path, l.planPath ? c.firstStroke.slice(runStart, runEnd) : c.firstStroke, false, trkOf(t0s), runWins);
    if (!l.bus && l.path.length) rowTails(lineTail, l.id, l.path, runWins, tailLook);
    const slot = backSlotOf(r.lineTable, r.meta, l.id);
    if (slot >= 0 && backPath.length) {
      const backWins = rr && lr!.back.some((e) => e.lo > 0 || e.hi < 1) ? lr!.back.flatMap((e) => [e.lo, e.hi]) : NO_WINDOWS;
      runSamples(slot, l.id * 2 + 1, backPath, c.backStroke ?? [], true, trkOf(lr ? rowTracks(backPath, lr.back, 0) : null), backWins);
      if (!l.bus) rowTails(lineTail, slot, backPath, backWins, tailLook);
    }
    netLaps["lines.samples"] = (netLaps["lines.samples"] ?? 0) + performance.now() - ts0;
  }
  // (T-4153 stage 10: a slot written at the last build and not now holds the fill values, as a whole build's tables do)
  if (laid) for (const [slot, w] of tk!.slots) if (!slotsSeen.has(slot)) {
    if (fault !== "tables-drop") w.stale = true;
    putRange(sampleStroke, w.first, w.count, null, -1, true);
    putRange(sampleStretch, w.first, w.count, null, -1, true);
    putRange(sampleLane, w.first, w.count, null, 1, true);
    putRange(sampleBand, w.first * 2, w.count * 2, null, 0, true);
  }
  return {
    allLines, maxLine, shareParentOf, shareParent, shareIndex, shareSlots, lineColours, lineCars, lineTail,
    lineParts, lineCount, linesSeen, samplesSeen, stretchesNew, lanesNew, lineIds, touched, lineRows,
    countsWas, counted, laid, sampleStroke, sampleLane, sampleBand, sampleStretch, sampleStrokeBase,
    slotsSeen, sampleTrack, lrByLine, changed, corridor: bands.corridor,
  };
}

export interface SpeedsCacheView {
  speeds: Map<number, LineSpeeds>;
  trains: Map<number, Float32Array>;
  edgeLines: Map<number, Set<number>>;
  edgeRows: Map<number, ClockState["lines"][number]>;
  last: { track: EdgeEntry[]; trackCount: number } | null;
}

export interface SpeedsBuildResult {
  speedsSeen: Map<number, LineSpeeds>;
  trainNew: Map<number, Float32Array | null>;
  trainPut: Map<number, EdgeEntry>;
  trackParts: EdgeEntry[];
  trackCount: number;
}

/** Build or incrementally patch per-segment train speeds and fold them onto track pieces (`networkSteps` speeds stage). */
export function buildSpeeds(
  s: ClockState,
  cache: SpeedsCacheView,
  side: EdgeSide,
  diff: EdgeDiff | null,
  eb: EdgesBuildResult,
  lb: LinesBuildResult,
): SpeedsBuildResult {
  const r = s.render;
  const { edgeEnds } = side;
  const { loopSame, trackOrder, edgesSeen, keptEdge, sameEdge } = eb;
  const { allLines, linesSeen, touched } = lb;
  const edgeLen = { get: (id: number) => edgeEnds.get(id)?.lengthM };
  const builtEdge = { get: (id: number) => edgeEnds.get(id)?.built };

  // the fastest train over each built segment (T-1271), from each line's speeds, kept per line; T-4153: a line is looked
  // at again only when its row, its timing or a piece of its path changed, and a piece's fastest train is folded
  // again only from the lines on a piece whose lines' speeds changed
  const speedsSeen = new Map<number, LineSpeeds>();
  /** T-4037: the metres of entry `k` of line `l`'s run path its trains run: its piece, or the window of it `windows` gives */
  const winOf = (id: number) => linesSeen.get(id)?.windows ?? NO_WINDOWS;
  const runLen = (l: ClockState["lines"][number], k: number) => {
    const w = winOf(l.id), at = k + (l.pathStart ?? 0);
    return (edgeLen.get(l.path[k] >> 1) ?? 0) * (winTo(w, at) - winFrom(w, at));
  };
  /** pieces whose fastest train may differ from the kept one */
  const trainDirty = new Set<number>();
  const pathDirty = (path: readonly number[]) => { for (const p of path) trainDirty.add(p >> 1); };
  // (T-4153: a line's phase tables compared where they lie, copied out only for a line worked out again)
  const phaseBits = new Uint32Array(r.phases.buffer, r.phases.byteOffset, r.phases.length);
  // (T-3966: a line's own table the same array as then is the same numbers, whichever other line's moved)
  const tableOf = (id: number) => (r.tables ? r.tables.get(id) ?? null : undefined);
  for (const l of allLines) {
    let sp = cache.speeds.get(l.id);
    if (sp && sp.row === l && (sp.phases === r.phases || (sp.table !== undefined && sp.table === tableOf(l.id))) && sameMetaOf(sp.meta, l.id, r) && (loopSame || (!!diff && !touched.has(l.id)) || sp.path.every((p) => sameEdge(p >> 1)) || sp.path.every((p, k) => { const e = p >> 1; return edgesSeen.get(e)?.strokes === sp!.strokes[k] && (builtEdge.get(e) === true) === sp!.built[k] && runLen(l, k) === sp!.lens[k]; }))) {
      speedsSeen.set(l.id, sp);
      continue;
    }
    const runs = l.ok && l.running && Math.max(...l.trains) > 0;
    const phSame = !!sp && (sp.ph !== null) === runs && (!runs || samePhasesOf(sp.ph!, l.id, r, phaseBits));
    let same = phSame && sameArray(sp!.path, l.path);
    let lens: number[] | undefined, strokes: (TrackStrokes | undefined)[] | undefined, built: boolean[] | undefined;
    // (over the same pieces of track their lengths, strokes and building are as they were)
    if (same && !loopSame && !sp!.path.every((p) => sameEdge(p >> 1))) {
      lens = l.path.map((_, k) => runLen(l, k));
      strokes = l.path.map((p) => edgesSeen.get(p >> 1)?.strokes);
      built = l.path.map((p) => builtEdge.get(p >> 1) === true);
      same = sameArray(sp!.lens, lens) && strokes.every((x, k) => x === sp!.strokes[k]) && built.every((x, k) => x === sp!.built[k]);
    }
    const meta = metaOf(l.id, r);
    if (!same) {
      netWork.speeds++;
      lens ??= l.path.map((_, k) => runLen(l, k));
      strokes ??= l.path.map((p) => edgesSeen.get(p >> 1)?.strokes);
      built ??= l.path.map((p) => builtEdge.get(p >> 1) === true);
      // (same phases and timing: the entries of the old path that line up with the new one's, from its start and from its end, take their numbers where their piece, length, distance along and strokes are as they were)
      const ph = runs ? (phSame ? sp!.ph : speedPhases(l.id, r)) : null;
      // (phases that differ in a few places: the entries along those places are worked out again)
      const bad = sp && sp.out && runs && ph && sameRunLens(sp.meta, l.id, r) ? (phSame ? [] : phaseDelta(sp.ph!, ph, r.meta[profileOf(l.id, 1, ROW_SLOT[SPEED_LEVEL]) * 4 + 3])) : null;
      const old = bad ? sp! : null;
      let keep: SpeedsKeep | undefined;
      if (old) {
        const no = old.path.length, nn = l.path.length, from = new Int32Array(nn).fill(-1), offs = new Float64Array(no);
        let pre = 0;
        while (pre < no && pre < nn && old.path[pre] === l.path[pre]) pre++;
        for (let k = 0; k < pre; k++) from[k] = k;
        for (let i = 1; i <= no - pre && i <= nn - pre && old.path[no - i] === l.path[nn - i]; i++) from[nn - i] = no - i;
        for (let k = 0, o = 0; k < no; k++) { offs[k] = o; o += old.lens[k]; }
        keep = { old, from, offs, used: new Uint8Array(no), fresh: [], bad: bad! };
      }
      const lw = winOf(l.id);
      const out = ph ? lineTrainSpeeds(l, r, (e) => edgesSeen.get(e)?.strokes, lens, (e) => builtEdge.get(e) === true, lw, keep) : null;
      if (keep && out) {
        // (only the pieces whose entries were worked out or dropped can fold another fastest train)
        for (const e of keep.fresh) trainDirty.add(e);
        for (let k = 0; k < keep.used.length; k++) if (!keep.used[k]) trainDirty.add(keep.old.path[k] >> 1);
      } else {
        if (sp) pathDirty(sp.path);
        pathDirty(l.path);
      }
      sp = { row: l, phases: r.phases, table: tableOf(l.id), meta, path: l.path.slice(), windows: lw, lens, ph, strokes, built, out };
    } else sp = { ...sp!, row: l, phases: r.phases, table: tableOf(l.id), meta };
    speedsSeen.set(l.id, sp);
  }
  for (const [id, sp] of cache.speeds) if (!speedsSeen.has(id)) pathDirty(sp.path);
  // (each dirty piece's fastest train folded from every line on it, in the lines' order, as a whole fold would)
  const trainNew = new Map<number, Float32Array | null>();
  if (trainDirty.size) {
    for (const e of trainDirty) trainNew.set(e, null);
    // (T-4153: only the lines on a dirty piece, by the last build's rows or their own new ones)
    const onDirty = new Set<number>();
    if (diff) for (const e of trainDirty) for (const id of cache.edgeLines.get(e) ?? []) onDirty.add(id);
    for (const l of allLines) {
      if (diff && !onDirty.has(l.id) && cache.edgeRows.get(l.id) === l) continue;
      const out = speedsSeen.get(l.id)!.out;
      if (!out) continue;
      const { v, idx } = out;
      for (let k = 0; k < idx.length >> 1; k++) {
        const e = l.path[k] >> 1, o = idx[k * 2], n = idx[k * 2 + 1];
        if (n < 0 || !trainDirty.has(e)) continue;
        let t = trainNew.get(e);
        if (!t) trainNew.set(e, (t = new Float32Array(n).fill(-1)));
        for (let j = 0; j < n; j++) if (v[o + j] > t[j]) t[j] = v[o + j];
      }
    }
  }
  const trainOf = (id: number) => (trainNew.has(id) ? trainNew.get(id) ?? undefined : cache.trains.get(id));
  /** pieces whose fastest train changed, put in `edgesSeen` as the build finishes (only the track's pieces read them) */
  const trainPut = new Map<number, EdgeEntry>();
  const withTrain = (id: number, c: EdgeEntry) => {
    const t = trainOf(id);
    if (t ? sameFloats(t, c.train) : !c.train.some((v) => v !== -1)) return c;
    trainPut.set(id, (c = { ...c, train: t ?? NO_TRAIN }));
    return c;
  };
  let trackParts: EdgeEntry[];
  let trackCount = 0;
  const last0 = cache.last;
  if (loopSame && last0 && last0.track.length === trackOrder.length) {
    // (T-4153: the last build's pieces in their order, those whose fastest train changed replaced)
    trackParts = last0.track;
    trackCount = last0.trackCount;
    if (trainNew.size) {
      trackParts = trackParts.slice();
      for (let k = 0; k < trackOrder.length; k++) if (trainNew.has(trackOrder[k])) trackParts[k] = withTrain(trackOrder[k], trackParts[k]);
    }
  } else {
    trackParts = [];
    for (const id of trackOrder) {
      let c = edgesSeen.get(id)!;
      // (a piece kept as it was, whose lines' speeds are as they were, has its fastest train already)
      if (!keptEdge(id) || trainNew.has(id)) c = withTrain(id, c);
      trackParts.push(c);
      trackCount += c.strokes.count;
    }
  }
  return { speedsSeen, trainNew, trainPut, trackParts, trackCount };
}
