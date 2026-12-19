// Worker-only line strokes, band points, train sample tables, and per-segment train speed
// builders. Extracted from `network.ts`.

import { LANE_ONE } from "./networkTypes";
import { backStretches, run0Stretch } from "../game/lineRuns";
import { boatOf } from "../game/boats";
import { busSizeOf } from "../game/buses";
import { rgb } from "../game/palette";
import type { ClockLine, ClockState, DrawnLineRow, LineRails } from "../workers/protocol";
import { consecutiveRows, drawnRows, pairCrossovers, LINE_ALT, LINE_BLUEPRINT, LINE_FADED, LINE_PAIR, LINE_TURN } from "../workers/railPolylines";
import { mixAxis, writeAcross, KNOT, bandKnots, knotBand, sameBands, sampleOnStroke, strokeRange, strokeWalk, type BandKnots, type BandProfile } from "./bandConstants";
import { kAtY, WORLD_ANCHOR } from "./geo";
import { bandChecking, lineBands, type BandLine, type BandState } from "./lineBands";
import { ordersByTrack } from "./bandRuns";
import { ribbonSlots, type LineSlots, type SlotState, type SlotStroke } from "./ribbonSlots";
import {
  NO_TRAIN,
  railProfile,
  netLaps,
  netWork,
  type EdgeDiff,
  type EdgeEntry,
  type EdgeSide,
  type EdgesBuildResult,
  type LoopKept,
} from "./networkEdges";
import { sameBytes, sameNumbers } from "../same";
import { backBaseOf, backSlotOf, speedAt } from "./networkEval";
import {
  BOAT_CAR,
  BUS_CAR,
  F_BLUEPRINT,
  F_FADED,
  F_HSR,
  F_OFF,
  F_PAIR_XO,
  F_SPLIT,
  F_TRAM,
  MIN_SEG_M,
  SPEED_LEVEL,
  TRAM_MARK,
  LANE_HALF_M,
  lineDrawOrder,
  type LineStrokes,
  type TrackStrokes,
} from "./networkTypes";
import { rowTails, rowWays, TAIL_ROW, WAY_HDR, type TailLook } from "./lineTails";
import { ROW_SLOT, profileOf } from "./profiles";
import { backPathOf, foldedRowWindows, runPathOf } from "./runRows";
import { fault } from "./selfTest";
import {
  StrokeBuilder,
  type LanePoints,
} from "./trackStrokes";

export type LineRow = ClockState["lines"][number];

/** each line row's edges, once each, over its whole plan as it is drawn (T-3474) */
const edgesOfRow = new WeakMap<object, number[]>();
/** How many lines are on each edge: `was` itself when the same. */
export function lineCounts(lines: readonly ClockState["lines"][number][], was?: Map<number, number>) {
  const on = new Map<number, number>();
  for (const l of lines) {
    if (!l.ok) continue;
    let v = edgesOfRow.get(l);
    if (!v) edgesOfRow.set(l, (v = [...new Set(l.path.map((p) => p >> 1))]));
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
  if (!v) edgesOfRow.set(l, (v = [...new Set(l.path.map((p) => p >> 1))]));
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

/** T-4669: how a cut entry's samples split: the cuts, as `LineEntry.cuts`, the first stroke of each stretch they make, and
 * whether the samples run the entry the other way (a return run on the path's own stroke) */
export interface EntryCuts { at: readonly number[]; stroke: readonly number[]; flip: boolean }
/** T-4037: `ClockLine.windows` of a line on whole pieces; entry `k`'s window, from and to as fractions of its piece from a */
export const NO_WINDOWS: number[] = [];
export const winFrom = (w: readonly number[], k: number) => w[k * 2] ?? 0;
export const winTo = (w: readonly number[], k: number) => w[k * 2 + 1] ?? 1;
/** T-5854: the index of the track keyed `key` among piece `e`'s (`offsets`' order), -1 none */
export const trackOf = (edgesSeen: ReadonlyMap<number, EdgeEntry>, e: number, key: number) =>
  (key < 0 ? -1 : edgesSeen.get(e)?.railsGiven?.keys.indexOf(key) ?? -1);
/** entry `ka` of windows `a` and `kb` of `b` run over the same stretch of their pieces */
const sameWin = (a: readonly number[], ka: number, b: readonly number[], kb: number) => winFrom(a, ka) === winFrom(b, kb) && winTo(a, ka) === winTo(b, kb);

/** T-5854: a line's drawn rows (`LineRails`) by the path entries they draw: per entry of its forward spine and of its return
 * spine (`appEntry`), its rows' indices in order */
interface SpineEntries { fwd: number[][]; back: number[][] }
const spinesOf = new WeakMap<Float64Array, SpineEntries>();
function spineEntries(lr: LineRails): SpineEntries {
  let v = spinesOf.get(lr.key);
  if (v) return v;
  v = { fwd: [], back: [] };
  lr.rows.forEach((q, i) => {
    if (q.branch !== -1 || q.appEntry < 0) return;
    ((q.run ? v!.back : v!.fwd)[q.appEntry] ??= []).push(i);
  });
  spinesOf.set(lr.key, v);
  return v;
}
/** Match each entry of a run's path (`runPathOf` / `backPathOf`) to its drawn rows in `lr`:
 * 1. that run's unfaded spine entry lining up with it (cursor set on first match; a miss resyncs from cursor).
 *    If `rrWins` is given and the spine entry covers less than the run's window on that piece, any unused turn-row
 *    group of that run on `(piece, dir)` is combined and sorted in travel order;
 * 2. else the next unused consecutive group of turn rows of that run on `(piece, dir)` (which also beats a faded
 *    spine entry at the cursor, still advancing the cursor);
 * 3. else a faded spine entry matching `(piece, dir)`;
 * 4. else null (caller falls back to the first stroke on the piece with the service row's window). */
export function matchRunRows(
  lr: LineRails,
  run: 0 | 1,
  path: readonly number[],
  rrWins?: readonly number[] | null,
  edgeLen?: { get(id: number): number | undefined },
): (number[] | null)[] {
  const sp = spineEntries(lr), spine = run ? sp.back : sp.fwd;
  const spineAt = (a: number) => { const q = lr.rows[spine[a]?.[0] ?? -1]; return q ? (q.piece << 1) | q.dir : -1; };
  const isFaded = (a: number) => !!(lr.rows[spine[a][0]].flags & LINE_FADED);
  const findSpine = (from: number, p: number, faded: boolean) => {
    for (let k = from; k < spine.length; k++) if (spineAt(k) === p && isFaded(k) === faded) return k;
    return -1;
  };
  let turns: Map<number, number[][]> | null = null;
  let turnAt: Map<number, number> | null = null;
  const takeTurn = (p: number): number[] | null => {
    if (!turns) {
      turns = new Map();
      turnAt = new Map();
      for (let i = 0; i < lr.rows.length; ) {
        const q = lr.rows[i];
        if (q.run !== run || !(q.flags & LINE_TURN)) { i++; continue; }
        const key = (q.piece << 1) | q.dir, br = q.branch, group = [i++];
        while (i < lr.rows.length) {
          const n = lr.rows[i];
          if (n.run !== run || !(n.flags & LINE_TURN) || ((n.piece << 1) | n.dir) !== key || n.branch !== br) break;
          group.push(i++);
        }
        (turns.get(key) ?? turns.set(key, []).get(key)!).push(group);
      }
    }
    const list = turns.get(p);
    if (!list) return null;
    const idx = turnAt!.get(p) ?? 0;
    if (idx >= list.length) return null;
    turnAt!.set(p, idx + 1);
    return list[idx];
  };
  const withTurnParts = (v: number[], p: number, j: number): number[] => {
    if (!rrWins || !edgeLen) return v;
    const len = edgeLen.get(p >> 1) ?? 0;
    if (!(len > 0)) return v;
    const rrLo = (rrWins[j * 2] ?? 0) * len, rrHi = (rrWins[j * 2 + 1] ?? 1) * len;
    let lo = Infinity, hi = -Infinity;
    for (const i of v) (lo = Math.min(lo, lr.rows[i].from)), (hi = Math.max(hi, lr.rows[i].to));
    if (lo <= rrLo + 0.5 && hi >= rrHi - 0.5) return v;
    const combined = v.slice();
    while (lo > rrLo + 0.5 || hi < rrHi - 0.5) {
      const extra = takeTurn(p);
      if (!extra) break;
      for (const i of extra) {
        combined.push(i);
        lo = Math.min(lo, lr.rows[i].from);
        hi = Math.max(hi, lr.rows[i].to);
      }
    }
    if (combined.length === v.length) return v;
    const rev = (p & 1) === 1;
    combined.sort((a, b) => (rev ? lr.rows[b].to - lr.rows[a].to : lr.rows[a].from - lr.rows[b].from));
    return combined;
  };
  const out: (number[] | null)[] = new Array(path.length).fill(null);
  let cursor = -1;
  for (let j = 0; j < path.length; j++) {
    const p = path[j];
    if (cursor >= 0 && cursor < spine.length && spineAt(cursor) === p) {
      out[j] = !isFaded(cursor) ? withTurnParts(spine[cursor], p, j) : (takeTurn(p) ?? spine[cursor]);
      cursor++;
      continue;
    }
    const unfaded = findSpine(Math.max(0, cursor), p, false);
    if (unfaded >= 0) {
      out[j] = withTurnParts(spine[unfaded], p, j);
      cursor = unfaded + 1;
      continue;
    }
    const turn = takeTurn(p);
    if (turn) {
      out[j] = turn;
      continue;
    }
    const faded = findSpine(Math.max(0, cursor), p, true);
    if (faded >= 0) {
      out[j] = spine[faded];
      cursor = faded + 1;
    }
  }
  return out;
}
/** T-5854: a rail line's drawn rows, none for a bus or a line the sim sends none for (`ClockRender.lineRails`) */
export const drawnRailsOf = (r: ClockState["render"], l: LineRow): LineRails | undefined => (l.bus ? undefined : r.lineRails?.get(l.id));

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
function lineTrainSpeeds(l: ClockState["lines"][number], path: readonly number[], r: ClockState["render"], strokesOf: (e: number) => TrackStrokes | undefined, lens: number[], built: (e: number) => boolean, windows: readonly number[], keep?: SpeedsKeep): TrainSpeeds | null {
  if (!l.ok || !l.running || Math.max(...l.trains) <= 0) return null;
  const runs = [0, 1].map((run) => {
    const m = profileOf(l.id, run, ROW_SLOT[SPEED_LEVEL]) * 4;
    return { first: r.meta[m], count: r.meta[m + 1], len: r.meta[m + 3] };
  });
  if (runs.some((p) => !(p.count > 0))) return null;
  // (T-4153: each run's phases found by stepping from the last one found, as `speedAt` finds them while they are in order)
  const at0 = phaseFinder(r.phases, runs[0].first, runs[0].count), at1 = phaseFinder(r.phases, runs[1].first, runs[1].count);
  const idx = new Int32Array(path.length * 2);
  let all = 0;
  // (T-4153 stage 11: an entry on an edge, in a place and from phases as at the last time takes the last numbers: `keep`)
  const kept: number[] = new Array(path.length).fill(-1);
  let offAt = 0;
  const sts = path.map((p, k) => {
    const raw = strokesOf(p >> 1), b = built(p >> 1), on = !!raw && b;
    idx[k * 2] = all;
    idx[k * 2 + 1] = on ? raw!.count : -1;
    if (on) all += raw!.count;
    const ko = keep ? keep.from[k] : -1;
    if (ko >= 0 && keep!.old.path[ko] === p && sameWin(keep!.old.windows, ko, windows, k) && keep!.old.lens[ko] === lens[k] && (fault === "speeds" || Object.is(keep!.offs[ko], offAt)) && keep!.old.strokes[ko] === raw && keep!.old.built[ko] === b
      && keep!.old.out!.idx[ko * 2 + 1] === idx[k * 2 + 1] && (fault === "speeds" || !speedsHit(keep!.bad, offAt, offAt + lens[k]))) kept[k] = ko;
    offAt += lens[k];
    return on ? raw : undefined;
  });
  const v = new Float32Array(all);
  let off = 0;
  path.forEach((p, k) => {
    const len = lens[k], st = sts[k], wa = winFrom(windows, k), wb = winTo(windows, k);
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
const bpScratch = { at: new Float64Array(64), pts: new Float64Array(192), lane: new Uint8Array(64), across: new Float32Array(64), mid: new Float32Array(64), band: new Float32Array(192), ease: new Uint8Array(64), knot: new Float64Array(64), cuts: [] as number[], ms: [] as number[] };

/**
 * An edge's drawn points for a line on it (T-1799): with a point added at each knot of its band
 * (`lineBands`), and per point its shift and `1 - width share` (`StrokeBuilder.add`'s `band`). `b`:
 * the line's band profile, `k` the path entry, in its travel direction (`reverse`: b to a). `win` (T-5854): the
 * stretch of the piece `dr` covers, as shares of it from a (a line row's window; the knots are along the whole piece).
 * `base` (T-6077): the offset added to local knot positions for Traffic (-1:
 * none). (T-4153: views of `bpScratch`, read before the next call.)
 */
function bandPoints(dr: LanePoints<Float64Array>, reverse: boolean, b: BandProfile, entry: number, win?: readonly [number, number], base = -1): { pts: Float64Array; lane: number | Uint8Array; across?: Float32Array; mid?: Float32Array; band: Float32Array; ease: Uint8Array; knot: Float64Array; knots?: BandKnots } {
  const p = dr.lpts, n = p.length / 3, S = bpScratch;
  if (S.at.length < n) S.at = new Float64Array(n * 2);
  const at = S.at;
  at[0] = 0;
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(p[k * 3] - p[k * 3 - 3], p[k * 3 + 1] - p[k * 3 - 2]);
  const perM = kAtY(p[1], WORLD_ANCHOR), len = at[n - 1] / perM;
  const w0 = win ? win[0] : 0, ws = win ? win[1] - win[0] : 1;
  /** the share of the piece from a at `m` m along `dr` */
  const pieceAt = (m: number) => (len > 0 ? w0 + (m / len) * ws : w0);
  const [o, c] = bandKnots(b, entry);
  // the knots, m along `dr` a to b
  const cuts = S.cuts;
  cuts.length = 0;
  for (let i = 0; i < c; i++) cuts.push(ws > 0 ? (((reverse ? 1 - b[o + i * KNOT] : b[o + i * KNOT]) - w0) / ws) * len : -1);
  cuts.sort((x, y) => x - y);
  // the knots' places are in order, so the knot a place falls after is found by bisection (and a profile
  // out of order is read knot by knot from the first)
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
    S.pts = new Float64Array(cap * 6);
    S.lane = new Uint8Array(cap * 2);
    S.across = new Float32Array(cap * 2);
    S.mid = new Float32Array(cap * 2);
    S.band = new Float32Array(cap * 6);
    S.ease = new Uint8Array(cap * 2);
    S.knot = new Float64Array(cap * 2);
  }
  const out = S.pts, lane = S.lane, band = S.band, knot = S.knot, ms = S.ms;
  const knots = c ? { profile: b, first: o, count: c, base: c >= 2 ? base : -1 } : undefined;
  ms.length = 0;
  let np = 0;
  const laneAt = (k: number) => (typeof dr.lane === "number" ? dr.lane : dr.lane[k]);
  const push = (x: number, y: number, z: number, m: number, k: number, t = 0) => {
    out[np * 3] = x;
    out[np * 3 + 1] = y;
    out[np * 3 + 2] = z;
    lane[np] = t ? Math.round(laneAt(k) + (laneAt(k + 1) - laneAt(k)) * t) : laneAt(k);
    if (dr.across) S.across[np] = t ? mixAxis(dr.across[k], dr.across[k + 1], t) : dr.across[k];
    if (dr.mid) S.mid[np] = t ? dr.mid[k] + (dr.mid[k + 1] - dr.mid[k]) * t : dr.mid[k];
    ms.push(m);
    const q3 = np * 3;
    np++;
    // (the band at f between the knots either side; the Traffic view reads the same place between the same two knots, `knot`)
    const fa = pieceAt(m), f = reverse ? 1 - fa : fa;
    let kc = 0;
    if (c <= 0) (band[q3] = 0), (band[q3 + 1] = 0), (band[q3 + 2] = 0);
    else {
      const i = f <= b[o] ? 0 : firstGE(f);
      const left = Math.max(0, i - 1), right = Math.min(c - 1, i);
      const x = o + left * KNOT, y = o + right * KNOT;
      const a = knotBand(b, x), z = x === y ? a : knotBand(b, y);
      const t = x === y ? 0 : b[y] > b[x] ? (f - b[x]) / (b[y] - b[x]) : 1;
      band[q3] = a.slot + (z.slot - a.slot) * t;
      band[q3 + 1] = a.widthLoss + (z.widthLoss - a.widthLoss) * t;
      band[q3 + 2] = a.metres + (z.metres - a.metres) * t;
      kc = left + t;
    }
    knot[np - 1] = knots ? kc : -1;
  };
  push(p[0], p[1], p[2], 0, 0);
  let ci = 0;
  for (let k = 0; k < n - 1; k++) {
    const m0 = at[k] / perM, m1 = at[k + 1] / perM;
    // the cuts strictly inside this segment: those at or before its start are done with
    while (ci < cuts.length && cuts[ci] <= m0 + 1e-3) ci++;
    for (let qi = ci; qi < cuts.length && cuts[qi] < m1 - 1e-3; qi++) {
      const c = cuts[qi];
      const f = (c - m0) / (m1 - m0);
      push(p[k * 3] + (p[k * 3 + 3] - p[k * 3]) * f, p[k * 3 + 1] + (p[k * 3 + 4] - p[k * 3 + 1]) * f, p[k * 3 + 2] + (p[k * 3 + 5] - p[k * 3 + 2]) * f, c, k, f);
    }
    push(p[k * 3 + 3], p[k * 3 + 4], p[k * 3 + 5], m1, k + 1);
  }
  // per segment, a to b: whether it lies between two knots that differ (in either view)
  const ease = S.ease, ne = Math.max(0, np - 1);
  for (let i = 0; i < ne; i++) {
    const f = pieceAt((ms[i] + ms[i + 1]) / 2), t = reverse ? 1 - f : f;
    const j = c > 1 ? Math.min(firstGE(t), c - 1) : 1;
    const x = o + (j - 1) * KNOT, y = o + j * KNOT;
    const a = c > 1 ? knotBand(b, x) : null, z = c > 1 ? knotBand(b, y) : null;
    ease[i] = (a && z && (a.contact !== z.contact || a.bends || z.bends || a.slot !== z.slot || a.widthLoss !== z.widthLoss || a.recipe !== z.recipe || a.recipe < 0 || a.metres !== z.metres)) ? 1 : 0;
  }
  const same = np * 3 === p.length;
  return { across: dr.across && S.across.subarray(0, np), mid: dr.mid && S.mid.subarray(0, np), pts: same ? p : out.subarray(0, np * 3), lane: typeof dr.lane === "number" && same ? dr.lane : lane.subarray(0, np), band: band.subarray(0, np * 3), ease: ease.subarray(0, ne), knot: knot.subarray(0, np), knots };
}

export function linePoints(dr: LanePoints<Float64Array>, reverse: boolean, prof: BandProfile | null, entry: number, win?: Parameters<typeof bandPoints>[4], base = -1): ReturnType<typeof bandPoints> | null {
  return prof && bandPoints(dr, reverse, prof, entry, win, base);
}

/** Sample a row's shared-middle offsets (`src` covering `[w0, w1]`) onto whole-piece points `dst` (station-split single track). */
function sampleMid(dst: Float64Array, src: Float64Array, mid: Float32Array, w0: number, w1: number): Float32Array {
  const dn = dst.length / 3, sn = src.length / 3;
  const out = new Float32Array(dn);
  if (dn === 0 || sn === 0) return out;
  if (sn === 1) return out.fill(mid[0]);
  const sat = new Float64Array(sn);
  for (let k = 1; k < sn; k++) sat[k] = sat[k - 1] + Math.hypot(src[k * 3] - src[k * 3 - 3], src[k * 3 + 1] - src[k * 3 - 2]);
  const dat = new Float64Array(dn);
  for (let k = 1; k < dn; k++) dat[k] = dat[k - 1] + Math.hypot(dst[k * 3] - dst[k * 3 - 3], dst[k * 3 + 1] - dst[k * 3 - 2]);
  const slen = sat[sn - 1], dlen = dat[dn - 1], ws = w1 - w0;
  let j = 0;
  for (let i = 0; i < dn; i++) {
    const f = dlen > 0 ? dat[i] / dlen : 0;
    const u = ws > 0 ? Math.max(0, Math.min(1, (f - w0) / ws)) : 0;
    const target = u * slen;
    while (j < sn - 2 && sat[j + 1] < target) j++;
    const span = sat[j + 1] - sat[j];
    const t = span > 0 ? Math.max(0, Math.min(1, (target - sat[j]) / span)) : 0;
    out[i] = mid[j] + (mid[j + 1] - mid[j]) * t;
  }
  return out;
}

/** Sample a pair stroke's track-pitch lanes onto an absorbed crossover's points by arc length. */
function samplePairLane(dst: Float64Array, src: Float64Array, lane: number | Uint8Array, flip: boolean): number | Uint8Array {
  if (typeof lane === "number") return lane;
  const dn = dst.length / 3, sn = src.length / 3, out = new Uint8Array(dn);
  if (dn === 0 || sn === 0) return out;
  if (sn === 1) return out.fill(lane[0]);
  const sat = new Float64Array(sn), dat = new Float64Array(dn);
  for (let k = 1; k < sn; k++) sat[k] = sat[k - 1] + Math.hypot(src[k * 3] - src[k * 3 - 3], src[k * 3 + 1] - src[k * 3 - 2]);
  for (let k = 1; k < dn; k++) dat[k] = dat[k - 1] + Math.hypot(dst[k * 3] - dst[k * 3 - 3], dst[k * 3 + 1] - dst[k * 3 - 2]);
  const slen = sat[sn - 1], dlen = dat[dn - 1];
  for (let i = 0; i < dn; i++) {
    const f = dlen > 0 ? dat[i] / dlen : 0;
    const target = (flip ? 1 - f : f) * slen;
    let j = 0;
    while (j < sn - 2 && sat[j + 1] < target) j++;
    const span = sat[j + 1] - sat[j];
    const t = span > 0 ? Math.max(0, Math.min(1, (target - sat[j]) / span)) : 0;
    out[i] = Math.round(lane[j] + (lane[j + 1] - lane[j]) * t);
  }
  return out;
}

/**
 * T-4037: a line's points on a piece (x, y, z triples, a to b), with their lanes (per point, or one value), band triples
 * per point, ease per segment and Traffic knot per point (`bandPoints`), cut to the stretch from `w0` to `w1` of the way
 * along (`ClockLine.windows`): a line that ends or turns at a station placed on the piece runs only to it. As given where
 * that is all of it.
 */
export function windowPoints(pts: Float64Array, lane: number | Uint8Array, w0: number, w1: number, band?: Float32Array, ease?: Uint8Array, knot?: ArrayLike<number>, across?: Float32Array, mid?: Float32Array): { pts: Float64Array; across?: Float32Array; mid?: Float32Array; lane: number | Uint8Array; band?: Float32Array; ease?: Uint8Array; knot?: ArrayLike<number> } {
  const n = pts.length / 3;
  if ((w0 <= 0 && w1 >= 1) || n < 2) return { pts, lane, band, ease, knot, across, mid };
  const at = new Float64Array(n);
  for (let k = 1; k < n; k++) at[k] = at[k - 1] + Math.hypot(pts[k * 3] - pts[k * 3 - 3], pts[k * 3 + 1] - pts[k * 3 - 2]);
  const s0 = Math.max(0, w0) * at[n - 1], s1 = Math.max(s0, Math.min(1, w1) * at[n - 1]);
  const out: number[] = [], ln: number[] = [], bd: number[] = [], ez: number[] = [], kn: number[] = [], axes: number[] = [], mids: number[] = [];
  /** the point `f` of the way along segment `k`, ending an output segment on segment `seg` (-1: the first point) */
  const put = (k: number, f: number, seg: number) => {
    const j = k + 1;
    for (let c = 0; c < 3; c++) out.push(pts[k * 3 + c] + (pts[j * 3 + c] - pts[k * 3 + c]) * f);
    if (typeof lane !== "number") ln.push(Math.round(lane[k] + (lane[j] - lane[k]) * f));
    if (band) for (let c = 0; c < 3; c++) bd.push(band[k * 3 + c] + (band[j * 3 + c] - band[k * 3 + c]) * f);
    if (ease && seg >= 0) ez.push(ease[seg]);
    if (across) axes.push(mixAxis(across[k], across[j], f));
    if (mid) mids.push(mid[k] + (mid[j] - mid[k]) * f);
    if (knot) kn.push(knot[k] < 0 ? -1 : knot[k] + (knot[j] - knot[k]) * f);
  };
  const fOn = (k: number, s: number) => (at[k + 1] > at[k] ? Math.min(1, Math.max(0, (s - at[k]) / (at[k + 1] - at[k]))) : 0);
  let k = 0;
  while (k < n - 2 && at[k + 1] <= s0) k++;
  put(k, fOn(k, s0), -1);
  for (; k < n - 2 && at[k + 1] < s1; k++) put(k, 1, k);
  put(k, fOn(k, s1), k);
  return { pts: Float64Array.from(out), lane: typeof lane === "number" ? lane : Uint8Array.from(ln), band: band && Float32Array.from(bd), ease: ease && Uint8Array.from(ez), knot: knot && kn, across: across && Float32Array.from(axes), mid: mid && Float32Array.from(mids) };
}

/** T-4153: per drawn points of a piece of track whose lanes change along it, the points' distances along (`laneAlong`) */
const laneCum = new WeakMap<Float64Array, Float64Array>();
/** The lane value (0-1) a fraction `f` of the way along an edge's drawn points. */
function laneAlong(dr: LanePoints<Float64Array>, f: number): number {
  if (typeof dr.lane === "number") return dr.lane / LANE_ONE;
  const p = dr.lpts, n = p.length / 3;
  if (n < 2) return dr.lane[0] / LANE_ONE;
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
  return (dr.lane[k - 1] + (dr.lane[k] - dr.lane[k - 1]) * u) / LANE_ONE;
}

// Pair axes take priority to keep both rails on their tracks. Where the rails coincide,
// the end needs the shared axis but has no direction to contribute to either average.
function joinLineAxes({ rows, strokes }: LineRails, rowSegs: Int32Array, band: Int16Array) {
  type Joint = { angle: number; axes: number; pairs: number; ends: number[] };
  const joints = new Map<number, Joint>();
  function joint(i: number, end: boolean) {
    const row = rows[i], stroke = strokes[row.drawnBy] ?? row;
    const first = rowSegs[2 * i], limit = rowSegs[2 * i + 1];
    if (first < 0 || limit <= first || !row.pts.length || !stroke.pts.length) return;
    const rat = end === (row.dir === 0) ? row.pts.length - 3 : 0;
    const rx = row.pts[rat], ry = row.pts[rat + 1], sn = stroke.pts.length - 3;
    const atB = stroke === row
      ? end === (row.dir === 0)
      : Math.hypot(rx - stroke.pts[sn], ry - stroke.pts[sn + 1]) < Math.hypot(rx - stroke.pts[0], ry - stroke.pts[1]);
    const key = atB === (stroke.dir === 0) ? 2 * limit - 1 : 2 * first;
    const angle = stroke.across[atB ? stroke.across.length - 1 : 0];
    const axes = Number.isFinite(angle) ? 1 : 0;
    return joints.get(key) ?? { angle, axes, pairs: (stroke.flags & LINE_PAIR) ? axes : 0, ends: [key] };
  }
  for (let i = 1; i < rows.length; i++) {
    if (!consecutiveRows(rows[i - 1], rows[i])) continue;
    let a = joint(i - 1, true), b = joint(i, false);
    if (!a || !b || a === b || a.ends[0] === b.ends[0]) continue;
    if (a.ends.length < b.ends.length) [a, b] = [b, a];
    a.axes += b.axes;
    a.pairs += b.pairs;
    if (a.axes) a.angle = mixAxis(a.angle, b.angle, a.pairs ? b.pairs / a.pairs : b.axes / a.axes);
    joints.set(a.ends[0], a);
    for (const key of b.ends) {
      a.ends.push(key);
      joints.set(key, a);
    }
  }
  for (const [key, joint] of joints) writeAcross(band, key >> 1, key & 1, joint.angle);
}

export interface LineEntry {
  /** its plan's path (`ClockLine.path`), which its strokes draw */
  path: number[];
  /** run 0 and run 1 paths (`runPathOf`, `backPathOf`) that `firstStroke`/`backStroke` and windows were built for */
  runPath: number[];
  backPath: number[];
  /** T-5854: the rows its strokes were drawn from (`LineRails.key`), undefined for a line drawn on its pieces */
  rails: Float64Array | undefined;
  /** [first, end) in strokes per routed row, including rows sharing a stroke. */
  rowSegs: Int32Array;
  /** T-4037: per entry of `runPath`, the window of its piece its rows run (`ClockLine.windows`' format), empty for none */
  windows: readonly number[];
  /** T-5854: per entry of `backPath`, its window, empty for none */
  backWins: readonly number[];
  /** T-5854: per entry of `runPath` and of `backPath`, the key of the track its first row is on (-1 none) */
  keys: readonly number[];
  backKeys: readonly number[];
  stops: number[];
  running: boolean;
  /** high-speed trains: only such a line is drawn in the high-speed look (T-1494) */
  fast: boolean;
  tram: boolean;
  /** T-6077: its strokes' slots (`ribbonSlots`; the same object while they are), null where it is alone all along */
  slots: LineSlots | null;
  strokes: LineStrokes;
  /** T-4187: its id, the colour of each of its strokes' segments */
  colour: number;
  /** per entry of `runPath`, its first stroke segment, -1 none */
  firstStroke: number[];
  /** T-3250: per entry of `backPath`, its first stroke segment, -1 none */
  backStroke: number[];
  /** T-4669: per entry of `runPath`, how its samples split where it is cut */
  cuts: (EntryCuts | null)[];
  /** T-4669: per entry of `backPath`, how its samples split where it is cut */
  backCut: (EntryCuts | null)[];
}
/** T-6076: the stroke from segment `fa` of `a` and from `fb` of `b` read alike by a train sample (`sampleOnStroke`): the
 * same segments, shifts and metres, bit for bit */
function sameStroke(a: LineStrokes, fa: number, b: LineStrokes, fb: number): boolean {
  if (a === b && fa === fb) return true;
  if (fa < 0 || fb < 0 || fa >= a.count || fb >= b.count) return fa < 0 && fb < 0;
  const [a0, a1] = strokeRange(a, fa), [b0, b1] = strokeRange(b, fb);
  if (a1 - a0 !== b1 - b0 || fa - a0 !== fb - b0) return false;
  return sameBytes(a.seg.subarray(a0 * 4, a1 * 4), b.seg.subarray(b0 * 4, b1 * 4)) && sameBands(a.band!, a0, b.band!, b0, a1 - a0, a.bends, b.bends);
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
  /** Empty when the stroke has neither slots nor a pull towards the middle. */
  band: Float32Array;
  curve: Float32Array;
  /** a bus: its lane is the centre line, so a rail line never takes its samples */
  bus: boolean;
  /** T-4153: per entry of `path` its first sample, and `count` past the last (`entrySamples`) */
  ks: Int32Array;
  /** T-4669: per entry of `path`, whether its samples are on more than one stroke (a cut entry) */
  mixed: boolean[] | null;
}

/** T-4280: whether two runs' samples give other per-sample stretches (1: `sampleStretch`) or lanes or bands (2:
 * `sampleLane`, `sampleBand`, `sampleCurve`) */
function sampleValuesDiffer(a: LineSamples, b: LineSamples): number {
  if (a.count !== b.count) return 3;
  let out = 0;
  if (a.lane.length !== b.lane.length || a.band.length !== b.band.length) out = 2;
  for (let k = 0; !out && k < a.lane.length; k++) if (a.lane[k] !== b.lane[k]) out = 2;
  for (let k = 0; !out && k < a.band.length; k++) if (a.band[k] !== b.band[k] || a.curve[k] !== b.curve[k]) out = 2;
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

/** T-4153: a run's samples made again entry by entry: on the first `upTo` entries (alike from the start of `was`'s)
 * copied from it, on an entry whose lane is one value all along filled with it (what each sample there works out to,
 * bit for bit), the rest sample by sample. T-6076: each sample's band is read off the stroke it is on (`sampleOnStroke`,
 * `xy` the samples' places from `first`), as the Traffic view's is. */
function makeSamples(c: LineEntry, path: readonly number[], lens: number[], count: number, step: number, strokeOf: readonly number[], bus: boolean, drawn: ReadonlyMap<number, LanePoints<Float64Array>>, was: LineSamples | undefined, upTo: number, xy: Float64Array, first: number, wins: readonly number[] = NO_WINDOWS, cutsOf: ((j: number) => EntryCuts | null) | null = null): LineSamples {
  const n = path.length, ks = entrySamples(lens, count, step);
  const rel = new Int32Array(count), lane = new Float32Array(count).fill(bus ? 0 : 1), band = new Float32Array(c.slots ? count * 2 : 0);
  const curve = new Float32Array(band.length);
  // (per entry, its first sample not copied from `was`)
  const from = band.length ? ks.slice(0, n) : null;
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
        if (band.length) {
          band.set(was.band.subarray(ka * 2, cb * 2), ka * 2);
          curve.set(was.curve.subarray(ka * 2, cb * 2), ka * 2);
        }
        netWork.kept += cb - ka;
        netWork.keptAll += cb - ka;
        k = cb;
      }
    }
    if (from) from[j] = k;
    if (k >= kb) continue;
    const p = path[j], dr = drawn.get(p >> 1), rev = (p & 1) === 1;
    // how far apart the tracks are (T-658), one value where the drawn piece's lanes are (NaN: they change along it)
    let lv = NaN;
    if (dr) {
      if (typeof dr.lane === "number") lv = dr.lane / LANE_ONE;
      else if (dr.lpts.length < 6) lv = dr.lane[0] / LANE_ONE;
      else {
        const L = dr.lane;
        let i = 1;
        while (i < L.length && L[i] === L[0]) i++;
        if (i === L.length) lv = L[0] / LANE_ONE;
      }
    }
    if (!dr) continue;
    if (!Number.isNaN(lv)) {
      lane.fill(lv, k, kb);
      continue;
    }
    // (T-4037: `along` its piece in its travel direction, over the window of it the entry runs)
    const wa = winFrom(wins, j), ww = winTo(wins, j) - wa, w0 = rev ? 1 - wa - ww : wa;
    for (; k < kb; k++) {
      const along = w0 + ww * (len > 0 ? Math.max(0, Math.min(1, 1 - (end - k * step) / len)) : 0);
      lane[k] = laneAlong(dr, rev ? 1 - along : along);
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
  if (from) {
    const L = c.strokes, w = strokeWalk();
    for (let j = 0; j < n; j++) for (let k = from[j]; k < ks[j + 1]; k++) if (rel[k] >= 0 && rel[k] < L.count) sampleOnStroke(L, w, rel[k], xy, first + k, first, first + count, null, band, k * 2, WORLD_ANCHOR, curve);
  }
  return { c, path, count, step, lens, rel, lane, band, curve, bus, ks, mixed };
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
  if (len && (!check || !sameBytes(x.t.subarray(at, at + len) as Float32Array, src!))) owned(x).set(src!, at);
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
 * by reference: workers/clockPost.ts `BY_REFERENCE`), the immutable line table they are laid out by, and per slot what its
 * range was written from (its samples, its line's first stroke and stretches) */
export interface SampleTables { table: Float32Array; stroke: Int32Array; lane: Float32Array; band: Float32Array; curve: Float32Array; stretch: Float32Array; base: Int32Array; slots: Map<number, { first: number; count: number; base: number; sm: LineSamples; stretchOf: ArrayLike<number>; stale?: boolean }> }

export interface LinesCacheView {
  lines: Map<number, LineEntry>;
  samples: Map<number, LineSamples>;
  edgeRows: Map<number, { row: ClockLine; key: Float64Array | undefined }>;
  bandIn: Map<number, BandLine>;
  plans: Map<number, SlotStroke[]>;
  tables: SampleTables | null;
  edgeLines: Map<number, Set<number>>;
  bands: BandState;
  slots: SlotState;
}

/** T-6077: a stroke that draws nothing, holding its place in a line's list (`planOf`) */
const NO_STROKE: SlotStroke = { e: -1, w0: 0, w1: 0, rev: false, stretch: -1, key: -1 };

export interface LinesBuildResult {
  allLines: ClockLine[];
  maxLine: number;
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
  bandInSeen: Map<number, BandLine>;
  plansSeen: Map<number, SlotStroke[]>;
  sampleSide?: Float32Array;
  countsWas: Map<number, number> | undefined;
  counted: LineCounts & { edges: Set<number> | null; stops: Set<number> | null };
  laid: boolean;
  sampleStroke: SampleTab<Int32Array>;
  sampleLane: SampleTab<Float32Array>;
  sampleBand: SampleTab<Float32Array>;
  sampleCurve: SampleTab<Float32Array>;
  sampleStretch: SampleTab<Float32Array>;
  sampleStrokeBase: Int32Array;
  slotsSeen: SampleTables["slots"];
  changed: { pts: ReadonlyMap<number, Float64Array>; ends: ReadonlyMap<number, { id: number; a: number; b: number }>; edges: ReadonlySet<number> } | undefined;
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
  { countsWas, counted }: Pick<LinesBuildResult, "countsWas" | "counted">,
  lap: (k: string) => void,
): LinesBuildResult {
  const r = s.render;
  const { at: nodeEnds, edgeEnds } = side;
  const { dirty, loopSame, edgePts, splitEdge, fresh, gone, rowsNew, edgesSeen, keptEdge, sameEdge } = eb;
  const drawn: ReadonlyMap<number, LanePoints<Float64Array>> = edgesSeen;
  const edgeLen = { get: (id: number) => edgeEnds.get(id)?.lengthM };
  const builtEdge = { get: (id: number) => edgeEnds.get(id)?.built };
  const offEdge = { has: (id: number) => !!edgeEnds.get(id)?.off };
  const hsrEdge = { has: (id: number) => !!edgeEnds.get(id)?.hsr };
  const tramEdge = { has: (id: number) => !!edgeEnds.get(id)?.kind };

  const allLines: ClockLine[] = s.lines;
  const maxLine = allLines.reduce((m, l) => Math.max(m, l.id), -1);
  const lineColours = new Uint8Array(Math.max(1, maxLine + 1) * 4);
  const lineCars = new Float32Array(r.lineTable.length / 4).fill(8);
  for (const l of allLines) lineCars[l.id] = l.bus?.ferry ? BOAT_CAR[boatOf(l.bus)] : l.bus ? BUS_CAR[busSizeOf(l.bus)] : l.tram ? Math.max(1, l.cars) + TRAM_MARK : Math.max(1, l.cars);
  const tailRows = r.lineTable.length / 4;
  const wayLines = backBaseOf(r.lineTable, r.meta) || tailRows;
  let wayPts = 0;
  if (tailRows > 0) for (const l of allLines) if (!l.bus && l.id < wayLines && l.runRows?.alt.length) for (const w of l.runRows.alt) wayPts += w.pts.length / 2;
  const lineTail = new Float32Array((tailRows * TAIL_ROW + (tailRows > 0 ? wayLines * WAY_HDR + wayPts : 0)) * 2);
  let wayCursor = tailRows * TAIL_ROW + wayLines * WAY_HDR;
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
  const sampleCurve = tab(tk?.curve, () => new Float32Array(nSamples * 2));
  const sampleBand = tab(tk?.band, () => new Float32Array(nSamples * 2));
  const sampleStretch = tab(tk?.stretch, () => new Float32Array(Math.max(1, nSamples)).fill(-1));
  const sampleStrokeBase = new Int32Array(r.lineTable.length / 4);
  const slotsSeen: SampleTables["slots"] = new Map();
  for (const l of allLines) lineColours.set([...rgb(l.colour), 255], l.id * 4);
  // A single or double can swing away from its centre line to meet a platform.
  // Weight the offset by distance so extra vertices on a curve don't bias the order.
  const offset = (e: EdgeEntry, t: number) => {
    if (ordersByTrack(e.rails.length)) return e.offs[t * 3];
    const p = railProfile(e.pts, e.rails[t]);
    if (!p) return 0;
    let sum = 0;
    for (let i = 1; i < p.off.length; i++) sum += (p.at[i] - p.at[i - 1]) * (p.off[i] + p.off[i - 1]) / 2;
    return sum;
  };
  /** Mean metres left of a to b. On wider pieces a two-way line using only one track
   * can be a turnback stub, so it leaves order to the corridor. */
  const rowOffsets = (path: readonly number[], keys: (k: number) => number, twoWay: boolean, taken: ReadonlyMap<number, Set<number>>) => {
    return path.map((p, k) => {
      const id = p >> 1, e = edgesSeen.get(id), t = trackOf(edgesSeen, id, keys(k));
      if (!e || t < 0) return NaN;
      if (!twoWay) return offset(e, t);
      let sum = 0, cnt = 0;
      for (const key of taken.get(id) ?? []) {
        const ti = trackOf(edgesSeen, id, key);
        if (ti >= 0) (sum += offset(e, ti)), cnt++;
      }
      return cnt && (cnt >= 2 || !ordersByTrack(e.rails.length)) ? sum / cnt : NaN;
    });
  };
  // T-5854: each rail line's drawn rows, by the entries of its spines
  const railsOf = (l: LineRow) => drawnRailsOf(r, l);
  const lineKept = (l: LineRow) => {
    const was = cache.edgeRows.get(l.id);
    return diff && was?.row === l && !touched.has(l.id) && was.key === railsOf(l)?.key;
  };
  /** the key of the track the first row of `v` is on, -1 none */
  const keyOf = (lr: LineRails, v: number[] | null | undefined) => lr.rows[v?.[0] ?? -1]?.key ?? -1;
  const backMatches = new Map<number, (number[] | null)[]>();
  lap("lines.arrays");
  // lines sharing track side by side (T-1799); T-4034: on different tracks of a piece drawn track by track, in their
  // tracks' order; T-4814: return-run legs included
  // (T-4153: the edges whose row or points may differ from the last finished build's, which the bands' last call most
  // likely had, so the bands look at those alone)
  const changes = dirty && prevSide ? { ends: prevSide.edgeEnds, edges: gone.size ? new Set([...dirty, ...gone]) : dirty } : undefined;
  const changed = changes && kept0 ? { ...changes, pts: kept0.edgePts } : undefined;
  const bandInSeen = new Map<number, BandLine>();
  const bandIn = allLines.map((l) => {
    if (!l.ok || l.bus) return l;
    const kept = lineKept(l) ? cache.bandIn.get(l.id) : undefined;
    if (kept) { bandInSeen.set(l.id, kept); return kept; }
    const lr = railsOf(l), back = backPathOf(l.runRows), sp = lr && spineEntries(lr);
    const bm = lr && back.length ? matchRunRows(lr, 1, back, l.runRows?.back.length ? foldedRowWindows(l.runRows.back) : null, edgeLen) : undefined;
    if (bm) backMatches.set(l.id, bm);
    const twoWay = !l.oneWay;
    const taken = new Map<number, Set<number>>();
    if (lr) for (const q of lr.rows) if (q.branch === -1) (taken.get(q.piece) ?? taken.set(q.piece, new Set()).get(q.piece)!).add(q.key);
    const tracks = lr && sp ? rowOffsets(l.path, (k) => keyOf(lr, sp.fwd[k]), twoWay, taken) : undefined;
    const backTracks = lr && bm ? rowOffsets(back, (j) => keyOf(lr, bm[j]), twoWay, taken) : undefined;
    const row: BandLine = !tracks && !back.length ? l : { ...l, ...(tracks ? { tracks } : {}), ...(back.length ? { back } : {}), ...(backTracks ? { backTracks } : {}) };
    bandInSeen.set(l.id, row);
    return row;
  });
  lap("lines.bandRows");
  const bands = lineBands(bandIn, s.edges, edgePts, { state: cache.bands, ends: edgeEnds, rails: edgesSeen, changed });
  lap("lines.bands");
  // (T-5459: a line's tail carries on past its end along the piece most nearly straight on)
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
  /** a stroke's flags on piece `e`: faded where no train runs it yet (blueprint where its track is not built), and the
   * piece's kinds */
  const strokeFlags = (l: LineRow, e: number, faded: boolean, blueprint: boolean) =>
    (faded ? F_FADED | (blueprint ? F_BLUEPRINT | (offEdge.has(e) ? F_OFF : 0) : 0) : 0)
    | (l.fast && hsrEdge.has(e) ? F_HSR : 0)
    | (l.tram && tramEdge.has(e) ? F_TRAM : 0)
    | (splitEdge.has(e) ? F_SPLIT : 0);
  /** one stroke of line `id` along `dr` on piece `e`, through `linePoints`: its slots `prof` (`ribbonSlots`, its first
   * Traffic knot `base`); the window `w0`..`w1` of the piece (`whole`: `dr` is that window, else it is cut to it); the next
   * distance along */
  const addAlong = (lines: StrokeBuilder, id: number, e: number, dr: LanePoints<Float64Array>, rev: boolean, prof: BandProfile | null, base: number, w0: number, w1: number, flags: number, at: number, stretchOf: number, whole = false): number => {
    const bp = dr.lpts.length >= 6 ? linePoints(dr, rev, prof, 0, whole ? [w0, w1] : undefined, base) : null;
    const p: ReturnType<typeof windowPoints> = bp ?? { pts: dr.lpts, lane: dr.lane, across: dr.across, mid: dr.mid };
    const wp = whole ? p : windowPoints(p.pts, p.lane, w0, w1, p.band, p.ease, p.knot, p.across, p.mid);
    return lines.add(wp.pts, id, e, flags, rev, at, stretchOf, wp.lane, wp.band, wp.ease, undefined, wp.knot, bp?.knots, wp.across, wp.mid);
  };
  /** shares of a piece `len` m long `m` m from a, its ends exact */
  const shareOf = (m: number, len: number) => { const f = len > 0 ? Math.max(0, Math.min(1, m / len)) : 0; return f < 1e-6 ? 0 : f > 1 - 1e-6 ? 1 : f; };
  /** T-6077: line `l`'s strokes in the order it draws them (`rowStrokes`: its rows that draw themselves, then its stroke
   * rows; `pieceStrokes`: its plan's entries), each its piece, window, way, stretch and key, NO_STROKE where it draws none. A
   * row's stretch is counted from the first stop its trains serve (-1 where none runs it): spine and terminal rows count
   * their spine's stops, turn rows their run's, alt rows run 0's. */
  const planOf = (l: LineRow, lr: LineRails | undefined): SlotStroke[] => {
    const lastStretch = Math.max(0, l.stops.length - 2);
    // (`SlotStroke.key`: stretch s by its first stop's node and how many times that node came earlier in the stops, so a
    // line through one station twice keeps two; -2 on a line with no stops). A faded row takes `stretch` -1. It keeps its key when
    // every row of the line is faded (a service still being worked out), so that does not renumber the line's ribbons; a
    // faded row beside running ones (a detour) takes key -1, so the Traffic table never counts it as a running stretch.
    const seenAt = new Map<number, number>(), keys = l.stops.map((n) => { const c = seenAt.get(n) ?? 0; seenAt.set(n, c + 1); return c * 2 ** 32 + n; });
    const stroke = (e: number, w0: number, w1: number, rev: boolean, at: number, faded = false, lineFaded = false): SlotStroke =>
      ({ e, w0, w1, rev, stretch: faded ? -1 : at, key: faded && !lineFaded ? -1 : keys[at] ?? -2 });
    const strokes: SlotStroke[] = [];
    if (lr) {
      const pairs = new Map<DrawnLineRow, number[]>(), xos = pairCrossovers(lr);
      for (const row of lr.rows) {
        const pair = lr.strokes[row.drawnBy];
        if (!pair || !(pair.flags & LINE_PAIR) || row.piece !== pair.piece) continue;
        const t = trackOf(edgesSeen, row.piece, row.key);
        if (t < 0) continue;
        const tracks = pairs.get(pair) ?? [];
        if (!tracks.includes(t)) tracks.push(t);
        pairs.set(pair, tracks);
      }
      const drawn = drawnRows(lr);
      const lineFaded = drawn.length > 0 && drawn.every((q) => q.flags & LINE_FADED);
      const back = l.backRun && backStretches(l.stops, l.backRun);
      const lastBack = back ? back.length - 1 : lastStretch;
      for (const q of drawn) {
        const len = edgeLen.get(q.piece) ?? 0, w0 = shareOf(q.from, len);
        // Turnback rows beyond the terminus still belong to the run's last stretch.
        const returning = q.run && !(q.flags & LINE_ALT);
        const j = Math.min(q.stretch, returning ? lastBack : lastStretch);
        const s = returning ? back?.[j] ?? run0Stretch(l.stops, undefined, 1, j) : j;
        if (q.pts.length < 6 || !edgesSeen.has(q.piece) || !(len > 0)) { strokes.push(NO_STROKE); continue; }
        const plan = stroke(q.piece, w0, Math.max(w0, shareOf(q.to, len)), q.dir === 1, s, (q.flags & LINE_FADED) !== 0, lineFaded);
        plan.drawn = q.pts;
        plan.tracks = pairs.get(q) ?? [trackOf(edgesSeen, q.piece, q.key)];
        const pairXos = xos.get(q);
        if (pairXos) {
          if (plan.tracks.length === 1) plan.drawnOff = true;
          const e0: [number, number][] = [], e1: [number, number][] = [];
          for (const { row, flip } of pairXos) {
            if (row.pts.length < 6 || q.pts.length < 6) continue;
            const rn = row.pts.length - 3;
            const r0: [number, number] = [row.pts[0], row.pts[1]], r1: [number, number] = [row.pts[rn], row.pts[rn + 1]];
            e0.push(flip ? r1 : r0);
            e1.push(flip ? r0 : r1);
          }
          if (e0.length || e1.length) plan.rowEnds = [e0, e1];
        }
        strokes.push(plan);
      }
    } else {
      let stretch = 0, next = 1;
      l.path.forEach((p) => {
        const e = p >> 1, ec = edgesSeen.get(e), ends = edgeEnds.get(e);
        // a path entry runs a -> b, or b -> a when its low bit is set
        const to = ends ? ((p & 1) === 1 ? ends.a : ends.b) : -1;
        const drawn = ec?.lpts;
        strokes.push(drawn && drawn.length >= 6 ? { ...stroke(e, 0, 1, (p & 1) === 1, Math.max(0, Math.min(stretch, lastStretch))), drawn } : NO_STROKE);
        if (to === l.stops[next]) (stretch++), next++;
      });
    }
    return strokes;
  };
  // T-6077: every line's strokes in the ribbons they are drawn in
  const plans = new Map<number, SlotStroke[]>();
  for (const l of allLines) if (l.ok) plans.set(l.id, (lineKept(l) ? cache.plans.get(l.id) : undefined) ?? planOf(l, railsOf(l)));
  lap("lines.plans");
  const slotsOut = ribbonSlots(plans, bands.ribbon, edgePts, edgeEnds, (e) => edgeEnds.get(e)?.lengthM ?? 0, cache.slots, bandChecking());
  lap("lines.slots");
  /** T-5854: line `l`'s strokes from its drawn rows (`lr`: the sim's two spines in full, faded where no train runs yet, and
   * the branches its trains take off them), each in its own slots (`plan`, `sl`): a routed row the sim draws by itself, and
   * (T-6004, track-rules E19) each stroke row, which draws every row of the line over its stretch of track. Per entry of
   * each run's path (`runPathOf`, `backPathOf`), the strokes its rows made. */
  const rowStrokes = (l: LineRow, lr: LineRails, runPath: readonly number[], back: readonly number[], plan: readonly SlotStroke[], sl: LineSlots | null) => {
    const lines = new StrokeBuilder(true, MIN_SEG_M, false, true);
    const rowSegs = new Int32Array(2 * lr.rows.length).fill(-1);
    let d = 0, chain = NaN, next = 0;
    const draw = (q: DrawnLineRow, k: number): number => {
      const e = q.piece, ec = edgesSeen.get(e), s = plan[k];
      if (s === NO_STROKE || !ec) return -1;
      // (one chain of rows, a run's spine or a branch, measured along from its start)
      if (q.run * 4096 + q.branch !== chain) (chain = q.run * 4096 + q.branch), (d = 0);
      const flags = strokeFlags(l, e, (q.flags & LINE_FADED) !== 0, (q.flags & LINE_BLUEPRINT) !== 0), at = lines.count;
      const prof = sl?.prof[k] ?? null, base = sl?.base[k] ?? -1;
      // (T-3212: single track split at a station has its lanes on its piece's own points, which are its rail)
      if (ec.rails.length === 1 && typeof ec.lane !== "number") {
        const dr = q.mid ? { ...ec, mid: sampleMid(ec.lpts, q.pts, q.mid, s.w0, s.w1) } : ec;
        d = addAlong(lines, l.id, e, dr, s.rev, prof, base, s.w0, s.w1, flags, d, s.stretch);
      } else {
        d = addAlong(lines, l.id, e, { lpts: q.pts, lane: q.lane, across: q.across, mid: q.mid, src: null }, s.rev, prof, base, s.w0, s.w1, flags, d, s.stretch, true);
      }
      return at;
    };
    lr.rows.forEach((q, i) => {
      if (q.drawnBy < 0) {
        rowSegs[2 * i] = draw(q, next++);
        rowSegs[2 * i + 1] = lines.count;
      }
    });
    const strokePlanAt = next;
    const shared = lr.strokes.map((q) => {
      chain = NaN;
      return [draw(q, next++), lines.count];
    });
    lr.rows.forEach((q, i) => {
      if (shared[q.drawnBy]) rowSegs.set(shared[q.drawnBy], 2 * i);
    });
    joinLineAxes(lr, rowSegs, lines.band);
    // Appended last so `rowSegs` and train stroke indices stay on the pair; shown by the shader as the pair's middle opens.
    const xos = pairCrossovers(lr);
    lr.strokes.forEach((pair, si) => {
      const list = xos.get(pair);
      if (!list) return;
      const k = strokePlanAt + si, s = plan[k];
      if (s === NO_STROKE || s.drawnOff) return;
      const prof = sl?.prof[k] ?? null, base = sl?.base[k] ?? -1;
      for (const { row, flip } of list) {
        const e = row.piece;
        if (!edgesSeen.has(e)) continue;
        const flags = strokeFlags(l, e, (row.flags & LINE_FADED) !== 0, (row.flags & LINE_BLUEPRINT) !== 0) | F_PAIR_XO;
        // Mirror the window when `rev` flips so `bandPoints` samples the same knot range in `prof`.
        const w0 = flip ? 1 - s.w1 : s.w0, w1 = flip ? 1 - s.w0 : s.w1;
        // Carry the pair's lane pitch in `a_lane` so widened pairs open the crossover in step with their middle.
        const pairLane = samplePairLane(row.pts, pair.pts, pair.lane, flip);
        addAlong(lines, l.id, e, { lpts: row.pts, lane: pairLane, across: row.across, mid: row.mid, src: null }, s.rev !== flip, prof, base, w0, w1, flags, 0, s.stretch, true);
      }
    });
    /** a matched entry's rows: its window of its piece (from `rrWins` whenever the run has rows), its first row's track,
     * the stroke of each row and where each after the first begins, as shares of the window along it */
    const entryOf = (v: number[] | null | undefined, rrW0?: number, rrW1?: number) => {
      if (!v?.length) return null;
      const q0 = lr.rows[v[0]], len = edgeLen.get(q0.piece) ?? 0;
      let loM: number, hiM: number, lo: number, hi: number;
      if (rrW0 !== undefined && rrW1 !== undefined) {
        lo = rrW0;
        hi = rrW1;
        loM = rrW0 * len;
        hiM = rrW1 * len;
      } else {
        loM = Infinity; hiM = -Infinity;
        for (const i of v) (loM = Math.min(loM, lr.rows[i].from)), (hiM = Math.max(hiM, lr.rows[i].to));
        lo = shareOf(loM, len);
        hi = shareOf(hiM, len);
      }
      const span = hiM - loM, stroke = v.map((i) => rowSegs[2 * i]), at: number[] = [];
      for (let j = 1; j < v.length; j++) { const q = lr.rows[v[j]]; at.push(span > 0 ? Math.max(0, Math.min(1, (q.dir === 0 ? q.from - loM : hiM - q.to) / span)) : 0); }
      const cut = stroke.some((x) => x !== stroke[0]);
      return { lo, hi, key: q0.key, stroke, at: cut ? at : null };
    };
    const part = (w: number[]) => (w.some((x, i) => x !== (i & 1)) ? w : NO_WINDOWS);
    const runEntries = (run: 0 | 1, path: readonly number[], rrWins: number[] | null, matched: (number[] | null)[]) => {
      const firstStroke = path.map(() => -1), keys = path.map(() => -1), cuts: (EntryCuts | null)[] = path.map(() => null), wins: number[] = [];
      let onPiece: Map<number, number> | null = null;
      path.forEach((p, j) => {
        const w0 = rrWins ? rrWins[j * 2] ?? 0 : undefined, w1 = rrWins ? rrWins[j * 2 + 1] ?? 1 : undefined;
        const en = entryOf(matched[j], w0, w1);
        if (en) {
          wins.push(en.lo, en.hi);
          firstStroke[j] = en.stroke.find((x) => x >= 0) ?? -1;
          keys[j] = en.key;
          if (en.at) cuts[j] = { at: en.at, stroke: en.stroke, flip: false };
          return;
        }
        if (!onPiece) {
          onPiece = new Map();
          lr.rows.forEach((q, i) => { if (rowSegs[2 * i] >= 0 && q.run === run && !onPiece!.has(q.piece)) onPiece!.set(q.piece, rowSegs[2 * i]); });
          lr.rows.forEach((q, i) => { if (rowSegs[2 * i] >= 0 && !onPiece!.has(q.piece)) onPiece!.set(q.piece, rowSegs[2 * i]); });
        }
        wins.push(w0 ?? 0, w1 ?? 1);
        firstStroke[j] = onPiece.get(p >> 1) ?? -1;
      });
      return { firstStroke, keys, cuts, windows: part(wins) };
    };
    const rr0 = l.runRows?.own.length ? foldedRowWindows(l.runRows.own) : null;
    const rr1 = back.length && l.runRows?.back.length ? foldedRowWindows(l.runRows.back) : null;
    const r0 = runEntries(0, runPath, rr0, matchRunRows(lr, 0, runPath, rr0, edgeLen));
    const r1 = back.length ? runEntries(1, back, rr1, backMatches.get(l.id) ?? matchRunRows(lr, 1, back, rr1, edgeLen)) : { firstStroke: [], keys: [], cuts: [], windows: NO_WINDOWS };
    return { strokes: lines.keepLine(), rowSegs, firstStroke: r0.firstStroke, keys: r0.keys, cuts: r0.cuts, windows: r0.windows, backStroke: r1.firstStroke, backKeys: r1.keys, backCut: r1.cuts, backWins: r1.windows };
  };
  /** a line with no drawn rows (a bus, a ferry, a rail line whose plan the sim cannot draw) on whole pieces, its stretches
   * counted at its entries' ends */
  const pieceStrokes = (l: LineRow, plan: readonly SlotStroke[], sl: LineSlots | null) => {
    const lines = new StrokeBuilder(true, MIN_SEG_M, false, true), firstStroke = l.path.map(() => -1);
    let d = 0;
    l.path.forEach((p, k) => {
      const e = p >> 1, ec = edgesSeen.get(e), s = plan[k];
      if (!ec || s === NO_STROKE) return;
      firstStroke[k] = lines.count;
      d = addAlong(lines, l.id, e, ec, s.rev, sl?.prof[k] ?? null, sl?.base[k] ?? -1, 0, 1, strokeFlags(l, e, !l.running, !builtEdge.get(e)), d, s.stretch);
    });
    const none = l.path.map(() => null);
    return { strokes: lines.keepLine(), rowSegs: new Int32Array(), firstStroke, keys: l.path.map(() => -1), cuts: none, windows: NO_WINDOWS, backStroke: [], backKeys: [], backCut: [], backWins: NO_WINDOWS };
  };
  let sampleSide = r.sampleSide;
  for (const l of lineDrawOrder(allLines)) {
    if (!l.ok) continue;
    const drawId = l.id;
    if (drawId === l.id) lineIds.push(String(l.id));
    let c = cache.lines.get(l.id);
    const sl = slotsOut.lines.get(l.id), slots = sl && sl.prof.some((p) => p) ? sl : null;
    // T-5854: a rail line is drawn from the rows the sim draws it with (`ClockRender.lineRails`)
    const lr = railsOf(l);
    const runPath = lr ? runPathOf(l) : l.path, backPath = backPathOf(l.runRows);
    const sameRow = cache.edgeRows.get(l.id)?.row === l;
    // (T-4153: a line whose row is the one its piece was made for, over the same pieces of track, in the same slots, is as it was)
    if (!c || c.colour !== drawId || c.rails !== lr?.key || (!sameRow && (c.running !== l.running || c.fast !== l.fast || c.tram !== l.tram || !sameNumbers(c.path, l.path) || !sameNumbers(c.runPath, runPath) || !sameNumbers(c.backPath, backPath) || !sameNumbers(c.stops, l.stops))) || (!loopSame && !lineKept(l) && !(lr ? lr.rows.every((q) => keptEdge(q.piece)) : l.path.every((p) => keptEdge(p >> 1)))) || c.slots !== slots) {
      netWork.lines++;
      const plan = plans.get(l.id)!, made = lr ? rowStrokes(l, lr, runPath, backPath, plan, slots) : pieceStrokes(l, plan, slots);
      c = { ...made, path: l.path.slice(), runPath, backPath, rails: lr?.key, stops: l.stops.slice(), running: l.running, fast: l.fast, tram: l.tram, slots, colour: drawId };
    }
    linesSeen.set(l.id, c);
    lineParts.push(c);
    const base = lineCount;
    lineCount += c.strokes.count;
    // each train sample's stroke segment (run 0 resampled every `step` m) and lane, per line (T-1029);
    // and a return run's own samples, where it takes its own way back (T-3250, `backSlot`)
    const alikeSamples = (sm: LineSamples, path: readonly number[]) => {
      const o = sm.c, n = Math.min(path.length, sm.path.length), banded = !!c!.slots;
      if (banded !== !!sm.band.length || sm.bus !== !!l.bus) return 0;
      let j = 0;
      while (j < n && path[j] === sm.path[j] && sameEdge(path[j] >> 1) && c!.firstStroke[j] === o.firstStroke[j] && !c!.cuts[j] && !o.cuts[j] && sameWin(c!.windows, j, o.windows, j) && sameStroke(o.strokes, o.firstStroke[j], c!.strokes, c!.firstStroke[j])) j++;
      return j;
    };
    // (T-4153: a line on no edge that changed, by the last build's rows, which are its own)
    const untouched = !!diff && sameRow && !touched.has(l.id);
    // (T-4285: a run's kept samples and passing places by its row key, line id times 2 plus 1 for a return run's own way
    // back, trainSlots.ts `rowKey`; its line table slot moves when a line is made or the top one goes)
    const runSamples = (slot: number, key: number, path: readonly number[], strokeOf: readonly number[], back: boolean, wins: readonly number[]) => {
      const first = r.lineTable[slot * 4], count = r.lineTable[slot * 4 + 1], step = r.lineTable[slot * 4 + 3];
      let sm = cache.samples.get(key);
      // (T-4153: the same path over the same edges has the same lengths)
      const kept = !!sm && sm.c === c && sm.count === count && sm.step === step && sm.path === path && (edgesSame || untouched || path.every((p) => sameEdge(p >> 1)));
      const lens = kept ? sm!.lens : path.map((p, j) => (edgeLen.get(p >> 1) ?? 0) * (winTo(wins, j) - winFrom(wins, j)));
      if (sm && !kept && sm.c === c && sm.count === count && sm.step === step && sameNumbers(sm.lens, lens)) sm = { ...sm, path };
      else if (!kept) {
        netWork.samples++;
        // T-4153: the samples on the entries before the first unlike those the last ones were made from are those
        const upTo = sm && !back && sm.step === step ? alikeSamples(sm, path) : 0, was = sm;
        sm = makeSamples(c!, path, lens, count, step, strokeOf, !!l.bus, drawn, was, upTo, r.samples, first, wins, back ? (j) => c!.backCut[j] : (j) => c!.cuts[j]);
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
        putRange(sampleCurve, first * 2, count * 2, sm!.curve.length ? sm!.curve : null, 0, laid);
        putRange(sampleBand, first * 2, count * 2, sm!.band.length ? sm!.band : null, 0, laid);
      }
      // Only the map splits single track at a station. Its simulation side is zero.
      if (splitEdge.size && sampleSide) for (let j = 0; j < path.length; j++) {
        if (!splitEdge.has(path[j] >> 1)) continue;
        if (sampleSide === r.sampleSide) sampleSide = sampleSide.slice();
        const left = s.rightHand === false ? LANE_HALF_M : -LANE_HALF_M;
        for (let k = sm!.ks[j]; k < sm!.ks[j + 1]; k++) sampleSide[first + k] = left * sm!.lane[k];
      }
      if (!(at && w!.sm === sm && w!.stretchOf === stretchOf)) {
        touch();
        putEntries(sampleStretch, first, sm!, (f) => stretchOf[f], laid);
      }
      slotsSeen.set(slot, { first, count, base, sm: sm!, stretchOf });
    };
    const ts0 = performance.now();
    runSamples(l.id, l.id * 2, c.runPath, c.firstStroke, false, c.windows);
    if (!l.bus && c.runPath.length) rowTails(lineTail, l.id, c.runPath, c.windows, tailLook);
    const slot = backSlotOf(r.lineTable, r.meta, l.id);
    if (slot >= 0 && c.backPath.length) {
      runSamples(slot, l.id * 2 + 1, c.backPath, c.backStroke, true, c.backWins);
      if (!l.bus) rowTails(lineTail, slot, c.backPath, c.backWins, tailLook);
    }
    if (!l.bus && tailRows > 0 && l.id < wayLines) {
      wayCursor = rowWays(lineTail, tailRows, l.id, slot, r.lineTable, r.samples, l.runRows?.throat, l.runRows?.alt, s.wayWorld?.get(l.id), wayCursor);
    }
    netLaps["lines.samples"] = (netLaps["lines.samples"] ?? 0) + performance.now() - ts0;
  }
  // (T-4153 stage 10: a slot written at the last build and not now holds the fill values, as a whole build's tables do)
  if (laid) for (const [slot, w] of tk!.slots) if (!slotsSeen.has(slot)) {
    if (fault !== "tables-drop") w.stale = true;
    putRange(sampleStroke, w.first, w.count, null, -1, true);
    putRange(sampleStretch, w.first, w.count, null, -1, true);
    putRange(sampleLane, w.first, w.count, null, 1, true);
    putRange(sampleCurve, w.first * 2, w.count * 2, null, 0, true);
    putRange(sampleBand, w.first * 2, w.count * 2, null, 0, true);
  }
  return {
    allLines, maxLine, lineColours, lineCars, lineTail,
    lineParts, lineCount, linesSeen, samplesSeen, stretchesNew, lanesNew, lineIds, touched, bandInSeen,
    countsWas, counted, laid, sampleStroke, sampleLane, sampleBand, sampleCurve, sampleStretch, sampleStrokeBase,
    slotsSeen, changed, plansSeen: plans, sampleSide, corridor: slotsOut.table,
  };
}

export interface SpeedsCacheView {
  speeds: Map<number, LineSpeeds>;
  trains: Map<number, Float32Array>;
  edgeLines: Map<number, Set<number>>;
  edgeRows: Map<number, { row: ClockState["lines"][number] }>;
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
  const runLen = (id: number, path: readonly number[], k: number) => {
    const w = winOf(id);
    return (edgeLen.get(path[k] >> 1) ?? 0) * (winTo(w, k) - winFrom(w, k));
  };
  /** pieces whose fastest train may differ from the kept one */
  const trainDirty = new Set<number>();
  const pathDirty = (path: readonly number[]) => { for (const p of path) trainDirty.add(p >> 1); };
  // (T-4153: a line's phase tables compared where they lie, copied out only for a line worked out again)
  const phaseBits = new Uint32Array(r.phases.buffer, r.phases.byteOffset, r.phases.length);
  // (T-3966: a line's own table the same array as then is the same numbers, whichever other line's moved)
  const tableOf = (id: number) => (r.tables ? r.tables.get(id) ?? null : undefined);
  for (const l of allLines) {
    const path = linesSeen.get(l.id)?.runPath ?? l.path, lw = winOf(l.id);
    let sp = cache.speeds.get(l.id);
    if (sp && sp.row === l && (sp.windows === lw || sameNumbers(sp.windows, lw)) && (sp.phases === r.phases || (sp.table !== undefined && sp.table === tableOf(l.id))) && sameMetaOf(sp.meta, l.id, r) && (loopSame || (!!diff && !touched.has(l.id)) || sp.path.every((p) => sameEdge(p >> 1)) || sp.path.every((p, k) => { const e = p >> 1; return edgesSeen.get(e)?.strokes === sp!.strokes[k] && (builtEdge.get(e) === true) === sp!.built[k] && runLen(l.id, path, k) === sp!.lens[k]; }))) {
      speedsSeen.set(l.id, sp);
      continue;
    }
    const runs = l.ok && l.running && Math.max(...l.trains) > 0;
    const phSame = !!sp && (sp.ph !== null) === runs && (!runs || samePhasesOf(sp.ph!, l.id, r, phaseBits));
    let same = phSame && sameNumbers(sp!.path, path) && (sp!.windows === lw || sameNumbers(sp!.windows, lw));
    let lens: number[] | undefined, strokes: (TrackStrokes | undefined)[] | undefined, built: boolean[] | undefined;
    // (over the same pieces of track their lengths, strokes and building are as they were)
    if (same && !loopSame && !sp!.path.every((p) => sameEdge(p >> 1))) {
      lens = path.map((_, k) => runLen(l.id, path, k));
      strokes = path.map((p) => edgesSeen.get(p >> 1)?.strokes);
      built = path.map((p) => builtEdge.get(p >> 1) === true);
      same = sameNumbers(sp!.lens, lens) && strokes.every((x, k) => x === sp!.strokes[k]) && built.every((x, k) => x === sp!.built[k]);
    }
    const meta = metaOf(l.id, r);
    if (!same) {
      netWork.speeds++;
      lens ??= path.map((_, k) => runLen(l.id, path, k));
      strokes ??= path.map((p) => edgesSeen.get(p >> 1)?.strokes);
      built ??= path.map((p) => builtEdge.get(p >> 1) === true);
      // (same phases and timing: the entries of the old path that line up with the new one's, from its start and from its end, take their numbers where their piece, length, distance along and strokes are as they were)
      const ph = runs ? (phSame ? sp!.ph : speedPhases(l.id, r)) : null;
      // (phases that differ in a few places: the entries along those places are worked out again)
      const bad = sp && sp.out && runs && ph && sameRunLens(sp.meta, l.id, r) ? (phSame ? [] : phaseDelta(sp.ph!, ph, r.meta[profileOf(l.id, 1, ROW_SLOT[SPEED_LEVEL]) * 4 + 3])) : null;
      const old = bad ? sp! : null;
      let keep: SpeedsKeep | undefined;
      if (old) {
        const no = old.path.length, nn = path.length, from = new Int32Array(nn).fill(-1), offs = new Float64Array(no);
        let pre = 0;
        while (pre < no && pre < nn && old.path[pre] === path[pre]) pre++;
        for (let k = 0; k < pre; k++) from[k] = k;
        for (let i = 1; i <= no - pre && i <= nn - pre && old.path[no - i] === path[nn - i]; i++) from[nn - i] = no - i;
        for (let k = 0, o = 0; k < no; k++) { offs[k] = o; o += old.lens[k]; }
        keep = { old, from, offs, used: new Uint8Array(no), fresh: [], bad: bad! };
      }
      const out = ph ? lineTrainSpeeds(l, path, r, (e) => edgesSeen.get(e)?.strokes, lens, (e) => builtEdge.get(e) === true, lw, keep) : null;
      if (keep && out) {
        // (only the pieces whose entries were worked out or dropped can fold another fastest train)
        for (const e of keep.fresh) trainDirty.add(e);
        for (let k = 0; k < keep.used.length; k++) if (!keep.used[k]) trainDirty.add(keep.old.path[k] >> 1);
      } else {
        if (sp) pathDirty(sp.path);
        pathDirty(path);
      }
      sp = { row: l, phases: r.phases, table: tableOf(l.id), meta, path: path.slice(), windows: lw, lens, ph, strokes, built, out };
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
      if (diff && !onDirty.has(l.id) && cache.edgeRows.get(l.id)?.row === l) continue;
      const out = speedsSeen.get(l.id)!.out;
      if (!out) continue;
      const { v, idx } = out, path = linesSeen.get(l.id)?.runPath ?? l.path;
      for (let k = 0; k < idx.length >> 1; k++) {
        const e = path[k] >> 1, o = idx[k * 2], n = idx[k * 2 + 1];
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
    if (t ? sameBytes(t, c.train) : !c.train.some((v) => v !== -1)) return c;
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
