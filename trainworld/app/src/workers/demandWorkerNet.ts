// Network comparison, fare diffing, route-node remapping and edit classification for the demand worker (T-2374).

import { IntercityApi } from "../wasm/demand/sim";
import { PERIODS, TIMES_PER_STOP } from "../game/periods";
import type { DemandNetwork } from "./demandProtocol";
import { VIEW_TOLERANCE } from "./demandView";
import { cityOn, held, heldOn, marketFare, marketNet, marketSt, state, trail, type FareOf, type NetIds, type PartSum, type Population } from "./demandWorkerState";

/** T-1862: the settle moves lines no edit touched by float noise (0.12 s and 0.08% seen, T-1850);
 * one train on a line of under 500 an hour is past 0.2%. Span is compared exactly */
const NOISE_RUN_S = 0.5;
const NOISE_TRAINS = 0.002;
/** T-1862: run times and trains an hour of `now` within noise of `was` (same shape), span and gaps (T-4514) the same */
export function withinNoise(was: DemandNetwork, now: DemandNetwork): boolean {
  const s0 = was.span ?? new Float32Array(0), s1 = now.span ?? new Float32Array(0);
  if (was.times.length !== now.times.length || was.tph.length !== now.tph.length || s0.length !== s1.length) return false;
  for (let k = 0; k < s0.length; k++) if (s0[k] !== s1[k]) return false;
  const g0 = was.gaps ?? new Float32Array(0), g1 = now.gaps ?? new Float32Array(0);
  if (g0.length !== g1.length) return false;
  for (let k = 0; k < g0.length; k++) if (g0[k] !== g1[k]) return false;
  for (let k = 0; k < was.times.length; k++) if (!(Math.abs(was.times[k] - now.times[k]) <= NOISE_RUN_S)) return false;
  for (let k = 0; k < was.tph.length; k++) if (!(Math.abs(was.tph[k] - now.tph[k]) <= NOISE_TRAINS * Math.abs(was.tph[k]))) return false;
  return true;
}

/** T-1733: a route node with no counterpart in the network now (a write there is dropped) */
export const NONE = 0xffffffff;
export let lastNet: NetIds | null = null;
/** T-2624: the network the solve before this one started on */
export let netBefore: NetIds | null = null;

/**
 * T-2624: the periods of `mine` in the order a local solve takes them: those whose trains an hour changed on one of
 * `lines` (indices into `b`'s) since network `a`, then the rest, each in period order. An edit's trains can change
 * nothing at a level (a line at its most trains an hour at high demand: Seoul's Line 1a, 48 to 49 trains) and
 * those periods' figures then barely move, so they go last, and with the last message (`quiet`). Period order
 * where every period or none changed, or a line is new or its stops changed (every period changed).
 */
export function localOrder(lines: ArrayLike<number>, a: NetIds | null, b: NetIds | null): { periods: number[]; quiet: Set<number> } {
  const none = { periods: state.mine, quiet: new Set<number>() };
  if (!a || !b) return none;
  const P = PERIODS.length, lineA = new Map(a.lines.map((id, l) => [id, l]));
  const offs = (n: Uint32Array) => { const o = [0]; for (const v of n) o.push(o[o.length - 1] + v); return o; };
  const oa = offs(a.lineN), ob = offs(b.lineN), moved = PERIODS.map(() => false);
  for (let i = 0; i < lines.length; i++) {
    const lb = lines[i], la = lineA.get(b.lines[lb]);
    if (la === undefined || a.lineN[la] !== b.lineN[lb]) return none;
    for (let k = 0; k < b.lineN[lb]; k++) if (a.stations[a.stops[oa[la] + k]] !== b.stations[b.stops[ob[lb] + k]]) return none;
    for (let q = 0; q < P; q++) { const x = a.tph[P * la + q], y = b.tph[P * lb + q]; if (!(Math.abs(x - y) <= NOISE_TRAINS * Math.abs(x))) moved[q] = true; }
  }
  const first = state.mine.filter((q) => moved[q]), rest = state.mine.filter((q) => !moved[q]);
  return first.length && rest.length ? { periods: [...first, ...rest], quiet: new Set(rest) } : none;
}

export function fareOf(n: DemandNetwork, ids: NetIds): FareOf {
  const lines = new Map<string, string>(), stations = new Map<string, string>();
  let o = 0;
  ids.lines.forEach((id, l) => { const k = 2 * o; lines.set(id, `${n.fareW?.[k] ?? 1},${n.baseW?.[k] ?? 1},${n.fzDist?.[k] ?? 0}`); o += n.lineN[l]; });
  if (n.fz || n.fareS || n.baseS) ids.stations.forEach((id, k) => stations.set(id, `${n.fz?.[k] ?? 0},${n.fareS?.[k] ?? 1},${n.baseS?.[k] ?? 1}`));
  return { fare: JSON.stringify(n.fare), lines, stations };
}
/** T-2188: `b` prices a line or station both networks have otherwise than `a` (a fare edit) */
export function faresMoved(a: FareOf, b: FareOf): boolean {
  if (a.fare !== b.fare) return true;
  for (const [id, v] of b.lines) { const w = a.lines.get(id); if (w !== undefined && w !== v) return true; }
  for (const [id, v] of b.stations) { const w = a.stations.get(id); if (w !== undefined && w !== v) return true; }
  return false;
}

/** T-1733: route node of network `a` -> route node of network `b` (-1: none), by line id and stop
 * station id (the k-th visit of a station on a run to the k-th) */
function nodeMap(a: Layout, b: Layout): Int32Array {
  const out = new Int32Array(2 * a.stops.length).fill(-1);
  const at = new Map<string, [number, number]>();
  let o = 0;
  b.lines.forEach((id, l) => { at.set(id, [o, b.lineN[l]]); o += b.lineN[l]; });
  let oa = 0;
  a.lines.forEach((id, l) => {
    const n = a.lineN[l], hit = at.get(id);
    if (hit) {
      const [ob, nb] = hit;
      for (let dir = 0; dir < 2; dir++) {
        const where = new Map<string, number>(), seen = new Map<string, number>();
        for (let j = 0; j < nb; j++) {
          const s = b.stations[b.stops[ob + (dir ? nb - 1 - j : j)]], k = seen.get(s) ?? 0;
          seen.set(s, k + 1);
          where.set(`${s}#${k}`, j);
        }
        seen.clear();
        for (let i = 0; i < n; i++) {
          const s = a.stations[a.stops[oa + (dir ? n - 1 - i : i)]], k = seen.get(s) ?? 0;
          seen.set(s, k + 1);
          const j = where.get(`${s}#${k}`);
          if (j !== undefined) out[2 * oa + dir * n + i] = 2 * ob + dir * nb + j;
        }
      }
    }
    oa += n;
  });
  return out;
}

/** T-1735: a window's reach by rail from the stations an edit changed, at most (`set_window`); the
 * stations it may hold bound it first on a big market */
export const WINDOW_REACH_MIN = 180;
/** T-1735: the most of the market's searched stations a window holds, or `WINDOW_FLOOR` stations
 * (`set_window`). Its pass costs about that share of a whole pass, and the local solve two such
 * passes a period (all of Japan's new 675 km express at free flow: 83% of its market riders at 8%,
 * 88% at 10%); a search costs less on a smaller network, and China's longer trips come to an express
 * from further round its stops (a 2,400 km one: 22% of them at 9%, 89% at half its stations) */
export const WINDOW_SHARE = 0.09;
export const WINDOW_FLOOR = 800;
/** T-1735: an edit whose longest changed run (`editedStations`' `minutes`) is shorter leaves the
 * market frozen: a city line's market riders are a few percent of its riders (China's new metro
 * lines 1.5-2%), and the window's market set on the network was most of China's local solve.
 * T-3600: except a line switched on or off (`switched`), whose zones' pairs are solved in the window
 * with no reach beyond them: five Kaohsiung feeders switched on moved the intercity lines by 7-16% */
export const WINDOW_EDIT_MIN = 20;
/** T-2188: an edit is an intercity one, its solve going on to the whole solve, when against the network the market
 * last solved on it changes the market's fares (`faresMoved`), switches a line on or off (`switched`), adds or drops a
 * stop on a run (`stopMinutes`) of `WINDOW_EDIT_MIN` or more, or moves a line's run time end to end by this many minutes or more (a
 * faster or slower line). A train-count
 * edit moves run times only here and there (dwell, trains on shared track): 0.2-1.5 minutes on the Asia save's lines,
 * which would otherwise open a window, and a whole solve, for a city line (notes/T-2188.md) */
export const RUN_SHIFT_MIN = 3;

/** T-1735: the stations network `b` changed from `a` (a stop added or dropped there, or a hop's run
 * time changed, or, T-3600, every station of a line whose trains at some level went to or from none),
 * as masks over `b`'s and `a`'s stations; `map` is `nodeMap(a, b)`; `switched`: such a line.
 * `minutes`: the longest run between the unchanged stops either side of a line's changed ones (to the line's end where
 * there is none), so one far stop counts as far: the window's reach (a pair goes out of its way for a new service only
 * about as far as the service itself goes). `stopMinutes`: the same of stops added or dropped alone */
export function editedStations(a: NetIds, b: NetIds, map: Int32Array): { now: Uint8Array; was: Uint8Array; minutes: number; switched: boolean; stopMinutes: number; shift: number } {
  const now = new Uint8Array(b.stations.length), was = new Uint8Array(a.stations.length);
  const atB = new Map(b.stations.map((id, k) => [id, k]));
  const offs = (n: Uint32Array) => { const o = [0]; for (const v of n) o.push(o[o.length - 1] + v); return o; };
  const oa = offs(a.lineN), ob = offs(b.lineN);
  // a route node's stop, by its place in the line's two runs
  const stopOf = (n: Uint32Array, o: number[], l: number, k: number) => { const len = n[l], i = k - 2 * o[l]; return o[l] + (i < len ? i : 2 * len - 1 - i); };
  const lineOf = (o: number[], k: number) => { let lo = 0, hi = o.length - 2; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (2 * o[m] <= k) lo = m; else hi = m - 1; } return lo; };
  const hit = new Uint8Array(2 * b.stops.length);
  // per line, the first and last stop changed (indices into `stops`), each network's
  const spanA = new Map<number, [number, number]>(), spanB = new Map<number, [number, number]>();
  // (T-2188: the same from stops added or dropped alone)
  const stopA = new Map<number, [number, number]>(), stopB = new Map<number, [number, number]>();
  const widen = (m: Map<number, [number, number]>, l: number, i: number) => { const s = m.get(l); m.set(l, s ? [Math.min(s[0], i), Math.max(s[1], i)] : [i, i]); };
  const mark = (stA: number, la: number, ia: number) => { was[stA] = 1; widen(spanA, la, ia); const k = atB.get(a.stations[stA]); if (k !== undefined) now[k] = 1; };
  for (let k = 0; k < map.length; k++) {
    const la = lineOf(oa, k), sa = a.stops[stopOf(a.lineN, oa, la, k)];
    if (map[k] < 0) { mark(sa, la, stopOf(a.lineN, oa, la, k)); widen(stopA, la, stopOf(a.lineN, oa, la, k)); continue; }
    hit[map[k]] = 1;
    const m = map[k], lb = lineOf(ob, m), ia = stopOf(a.lineN, oa, la, k), ib = stopOf(b.lineN, ob, lb, m);
    // this hop's run time past VIEW_TOLERANCE (trains an hour do not count, but for a line switched
    // on or off below: a train-count edit moves the market's riders by under 1% on lines, T-1650, and
    // an edit's knock-on trains on whole far lines would open a window for a city line)
    const off = (x: number, y: number, tol: number) => x !== y && Math.abs(x - y) > tol * Math.max(1, Math.abs(x));
    let changed = false;
    // (times: per line, two directions by five periods of a value per stop, T-3542)
    const ta = TIMES_PER_STOP * oa[la], tb = TIMES_PER_STOP * ob[lb], na = a.lineN[la], nb = b.lineN[lb];
    for (let r = 0; r < TIMES_PER_STOP && !changed; r++) changed = off(a.times[ta + r * na + (ia - oa[la])], b.times[tb + r * nb + (ib - ob[lb])], VIEW_TOLERANCE);
    if (changed) { mark(sa, la, ia); widen(spanB, lb, ib); }
  }
  for (let m = 0; m < hit.length; m++) if (!hit[m]) { const lb = lineOf(ob, m), ib = stopOf(b.lineN, ob, lb, m); now[b.stops[ib]] = 1; widen(spanB, lb, ib); widen(stopB, lb, ib); }
  // (run times are seconds, the first row each hop's on from its stop one way at the first period)
  const run = (n: NetIds, o: number[], spans: Map<number, [number, number]>) => {
    let most = 0;
    for (const [l, [i, j]] of spans) { let s = 0; for (let k = Math.max(o[l], i - 1); k < Math.min(o[l] + n.lineN[l] - 1, j + 1); k++) s += n.times[TIMES_PER_STOP * o[l] + (k - o[l])] || 0; most = Math.max(most, s); }
    return most / 60;
  };
  // (tph: five periods per line, T-3542)
  const lineA = new Map(a.lines.map((id, l) => [id, l]));
  let switched = false;
  b.lines.forEach((id, lb) => {
    const la = lineA.get(id);
    if (la === undefined) return;
    let flip = false;
    for (let v = 0; v < PERIODS.length; v++) flip ||= a.tph[PERIODS.length * la + v] > 0 !== b.tph[PERIODS.length * lb + v] > 0;
    if (!flip) return;
    switched = true;
    for (let i = oa[la]; i < oa[la + 1]; i++) was[a.stops[i]] = 1;
    for (let i = ob[lb]; i < ob[lb + 1]; i++) now[b.stops[i]] = 1;
  });
  // T-2188: the most a line with the same stops moved its run time end to end, in any period and either way, minutes
  let shift = 0;
  b.lines.forEach((id, lb) => {
    const la = lineA.get(id);
    if (la === undefined || stopA.has(la) || stopB.has(lb) || a.lineN[la] !== b.lineN[lb]) return;
    const n = b.lineN[lb], ta = TIMES_PER_STOP * oa[la], tb = TIMES_PER_STOP * ob[lb];
    for (let r = 0; r < TIMES_PER_STOP; r++) {
      let sa = 0, sb = 0;
      for (let k = 0; k < n; k++) { sa += a.times[ta + r * n + k] || 0; sb += b.times[tb + r * n + k] || 0; }
      shift = Math.max(shift, Math.abs(sb - sa) / 60);
    }
  });
  return { now, was, minutes: Math.min(WINDOW_REACH_MIN, Math.max(run(a, oa, spanA), run(b, ob, spanB))), switched, stopMinutes: Math.max(run(a, oa, stopA), run(b, ob, stopB)), shift };
}

/** what `nodeMap` reads of a network: all a kept figure holds of the one it was made on */
type Layout = Pick<NetIds, "lines" | "stations" | "lineN" | "stops">;
/** `lastNet`'s: the same object while its lines and stops stay the same, so figures kept from those networks share it */
let layout: Layout | null = null;
const sameIds = (a: readonly string[], b: readonly string[]) => a.join("\n") === b.join("\n");
const sameInts = (a: Uint32Array, b: Uint32Array) => a.length === b.length && a.every((v, k) => v === b[k]);
const sameLayout = (a: Layout, b: Layout) => sameIds(a.lines, b.lines) && sameIds(a.stations, b.stations) && sameInts(a.lineN, b.lineN) && sameInts(a.stops, b.stops);

/** by a network's `stops`: `nodeMap` from it to `lastNet`, made once a solve */
const maps = new Map<Uint32Array, Int32Array>();
export function mapFrom(a: Layout): Int32Array {
  let m = maps.get(a.stops);
  if (!m) maps.set(a.stops, (m = nodeMap(a, lastNet!)));
  return m;
}

type Made<T> = { on: Layout; made: T } | undefined;
/** T-7858: figures on the network's route nodes that outlive a solve, one per key and period. Each is kept as made, with
 * the network it was made on, and read through the one map from that network to `lastNet`: carried through the networks
 * in between, it would lose what a line gone for a moment (back at blueprint, undone) had. A figure is never written into,
 * only replaced, so periods made on different networks stay apart and two keys may share them */
class Kept<K, T> {
  private at = new Map<K, Made<T>[]>();
  /** what was read of it on `lastNet` */
  private read = new Map<K, (T | undefined)[]>();
  constructor(private move: (v: T, map: Int32Array, nodes: number) => T, private max = Infinity) {}
  has(k: K) { return this.at.has(k); }
  delete(k: K) { this.read.delete(k); this.at.delete(k); }
  clear() { this.at.clear(); this.read.clear(); }
  /** `lastNet` is another network */
  turn() { this.read.clear(); }
  /** drops every key but `use`'s */
  only(use: ReadonlySet<K>) { for (const k of [...this.at.keys()]) if (!use.has(k)) this.delete(k); }
  set(k: K, v: T | undefined, q = 0) {
    if (!layout) return;
    const list = this.at.get(k)?.slice() ?? [];
    list[q] = v === undefined ? undefined : { on: layout, made: v };
    this.put(k, list);
  }
  /** per period, on `lastNet`'s route nodes */
  get(k: K): (T | undefined)[] | undefined {
    const list = this.at.get(k);
    if (!list || !lastNet) return undefined;
    let out = this.read.get(k);
    if (!out) {
      const nodes = 2 * lastNet.stops.length;
      out = Array.from(list, (e) => e && (e.on === layout ? e.made : this.move(e.made, mapFrom(e.on), nodes)));
      this.read.set(k, out);
    }
    return out;
  }
  /** `to` keeps what `from` does, as made */
  same(from: K, to: K) { const list = this.at.get(from); if (list) this.put(to, list); }
  private put(k: K, list: Made<T>[]) {
    this.delete(k);
    this.at.set(k, list);
    while (this.at.size > this.max) this.delete(this.at.keys().next().value!);
  }
}
const moveSum = (t: PartSum, map: Int32Array, N1: number): PartSum => {
  const N0 = map.length, out = t instanceof Float64Array ? new Float64Array(3 * N1) : new Float32Array(3 * N1);
  for (let k = 0; k < N0; k++) { const m = map[k]; if (m >= 0) for (let b = 0; b < 3; b++) out[b * N1 + m] = t[b * N0 + k]; }
  return out;
};
/** T-1733: a market part's route nodes, for the network it holds solved, untouched since (one figure, no periods) */
export const marketOn = new Kept<IntercityApi, Uint32Array>((g, map) => g.map((v) => (v === NONE || map[v] < 0 ? NONE : map[v])));
/** T-1607, T-1733: the cities' side of a shared period keeps the market's last loads there (the other
 * worker's), whole-network route nodes */
export const sharedMkt = new Kept<IntercityApi, PartSum>(moveSum);
/** T-1733: the same per round as each was priced on (`trail`), round 0 to the last */
export const sharedTrail = new Kept<IntercityApi, PartSum[]>((rounds, map, N1) => rounds.map((t) => moveSum(t, map, N1)));
/** T-1609: per cluster `sig` and period, the last whole solve's loads before the capacity fit over
 * those after it, where they differ (route nodes of the whole network, the three blocks as `step`'s
 * totals): the frozen loads a local refine crowds on are the populations' capped loads times this */
export const capRatio = new Kept<string, { idx: Uint32Array; v: Float32Array }>((r, map, N1) => {
  const N0 = map.length, idx: number[] = [], v: number[] = [];
  for (let i = 0; i < r.idx.length; i++) { const b = Math.floor(r.idx[i] / N0), m = map[r.idx[i] % N0]; if (m >= 0) { idx.push(b * N1 + m); v.push(r.v[i]); } }
  return { idx: Uint32Array.from(idx), v: Float32Array.from(v) };
}, 32);
export function keepCapRatio(sig: string, q: number, before: Float32Array, after: Float32Array) {
  const idx: number[] = [], v: number[] = [];
  for (let k = 0; k < before.length; k++) if (after[k] > 0 && before[k] !== after[k]) { idx.push(k); v.push(before[k] / after[k]); }
  capRatio.set(sig, idx.length ? { idx: Uint32Array.from(idx), v: Float32Array.from(v) } : undefined, q);
}

/** T-1733: `next` is the network a solve starts on (`lastNet`). Without its ids, or the last one's, nothing kept can be
 * read on it */
export function remapKept(next: NetIds | null) {
  const same = !!next && !!layout && sameLayout(layout, next);
  netBefore = lastNet;
  // (the same `stops` while the layout stays, which `maps` goes by)
  lastNet = same ? { ...next, stops: layout!.stops } : next;
  if (!same) layout = next && { lines: next.lines, stations: next.stations, lineN: next.lineN, stops: next.stops };
  maps.clear();
  if (!netBefore || !next) { marketOn.clear(); marketSt.clear(); sharedMkt.clear(); sharedTrail.clear(); capRatio.clear(); marketNet.clear(); return; }
  for (const t of [marketOn, sharedMkt, sharedTrail, capRatio]) t.turn();
  // (a ratio is read only by a cluster its populations hold, or that the last solve had; one left behind would hold on to
  // its network)
  capRatio.only(new Set([...held.values(), ...state.jobClusters.map((c) => c.sig)]));
}

/** T-1733: a population set on a network again no longer holds what it solved */
export function disturbed(p: Population) {
  cityOn.delete(p);
  heldOn.delete(p);
  trail.delete(p);
  marketNet.delete(p);
  marketFare.delete(p);
  if (p instanceof IntercityApi) { marketOn.delete(p); marketSt.delete(p); sharedMkt.delete(p); sharedTrail.delete(p); }
}
