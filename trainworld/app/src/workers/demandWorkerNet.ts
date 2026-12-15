// Network comparison, fare diffing, route-node remapping and edit classification for the demand worker (T-2374).

import { IntercityApi } from "../wasm/demand/sim";
import { PERIODS, TIMES_PER_STOP } from "../game/periods";
import type { DemandNetwork } from "./demandProtocol";
import { VIEW_TOLERANCE } from "./demandView";
import { capRatio, cityOn, heldOn, marketFare, marketNet, marketOn, marketSt, sharedMkt, sharedTrail, shownIntact, state, trail, windowShown, type FareOf, type NetIds, type PartSum, type Population } from "./demandWorkerState";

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
export function nodeMap(a: NetIds, b: NetIds): Int32Array {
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
 * stop on a run of `WINDOW_EDIT_MIN` or more, or moves a line's run time end to end by this many minutes or more (a
 * faster or slower line). A train-count
 * edit moves run times only here and there (dwell, trains on shared track): 0.2-1.5 minutes on the Asia save's lines,
 * which would otherwise open a window, and a whole solve, for a city line (notes/T-2188.md) */
export const RUN_SHIFT_MIN = 3;

/** T-1735: the stations network `b` changed from `a` (a stop added or dropped there, or a hop's run
 * time changed, or, T-3600, every station of a line whose trains at some level went to or from none),
 * as masks over `b`'s and `a`'s stations; `map` is `nodeMap(a, b)`; `switched`: such a line.
 * `minutes`: the longest run between a line's first and last changed stops, the window's reach (a
 * pair goes out of its way for a new service only about as far as the service itself goes) */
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
    for (const [l, [i, j]] of spans) { let s = 0; for (let k = i; k < j; k++) s += n.times[TIMES_PER_STOP * o[l] + (k - o[l])] || 0; most = Math.max(most, s); }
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

/** T-1733: carry the route-node state kept across solves (`marketOn`, `sharedMkt`, `capRatio`) to a
 * new network; without both networks' ids it is dropped */
export function remapKept(next: NetIds | null) {
  const prev = lastNet;
  lastNet = next;
  netBefore = prev;
  if (!prev || !next) { marketOn.clear(); marketSt.clear(); sharedMkt.clear(); sharedTrail.clear(); capRatio.clear(); marketNet.clear(); return; }
  const same = prev.lines.join("\n") === next.lines.join("\n") && prev.stations.join("\n") === next.stations.join("\n")
    && prev.lineN.length === next.lineN.length && prev.lineN.every((v, k) => v === next.lineN[k]) && prev.stops.length === next.stops.length && prev.stops.every((v, k) => v === next.stops[k]);
  if (same) return;
  const map = nodeMap(prev, next), N0 = map.length, N1 = 2 * next.stops.length;
  for (const [p, g] of marketOn) marketOn.set(p, g.map((v) => (v === NONE || map[v] < 0 ? NONE : map[v])));
  const move = (t: PartSum): PartSum => {
    const out = t instanceof Float64Array ? new Float64Array(3 * N1) : new Float32Array(3 * N1);
    for (let k = 0; k < N0; k++) { const m = map[k]; if (m >= 0) for (let b = 0; b < 3; b++) out[b * N1 + m] = t[b * N0 + k]; }
    return out;
  };
  for (const [p, list] of sharedMkt) sharedMkt.set(p, list.map((t) => t && move(t)));
  for (const [p, list] of sharedTrail) sharedTrail.set(p, list.map((rs) => rs?.map(move)));
  for (const [sig, list] of capRatio) capRatio.set(sig, list.map((r) => {
    if (!r) return r;
    const idx: number[] = [], v: number[] = [];
    for (let i = 0; i < r.idx.length; i++) { const b = Math.floor(r.idx[i] / N0), m = map[r.idx[i] % N0]; if (m >= 0) { idx.push(b * N1 + m); v.push(r.v[i]); } }
    return idx.length ? { idx: Uint32Array.from(idx), v: Float32Array.from(v) } : null;
  }));
}

/** T-1733: a population set on a network again no longer holds what it solved */
export function disturbed(p: Population) {
  cityOn.delete(p);
  heldOn.delete(p);
  trail.delete(p);
  marketNet.delete(p);
  marketFare.delete(p);
  shownIntact.delete(p);
  if (p instanceof IntercityApi) { marketOn.delete(p); marketSt.delete(p); sharedMkt.delete(p); sharedTrail.delete(p); windowShown.delete(p); }
}
