// T-3360: a network of buses and ferries with no rail near it (docs/ui-diagram.md "Buses and ferries"). Near rail, buses
// and ferries are drawn thin into the rail lines' layout and pull on nothing (thin.ts); with no rail near, nothing would
// lay them out, so here they make a graph of their own and are laid out as rail lines are, drawn thin. Its nodes are
// their stops (a station's stops one node per complex), each line its stops in order.

import { kAtY, simplifyLine, toLocal, toMerc01, worldsEast, type Anchor } from "../map/geo";
import { boxHolds, lonGap } from "../game/frame";
import { graphAnchor } from "./regions";
import { cutOf, type DiagramGraph, type DiagramLine } from "./graph";

/** a bus or ferry stop within this many degrees of a rail region's stations' box goes with that region (thin.ts) */
const THIN_BOX_PAD = 0.05;
type LngLat = { lng: number; lat: number };
/** whether a bus or ferry stop goes with the region whose stations' box (west, south, east, north, degrees) this is */
export const stopNear = (s: LngLat, b: readonly number[]): boolean =>
  boxHolds([b[0] - THIN_BOX_PAD, b[1] - THIN_BOX_PAD, b[2] + THIN_BOX_PAD, b[3] + THIN_BOX_PAD], s.lng, s.lat);

/** the index in a route (longitude, latitude pairs) of the point nearest a stop, from index `from` on */
export function routeVertex(routeLL: readonly number[], s: LngLat, from: number): number {
  let best = Infinity, bi = from;
  for (let i = from; i + 1 < routeLL.length; i += 2) {
    const d = lonGap(s.lng, routeLL[i]) ** 2 + (routeLL[i + 1] - s.lat) ** 2;
    if (d < best) (best = d), (bi = i);
  }
  return bi;
}

/** A line's route and stops (mercator x, y pairs) beside a region with its middle at longitude `mid`. A ferry can be longer
 * than half the world, so each point lies the short way from the one before, and the whole line where its stop `home`, the
 * one in the region, is nearest the middle. */
export function lineBeside(routeLL: readonly number[], stops: readonly LngLat[], home: number, mid: number): { route: Float64Array; stops: Float64Array } {
  const route = new Float64Array(routeLL.length), at = new Float64Array(stops.length * 2);
  let w = Infinity, e = -Infinity;
  for (let i = 0; i + 1 < route.length; i += 2) {
    const [x, y] = toMerc01(routeLL[i], routeLL[i + 1]);
    route[i] = i ? x + worldsEast(route[i - 2], x) : x;
    route[i + 1] = y;
    (w = Math.min(w, route[i])), (e = Math.max(e, route[i]));
  }
  stops.forEach((s, i) => {
    const [x, y] = toMerc01(s.lng, s.lat);
    at[2 * i] = w <= e ? x + worldsEast((w + e) / 2, x) : x;
    at[2 * i + 1] = y;
  });
  const east = worldsEast(toMerc01(mid, 0)[0], at[2 * home]);
  if (east) for (const a of [route, at]) for (let i = 0; i < a.length; i += 2) a[i] += east;
  return { route, stops: at };
}

/** a bus or ferry line as the clock worker has it (protocol.ts `ClockLine` with its `bus` row) */
export interface BusLineIn {
  id: number;
  colour: string;
  bus?: { routeLL: number[]; stops: { id: number; lng: number; lat: number; station: number }[]; ferry?: unknown };
  /** T-3409: a run cut to the chosen cities (cut.ts) */
  from?: number;
  cutA?: [number, number];
  cutB?: [number, number];
}

const NO_COMPLEX = 0xffffffff;
/** a hop's route kept to within this of the ground's, metres */
const HOP_TOL_M = 15;

/** whether any of a line's stops goes with one of the regions whose boxes these are */
export const stopsIn = (l: BusLineIn, boxes: readonly (readonly number[])[]): boolean =>
  !!l.bus?.stops.some((s) => boxes.some((b) => stopNear(s, b)));

/** The graph of bus and ferry lines `lines`, places from anchor `at`; `complexOf` each node's complex (stations). */
export function busGraph(lines: readonly BusLineIn[], complexOf: Uint32Array, at: Anchor): DiagramGraph {
  const idOf = new Map<string, number>(), keys: number[] = [], sx: number[] = [], sy: number[] = [], cnt: number[] = [];
  const nodeOf = (s: { id: number; lng: number; lat: number; station: number }): number => {
    const st = s.station, c = st >= 0 && st < complexOf.length ? complexOf[st] : NO_COMPLEX;
    const name = st >= 0 ? (c !== NO_COMPLEX ? `c${c}` : `s${st}`) : `b${s.id}`, key = st >= 0 ? st : s.id;
    let g = idOf.get(name);
    if (g === undefined) idOf.set(name, (g = keys.length)), keys.push(key), sx.push(0), sy.push(0), cnt.push(0);
    else if (key < keys[g]) keys[g] = key;
    const [x, y] = toLocal(s.lng, s.lat, at);
    (sx[g] += x), (sy[g] += y), cnt[g]++;
    return g;
  };
  type Out = { l: BusLineIn; chain: number[]; cuts: number[] };
  const outs: Out[] = [];
  for (const l of [...lines].sort((a, b) => a.id - b.id)) {
    const b = l.bus;
    if (!b || b.stops.length < 2) continue;
    // each stop's place along the route, found from the last one's on
    const chain: number[] = [], cuts: number[] = [];
    let from = 0;
    for (const s of b.stops) {
      const g = nodeOf(s);
      from = routeVertex(b.routeLL, s, from);
      if (chain.length && chain[chain.length - 1] === g) continue;
      chain.push(g), cuts.push(from);
    }
    if (chain.length >= 2) outs.push({ l, chain, cuts });
  }
  const n = keys.length;
  let mx = 0, my = 0;
  const px = new Float64Array(n), py = new Float64Array(n);
  for (let i = 0; i < n; i++) (px[i] = sx[i] / cnt[i]), (py[i] = sy[i] / cnt[i]), (mx += px[i]), (my += py[i]);
  mx /= Math.max(1, n);
  my /= Math.max(1, n);
  const k = kAtY(my, at);
  // nodes numbered in order of their keys, as the rail graph's are
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => keys[a] - keys[b]), renum = new Int32Array(n);
  order.forEach((g, i) => (renum[g] = i));
  const key = new Int32Array(n), x = new Float64Array(n), y = new Float64Array(n);
  order.forEach((g, i) => ((key[i] = keys[g]), (x[i] = (px[g] - mx) / k), (y[i] = -(py[g] - my) / k)));
  const dl: DiagramLine[] = outs.map(({ l, chain }) => ({ id: l.id, colour: l.colour.toLowerCase(), ...(l.bus!.ferry ? { ferry: true } : { bus: true }), chain: Int32Array.from(chain, (g) => renum[g]), stop: new Uint8Array(chain.length).fill(1), ...cutOf(l) }));
  // edges, each line its own stroke; each edge's route as the first line on it runs it
  const em = new Map<number, number[]>(), hops = new Map<number, number[]>();
  dl.forEach((l, li) => {
    const { l: src, cuts } = outs[li], ll = src.bus!.routeLL;
    for (let i = 1; i < l.chain.length; i++) {
      const a = Math.min(l.chain[i - 1], l.chain[i]), b = Math.max(l.chain[i - 1], l.chain[i]), kk = a * n + b;
      let v = em.get(kk);
      if (!v) em.set(kk, (v = []));
      if (v[v.length - 1] !== li) v.push(li);
      if (hops.has(kk)) continue;
      const p: number[] = [];
      const i0 = Math.min(cuts[i - 1], cuts[i]), i1 = Math.max(cuts[i - 1], cuts[i]);
      for (let q = i0; q <= i1; q += 2) {
        const [qx, qy] = toLocal(ll[q], ll[q + 1], at);
        p.push((qx - mx) / k, -(qy - my) / k);
      }
      if (p.length < 4) continue;
      const fwd = l.chain[i - 1] === a ? cuts[i - 1] <= cuts[i] : cuts[i - 1] > cuts[i];
      if (!fwd) for (let s = 0, t = p.length - 2; s < t; s += 2, t -= 2) [p[s], p[s + 1], p[t], p[t + 1]] = [p[t], p[t + 1], p[s], p[s + 1]];
      hops.set(kk, simplifyLine(p, HOP_TOL_M));
    }
  });
  const ek = [...em.keys()].sort((a, b) => a - b);
  const ea = new Int32Array(ek.length), eb = new Int32Array(ek.length), first = new Int32Array(ek.length + 1), on: number[] = [];
  const hopAt = new Int32Array(ek.length + 1), hp: number[] = [];
  ek.forEach((kk, e) => {
    (ea[e] = Math.floor(kk / n)), (eb[e] = kk % n), (first[e] = on.length);
    on.push(...em.get(kk)!);
    const h = hops.get(kk);
    if (h) hp.push(...h);
    hopAt[e + 1] = hp.length / 2;
  });
  first[ek.length] = on.length;
  return { key, x, y, lines: dl, ea, eb, first, on: Int32Array.from(on), stroke: Int32Array.from(on), mid: [mx, my], origin: [at.lng, at.lat], k, hop: Float32Array.from(hp), hopAt };
}

/** T-3947: merge bus lines into a rail region's graph so they are laid out together on the rubber sheet.
 * Existing rail nodes keep their indices and keys; bus stops at a rail station (or in a bus place holding one)
 * join that station's node; bus-only stops/places get negative keys `-(minStopId + 1)` so they never collide with
 * rail station ids. Existing rail edges keep their strokes and hop polylines. */
export function mergeBuses(
  g: DiagramGraph,
  runs: readonly BusLineIn[],
  cx: { of: ReadonlyMap<string, number>; members: ReadonlyMap<number, readonly string[]> },
  busPlaceOf?: ReadonlyMap<number, number>,
  busPlaceStations?: readonly (readonly string[])[],
): DiagramGraph {
  if (!runs.length) return g;
  const n0 = g.key.length, at = graphAnchor(g), [mx, my] = g.mid, k = g.k;
  /** station id -> existing rail node index */
  const stationNode = new Map<string, number>();
  for (let i = 0; i < n0; i++) {
    if (g.key[i] < 0) continue;
    const id = String(g.key[i]), c = cx.of.get(id);
    for (const m of (c === undefined ? undefined : cx.members.get(c)) ?? [id]) stationNode.set(m, i);
  }
  const newIdOf = new Map<string, number>(), newKeys: number[] = [], sx: number[] = [], sy: number[] = [], cnt: number[] = [];
  const addNew = (tag: string, key: number, lng: number, lat: number): number => {
    let idx = newIdOf.get(tag);
    if (idx === undefined) newIdOf.set(tag, (idx = newKeys.length)), newKeys.push(key), sx.push(0), sy.push(0), cnt.push(0);
    else if (key >= 0 ? key < newKeys[idx] : key > newKeys[idx]) newKeys[idx] = key; // lowest positive station id, or lowest stop id (least negative)
    const [lx, ly] = toLocal(lng, lat, at);
    (sx[idx] += (lx - mx) / k), (sy[idx] += -(ly - my) / k), cnt[idx]++;
    return n0 + idx;
  };
  const nodeOf = (s: { id: number; lng: number; lat: number; station: number }): number => {
    if (s.station >= 0) {
      const hit = stationNode.get(String(s.station));
      if (hit !== undefined) return hit;
    }
    const pi = busPlaceOf?.get(s.id);
    if (pi !== undefined) {
      for (const stId of busPlaceStations?.[pi] ?? []) {
        const hit = stationNode.get(stId);
        if (hit !== undefined) return hit;
      }
      if (s.station < 0) return addNew(`p${pi}`, -(s.id + 1), s.lng, s.lat);
    }
    if (s.station >= 0) {
      const c = cx.of.get(String(s.station));
      return addNew(c !== undefined ? `c${c}` : `s${s.station}`, s.station, s.lng, s.lat);
    }
    return addNew(`b${s.id}`, -(s.id + 1), s.lng, s.lat);
  };
  type Out = { l: BusLineIn; chain: number[]; cuts: number[] };
  const outs: Out[] = [];
  const sorted = [...runs].sort((a, b) => a.id - b.id || (a.from ?? -1) - (b.from ?? -1));
  for (const l of sorted) {
    const b = l.bus;
    if (!b || b.stops.length < 2) continue;
    const chain: number[] = [], cuts: number[] = [];
    let from = 0;
    for (const s of b.stops) {
      const gi = nodeOf(s);
      from = routeVertex(b.routeLL, s, from);
      if (chain.length && chain[chain.length - 1] === gi) continue;
      chain.push(gi), cuts.push(from);
    }
    if (chain.length >= 2) outs.push({ l, chain, cuts });
  }
  if (!outs.length) return g;
  const nNew = newKeys.length, n = n0 + nNew;
  // sort new nodes by key for determinism, keeping rail nodes 0..n0-1 unchanged
  const order = Array.from({ length: nNew }, (_, i) => i).sort((a, b) => newKeys[a] - newKeys[b]);
  const renum = new Int32Array(nNew);
  order.forEach((idx, i) => (renum[idx] = n0 + i));
  const mapNode = (u: number) => (u < n0 ? u : renum[u - n0]);
  const key = new Int32Array(n), x = new Float64Array(n), y = new Float64Array(n);
  key.set(g.key), x.set(g.x), y.set(g.y);
  order.forEach((idx, i) => ((key[n0 + i] = newKeys[idx]), (x[n0 + i] = sx[idx] / cnt[idx]), (y[n0 + i] = sy[idx] / cnt[idx])));
  const busLines: DiagramLine[] = outs.map(({ l, chain }) => ({
    id: l.id, colour: l.colour.toLowerCase(), ...(l.bus!.ferry ? { ferry: true } : { bus: true }),
    chain: Int32Array.from(chain, mapNode), stop: new Uint8Array(chain.length).fill(1), ...cutOf(l),
  }));
  const lines = [...g.lines, ...busLines];
  const em = new Map<number, { on: number[]; stroke: number[]; hop?: ArrayLike<number> }>();
  for (let e = 0; e < g.ea.length; e++) {
    const kk = g.ea[e] * n + g.eb[e];
    const on: number[] = [], stroke: number[] = [];
    for (let q = g.first[e]; q < g.first[e + 1]; q++) on.push(g.on[q]), stroke.push(g.stroke[q]);
    const hop = g.hop && g.hopAt && g.hopAt[e + 1] > g.hopAt[e] ? g.hop.subarray(g.hopAt[e] * 2, g.hopAt[e + 1] * 2) : undefined;
    em.set(kk, { on, stroke, hop });
  }
  const L0 = g.lines.length;
  busLines.forEach((l, bi) => {
    const li = L0 + bi, { l: src, cuts } = outs[bi], ll = src.bus!.routeLL;
    for (let i = 1; i < l.chain.length; i++) {
      const a = Math.min(l.chain[i - 1], l.chain[i]), b = Math.max(l.chain[i - 1], l.chain[i]), kk = a * n + b;
      let entry = em.get(kk);
      if (!entry) em.set(kk, (entry = { on: [], stroke: [] }));
      if (!entry.on.includes(li)) entry.on.push(li), entry.stroke.push(li);
      if (entry.hop) continue;
      const p: number[] = [];
      const i0 = Math.min(cuts[i - 1], cuts[i]), i1 = Math.max(cuts[i - 1], cuts[i]);
      for (let q = i0; q <= i1; q += 2) {
        const [qx, qy] = toLocal(ll[q], ll[q + 1], at);
        p.push((qx - mx) / k, -(qy - my) / k);
      }
      if (p.length < 4) continue;
      const fwd = l.chain[i - 1] === a ? cuts[i - 1] <= cuts[i] : cuts[i - 1] > cuts[i];
      if (!fwd) for (let s = 0, t = p.length - 2; s < t; s += 2, t -= 2) [p[s], p[s + 1], p[t], p[t + 1]] = [p[t], p[t + 1], p[s], p[s + 1]];
      entry.hop = simplifyLine(p, HOP_TOL_M);
    }
  });
  const ek = [...em.keys()].sort((a, b) => a - b);
  const ea = new Int32Array(ek.length), eb = new Int32Array(ek.length), first = new Int32Array(ek.length + 1);
  const on: number[] = [], stroke: number[] = [], hopAt = new Int32Array(ek.length + 1), hp: number[] = [];
  ek.forEach((kk, e) => {
    (ea[e] = Math.floor(kk / n)), (eb[e] = kk % n), (first[e] = on.length);
    const entry = em.get(kk)!;
    on.push(...entry.on), stroke.push(...entry.stroke);
    if (entry.hop) for (let q = 0; q < entry.hop.length; q++) hp.push(entry.hop[q]);
    hopAt[e + 1] = hp.length / 2;
  });
  first[ek.length] = on.length;
  return { key, x, y, lines, ea, eb, first, on: Int32Array.from(on), stroke: Int32Array.from(stroke), mid: g.mid, origin: g.origin, k, hop: Float32Array.from(hp), hopAt };
}
