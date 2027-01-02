// T-326: the network split into clusters that share no rider. A cluster is the populations (city
// packs, the regional market) and the stations and lines they can reach, joined by lines, station
// complexes and stations close enough to walk between. A cluster's figures depend only on its own
// lines and populations, so each is solved on its own sub-network, and one whose sub-network has
// not changed keeps its result (docs/demand-runtime.md "Clusters"). Reach is judged generously: joining two
// clusters that share nothing costs only time, splitting two that share riders would change figures.

import { CITIES, worldToCity, worldToLonLat, zoneBox, zonesNearBox, type CityId } from "../game/cities";
import { PERIODS, TIMES_PER_STOP } from "../game/periods";
import { curveKnots, perStopFare, transferFare } from "../game/fareCurve";
import { chargedPrices } from "../game/fareZones";
import { M_PER_DEG } from "../game/frame";
import type { DemandNetwork } from "./demandProtocol";

/** Each demand level's index among a line's run times and trains an hour */
export const LEVEL = { high: 0, medium: 1, low: 2 } as const;

/** A city reaches a station within this of its cells' bounding box: past the 4 km walk and the
 * 15 km ride from a home's group centre (`ride_max_m`, up to about 9 km off the cell). */
const CITY_REACH_M = 30_000;
/** T-396: the regional market reaches a station within this of a market zone's registry box: its
 * sites are the zones' cells, inside the boxes, and its rides reach about 17 km. */
const MARKET_REACH_M = 30_000;
/** Stations this close are joined: platforms merged into one demand station (100 m) and walking
 * transfers (300 m) lie well inside it. */
const JOIN_M = 1_000;

const MARKET_BOXES = CITIES.map((c) => [c.id, zoneBox(c)] as const);

/** T-396, T-377: the zones whose market riders can use a station at (lon, lat): within
 * `MARKET_REACH_M` of the zone's box. What opens a zone's market pack (workers/demandClient.ts). */
export function marketZonesNear(lon: number, lat: number): CityId[] {
  const dy = MARKET_REACH_M / M_PER_DEG, dx = dy / Math.cos((lat * Math.PI) / 180);
  // T-1008: the boxes near the place only (every station asks, for every network)
  return zonesNearBox(lon - dx, lat - dy, lon + dx, lat + dy).map((i) => MARKET_BOXES[i]).filter(([, [w, s, e, n]]) => lon >= w - dx && lon <= e + dx && lat >= s - dy && lat <= n + dy).map(([id]) => id);
}

export interface Cluster {
  /** the job's cities in it, in the order given */
  cities: CityId[];
  /** the regional market's riders can reach it */
  market: boolean;
  /** T-409: the market's 6 km zones (their world ids, T-377) whose stations are in it, ascending,
   * joined by commas (the market's part for this cluster is kept by it); "" for the market no
   * station reaches */
  marketKey: string;
  /** its own network: the cluster's stations (ascending snapshot order) and lines (snapshot order) */
  net: DemandNetwork;
  /** its lines' indices in the whole network (ascending) */
  lines: Uint32Array;
  /** snapshot station -> station of `net`, or -1 */
  stLocal: Int32Array;
  /** route node of `net` -> route node of the whole network */
  nodeGlobal: Uint32Array;
  /** everything its result depends on, so an unchanged cluster can keep its result */
  sig: string;
  /** T-1862: `sig` less the service values (run times, trains an hour, span, gaps, stayS) */
  shape: string;
  /** T-124: per period, everything that period's result depends on: `sig` less the other demand
   * levels' run times and trains an hour */
  psig: string[];
}

/** A city's cells' bounding box in its own frame: west, south, east, north metres (null: no cells). */
export type Box = [number, number, number, number] | null;

export function cellBox(xy: ArrayLike<number>): Box {
  if (xy.length < 2) return null;
  const b: [number, number, number, number] = [Infinity, Infinity, -Infinity, -Infinity];
  for (let k = 0; k < xy.length; k += 2) {
    const x = xy[k], y = xy[k + 1];
    if (x < b[0]) b[0] = x;
    if (y < b[1]) b[1] = y;
    if (x > b[2]) b[2] = x;
    if (y > b[3]) b[3] = y;
  }
  return b;
}

/** FNV-1a over the bytes of each array, two seeds: a 64-bit key. */
function hashOf(parts: (ArrayBufferView | string)[]): string {
  let h1 = 0x811c9dc5, h2 = 0x01000193 ^ 0x5bd1e995;
  for (const p of parts) {
    const b = typeof p === "string" ? new TextEncoder().encode(p) : new Uint8Array(p.buffer, p.byteOffset, p.byteLength);
    for (let k = 0; k < b.length; k++) {
      h1 = Math.imul(h1 ^ b[k], 0x01000193);
      h2 = Math.imul(h2 ^ b[k], 0x5bd1e995) ^ (h2 >>> 15);
    }
    h1 = Math.imul(h1 ^ 0xff, 0x01000193);
  }
  return (h1 >>> 0).toString(16) + (h2 >>> 0).toString(16);
}

/**
 * The network's clusters, each holding at least one population. `oneMarket` joins the
 * market's zones into one node. Lines and stations no population can
 * reach belong to no cluster: nobody rides them, so their figures are zero.
 */
export function splitClusters(n: DemandNetwork, cities: { id: CityId; box: Box }[], marketZones: Float64Array | null, rounds: number, oneMarket = false): Cluster[] {
  const market = !!marketZones;
  const S = n.stXY.length / 2, L = n.lineN.length, P = cities.length;
  // (each cluster's run times and trains an hour are cut out period by period; the sim's older layout of three rows,
  // which `per_period` still takes, would hand a cluster another line's, T-4707)
  if (n.times.length !== TIMES_PER_STOP * n.stops.length || n.tph.length !== PERIODS.length * L) throw new Error(`demand network: ${n.times.length} run times and ${n.tph.length} trains an hour for ${L} lines of ${n.stops.length} stops, not ${TIMES_PER_STOP} a stop and ${PERIODS.length} a line`); // i18n-ignore
  const lineOff = lineOffsets(n);
  // T-377: per open 6 km zone its world id, then its sites' box in degrees (`IntercityApi.zone_boxes`)
  const M = marketZones ? marketZones.length / 5 : 0;
  const parent = new Int32Array(S + P + Math.max(M, 1)).map((_, i) => i);
  const find = (i: number) => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  const join = (a: number, b: number) => {
    const ra = find(a), rb = find(b);
    if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb);
  };
  // T-409: one node per zone of the market (`IntercityApi.zone_boxes`, its 6 km zones), joined to
  // the stations within `MARKET_REACH_M` of its sites: every station in its access lists. So every
  // zone's stations are in one cluster, and the market's pairs split by cluster exactly
  const MARKET = S + P;
  for (let l = 0; l < L; l++) for (let k = lineOff[l] + 1; k < lineOff[l + 1]; k++) join(n.stops[k - 1], n.stops[k]);
  // T-3348: a way back's platform beside a stop is the line's too
  if (n.back) for (let k = 0; k < n.stops.length; k++) join(n.stops[k], n.back[k]);
  if (n.complex && n.complex.length === S) {
    const first = new Map<number, number>();
    for (let s = 0; s < S; s++) {
      const f = first.get(n.complex[s]);
      if (f === undefined) first.set(n.complex[s], s);
      else join(f, s);
    }
  }
  const grid = new Map<string, number[]>();
  const key = (gx: number, gy: number) => `${gx},${gy}`;
  for (let s = 0; s < S; s++) {
    const gx = Math.floor(n.stXY[2 * s] / JOIN_M), gy = Math.floor(n.stXY[2 * s + 1] / JOIN_M);
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      for (const t of grid.get(key(gx + dx, gy + dy)) ?? []) {
        if (Math.hypot(n.stXY[2 * s] - n.stXY[2 * t], n.stXY[2 * s + 1] - n.stXY[2 * t + 1]) <= JOIN_M) join(s, t);
      }
    }
    const k = key(gx, gy);
    const cell = grid.get(k);
    if (cell) cell.push(s);
    else grid.set(k, [s]);
  }
  cities.forEach(({ id, box }, i) => {
    if (box) for (let s = 0; s < S; s++) if (cityReaches(n, s, id, box)) join(s, S + i);
  });
  if (marketZones && S) {
    // a grid of `GD` degrees; each zone's box widened by the reach at its own latitude
    const GD = 0.5, dyR = MARKET_REACH_M / M_PER_DEG, cells = new Map<string, number[]>();
    const pad = (z: number) => {
      const lat = Math.min(85, Math.max(Math.abs(marketZones[5 * z + 2]), Math.abs(marketZones[5 * z + 4])));
      return [dyR / Math.cos((lat * Math.PI) / 180), dyR];
    };
    for (let z = 0; z < M; z++) {
      const [w, so, e, no] = marketZones.subarray(5 * z + 1, 5 * z + 5);
      if (!(w <= e)) continue;
      const [dx, dy] = pad(z);
      for (let gx = Math.floor((w - dx) / GD); gx <= Math.floor((e + dx) / GD); gx++) for (let gy = Math.floor((so - dy) / GD); gy <= Math.floor((no + dy) / GD); gy++) {
        const k = `${gx},${gy}`, c = cells.get(k);
        if (c) c.push(z); else cells.set(k, [z]);
      }
    }
    for (let s = 0; s < S; s++) {
      const [x, y] = worldToLonLat(n.stXY[2 * s], n.stXY[2 * s + 1]);
      for (const z of cells.get(`${Math.floor(x / GD)},${Math.floor(y / GD)}`) ?? []) {
        const b = 5 * z, [dx, dy] = pad(z);
        if (x >= marketZones[b + 1] - dx && x <= marketZones[b + 3] + dx && y >= marketZones[b + 2] - dy && y <= marketZones[b + 4] + dy) join(s, MARKET + z);
      }
    }
  }
  // `oneMarket`: the market's zones as one node
  if (oneMarket) for (let k = 1; k < M; k++) join(MARKET, MARKET + k);
  // the clusters, in the order of their first population
  const byRoot = new Map<number, { cities: CityId[]; market: boolean; zones: number[] }>();
  const of = (r: number) => {
    let c = byRoot.get(r);
    if (!c) byRoot.set(r, (c = { cities: [], market: false, zones: [] }));
    return c;
  };
  cities.forEach(({ id }, i) => of(find(S + i)).cities.push(id));
  if (market) {
    // a market zone no station reaches is in no cluster (its pairs carry no rail trip); if none
    // is reached, the market is a cluster of its own with no lines
    const railed = new Set<number>();
    for (let s = 0; s < S; s++) railed.add(find(s));
    let any = false;
    for (let z = 0; z < M; z++) {
      const r = find(MARKET + z);
      if (!railed.has(r)) continue;
      const c = of(r);
      c.market = true;
      c.zones.push(marketZones![5 * z]);
      any = true;
    }
    if (!any) of(find(MARKET)).market = true;
  }
  const out: Cluster[] = [];
  for (const [root, c] of byRoot) {
    const stations: number[] = [];
    for (let s = 0; s < S; s++) if (find(s) === root) stations.push(s);
    const lines: number[] = [];
    for (let l = 0; l < L; l++) if (n.lineN[l] > 0 && find(n.stops[lineOff[l]]) === root) lines.push(l);
    out.push(subNetwork(n, lineOff, c.cities, c.market, c.zones.sort((a, b) => a - b).join(","), stations, lines, rounds));
  }
  return out;
}

/**
 * T-756: a population's own network inside its cluster (notes/T-756.md). Each of the cluster's
 * lines with a stop it reaches runs from the stop before its first such stop to the stop after its
 * last (all stops between kept, so no rider changes trains where a line leaves the reach and comes
 * back); the stops outside are only those pads, which no rider of the population boards at.
 */
export interface PopView {
  net: DemandNetwork;
  /** snapshot station -> station of `net`, or -1 */
  stLocal: Int32Array;
  /** route node of `net` -> route node of the whole network */
  nodeGlobal: Uint32Array;
  /** route nodes of `net` that start a run at a pad: their boardings in the crowding input are the
   * riders already aboard there (the whole line's load on the hop leaving it), as the left-behind
   * model, which runs each train from its first stop, needs */
  pads: Uint32Array;
}

/** The view of a population that solves on its whole cluster (the market). */
export function clusterView(c: Cluster): PopView {
  return { net: c.net, stLocal: c.stLocal, nodeGlobal: c.nodeGlobal, pads: new Uint32Array(0) };
}

/** T-756: the snapshot stations a city reaches (`CITY_REACH_M` of its cells' box), 1 each. */
export function cityReach(n: DemandNetwork, id: CityId, box: Box): Uint8Array {
  const S = n.stXY.length / 2, out = new Uint8Array(S);
  if (box) for (let s = 0; s < S; s++) if (cityReaches(n, s, id, box)) out[s] = 1;
  return out;
}

/** Station `s` within `CITY_REACH_M` of city `id`'s cells' box (its own frame). */
function cityReaches(n: DemandNetwork, s: number, id: CityId, box: [number, number, number, number]): boolean {
  const p = worldToCity(n.stXY[2 * s], n.stXY[2 * s + 1], id);
  return p.x >= box[0] - CITY_REACH_M && p.x <= box[2] + CITY_REACH_M && p.y >= box[1] - CITY_REACH_M && p.y <= box[3] + CITY_REACH_M;
}

/** Each line's first stop in `stops`, then the stop count. */
function lineOffsets(n: DemandNetwork): Uint32Array {
  const off = new Uint32Array(n.lineN.length + 1);
  for (let l = 0; l < n.lineN.length; l++) off[l + 1] = off[l] + n.lineN[l];
  return off;
}

/** `stations` (whole-network indices, ascending) as a network of their own: each one's index there
 * (-1 for the rest), positions, and complexes numbered by their first station here (the numbers
 * carry no meaning past equality). */
function stationsOf(n: DemandNetwork, stations: number[]): { stLocal: Int32Array; stXY: Float32Array; complex: Uint32Array } {
  const S = n.stXY.length / 2;
  const stLocal = new Int32Array(S).fill(-1);
  stations.forEach((s, i) => (stLocal[s] = i));
  const stXY = new Float32Array(2 * stations.length);
  stations.forEach((s, i) => { stXY[2 * i] = n.stXY[2 * s]; stXY[2 * i + 1] = n.stXY[2 * s + 1]; });
  let complex = new Uint32Array(0);
  if (n.complex && n.complex.length === S) {
    const first = new Map<number, number>();
    complex = Uint32Array.from(stations, (s, i) => {
      const f = first.get(n.complex[s]);
      if (f !== undefined) return f;
      first.set(n.complex[s], i);
      return i;
    });
  }
  return { stLocal, stXY, complex };
}

/** T-756: the network of a population reaching the stations marked in `reach`, over the cluster's lines. */
export function reachView(n: DemandNetwork, c: Cluster, reach: Uint8Array): PopView {
  const lineOff = lineOffsets(n);
  const spans: [number, number, number][] = [];
  for (const l of c.lines) {
    const m = n.lineN[l], g = lineOff[l];
    let a = -1, b = -1;
    for (let k = 0; k < m; k++) if (reach[n.stops[g + k]]) { if (a < 0) a = k; b = k; }
    if (a < 0) continue;
    a = Math.max(0, a - 1); b = Math.min(m - 1, b + 1);
    if (b > a) spans.push([l, a, b]);
  }
  const S = n.stXY.length / 2, used = new Uint8Array(S);
  for (const [l, a, b] of spans) for (let k = a; k <= b; k++) { used[n.stops[lineOff[l] + k]] = 1; if (n.back) used[n.back[lineOff[l] + k]] = 1; }
  const stations: number[] = [];
  for (let s = 0; s < S; s++) if (used[s]) stations.push(s);
  const { stLocal, stXY, complex } = stationsOf(n, stations);
  const nStops = spans.reduce((t, [, a, b]) => t + b - a + 1, 0);
  const lineN = Uint32Array.from(spans, ([, a, b]) => b - a + 1);
  const stops = new Uint32Array(nStops), times = new Float32Array(TIMES_PER_STOP * nStops), hopKm = new Float32Array(2 * nStops);
  const tph = new Float32Array(PERIODS.length * spans.length), cars = new Float32Array(spans.length);
  const nodeGlobal = new Uint32Array(2 * nStops), pads: number[] = [];
  const back = n.back ? new Uint32Array(nStops) : null;
  let o = 0;
  spans.forEach(([l, a, b], i) => {
    const m = n.lineN[l], g = lineOff[l], p = b - a + 1;
    for (let k = 0; k < p; k++) stops[o + k] = stLocal[n.stops[g + a + k]];
    if (back) for (let k = 0; k < p; k++) back[o + k] = stLocal[n.back![g + a + k]];
    for (let r = 0; r < TIMES_PER_STOP; r++) {
      times.set(n.times.subarray(TIMES_PER_STOP * g + r * m + a, TIMES_PER_STOP * g + r * m + b + 1), TIMES_PER_STOP * o + r * p);
      // run 0 ends at the span's last stop, run 1 at its first: zero the hop past the cut so edits
      // past the pad stop don't disturb `viewDiff` or `same_periods`; whole lines keep their stand
      if (a > 0 || b < m - 1) times[TIMES_PER_STOP * o + r * p + (r < PERIODS.length ? p - 1 : 0)] = 0;
    }
    // route nodes: the span's p stops in order, then reversed (the whole line's alike)
    for (let j = 0; j < p; j++) {
      nodeGlobal[2 * o + j] = 2 * g + a + j;
      nodeGlobal[2 * o + p + j] = 2 * g + m + (m - 1 - (b - j));
      hopKm[2 * o + j] = j + 1 < p ? n.hopKm[2 * g + a + j] : 0;
      hopKm[2 * o + p + j] = j + 1 < p ? n.hopKm[2 * g + m + (m - 1 - (b - j))] : 0;
    }
    if (a > 0) pads.push(2 * o);
    if (b < m - 1) pads.push(2 * o + p);
    tph.set(n.tph.subarray(PERIODS.length * l, PERIODS.length * (l + 1)), PERIODS.length * i);
    cars[i] = n.cars[l];
    o += p;
  });
  const at = spans.flatMap(([l, a, b]) => Array.from({ length: b - a + 1 }, (_, k) => lineOff[l] + a + k)), ls = spans.map(([l]) => l);
  const whole = spans.map(([l, a, b]) => a === 0 && b === n.lineN[l] - 1);
  const net: DemandNetwork = { stXY, complex, ...passagesOf(n, stLocal), ...slicedOf(n, ls, at, stations), lineN, stops, ...backOf(back, stops), ...runsOnOf(n, ls, whole), times, tph, cars, fare: n.fare, hopKm, ...fareWOf(n, nodeGlobal), ...fzLinesOf(n, nodeGlobal, hopKm), span: spanOf(n, nodeGlobal), ...gapsOf(n, nodeGlobal, lineN), ...stayOf(n, nodeGlobal, lineN), ...islandsOf(n, nodeGlobal), ...catchesOf(n, at) };
  return { net, stLocal, nodeGlobal, pads: Uint32Array.from(pads) };
}

/** T-1281: the passages (and T-4048 the separated pairs) with both ends among the stations `stLocal`
 * numbers, renumbered by it. */
function passagesOf(n: DemandNetwork, stLocal: Int32Array): { passages?: Uint32Array; apart?: Uint32Array } {
  const local = (flat: Uint32Array | undefined) => {
    const pairs: number[] = [];
    for (let k = 0; k + 1 < (flat?.length ?? 0); k += 2) {
      const a = stLocal[flat![k]], b = stLocal[flat![k + 1]];
      if (a >= 0 && b >= 0) pairs.push(a, b);
    }
    return pairs.length ? Uint32Array.from(pairs) : undefined;
  };
  const passages = local(n.passages), apart = local(n.apart);
  return { ...(passages ? { passages } : {}), ...(apart ? { apart } : {}) };
}

/** T-1464: the bus corridors' stretches of the whole network's stops t, in that order; nothing
 * where none of them has one. */
function catchesOf(n: DemandNetwork, at: number[]): { catchN?: Uint32Array; catchXY?: Float32Array } {
  if (!n.catchN || !n.catchXY) return {};
  const off = new Uint32Array(n.catchN.length + 1);
  for (let k = 0; k < n.catchN.length; k++) off[k + 1] = off[k] + n.catchN[k];
  const catchN = Uint32Array.from(at, (k) => n.catchN![k]);
  if (!catchN.some((c) => c > 0)) return {};
  const xy: number[] = [];
  for (const k of at) for (let i = 2 * off[k]; i < 2 * off[k + 1]; i++) xy.push(n.catchXY[i]);
  return { catchN, catchXY: Float32Array.from(xy) };
}

/** T-1626: the whole network's fare multipliers for the route nodes `nodeGlobal` names, where any is not 1. */
function fareWOf(n: DemandNetwork, nodeGlobal: Uint32Array): { fareW?: Float32Array; baseW?: Float32Array } {
  const pick = (all: Float32Array | undefined) => {
    const w = all && Float32Array.from(nodeGlobal, (r) => all[r]);
    return w?.some((v) => v !== 1) ? w : undefined;
  };
  // T-3578: and the base's
  const fareW = pick(n.fareW), baseW = pick(n.baseW);
  return { ...(fareW ? { fareW } : {}), ...(baseW ? { baseW } : {}) };
}

/** T-3348: a view's run 1 stations, where any differs from its stop */
function backOf(back: Uint32Array | null, stops: Uint32Array): { back?: Uint32Array } {
  return back && back.some((s, k) => s !== stops[k]) ? { back } : {};
}

const NO_ON = 0xffffffff;
/** T-6632: the whole network's carry-on continuations (`n.on`), renumbered to the view's lines; a
 * continuation is kept only where both its line and its target are in the view (and whole, when `whole`
 * is given). Absent when none survives. */
function runsOnOf(n: DemandNetwork, lines: number[], whole?: boolean[]): { on?: Uint32Array } {
  if (!n.on || n.on.length !== 2 * n.lineN.length) return {};
  const local = new Int32Array(n.lineN.length).fill(-1);
  lines.forEach((l, i) => { if (!whole || whole[i]) local[l] = i; });
  const out = new Uint32Array(2 * lines.length).fill(NO_ON);
  let any = false;
  lines.forEach((l, i) => {
    if (whole && !whole[i]) return;
    for (let dir = 0; dir < 2; dir++) {
      const to = n.on![2 * l + dir];
      if (to === NO_ON) continue;
      const tl = local[to >>> 1];
      if (tl >= 0) { out[2 * i + dir] = 2 * tl + (to & 1); any = true; }
    }
  });
  return any ? { on: out } : {};
}

/** The DemandNetwork fields with one flag per line, per stop (as `stops`) or per station, copied to a view
 * from this one list (`slicedOf`): a new such field is added here and in `packService`, nowhere else. A view
 * keeps a field only where any of its flags is set (the solver reads none as all clear). Fields of another
 * shape (route nodes, stretches, pairs) have a helper each. */
export const SLICED = {
  ups: "station", // T-1281, T-3740: upgrades
  wayBack: "station",
  fz: "station", // fare zones
  fareS: "station", // T-6525: per-station rate fare multiple (default 1)
  baseS: "station", // T-6525: per-station base fare multiple (default 1)
  kind: "line",
  streetStops: "stop",
} as const satisfies Partial<Record<keyof DemandNetwork, "line" | "stop" | "station">>;

/** Groups numbered from 0 in the order of their numbers in the whole network, where a group made or gone elsewhere
 * renumbers the rest: a view's keys must not see that, and where stations merge the smallest number wins. */
function ranked(groups: number[]): number[] {
  const rank = new Map([...new Set(groups)].sort((a, b) => a - b).map((g, i) => [g, i]));
  return groups.map((g) => rank.get(g)!);
}

/** The whole network's `SLICED` fields for a view's `lines`, stops `at` (whole-network stop indices, in the view's
 * stop order) and `stations`. An array that is not one per line, stop or station is logged and left out. */
function slicedOf(n: DemandNetwork, lines: number[], at: number[], stations: number[]): Pick<DemandNetwork, keyof typeof SLICED> {
  const out: Record<string, Uint8Array | Uint32Array | Float32Array> = {};
  const size = { line: n.lineN.length, stop: n.stops.length, station: n.stXY.length / 2 };
  for (const [name, kind] of Object.entries(SLICED)) {
    const all = n[name as keyof typeof SLICED];
    if (!all?.length) continue;
    if (all.length !== size[kind]) { console.error(`demand network: ${name} has ${all.length} entries, one per ${kind} wants ${size[kind]}`); continue; }
    const idx = kind === "line" ? lines : kind === "stop" ? at : stations;
    const own = name === "wayBack" ? ranked(idx.map((i) => all[i])) : idx.map((i) => all[i]);
    const none = all instanceof Float32Array ? 1 : 0;
    if (own.every((v) => v === none)) continue;
    out[name] = all instanceof Float32Array ? Float32Array.from(own) : all instanceof Uint8Array ? Uint8Array.from(own) : Uint32Array.from(own);
  }
  return out;
}

/** T-3758: the whole network's distance-fare lines and passed stations for the route nodes `nodeGlobal` names
 * (`hopKm` theirs: a route node with no hop here passes nothing), where any. */
function fzLinesOf(n: DemandNetwork, nodeGlobal: Uint32Array, hopKm: Float32Array): { fzDist?: Uint8Array; fzPassOff?: Uint32Array; fzPass?: Uint32Array } {
  const out: { fzDist?: Uint8Array; fzPassOff?: Uint32Array; fzPass?: Uint32Array } = {};
  if (!n.fz) return out;
  if (n.fzDist) {
    const d = Uint8Array.from(nodeGlobal, (r) => n.fzDist![r]);
    if (d.some((v) => v)) out.fzDist = d;
  }
  if (n.fzPass && n.fzPassOff) {
    const off = new Uint32Array(nodeGlobal.length + 1), codes: number[] = [];
    nodeGlobal.forEach((r, k) => {
      if (hopKm[k] > 0) for (let i = n.fzPassOff![r]; i < n.fzPassOff![r + 1]; i++) codes.push(n.fzPass![i]);
      off[k + 1] = codes.length;
    });
    if (codes.length) { out.fzPassOff = off; out.fzPass = Uint32Array.from(codes); }
  }
  return out;
}

/** T-842: the whole network's span for the route nodes `nodeGlobal` names, period by period. */
function spanOf(n: DemandNetwork, nodeGlobal: Uint32Array): Float32Array {
  return perPeriodNode(n.span, n, nodeGlobal);
}
/** T-4514: the whole network's shared stretches' gaps for the route nodes `nodeGlobal` names, as `spanOf` */
function gapsOf(n: DemandNetwork, nodeGlobal: Uint32Array, lineN: Uint32Array): { gaps?: Float32Array } {
  const g = perPeriodNode(n.gaps, n, nodeGlobal, 1, lineN);
  return g.length ? { gaps: g } : {};
}
/** the whole network's extra stop seconds for the route nodes `nodeGlobal` names, as `spanOf` */
function stayOf(n: DemandNetwork, nodeGlobal: Uint32Array, lineN: Uint32Array): { stayS?: Float32Array } {
  const s = perPeriodNode(n.stayS, n, nodeGlobal, 0, lineN);
  return s.length ? { stayS: s } : {};
}
/** T-3978: the whole network's island platform ids for the route nodes `nodeGlobal` names; absent when all 0 */
function islandsOf(n: DemandNetwork, nodeGlobal: Uint32Array): { islands?: Uint32Array } {
  if (!n.islands) return {};
  const out = Uint32Array.from(nodeGlobal, (r) => n.islands![r]);
  return out.some((v) => v) ? { islands: out } : {};
}
/** a value per period and route node of the whole network, for the route nodes `nodeGlobal` names; empty where all are `none`.
 * `lineN`, for values of the hop leaving a node: `none` at each run's last stop, which has no hop here, so an edit past
 * a view's cut leaves it alone (as its `times`) */
function perPeriodNode(v: Float32Array | undefined, n: DemandNetwork, nodeGlobal: Uint32Array, none = 1, lineN?: Uint32Array): Float32Array {
  const all = 2 * n.stops.length, here = nodeGlobal.length;
  if (!v || v.length !== PERIODS.length * all) return new Float32Array(0);
  const out = new Float32Array(PERIODS.length * here);
  for (let q = 0; q < PERIODS.length; q++) for (let r = 0; r < here; r++) out[q * here + r] = v[q * all + nodeGlobal[r]];
  let end = -1;
  lineN?.forEach((m) => { for (let run = 0; run < 2; run++) { end += m; for (let q = 0; q < PERIODS.length; q++) out[q * here + end] = none; } });
  return out.some((x) => x !== none) ? out : new Float32Array(0);
}

/** everything of a network's fares its riders pay by, as a key */
function fareKey({ fare, fz }: DemandNetwork): string {
  const stop = perStopFare(fare);
  return `${fare.base}|${fare.perKm}|${curveKnots(fare).join(",")}|${JSON.stringify(fare.scales ?? {})}${fare.byCity ? `|c${JSON.stringify(fare.cityScales ?? {})}` : ""}${transferFare(fare) ? `|x${transferFare(fare)}` : ""}${stop ? `|s${stop}` : ""}${fz && fare.zones?.length ? `|z${JSON.stringify(fare.zones.map((a) => [a.id, chargedPrices(fare, a)]))}` : ""}`;
}

/** the optional parts only where there are any, each after its name: two of one shape (passages and separated
 * pairs, T-4048) never read as each other */
function optParts(net: DemandNetwork): (ArrayBufferView | string)[] {
  // the rest go into each signature by their own rules (`periodSigs`, `subNetwork`)
  const { stXY, complex, lineN, stops, times, tph, cars, hopKm, fare, span, gaps, stayS, borders, ...parts } = net;
  const opt = { ups: parts.ups, wayBack: parts.wayBack, passages: parts.passages, apart: parts.apart, catchN: parts.catchN, catchXY: parts.catchXY, fareW: parts.fareW, baseW: parts.baseW, fareS: parts.fareS, baseS: parts.baseS, kind: parts.kind, streetStops: parts.streetStops, back: parts.back, on: parts.on, fz: parts.fz, fzDist: parts.fzDist, fzPassOff: parts.fzPassOff, fzPass: parts.fzPass, islands: parts.islands } satisfies Record<keyof typeof parts, unknown>;
  return Object.entries(opt).flatMap(([k, v]) => (v ? [k, v] : []));
}

/** T-124: per period, a signature of everything `net` gives that period: `head`, and its arrays less the other periods'
 * run times, trains an hour, span, gaps and stayS. Hashed as they go to the sim, never sorted or rounded: the sim keeps a
 * period only where they are equal to the bit (`Service::same_periods`), so equal here must mean kept there. */
export function periodSigs(net: DemandNetwork, head = fareKey(net)): string[] {
  const { stXY, complex, lineN, stops, times, tph, cars, hopKm, span, gaps, stayS } = net;
  const ups = optParts(net), P = PERIODS.length, nr = 2 * stops.length;
  return PERIODS.map((_, q) => {
    // T-3542: the period's own run times and trains an hour
    const lt = new Float32Array(nr), lp = new Float32Array(lineN.length);
    let a = 0;
    lineN.forEach((m, i) => {
      lt.set(times.subarray(TIMES_PER_STOP * a + q * m, TIMES_PER_STOP * a + (q + 1) * m), 2 * a);
      lt.set(times.subarray(TIMES_PER_STOP * a + (P + q) * m, TIMES_PER_STOP * a + (P + q + 1) * m), 2 * a + m);
      lp[i] = tph[P * i + q];
      a += m;
    });
    const sig = hashOf([`${head}|period ${q}`, stXY, complex, ...ups, lineN, stops, lt, lp, cars, hopKm]); // i18n-ignore
    // T-842: its own span, where there is one; T-4514: its own gaps alike
    const own = span?.length ? hashOf([sig, span.subarray(q * nr, (q + 1) * nr)]) : sig;
    const spaced = gaps ? hashOf([own, "gaps", gaps.subarray(q * nr, (q + 1) * nr)]) : own;
    return stayS ? hashOf([spaced, "stayS", stayS.subarray(q * nr, (q + 1) * nr)]) : spaced;
  });
}

function subNetwork(n: DemandNetwork, lineOff: Uint32Array, cities: CityId[], market: boolean, marketKey: string, stations: number[], lines: number[], rounds: number): Cluster {
  const { stLocal, stXY, complex } = stationsOf(n, stations);
  const nStops = lines.reduce((a, l) => a + n.lineN[l], 0);
  const lineN = Uint32Array.from(lines, (l) => n.lineN[l]);
  const stops = new Uint32Array(nStops), times = new Float32Array(TIMES_PER_STOP * nStops), hopKm = new Float32Array(2 * nStops);
  const tph = new Float32Array(PERIODS.length * lines.length), cars = new Float32Array(lines.length);
  const nodeGlobal = new Uint32Array(2 * nStops);
  const back = n.back ? new Uint32Array(nStops) : null;
  let o = 0;
  lines.forEach((l, i) => {
    const m = n.lineN[l], g = lineOff[l];
    for (let k = 0; k < m; k++) stops[o + k] = stLocal[n.stops[g + k]];
    if (back) for (let k = 0; k < m; k++) back[o + k] = stLocal[n.back![g + k]];
    times.set(n.times.subarray(TIMES_PER_STOP * g, TIMES_PER_STOP * (g + m)), TIMES_PER_STOP * o);
    // route nodes: each line's 2m nodes in a row, its runs' stops (`hopKm` alike)
    hopKm.set(n.hopKm.subarray(2 * g, 2 * (g + m)), 2 * o);
    for (let r = 0; r < 2 * m; r++) { nodeGlobal[2 * o + r] = 2 * g + r; }
    tph.set(n.tph.subarray(PERIODS.length * l, PERIODS.length * (l + 1)), PERIODS.length * i);
    cars[i] = n.cars[l];
    o += m;
  });
  const span = spanOf(n, nodeGlobal);
  const at = lines.flatMap((l) => Array.from({ length: n.lineN[l] }, (_, k) => lineOff[l] + k));
  const net: DemandNetwork = { stXY, complex, ...passagesOf(n, stLocal), ...slicedOf(n, lines, at, stations), lineN, stops, ...backOf(back, stops), ...runsOnOf(n, lines), times, tph, cars, fare: n.fare, hopKm, ...fareWOf(n, nodeGlobal), ...fzLinesOf(n, nodeGlobal, hopKm), span, ...gapsOf(n, nodeGlobal, lineN), ...stayOf(n, nodeGlobal, lineN), ...islandsOf(n, nodeGlobal), ...catchesOf(n, at) };
  const head = `${cities.join(",")}|${market}|${marketKey}|${rounds}|${fareKey(net)}`;
  const ups = optParts(net);
  // (T-4514: the gaps, and the extra stop seconds, only where there are any, so other networks keep their keys)
  const sig = hashOf([head, stXY, complex, ...ups, lineN, stops, times, tph, cars, hopKm, span, ...(net.gaps ? ["gaps", net.gaps] : []), ...(net.stayS ? ["stayS", net.stayS] : [])]);
  const shape = hashOf([head, stXY, complex, ...ups, lineN, stops, cars, hopKm]);
  return { cities, market, marketKey, net, lines: Uint32Array.from(lines), stLocal, nodeGlobal, sig, shape, psig: periodSigs(net, head) };
}
