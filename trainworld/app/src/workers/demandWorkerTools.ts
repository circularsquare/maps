// Per-job population set-up, figure readers and local solve for the demand worker (T-2374).

import { DemandApi, EverydayApi, IntercityApi, day_factors, release_skims, wasm_memory_bytes } from "../wasm/demand/sim";
import { cityById, worldToCity, worldToLonLat, type CityId } from "../game/cities";
import { PURPOSE_KEYS } from "../game/purposeTable";
import { PERIODS } from "../game/periods";
import { DEMAND_DAYS } from "../game/days";
import { curveKnots, FARE_LIMIT, scaledKnots, transferFare } from "../game/fareCurve";
import { countryFareScales, faresIn, meanScale, roundedDefault } from "../game/fareDefault";
import { demandZones } from "../game/fareZones";
import { fareFactors, fareScale, fareWeight, marketFareWeight } from "../game/income";
import { comeMax, type DemandNetwork, type ExactParts } from "./demandProtocol";
import { CRUSH_SCALE, FARE_SCALE, LOAD_SCALE, addInto, stepOf } from "./exactSum";
import { clusterView } from "./demandClusters";
import { ShownPop } from "./demandShown";
import { disturbed, NONE } from "./demandWorkerNet";
import { addSummary } from "./demandWorkerPacks";
import { marketFigures, purposeParts, zonePops } from "./demandWorkerMarket";
import { layoutAt } from "./demandLayoutSpan";
import { capOr, crowdOr, isBadLoad, solveCrowdedOr, type RefusalInfo } from "./crowdRefusal";
import { asF32, boardsOf, capRatio, cities, CITY_ORDER, everyday, fullTrail, held, heldQ, heldSum, inbox, inOrder, isEveryday, keepTrail, keepTrails, kindOf, newSum, noteRecovered, onSide, ready, sendMessage, sharedTrail, state, termOf, trail, viewOf, waitWake, yieldNow, type HeldLocal, type JobCluster, type PartSum, type Population, type Reader, type Side } from "./demandWorkerState";

let dayTable: ReturnType<typeof day_factors> | null = null;

/** T-4220: what a job's set-up, readers and local solve (`jobTools`) take of it */
export interface JobCtx {
  version: number;
  rounds: number;
  n: DemandNetwork;
  /** the network's route nodes (2 x its stops): the whole network's sums are this long */
  nodes: number;
  exactMarket?: boolean;
  /** set_network's ms since a result last carried them */
  setupMs: number;
  /** periods solved, for `done` */
  periodsSolved: number;
  /** T-3373 B stage 8: whether this worker solves period `q` of population `a` under a split plan with copies */
  solvesQ?: (a: Reader, q: number) => boolean;
  /** T-5382: true for out-of-order aux `setupAuxCity` so `layoutAt` does not widen `[from, to]` across unchecked versions */
  exactLayout?: boolean;
}
/** T-4220: what a solve's local stage books: the periods it keeps (`keptOf` as the populations stand once set up), and
 * its T-2729 units' expected ms and whether they come before the zone in view's figures */
export interface LocalBooks {
  keptOf: (c: JobCluster<Reader>) => number;
  localExp: (c: JobCluster<Reader>, fresh: readonly Reader[], q: number) => number | null;
  inView: (c: JobCluster<Reader>, stage: 0 | 1) => boolean;
}
/** `localSolve`'s options (its comment). With `books`, a solve's local stage, which counts its units (`work`) and marks
 * the cluster set up (`ready`); with `keep` instead, a side job's (T-4220): the periods (bits) every population keeps
 * as shown, nothing booked */
export type LocalOpts = {
  ratioSig?: string;
  shared?: (PartSum | undefined)[];
  win?: { sub: IntercityApi; less: (q: number) => Float32Array | null };
  stage?: 0 | 1;
  done?: (q: number, last: boolean) => void;
  /** T-2879: when `round < ctx.rounds`, run rounds `0..round` for all active periods first, call `done`, then finish `round + 1..ctx.rounds`. */
  early?: { round: number; done: (q: number, last: boolean) => void };
  periods?: readonly number[];
  hl?: HeldLocal;
} & ({ books: LocalBooks; keep?: undefined } | { books?: undefined; keep: number });

// the cities' commutes, then their everyday layers, then the market, each in `solveOrder`'s order: the
// set-up order moves each worker's first solve in WASM by seconds (T-405, T-414), and this one was measured
const setUpOrder = (pops: Population[]) => [...pops.filter((p) => p instanceof DemandApi), ...pops.filter((p) => p instanceof EverydayApi), ...pops.filter((p) => !(p instanceof DemandApi) && !(p instanceof EverydayApi))];

function setUpPops(ctx: JobCtx, c: JobCluster<Reader>, pops: Population[], beside?: { sub: IntercityApi; part: IntercityApi }) {
  for (const p of pops) {
    if (p instanceof IntercityApi) c.views.set(p, clusterView(c));
    const m = viewOf(c, p).net;
    const sig = held.get(p);
    if (sig !== undefined) p.keep_shown(sig);
    held.delete(p);
    disturbed(p);
    p.set_complexes(m.complex);
    p.set_upgrades(m.ups ?? new Uint8Array(0));
    // T-2926, before set_network. Unguarded so a population type without the setter fails the typecheck (T-3909, T-3919)
    p.set_tram_lines(m.tram ?? new Uint8Array(0));
    p.set_stairs(m.pierLines ?? new Uint8Array(0), m.streetStops ?? new Uint8Array(0)); // T-3888, before set_network
    p.set_passages(m.passages ?? new Uint32Array(0));
    p.set_apart(m.apart ?? new Uint32Array(0)); // T-4048
    p.set_span(m.span ?? new Float32Array(0));
    p.set_gaps(m.gaps ?? new Float32Array(0)); // T-4514, before set_network
    p.set_islands(m.islands ?? new Uint32Array(0)); // T-3978, before set_network
    p.set_back_stops(m.back ?? new Uint32Array(0)); // T-3348, before set_network
    p.set_runs_on(m.on ?? new Uint32Array(0)); // T-6632, before set_network
    // T-1277, T-6525: riders weigh each km and boarding at the fare charged at its stop (`fareS`, `baseS`)
    // relative to this population's own multiple (`own`), so one-multiple networks send all 1s.
    let scale = 1, rounded: ReturnType<typeof roundedDefault> = null, own = { base: 1, rate: 1 };
    if (p instanceof IntercityApi) {
      // Pick the rate multiple with the most stops in this part of the network (ties by smaller value)
      if (m.fareS) {
        const counts = new Map<number, number>();
        for (let k = 0; k < m.stops.length; k++) {
          const r = m.fareS[m.stops[k]];
          counts.set(r, (counts.get(r) ?? 0) + 1);
        }
        let best = 1, bestN = -1;
        for (const [r, n] of counts) if (n > bestN || (n === bestN && r < best)) { best = r; bestN = n; }
        own = { base: best, rate: best };
        scale = best;
      }
      p.set_fare_weight(marketFareWeight(m.fare.scales) / own.rate);
      p.set_fare_factors(JSON.stringify(fareFactors(m.fare.scales, own.rate)));
      p.set_sampled(!ctx.exactMarket);
      // T-377: the market takes stations as longitude and latitude, each zone in its own frame
      const ll = new Float64Array(m.stXY.length);
      for (let k = 0; k < ll.length; k += 2) [ll[k], ll[k + 1]] = worldToLonLat(m.stXY[k], m.stXY[k + 1]);
      // T-1464: the bus corridors' stretches, as the stations
      const cxy = m.catchXY ?? new Float32Array(0), cll = new Float64Array(cxy.length);
      for (let k = 0; k < cll.length; k += 2) [cll[k], cll[k + 1]] = worldToLonLat(cxy[k], cxy[k + 1]);
      p.set_bus_ll(m.catchN ?? new Uint32Array(0), cll);
      ctx.setupMs += beside && p === beside.sub ? p.set_network_ll_beside(beside.part, ll, m.lineN, m.stops, m.times, m.tph, m.cars) : p.set_network_ll(ll, m.lineN, m.stops, m.times, m.tph, m.cars);
    } else {
      if (p instanceof DemandApi) p.set_chunked(!ctx.exactMarket);
      const city = c.cities.find((id) => cities.get(id) === p || everyday.get(id) === p)!;
      const country = cityById(city).country;
      p.set_fare_weight(fareWeight(country));
      // T-3766: its own city's multiple with fares by city (`faresIn`), else its country's
      const here = faresIn(m.fare, city);
      scale = fareScale(country, here.scales);
      rounded = roundedDefault(here, country); // T-1662
      own = countryFareScales(country, here);
      const xy = m.stXY.slice();
      for (let k = 0; k < xy.length; k += 2) {
        const w = worldToCity(xy[k], xy[k + 1], city);
        xy[k] = w.x; xy[k + 1] = w.y;
      }
      const cxy = m.catchXY ? m.catchXY.slice() : new Float32Array(0);
      for (let k = 0; k < cxy.length; k += 2) {
        const w = worldToCity(cxy[k], cxy[k + 1], city);
        cxy[k] = w.x; cxy[k + 1] = w.y;
      }
      p.set_bus(m.catchN ?? new Uint32Array(0), cxy);
      ctx.setupMs += p.set_network(xy, m.lineN, m.stops, m.times, m.tph, m.cars);
      if (p instanceof DemandApi) layoutAt(p, ctx.version, ctx.exactLayout);
      p.set_ferry(m.ferry ?? new Uint8Array(0)); // T-2196, T-3892: the outings' fans and the commute's
    }
    p.set_fare_limit(FARE_LIMIT.base, FARE_LIMIT.perKm);
    p.set_fares(rounded ? rounded.base : m.fare.base * scale, rounded ? rounded.perKm : m.fare.perKm * scale, m.hopKm);
    const nSt = m.stXY.length / 2, ownRateF = Math.fround(own.rate), ownBaseF = Math.fround(own.base);
    let anyRate = false, anyBase = false;
    for (let s = 0; s < nSt; s++) {
      if (Math.fround(m.fareS ? m.fareS[s] : 1) !== ownRateF) anyRate = true;
      if (Math.fround(m.baseS ? m.baseS[s] : 1) !== ownBaseF) anyBase = true;
    }
    if (anyRate) {
      const mul = new Float32Array(2 * m.stops.length), bk = m.back ?? m.stops;
      let o = 0;
      for (let l = 0; l < m.lineN.length; l++) {
        const n = m.lineN[l];
        for (let k = 0; k < n; k++) {
          const s0 = m.stops[o + k], s0Next = k + 1 < n ? m.stops[o + k + 1] : s0, r0 = 2 * o + k;
          const f0 = meanScale(m.fareS ? m.fareS[s0] : 1, m.fareS ? m.fareS[s0Next] : 1), w0 = m.fareW ? m.fareW[r0] : 1;
          mul[r0] = Math.fround(f0) === ownRateF ? w0 : w0 * (f0 / own.rate);
          const s1 = bk[o + n - 1 - k], s1Next = k + 1 < n ? bk[o + n - 2 - k] : s1, r1 = 2 * o + n + k;
          const f1 = meanScale(m.fareS ? m.fareS[s1] : 1, m.fareS ? m.fareS[s1Next] : 1), w1 = m.fareW ? m.fareW[r1] : 1;
          mul[r1] = Math.fround(f1) === ownRateF ? w1 : w1 * (f1 / own.rate);
        }
        o += n;
      }
      p.set_fare_mul(mul);
    } else p.set_fare_mul(m.fareW ?? new Float32Array(0));
    p.set_base_mul(m.baseW ?? new Float32Array(0)); // T-3578
    if (anyBase) {
      const baseAt = new Float32Array(nSt);
      for (let s = 0; s < nSt; s++) {
        const sb = m.baseS ? m.baseS[s] : 1;
        baseAt[s] = Math.fround(sb) === ownBaseF ? 1 : sb / own.base;
      }
      p.set_base_at(baseAt);
    } else p.set_base_at(new Float32Array(0));
    p.set_fare_curve(rounded ? curveKnots(rounded) : scaledKnots(m.fare, scale));
    const fz = demandZones(m.fare, m.fz, own.rate, { dist: m.fzDist, passOff: m.fzPassOff, pass: m.fzPass });
    p.set_fare_zones(fz.st, fz.off, fz.usd, fz.dist, fz.passOff, fz.pass);
    // T-1801: the market's trips change lines free (its fares weigh by income group)
    if (!(p instanceof IntercityApi)) p.set_transfer_fare(Math.min(transferFare(m.fare) * scale, rounded ? rounded.base : m.fare.base * scale)); // T-3689: never above the base fare charged
  }
}

// the clusters' loads, all their populations', per route node of the whole network
// (`pick`: only those populations, T-1607)
function sumAll(ctx: JobCtx, cs: JobCluster<Reader>[], read: (a: Reader) => Float32Array, out: PartSum = newSum(ctx.nodes), at = 0, pick?: (a: Reader) => boolean, step = LOAD_SCALE): PartSum {
  for (const c of inOrder(cs)) {
    for (const a of inOrder(c.pops)) {
      if (pick && !pick(a)) continue;
      const map = viewOf(c, a).nodeGlobal, v = read(a);
      for (let k = 0; k < map.length; k++) out[at + map[k]] += termOf(v[k] ?? 0, step);
    }
  }
  return out;
}

// the cluster's loads on a population's own route nodes; at a pad, the riders aboard as
// its boardings (`PopView.pads`)
function ownOfIn(ctx: JobCtx, c: JobCluster<Reader>, a: Reader, total: PartSum) {
  const N = ctx.nodes, { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length, own = new Float32Array(3 * nr);
  for (let k = 0; k < nr; k++) { const g = map[k]; own[k] = total[g]; own[nr + k] = total[N + g]; own[2 * nr + k] = total[2 * N + g]; }
  for (const k of pads) { own[nr + k] = own[k]; own[2 * nr + k] = 0; }
  return own;
}

// per route node of the whole network, clusters `cs`' boardings in period q before the hold
// to the trains' room: the last round's
const beforeHold = (ctx: JobCtx, cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean) => sumAll(ctx, cs, (a) => boardsOf(a).rounds[q] ?? a.board(q), undefined, 0, pick);

// T-1255: per route node of the whole network, the riders coming to the platforms of clusters
// `cs` in period q: the free-flow pass's boardings, at least the rounds' (before the cap)
function comeRaw(ctx: JobCtx, cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean): [PartSum, PartSum] {
  return [sumAll(ctx, cs, (a) => boardsOf(a).free[q] ?? a.board(q), undefined, 0, pick), beforeHold(ctx, cs, q, pick)];
}

function comeOf(ctx: JobCtx, cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean): Float32Array {
  const [f, r] = comeRaw(ctx, cs, q, pick);
  return comeMax(asF32(f), asF32(r));
}

// T-1530: the transfers in at each route node of the whole network, every kind of day: a
// population's weekday figures times the factor its `transfers_day` scales its pairs by
function xferDays(ctx: JobCtx, cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean): PartSum {
  const N = ctx.nodes, D = DEMAND_DAYS.length, out = newSum(D * N);
  const table = dayTable ??= day_factors(), K = PURPOSE_KEYS.length, P = PERIODS.length;
  const f = (day: number, p: number) => (day === 0 ? 1 : table[(day * K + p) * P + q] ?? 1);
  for (const c of inOrder(cs))
    for (const a of inOrder(c.pops)) {
      if (pick && !pick(a)) continue;
      const v = a.transfers_in(q);
      if (!v.length) continue;
      const map = viewOf(c, a).nodeGlobal;
      const kinds = isEveryday(a) ? a.kind_totals(q) : null, kind = kindOf(a);
      for (let day = 0; day < D; day++) {
        let k = 1;
        if (kind === "commute") k = f(day, 0);
        else if (kind === "market") k = f(day, K - 1);
        else if (kinds && day !== 0) {
          // the purposes' transfers are kept together: their rail riders' mean factor
          let rail = 0, weighted = 0;
          for (let i = 0; 3 * i + 1 < kinds.length; i++) { rail += kinds[3 * i + 1]; weighted += kinds[3 * i + 1] * f(day, 1 + i); }
          k = rail > 0 ? weighted / rail : 0;
        }
        for (let j = 0, o = day * N; j < map.length; j++) out[o + map[j]] += termOf(v[j] * k);
      }
    }
  return out;
}

// period q's figures over the clusters `cs` (all of them for a result), as the state stands.
// `part` (T-1543): this worker's part of the period's origins, its market left out of a period
// it does not hold (`noMarket`)
// (T-1607 `part.side`: one side of a shared period, its populations alone)
// (T-1733 `extra`: loads to add, three blocks as `step`'s totals: a shared period's market loads,
// which the other worker holds, all counted as longer trips)
// (T-1735 `delta`: loads to add by purpose, `marketBlocks`' blocks: a window's pairs' new loads
// less their old)
function figures(ctx: JobCtx, q: number, round: number, ms: number, cs: JobCluster<Reader>[], part?: { at: [number, number]; noMarket: boolean; side?: Side }, extra?: PartSum, delta?: Float32Array[]) {
  const { n } = ctx, jobNodes = ctx.nodes;
  const side = part?.side, basePick = side ? (a: Reader) => onSide(side, a) : undefined;
  const pick = ctx.solvesQ ? (a: Reader) => (!basePick || basePick(a)) && ctx.solvesQ!(a, q) : basePick;
  // (T-4220: each zone's populations as the clusters hold them, its stand-ins' where it is frozen aside)
  const zp = zonePops(cs);
  // in the job's order (the registry's): the summary adds the cities up in it
  const ids = side === "market" ? [] : [...zp].filter(([, z]) => z.a && (!pick || pick(z.a))).map(([id]) => id).sort((x, y) => CITY_ORDER.get(x)! - CITY_ORDER.get(y)!);
  // the market's figures are all its parts' as they stand, whichever clusters are asked for
  // (T-4220: none where its part is a stand-in, which holds no corridors; its loads still go in by purpose)
  const hasMarket = cs.some((c) => !!c.part && (!pick || pick(c.part)));
  const market = hasMarket && !part?.noMarket && !cs.some((c) => c.part instanceof ShownPop) ? marketFigures(state.jobClusters.flatMap((c) => c.part ? [c.part] : []), q) : null;
  const seg = sumAll(ctx, cs, a => a.seg(q), undefined, 0, pick), board = sumAll(ctx, cs, a => a.board(q), undefined, 0, pick), alight = sumAll(ctx, cs, a => a.alight(q), undefined, 0, pick), loadOfCrush = sumAll(ctx, cs, a => a.load_of_crush(q), undefined, 0, pick, CRUSH_SCALE), fareX = sumAll(ctx, cs, a => a.fare_extra(q), undefined, 0, pick, FARE_SCALE), baseX = sumAll(ctx, cs, a => a.base_extra(q), undefined, 0, pick, FARE_SCALE), xferIn = xferDays(ctx, cs, q, pick);
  // T-5901: the riders the hold turned away from each stop, its trains full: its boardings before the hold less after.
  // A plain sum, so parts add; the loads added below (`extra`, `delta`) carry no such riders
  const arriveSum = beforeHold(ctx, cs, q, pick);
  for (let k = 0; k < jobNodes; k++) arriveSum[k] = Math.max(0, arriveSum[k] - board[k]);
  if (extra) for (let k = 0; k < jobNodes; k++) { seg[k] += extra[k]; board[k] += extra[jobNodes + k]; alight[k] += extra[2 * jobNodes + k]; }
  // (less a window's old loads, which can pass a node's own)
  if (delta?.[0]) { const d = delta[0]; for (let k = 0; k < jobNodes; k++) { seg[k] = Math.max(0, seg[k] + termOf(d[k])); board[k] = Math.max(0, board[k] + termOf(d[jobNodes + k])); alight[k] = Math.max(0, alight[k] + termOf(d[2 * jobNodes + k])); } }
  for (let k = 0; k < jobNodes; k++) arriveSum[k] += board[k];
  const board32 = asF32(board), arrive = asF32(arriveSum);
  const citySummary = Object.fromEntries(ids.map((id) => [id, Array.from(zp.get(id)!.a!.summary(q))])) as Record<CityId, number[]>;
  for (const id of ids) { const e = zp.get(id)!.e; if (e) addSummary(citySummary[id], e.summary(q)); }
  const intercitySummary = market ? market.summary : [];
  const summary = [round, 0, 0, 0, ms, 0, 0, 0, 0, 0];
  for (const v of inOrder([...ids.map((id) => citySummary[id]), intercitySummary])) for (const k of [1, 2, 3, 5]) summary[k] += termOf(v[k] ?? 0);
  // T-1300: rail trips per curve dollar dearer on every fare, local and the market's (each
  // population's per perceived minute, summary slot 10, times its minutes a curve dollar), and
  // how far the trips' sensitivity reaches as against their riders: the sensitivity-weighted
  // mean km over the rider-weighted one (slots 11 and 12)
  const perDollar = (id: CityId) => { const c = cityById(id).country; return fareWeight(c) * fareScale(c, faresIn(n.fare, id).scales); };
  const reach = (d: number, dKm: number, rail: number, km: number) => (d < 0 && km > 0 && rail > 0 ? (dKm / d) / (km / rail) : 1);
  const ls = inOrder(ids).reduce((a, id) => {
    const v = citySummary[id], w = perDollar(id);
    return [a[0] + termOf((v[10] ?? 0) * w), a[1] + termOf((v[11] ?? 0) * w), a[2] + termOf(v[2] ?? 0), a[3] + termOf(v[12] ?? 0)];
  }, [0, 0, 0, 0]);
  const im = intercitySummary;
  const fareSense: [number, number, number, number] = [ls[0], (im[10] ?? 0) * marketFareWeight(n.fare.scales), reach(ls[0], ls[1], ls[2], ls[3]), reach(im[10] ?? 0, im[11] ?? 0, im[2] ?? 0, im[12] ?? 0)];
  const parts = purposeParts(q, jobNodes, cs, hasMarket, pick);
  if (extra && hasMarket) {
    const at = (parts.keys.length - 1) * jobNodes;
    for (let k = 0; k < jobNodes; k++) { parts.seg[at + k] += extra[k]; parts.board[at + k] += extra[jobNodes + k]; parts.alight[at + k] += extra[2 * jobNodes + k]; }
  }
  // (the commutes to work, each everyday purpose to its own, the rest to the longer trips, as `purposeParts`)
  if (delta?.[0] && hasMarket) {
    const N = jobNodes, [all, com, ...ev] = delta, last = parts.keys.length - 1, kinds = Math.min(ev.length, last - 1);
    const into = [parts.seg, parts.board, parts.alight];
    // (each part held at 0 or more, as the totals above: T-3600, a line switched off read -1,042 riders)
    for (let b = 0; b < 3; b++) for (let k = 0; k < N; k++) {
      const to = into[b];
      let rest = termOf(all[b * N + k]);
      if (com) { const x = termOf(com[b * N + k]); to[k] = Math.max(0, to[k] + x); rest -= x; }
      for (let i = 0; i < kinds; i++) { const j = (1 + i) * N + k, x = termOf(ev[i][b * N + k]); to[j] = Math.max(0, to[j] + x); rest -= x; }
      to[last * N + k] = Math.max(0, to[last * N + k] + rest);
    }
  }
  // T-260: each city's trips, rail and walked trips by purpose, `parts.keys` order less the
  // market, so the main thread can work out a weekend's mode split
  const local = parts.keys.length - (hasMarket ? 1 : 0);
  const cityParts = Object.fromEntries(ids.map((id) => {
    const v = new Array(3 * local).fill(0), s = zp.get(id)!.a!.summary(q);
    for (let k = 0; k < 3; k++) v[k] = s[1 + k] ?? 0;
    const e = zp.get(id)!.e?.kind_totals(q);
    if (e) for (let k = 0; k < Math.min(e.length, 3 * (local - 1)); k++) v[3 + k] = e[k];
    return [id, v];
  })) as Record<CityId, number[]>;
  // T-3373 B stage 2: a part (added to the others' on the page) carries its sums unrounded as well
  const exact: ExactParts | undefined = part && seg instanceof Float64Array ? {
    seg, board: board as Float64Array, alight: alight as Float64Array, loadOfCrush: loadOfCrush as Float64Array, fareX: fareX as Float64Array, baseX: baseX as Float64Array, xferIn: xferIn as Float64Array, arrive: arriveSum as Float64Array,
    parts: { seg: parts.seg as Float64Array, board: parts.board as Float64Array, alight: parts.alight as Float64Array, ...(parts.lean ? { lean: parts.lean as Float64Array } : {}) },
  } : undefined;
  const parts32 = { keys: parts.keys, seg: asF32(parts.seg), board: asF32(parts.board), alight: asF32(parts.alight), ...(parts.lean ? { lean: asF32(parts.lean) } : {}) };
  const [seg32, alight32, crush32, fareX32, baseX32, xferIn32] = [seg, alight, loadOfCrush, fareX, baseX, xferIn].map(asF32);
  const msg = { version: ctx.version, period: q, summary, fareSense, citySummary, cityParts, intercitySummary, intercityParts: market ? market.parts : [], corridorKey: market?.corridorKey, corridorBook: market?.corridorBook, corridorShares: market?.corridorShares, corridorRail: market?.corridorRail, elsewhere: market?.elsewhere, everydayPlaces: market?.everydayPlaces, seg: seg32, board: board32, alight: alight32, arrive, loadOfCrush: crush32, fareX: fareX32, baseX: baseX32, xferIn: xferIn32, parts: parts32, ms, setupMs: ctx.setupMs, memBytes: wasm_memory_bytes(), ...(part ? { part: part.at, fareRaw: ls as [number, number, number, number] } : {}), ...(exact ? { exact } : {}) };
  const ex = exact ? [exact.seg, exact.board, exact.alight, exact.loadOfCrush, exact.fareX, exact.baseX, exact.xferIn, exact.arrive, exact.parts.seg, exact.parts.board, exact.parts.alight, ...(exact.parts.lean ? [exact.parts.lean] : [])].map((a) => a.buffer as ArrayBuffer) : [];
  const big = [market?.corridorRail?.buffer, market?.corridorBook?.totals.buffer, market?.corridorBook?.own.buffer, market?.corridorBook?.apart.buffer, ...ex].filter((b): b is ArrayBuffer => !!b);
  return { msg, transfer: [seg32.buffer, board32.buffer, alight32.buffer, arrive.buffer, crush32.buffer, fareX32.buffer, baseX32.buffer, xferIn32.buffer, parts32.seg.buffer, parts32.board.buffer, parts32.alight.buffer, ...(parts32.lean ? [parts32.lean.buffer] : []), ...big] };
}

const sharedOf = (c: JobCluster<Reader>, q: number, shared?: (PartSum | undefined)[]) => (c.part && !(c.part.solved_mask() & (1 << q)) ? shared?.[q] : undefined);

// T-1735: population a's period-q loads added to `out` (three blocks per route node of the whole network)
function addOwn(ctx: JobCtx, c: JobCluster<Reader>, a: Reader, q: number, out: PartSum) {
  const N = ctx.nodes, map = viewOf(c, a).nodeGlobal, s = a.seg(q), b = a.board(q), l = a.alight(q);
  const t = out instanceof Float64Array ? termOf : (x: number) => x;
  for (let k = 0; k < map.length; k++) { const g = map[k]; out[g] += t(s[k]); out[N + g] += t(b[k]); out[2 * N + g] += t(l[k]); }
}

// T-1609: the populations `fresh` of cluster c solved alone, each of this worker's periods
// through every round, crowding on the other populations' loads (T-1733: round by round as
// their last solve was priced, `trail`) plus their own, then held to the trains' room
// as `step` holds them. The others keep their figures: the result is theirs with the fresh
// populations' in place of the ones they replace. False if a newer network came.
// (T-1733: `ratioSig` the cluster the frozen populations last solved; `shared` a shared period's
// market loads, for a period the market part here does not hold)
/**
 * T-7173: single owner for a frozen population set's round loads. Reads every trail through
 * `fullTrail`, falling back to ended loads with `capRatio` when any population lacks a full trail.
 */
function frozenLoads(ctx: JobCtx, c: JobCluster<Reader>, pops: readonly Reader[], q: number, ratioSig: string | undefined) {
  const N = ctx.nodes;
  const trails = pops.map((a) => fullTrail(c, a, q, ctx.rounds));
  const onTrail = trails.every(Boolean);
  let ended: PartSum | null = null;
  if (!onTrail) {
    const popSet = new Set(pops);
    const pick = (a: Reader) => popSet.has(a);
    const frozen = newSum(3 * N);
    sumAll(ctx, [c], (a) => a.seg(q), frozen, 0, pick);
    sumAll(ctx, [c], (a) => a.board(q), frozen, N, pick);
    sumAll(ctx, [c], (a) => a.alight(q), frozen, 2 * N, pick);
    const r = ratioSig === undefined ? undefined : capRatio.get(ratioSig)?.[q];
    if (r) for (let i = 0; i < r.idx.length; i++) frozen[r.idx[i]] = state.exactSums ? stepOf(frozen[r.idx[i]] * r.v[i]) : frozen[r.idx[i]] * r.v[i];
    ended = frozen;
  }
  const at = (round: number): PartSum => {
    const out = ended ? ended.slice() : newSum(3 * N);
    if (!ended) inOrder(pops.map((a, i) => [a, i] as const)).forEach(([a, i]) => {
      const v = trails[i]![round]!, map = viewOf(c, a).nodeGlobal, nr = map.length;
      for (let b = 0; b < 3; b++) for (let k = 0; k < nr; k++) if (map[k] !== NONE) out[b * N + map[k]] += termOf(v[b * nr + k]);
    });
    return out;
  };
  return { onTrail, at };
}

// (T-1735 `win`: the market's pairs with an end in a window solved too, `sub` set on the
// network as the cluster's market and solved, in the periods `less` gives, in one pass at the
// crowding of the touched cities' last round; the result's market less `less(q)`, the window's
// pairs' old loads, plus `sub`'s)
// (`stage`: the T-2729 work stage its periods count in)
// (T-2624 `done`: called as each period solved ends, `last` for the last of them; `periods`: the periods'
// order, `mine` by default: periods share no rider, so the order changes no figure)
// (T-3373 B `hl`: under the split, the cluster's other holders' loads added in: those solving locally too
// (`locals`) send theirs each round as they solve, the frozen ones theirs at once (`sendFrozen`); and the
// market's holder sends the window's final, whose loads it alone holds)
async function localSolve(ctx: JobCtx, c: JobCluster<Reader>, fresh: Population[], o: LocalOpts): Promise<boolean | null> {
  const { ratioSig = c.sig, shared, win, stage = 1, done, periods = state.mine, hl } = o;
  const N = ctx.nodes, isFresh = (a: Reader): a is Population => (fresh as readonly Reader[]).includes(a), order = c.solveOrder.filter(isFresh);
  const trails = new Map(order.map((p) => [p, trail.get(p)]));
  setUpPops(ctx, c, setUpOrder(win ? [...order, win.sub] : order), win && c.part instanceof IntercityApi && win.sub.same_market(c.part) ? { sub: win.sub, part: c.part } : undefined);
  const keep = o.books ? o.books.keptOf(c) : o.keep;
  keepTrails(trails, keep);
  for (const p of win ? [...fresh, win.sub] : fresh) {
    const m = p.solved_mask(), h = p === win?.sub ? undefined : heldQ.get(p);
    for (let q = 0; q < PERIODS.length; q++) if (m & (1 << q) && !(keep & (1 << q)) && (!hl || p === win?.sub || hl.solvesQ(p, q))) p.forget_period(q);
    heldQ.set(p, PERIODS.map((_, q) => (keep & (1 << q) && h?.[q]) || ""));
  }
  c.reuse = 0;
  if (o.books) ready.add(c);
  const activePeriods = periods.filter((q) => !(keep & (1 << q)) && (!hl || hl.localsQ(q).includes(hl.me)));
  const lastQ = activePeriods[activePeriods.length - 1];
  const tell = (q: number, round: number, t: PartSum, tag: "local" | "refine" | "come" | "window") => {
    const peers = hl ? hl.localsQ(q).filter((w) => w !== hl.me) : [];
    if (peers.length) sendMessage({ kind: "loads", version: ctx.version, cluster: hl!.idx, period: q, round, side: "held", loads: t, from: hl!.me, to: peers, tag }, [t.buffer]);
  };
  const stopped = () => !!state.pending || (stage === 0 && state.wholeGo >= ctx.version);
  // every other holder's (null: stopped)
  const heard = async (q: number, round: number, tag: "local" | "refine" | "come" | "window", ws?: number[]): Promise<PartSum[] | null> => {
    const list = ws ?? (hl ? hl.holdersQ(q).filter((w) => w !== hl.me) : []);
    const out: PartSum[] = [];
    for (const j of list) {
      const key = `${ctx.version}:${hl!.idx}:${q}:${round}:${j}:${tag}`;
      while (!inbox.has(key) && !stopped()) await waitWake();
      if (stopped()) return null;
      out.push(inbox.get(key)!);
    }
    return out;
  };
  const halt = () => {
    if (state.pending) return false;
    if (o.books) state.work?.dropLocal();
    return null;
  };
  const runRounds = async (
    q: number,
    orderQ: Population[],
    freshQ: Population[],
    ownAt: (round: number) => PartSum,
    total: (round: number) => Promise<PartSum | null>,
    sourceOf: (round: number, a: Reader, k: number) => string,
    fromRound: number,
    toRound: number,
  ): Promise<boolean | null> => {
    for (let round = fromRound; round <= toRound; round++) {
      // T-4433: each crowding round prices a new graph, so the round before's skims serve nobody now (each about 40 MB
      // on the real New York save; the other paths free them after every round too)
      if (round > 0) release_skims();
      const tt = round > 0 ? await total(round - 1) : null;
      if (round > 0 && !tt) return halt();
      const t = tt && asF32(tt);
      if (t) for (const a of freshQ) keepTrail(a, q, round - 1);
      for (const a of orderQ) {
        if (t === null) a.solve(q);
        else {
          let info: RefusalInfo | undefined;
          const rec = crowdOr(a, q, ownOfIn(ctx, c, a, t), "local", (k) => sourceOf(round - 1, a, k), (d) => { info = d; });
          if (rec) noteRecovered(rec, { ...info, version: ctx.version, period: q, round });
        }
        await yieldNow();
        if (state.pending) return false;
        // T-3512: `whole` came while this worker still solves locally (another worker went
        // straight to the whole solve), so its local result can never be shown: stop here
        if (stage === 0 && state.wholeGo >= ctx.version) {
          if (o.books) state.work?.dropLocal();
          return null;
        }
      }
      if (t === null) for (const a of freshQ) { const b = boardsOf(a); b.free[q] = a.board(q); b.rounds[q] = undefined; }
      if (hl) tell(q, round, ownAt(round), hl.tag);
    }
    return true;
  };
  const prepQ = (q: number) => {
    const hereQ = (a: Reader) => !hl || hl.solvesQ(a, q);
    const isFreshQ = (a: Reader): a is Population => isFresh(a) && hereQ(a);
    const orderQ = order.filter(hereQ);
    const freshQ = fresh.filter(hereQ);
    const sh = sharedOf(c, q, shared), shTrail = sh && c.part instanceof IntercityApi ? sharedTrail.get(c.part)?.[q] : undefined;
    // the others' loads as each round was priced on (`trail`), when every one holds them;
    // else as they ended, before the cap (`capRatio`)
    const others = c.pops.filter((a) => hereQ(a) && !isFresh(a) && !(sh && a === c.part));
    const frozen = frozenLoads(ctx, c, others, q, ratioSig);
    const onTrail = frozen.onTrail;
    if (import.meta.env.DEV) console.info(`T3512 v${ctx.version} local period ${q}: ${onTrail ? "on the trail" : "no full trail, the ended loads"}`); // i18n-ignore
    // (T-3373 B: under the split the holders agreed only where every one is on the trail, `trailMask`)
    if (import.meta.env.DEV && hl) console.assert(onTrail, "split local solve off the trail");
    const frozenAt = (round: number): PartSum => {
      const out = frozen.at(round);
      const m = sh && (shTrail?.[round] ?? sh);
      if (m) for (let k = 0; k < out.length; k++) out[k] += m[k];
      return out;
    };
    const ownAt = (round: number) => {
      const t = frozenAt(round);
      sumAll(ctx, [c], (a) => a.seg(q), t, 0, isFreshQ); sumAll(ctx, [c], (a) => a.board(q), t, N, isFreshQ); sumAll(ctx, [c], (a) => a.alight(q), t, 2 * N, isFreshQ);
      return t;
    };
    // the cluster's (T-3373 B: every holder's, exact steps added in any order); null: stopped
    const total = async (round: number): Promise<PartSum | null> => {
      const t = ownAt(round);
      if (!hl) return t;
      const o = await heard(q, round, hl.tag);
      if (!o) return null;
      for (const v of o) addInto(t as Float64Array, v as Float64Array);
      return t;
    };
    // Refusal-only diagnostic: locate which input carried a bad entry at local index `k` of `a`.
    const sourceOf = (round: number, a: Reader, k: number): string => {
      const suffix = hl ? ", split" : "";
      const { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length;
      if (nr === 0) return `unknown source${suffix}`;
      const b = Math.floor(k / nr), loc = k % nr, g = map[loc];
      const effB = b === 1 && pads.includes(loc) ? 0 : b;
      const gIdx = effB * N + g;
      if (isBadLoad(frozen.at(round)[gIdx])) return `${onTrail ? "frozen trail" : "frozen ended loads"}${suffix}`;
      const m = sh && (shTrail?.[round] ?? sh);
      if (m && isBadLoad(m[gIdx])) return `${shTrail?.[round] ? "shared market trail" : "shared market"}${suffix}`;
      if (hl) {
        for (const j of hl.holdersQ(q)) {
          if (j === hl.me) continue;
          const peer = inbox.get(`${ctx.version}:${hl.idx}:${q}:${round}:${j}:${hl.tag}`);
          if (peer && isBadLoad(peer[gIdx])) return "peer worker, split";
        }
      }
      for (const f of freshQ) {
        const fmap = viewOf(c, f).nodeGlobal;
        const arr = effB === 0 ? f.seg(q) : effB === 1 ? f.board(q) : f.alight(q);
        for (let i = 0; i < fmap.length; i++) if (fmap[i] === g && isBadLoad(arr[i])) return `own loads${suffix}`;
      }
      return `unknown source${suffix}`;
    };
    return { q, hereQ, orderQ, freshQ, ownAt, total, sourceOf };
  };
  if (stage === 0 && state.wholeGo >= ctx.version) {
    if (o.books) state.work?.dropLocal();
    return null;
  }
  const perQ = activePeriods.map(prepQ);
  const splitRound = o.early && o.early.round < ctx.rounds ? o.early.round : -1;
  const earlyFrac = splitRound >= 0 ? (splitRound + 1) / (ctx.rounds + 1) : 1;
  if (splitRound >= 0) {
    for (const p of perQ) {
      if (stage === 0 && state.wholeGo >= ctx.version) {
        if (o.books) state.work?.dropLocal();
        return null;
      }
      if (o.books) {
        const exp = o.books.localExp(c, p.freshQ, p.q);
        state.work?.begin(stage, exp === null ? null : exp * earlyFrac, o.books.inView(c, stage), p.q, (p.freshQ.length || 1) * earlyFrac);
      }
      const ok = await runRounds(p.q, p.orderQ, p.freshQ, p.ownAt, p.total, p.sourceOf, 0, splitRound);
      if (ok !== true) return ok;
      release_skims();
      if (o.books) state.work?.end();
      o.early!.done(p.q, p.q === lastQ);
    }
  }
  for (const p of perQ) {
    const { q, hereQ, orderQ, freshQ, ownAt, total, sourceOf } = p;
    if (stage === 0 && state.wholeGo >= ctx.version) {
      if (o.books) state.work?.dropLocal();
      return null;
    }
    if (o.books) {
      const exp = o.books.localExp(c, freshQ, q), f = splitRound >= 0 ? 1 - earlyFrac : 1;
      state.work?.begin(stage, exp === null ? null : exp * f, o.books.inView(c, stage), q, (freshQ.length || 1) * f);
    }
    const ok = await runRounds(q, orderQ, freshQ, ownAt, total, sourceOf, splitRound >= 0 ? splitRound + 1 : 0, ctx.rounds);
    if (ok !== true) return ok;
    let final = ctx.rounds > 0 ? await total(ctx.rounds) : null;
    if (ctx.rounds > 0 && !final) return halt();
    // T-1735, T-1760: the window's pairs solved against the rest of the network (`base`: cities and
    // non-window market pairs, without the window's old loads `less`) over up to 2 crowding rounds
    // so a crowded new express or parallel line equilibrates before capping
    const less = (!hl || (c.part && hereQ(c.part))) ? (win?.less(q) ?? null) : null, sub = less ? win!.sub : null;
    if (sub) {
      if (final) {
        const base = final.slice();
        // (the window's old loads, from one pass at the last crowding, can pass a node's frozen ones)
        for (let k = 0; k < base.length; k++) { base[k] -= termOf(less![k]); if (base[k] < 0) base[k] = 0; }
        {
          const subView = viewOf(c, sub), subNr = subView.nodeGlobal.length;
          let info: RefusalInfo | undefined;
          const rec = solveCrowdedOr(sub, q, ownOfIn(ctx, c, sub, base), subNr, (k) => {
            const b = subNr > 0 ? Math.floor(k / subNr) : 0, loc = subNr > 0 ? k % subNr : 0, g = subView.nodeGlobal[loc];
            const effB = b === 1 && subView.pads.includes(loc) ? 0 : b;
            if (isBadLoad(less![effB * N + g])) return hl ? "window less, split" : "window less";
            return sourceOf(ctx.rounds, sub, k);
          }, (d) => { info = d; });
          if (rec) noteRecovered(rec, { ...info, version: ctx.version, period: q, round: 0 });
        }
        await yieldNow();
        if (state.pending) return false;
        if (stage === 0 && state.wholeGo >= ctx.version) return halt();
        const b = boardsOf(sub);
        b.free[q] = sub.board(q);
        const winRounds = Math.min(ctx.rounds, 2);
        for (let r = 1; r <= winRounds; r++) {
          release_skims();
          const cur = base.slice();
          addOwn(ctx, c, sub, q, cur);
          {
            const subView = viewOf(c, sub), subNr = subView.nodeGlobal.length;
            let info: RefusalInfo | undefined;
            const rec = crowdOr(sub, q, ownOfIn(ctx, c, sub, cur), "window", (k) => {
              const blk = subNr > 0 ? Math.floor(k / subNr) : 0, loc = subNr > 0 ? k % subNr : 0, g = subView.nodeGlobal[loc];
              const effB = blk === 1 && subView.pads.includes(loc) ? 0 : blk;
              const ownArr = effB === 0 ? sub.seg(q) : effB === 1 ? sub.board(q) : sub.alight(q);
              if (isBadLoad(ownArr[loc])) return hl ? "window own loads, split" : "window own loads";
              if (isBadLoad(less![effB * N + g])) return hl ? "window less, split" : "window less";
              return sourceOf(ctx.rounds, sub, k);
            }, (d) => { info = d; });
            if (rec) noteRecovered(rec, { ...info, version: ctx.version, period: q, round: r });
          }
          await yieldNow();
          if (state.pending) return false;
          if (stage === 0 && state.wholeGo >= ctx.version) return halt();
        }
        b.rounds[q] = sub.board(q);
        final.set(base);
        addOwn(ctx, c, sub, q, final);
      } else {
        if (!sub.solve(q)) throw new Error("window free-flow solve failed");
        await yieldNow();
        if (state.pending) return false;
        const b = boardsOf(sub);
        b.free[q] = b.rounds[q] = sub.board(q);
      }
    }
    // (T-3373 B: the market's holder sends the window's final to the others solving, or none for this period)
    if (hl?.window && final) {
      const mAt = hl.marketAt(q);
      if (mAt === hl.me) tell(q, ctx.rounds, sub ? final.slice() : newSum(0), "window");
      else if (mAt !== null && hl.holdersQ(q).includes(mAt)) {
        const m = await heard(q, ctx.rounds, "window", [mAt]);
        if (!m) return halt();
        if (m[0]?.length) final = m[0];
      }
    }
    if (final) {
      for (const a of freshQ) { boardsOf(a).rounds[q] = a.board(q); keepTrail(a, q, ctx.rounds); }
      let come: Float32Array;
      if (!hl) come = comeOf(ctx, [c], q);
      else {
        // (every holder's riders coming, free flow then the last round, as `step`'s held side adds them)
        const [f, r] = comeRaw(ctx, [c], q, hereQ), both = newSum(2 * N);
        both.set(f); both.set(r, N);
        tell(q, ctx.rounds, both, "come");
        const o = await heard(q, ctx.rounds, "come");
        if (!o) return halt();
        come = comeMax(heldSum(f, o.map((v) => v.subarray(0, N))), heldSum(r, o.map((v) => v.subarray(N, 2 * N))));
      }
      for (const a of sub ? [...orderQ, sub] : orderQ) {
        const own = ownOfIn(ctx, c, a, final), { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length, four = new Float32Array(4 * nr);
        four.set(own);
        for (let k = 0; k < nr; k++) four[3 * nr + k] = Math.max(come[map[k]], own[nr + k]);
        for (const k of pads) four[3 * nr + k] = own[nr + k];
        let info: RefusalInfo | undefined;
        const rec = capOr(a, q, four, "local", (k) => {
          if (nr > 0 && k >= 3 * nr) {
            const loc = k - 3 * nr, g = map[loc];
            if (!pads.includes(loc) && isBadLoad(come[g])) return hl ? "coming riders, split" : "coming riders";
            return sourceOf(ctx.rounds, a, nr + loc);
          }
          if (sub) {
            const smap = viewOf(c, sub).nodeGlobal;
            const blk = nr > 0 ? Math.floor(k / nr) : 0, loc = nr > 0 ? k % nr : 0, g = map[loc];
            const effB = blk === 1 && pads.includes(loc) ? 0 : blk;
            const sArr = effB === 0 ? sub.seg(q) : effB === 1 ? sub.board(q) : sub.alight(q);
            for (let i = 0; i < smap.length; i++) if (smap[i] === g && isBadLoad(sArr[i])) return hl ? "window own loads, split" : "window own loads";
          }
          return sourceOf(ctx.rounds, a, k);
        }, (d) => { info = d; });
        if (rec) noteRecovered(rec, { ...info, version: ctx.version, period: q, round: ctx.rounds });
      }
    }
    release_skims();
    ctx.periodsSolved++;
    if (o.books) state.work?.end();
    done?.(q, q === lastQ);
  }
  return true;
}

/**
 * T-4220 stage 4: a job's set-up of populations on its network, the readers of a cluster's figures and the local solve,
 * made for each solve by `run` and for each side job by `sideJob`. They read the job only through `ctx`; the worker
 * state they write is that of the populations they set up and solve.
 */
export function jobTools(ctx: JobCtx) {
  return {
    setUpOrder,
    setUpPops: (c: JobCluster<Reader>, pops: Population[], beside?: { sub: IntercityApi; part: IntercityApi }) => setUpPops(ctx, c, pops, beside),
    sumAll: (cs: JobCluster<Reader>[], read: (a: Reader) => Float32Array, out?: PartSum, at?: number, pick?: (a: Reader) => boolean, step?: number) => sumAll(ctx, cs, read, out, at, pick, step),
    ownOfIn: (c: JobCluster<Reader>, a: Reader, total: PartSum) => ownOfIn(ctx, c, a, total),
    comeRaw: (cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean) => comeRaw(ctx, cs, q, pick),
    comeOf: (cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean) => comeOf(ctx, cs, q, pick),
    xferDays: (cs: JobCluster<Reader>[], q: number, pick?: (a: Reader) => boolean) => xferDays(ctx, cs, q, pick),
    figures: (q: number, round: number, ms: number, cs: JobCluster<Reader>[], part?: { at: [number, number]; noMarket: boolean; side?: Side }, extra?: PartSum, delta?: Float32Array[]) => figures(ctx, q, round, ms, cs, part, extra, delta),
    sharedOf,
    addOwn: (c: JobCluster<Reader>, a: Reader, q: number, out: PartSum) => addOwn(ctx, c, a, q, out),
    frozenLoads: (c: JobCluster<Reader>, pops: readonly Reader[], q: number, ratioSig: string | undefined) => frozenLoads(ctx, c, pops, q, ratioSig),
    localSolve: (c: JobCluster<Reader>, fresh: Population[], o: LocalOpts) => localSolve(ctx, c, fresh, o),
  };
}
