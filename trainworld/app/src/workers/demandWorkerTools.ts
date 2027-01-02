// Per-job population set-up, figure readers and local solve for the demand worker (T-2374).

import { DemandApi, EverydayApi, IntercityApi, FareIn, NetIn, day_factors, release_skims, wasm_memory_bytes, way_back } from "../wasm/demand/sim";
import { cityById, worldToCity, worldToLonLat, type CityId } from "../game/cities";
import { PURPOSE_KEYS } from "../game/purposeTable";
import { PERIODS } from "../game/periods";
import { DEMAND_DAYS } from "../game/days";
import { faresIn } from "../game/fareDefault";
import { fareScale, fareWeight, marketFareWeight } from "../game/income";
import { popFares } from "./popFares";
import { allNamed, comeMax, type DemandNetwork, type ExactParts } from "./demandProtocol";
import { CRUSH_SCALE, FARE_SCALE, LOAD_SCALE, addInto, stepOf, toF32 } from "./exactSum";
import { clusterView } from "./demandClusters";
import { applyWindow } from "./marketWindow";
import { capRatio, disturbed, NONE } from "./demandWorkerNet";
import { cityRows } from "./demandWorkerPacks";
import { marketFigures, purposeParts, zonePops } from "./demandWorkerMarket";
import { layoutAt } from "./demandLayoutSpan";
import { capOr, crowdOr, isBadLoad, solveCrowdedOr, type RefusalInfo } from "./crowdRefusal";
import { addPass, boardsOf, cities, CITY_ORDER, everyday, fullTrail, held, heldQ, heldSum, holeIn, inbox, isEveryday, keepTrail, keepTrails, kindOf, noteRecovered, ready, sendMessage, setOn, state, trail, viewOf, waitWake, yieldNow, type HeldLocal, type JobCluster, type PartSum, type Population } from "./demandWorkerState";

const NO_STOP_SCALES = new Float32Array(0);
let dayTable: ReturnType<typeof day_factors> | null = null;

/** What a job's set-up, readers and local solve (`jobTools`) take of it */
export interface JobCtx {
  version: number;
  rounds: number;
  n: DemandNetwork;
  /** the network's route nodes (2 x its stops): the whole network's sums are this long */
  nodes: number;
  /** set_network's ms since a result last carried them */
  setupMs: number;
  /** periods solved, for `done` */
  periodsSolved: number;
  /** T-3373 B stage 8: whether this worker solves period `q` of population `a` under a split plan with copies */
  solvesQ?: (a: Population, q: number) => boolean;
  /** T-5382: true for out-of-order aux `setupAuxCity` so `layoutAt` does not widen `[from, to]` across unchecked versions */
  exactLayout?: boolean;
}
/** What a solve's local stage books: the periods it keeps (`keptOf` as the populations stand once set up), and
 * its T-2729 units' expected ms and whether they come before the zone in view's figures */
export interface LocalBooks {
  keptOf: (c: JobCluster) => number;
  localExp: (c: JobCluster, fresh: readonly Population[], q: number) => number | null;
  inView: (c: JobCluster, stage: 0 | 1) => boolean;
}
/** `localSolve`'s options (its comment) */
export interface LocalOpts {
  ratioSig?: string;
  win?: { sub: IntercityApi; less: (q: number) => Float32Array | null };
  stage?: 0 | 1;
  done?: (q: number, last: boolean) => void;
  /** T-2879: when `round < ctx.rounds`, run rounds `0..round` for all active periods first, call `done`, then finish `round + 1..ctx.rounds`. */
  early?: { round: number; done: (q: number, last: boolean) => void };
  periods?: readonly number[];
  books: LocalBooks;
  hl?: HeldLocal;
}

// the cities' commutes, then their everyday layers, then the market, each in `solveOrder`'s order: the
// set-up order moves each worker's first solve in WASM by seconds (T-405, T-414), and this one was measured
const setUpOrder = (pops: Population[]) => [...pops.filter((p) => p instanceof DemandApi), ...pops.filter((p) => p instanceof EverydayApi), ...pops.filter((p) => !(p instanceof DemandApi) && !(p instanceof EverydayApi))];

/** `net`'s fields the sim takes beside its stations, lines and trains, as one `NetIn`, whose handle `set_network` takes
 * with it (so one a call). `busPoints`: its bus stretches' points in the units of the call's stations. Every field is
 * named, so a new one fails the typecheck here until it is passed on or set with the others. */
export function netIn(net: DemandNetwork, busPoints: Float64Array): NetIn {
  const {
    complex, ups, wayBack, passages, apart, catchN, kind, streetStops, back, on, span, gaps, stayS, islands,
    // passed or read by `setUpPops` itself
    stXY, lineN, stops, times, tph, cars, hopKm, catchXY, fare, borders, fz, fzDist, fzPassOff, fzPass, fareW, baseW, fareS, baseS,
    ...rest
  } = net;
  allNamed(rest);
  const u32 = (a?: Uint32Array) => a ?? new Uint32Array(0), u8 = (a?: Uint8Array) => a ?? new Uint8Array(0);
  const f32 = (a?: Float32Array) => a ?? new Float32Array(0);
  // each set by its name; `satisfies`: a field of `NetIn` left out or misspelt fails the typecheck
  return Object.assign(NetIn.none(), {
    complex, ups: u8(ups), way_back: u32(wayBack), passages: u32(passages), apart: u32(apart), bus_n: u32(catchN), bus_pts: busPoints,
    kind: u8(kind), street: u8(streetStops), back: u32(back), on: u32(on), span: f32(span), gaps: f32(gaps), stay_s: f32(stayS), islands: u32(islands),
  } satisfies Omit<NetIn, "free">);
}

/** x, y pairs through `to`, kept in 64 bits: the sim rounds them once */
function mapPairs(xy: ArrayLike<number>, to: (x: number, y: number) => readonly number[]): Float64Array {
  const out = new Float64Array(xy.length);
  for (let k = 0; k < out.length; k += 2) [out[k], out[k + 1]] = to(xy[k], xy[k + 1]);
  return out;
}

/** The whole network with its `wayBack`, worked out once. Before any cut: a one way loop that leaves a city's reach has
 * no way back in the city's own part. */
export function withWayBack(n: DemandNetwork): DemandNetwork {
  n.wayBack ??= way_back(mapPairs(n.stXY, worldToLonLat), n.lineN, n.stops, n.times, n.tph, n.cars, netIn(n, mapPairs(n.catchXY ?? [], worldToLonLat)));
  return n;
}

export function cityNetwork(m: DemandNetwork, city: CityId) {
  const xy = m.stXY.slice();
  for (let k = 0; k < xy.length; k += 2) {
    const w = worldToCity(xy[k], xy[k + 1], city);
    xy[k] = w.x; xy[k + 1] = w.y;
  }
  const busPoints = mapPairs(m.catchXY ?? [], (x, y) => { const w = worldToCity(x, y, city); return [w.x, w.y]; });
  return { xy, net: netIn(m, busPoints) };
}

export function fareIn(f: ReturnType<typeof popFares>, km: Float32Array): FareIn {
  const { weight, factors, limit, base, perKm, mul, baseMul, baseAt, curve, perStop, stopAt, transfer, zones, ...rest } = f;
  const { st, off, usd, dist, passOff, pass, ...other } = zones;
  allNamed(rest);
  allNamed(other);
  return Object.assign(new FareIn(), {
    weight, limit: Float32Array.from(limit), base, per_km: perKm, km, mul, base_mul: baseMul, base_at: baseAt, curve,
    per_stop: perStop ?? 0, stop_at: stopAt ?? NO_STOP_SCALES, transfer, st, off, usd, dist, pass_off: passOff, pass,
  } satisfies Omit<FareIn, "free">);
}

function setUpPops(ctx: JobCtx, c: JobCluster, pops: Population[], beside?: { sub: IntercityApi; part: IntercityApi }) {
  for (const p of pops) {
    if (p instanceof IntercityApi) c.views.set(p, clusterView(c));
    else setOn.set(p, viewOf(c, p));
    const m = viewOf(c, p).net;
    const sig = held.get(p);
    if (sig !== undefined) p.keep_shown(sig);
    held.delete(p);
    disturbed(p);
    let fares: ReturnType<typeof popFares>;
    if (p instanceof IntercityApi) {
      fares = popFares(m, null);
      p.set_fare_factors(JSON.stringify(fares.factors));
      // T-377: the market takes stations as longitude and latitude, each zone in its own frame
      const ll = mapPairs(m.stXY, worldToLonLat);
      // T-1464: the bus corridors' stretches, as the stations
      const net = netIn(m, mapPairs(m.catchXY ?? [], worldToLonLat));
      ctx.setupMs += beside && p === beside.sub ? p.set_network_ll_beside(beside.part, ll, m.lineN, m.stops, m.times, m.tph, m.cars, net) : p.set_network_ll(ll, m.lineN, m.stops, m.times, m.tph, m.cars, net);
    } else {
      const city = c.cities.find((id) => cities.get(id) === p || everyday.get(id) === p)!;
      fares = popFares(m, city);
      const { xy, net } = cityNetwork(m, city);
      ctx.setupMs += p.set_network(xy, m.lineN, m.stops, m.times, m.tph, m.cars, net);
      if (p instanceof DemandApi) layoutAt(p, ctx.version, ctx.exactLayout);
    }
    p.set_fare_inputs(fareIn(fares, m.hopKm));
  }
}

// the clusters' loads, all their populations', per route node of the whole network
function sumAll(ctx: JobCtx, cs: JobCluster[], read: (a: Population) => Float32Array, out: PartSum = new Float64Array(ctx.nodes), at = 0, pick?: (a: Population) => boolean, step = LOAD_SCALE): PartSum {
  for (const c of cs) {
    for (const a of c.pops) {
      if (pick && !pick(a)) continue;
      const map = viewOf(c, a).nodeGlobal, v = read(a);
      for (let k = 0; k < map.length; k++) out[at + map[k]] += stepOf(v[k] ?? 0, step);
    }
  }
  return out;
}

// the cluster's loads on a population's own route nodes; at a pad, the riders aboard as
// its boardings (`PopView.pads`)
function ownOfIn(ctx: JobCtx, c: JobCluster, a: Population, total: Float32Array | Float64Array) {
  const N = ctx.nodes, { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length, own = new Float32Array(3 * nr);
  for (let k = 0; k < nr; k++) { const g = map[k]; own[k] = total[g]; own[nr + k] = total[N + g]; own[2 * nr + k] = total[2 * N + g]; }
  for (const k of pads) { own[nr + k] = own[k]; own[2 * nr + k] = 0; }
  return own;
}

// per route node of the whole network, clusters `cs`' boardings in period q before the hold
// to the trains' room: the last round's
const beforeHold = (ctx: JobCtx, cs: JobCluster[], q: number, pick?: (a: Population) => boolean) => sumAll(ctx, cs, (a) => boardsOf(a).rounds[q] ?? a.board(q), undefined, 0, pick);

// T-1255: per route node of the whole network, the riders coming to the platforms of clusters
// `cs` in period q: the free-flow pass's boardings, at least the rounds' (before the cap)
function comeRaw(ctx: JobCtx, cs: JobCluster[], q: number, pick?: (a: Population) => boolean): [PartSum, PartSum] {
  return [sumAll(ctx, cs, (a) => boardsOf(a).free[q] ?? a.board(q), undefined, 0, pick), beforeHold(ctx, cs, q, pick)];
}

function comeOf(ctx: JobCtx, cs: JobCluster[], q: number, pick?: (a: Population) => boolean): Float32Array {
  const [f, r] = comeRaw(ctx, cs, q, pick);
  return comeMax(toF32(f), toF32(r));
}

// T-1530: the transfers in at each route node of the whole network, every kind of day: a
// population's weekday figures times the factor its `transfers_day` scales its pairs by
function xferDays(ctx: JobCtx, cs: JobCluster[], q: number, pick?: (a: Population) => boolean): PartSum {
  const N = ctx.nodes, D = DEMAND_DAYS.length, out = new Float64Array(D * N);
  const table = dayTable ??= day_factors(), K = PURPOSE_KEYS.length, P = PERIODS.length;
  const f = (day: number, p: number) => (day === 0 ? 1 : table[(day * K + p) * P + q] ?? 1);
  for (const c of cs)
    for (const a of c.pops) {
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
          for (let i = 0; 4 * i < kinds.length; i++) { rail += kinds[4 * i + 1]; weighted += kinds[4 * i + 1] * f(day, 1 + i); }
          k = rail > 0 ? weighted / rail : 0;
        }
        for (let j = 0, o = day * N; j < map.length; j++) out[o + map[j]] += stepOf(v[j] * k);
      }
    }
  return out;
}

// period q's figures over the clusters `cs` (all of them for a result), as the state stands.
// Only the worker solving the market for this period includes it in its part.
// (T-1735 `delta`: loads to add by purpose, `marketBlocks`' blocks: a window's pairs' new loads
// less their old)
function figures(ctx: JobCtx, q: number, round: number, ms: number, cs: JobCluster[], part?: { at: [number, number]; noMarket: boolean }, delta?: Float32Array[]) {
  const { n } = ctx, jobNodes = ctx.nodes;
  const pick = ctx.solvesQ ? (a: Population) => ctx.solvesQ!(a, q) : undefined;
  const zp = zonePops(cs);
  // in the job's order (the registry's): the summary adds the cities up in it
  const ids = [...zp].filter(([, z]) => z.a && (!pick || pick(z.a))).map(([id]) => id).sort((x, y) => CITY_ORDER.get(x)! - CITY_ORDER.get(y)!);
  // the market's figures are all its parts' as they stand, whichever clusters are asked for
  const hasMarket = cs.some((c) => !!c.part && (!pick || pick(c.part)));
  const market = hasMarket && !part?.noMarket ? marketFigures(state.jobClusters.flatMap((c) => c.part ? [c.part] : []), q) : null;
  const seg = sumAll(ctx, cs, a => a.seg(q), undefined, 0, pick), board = sumAll(ctx, cs, a => a.board(q), undefined, 0, pick), alight = sumAll(ctx, cs, a => a.alight(q), undefined, 0, pick), loadOfCrush = sumAll(ctx, cs, a => a.load_of_crush(q), undefined, 0, pick, CRUSH_SCALE), fareX = sumAll(ctx, cs, a => a.fare_extra(q), undefined, 0, pick, FARE_SCALE), baseX = sumAll(ctx, cs, a => a.base_extra(q), undefined, 0, pick, FARE_SCALE), xferIn = xferDays(ctx, cs, q, pick);
  // T-5901: the riders the hold turned away from each stop, its trains full: its boardings before the hold less after.
  // A plain sum, so parts add; the loads added below (`delta`) carry no such riders
  const arriveSum = beforeHold(ctx, cs, q, pick);
  for (let k = 0; k < jobNodes; k++) arriveSum[k] = Math.max(0, arriveSum[k] - board[k]);
  const parts = purposeParts(q, jobNodes, cs, hasMarket, pick);
  if (delta?.[0]) {
    const own = (read: (a: Population) => Float32Array, step?: number) => sumAll(ctx, cs, read, undefined, 0, (a) => kindOf(a) === "market" && (!pick || pick(a)), step);
    const market = { seg: own((a) => a.seg(q)), loadOfCrush: own((a) => a.load_of_crush(q), CRUSH_SCALE), fareX: own((a) => a.fare_extra(q), FARE_SCALE), baseX: own((a) => a.base_extra(q), FARE_SCALE) };
    applyWindow({ seg, board, alight, loadOfCrush, fareX, baseX, parts }, market, delta);
  }
  for (let k = 0; k < jobNodes; k++) arriveSum[k] += board[k];
  const board32 = toF32(board), arrive = toF32(arriveSum);
  const citySummary = {} as Record<CityId, number[]>, cityParts = {} as Record<CityId, number[]>;
  for (const id of ids) {
    const { a, e } = zp.get(id)!;
    const rows = cityRows(a!, e, q, parts.keys.length - Number(hasMarket));
    citySummary[id] = rows.summary;
    cityParts[id] = rows.parts;
  }
  const intercitySummary = market ? market.summary : [];
  const summary = [round, 0, 0, 0, ms, 0, 0, 0, 0, 0];
  for (const v of [...ids.map((id) => citySummary[id]), intercitySummary]) for (const k of [1, 2, 3, 5]) summary[k] += stepOf(v[k] ?? 0);
  // T-1300: rail trips per curve dollar dearer on every fare, local and the market's (each
  // population's per perceived minute, summary slot 10, times its minutes a curve dollar), and
  // how far the trips' sensitivity reaches as against their riders: the sensitivity-weighted
  // mean km over the rider-weighted one (slots 11 and 12)
  const perDollar = (id: CityId) => { const c = cityById(id).country; return fareWeight(c) * fareScale(c, faresIn(n.fare, id).scales); };
  const reach = (d: number, dKm: number, rail: number, km: number) => (d < 0 && km > 0 && rail > 0 ? (dKm / d) / (km / rail) : 1);
  const ls = ids.reduce((a, id) => {
    const v = citySummary[id], w = perDollar(id);
    return [a[0] + stepOf((v[10] ?? 0) * w), a[1] + stepOf((v[11] ?? 0) * w), a[2] + stepOf(v[2] ?? 0), a[3] + stepOf(v[12] ?? 0)];
  }, [0, 0, 0, 0]);
  const im = intercitySummary;
  const fareSense: [number, number, number, number] = [ls[0], (im[10] ?? 0) * marketFareWeight(n.fare.scales), reach(ls[0], ls[1], ls[2], ls[3]), reach(im[10] ?? 0, im[11] ?? 0, im[2] ?? 0, im[12] ?? 0)];
  // T-3373 B stage 2: a part (added to the others' on the page) carries its sums unrounded as well
  const partial = part ? { part: part.at, fareRaw: ls as [number, number, number, number], exact: {
    seg, board, alight, loadOfCrush, fareX, baseX, xferIn, arrive: arriveSum,
    parts: { seg: parts.seg, board: parts.board, alight: parts.alight, ...(parts.lean ? { lean: parts.lean } : {}) },
  } satisfies ExactParts } : undefined;
  const exact = partial?.exact;
  const parts32 = { keys: parts.keys, seg: toF32(parts.seg), board: toF32(parts.board), alight: toF32(parts.alight), ...(parts.lean ? { lean: toF32(parts.lean) } : {}) };
  const [seg32, alight32, crush32, fareX32, baseX32, xferIn32] = [seg, alight, loadOfCrush, fareX, baseX, xferIn].map(toF32);
  const hole = holeIn(cs, q, pick, !!part?.noMarket, [summary, fareSense, seg32, board32, alight32, arrive, crush32, fareX32, baseX32, xferIn32, parts32.seg, parts32.board, parts32.alight]);
  const base = { version: ctx.version, period: q, ...(hole ? { hole } : {}), summary, fareSense, citySummary, cityParts, intercitySummary, intercityParts: market ? market.parts : [], corridorKey: market?.corridorKey, corridorBook: market?.corridorBook, corridorShares: market?.corridorShares, corridorRail: market?.corridorRail, everydayPlaces: market?.everydayPlaces, seg: seg32, board: board32, alight: alight32, arrive, loadOfCrush: crush32, fareX: fareX32, baseX: baseX32, xferIn: xferIn32, parts: parts32, ms, setupMs: ctx.setupMs, memBytes: wasm_memory_bytes() };
  const msg = partial ? { ...base, ...partial } : base;
  const ex = exact ? [exact.seg, exact.board, exact.alight, exact.loadOfCrush, exact.fareX, exact.baseX, exact.xferIn, exact.arrive, exact.parts.seg, exact.parts.board, exact.parts.alight, ...(exact.parts.lean ? [exact.parts.lean] : [])].map((a) => a.buffer as ArrayBuffer) : [];
  const big = [market?.corridorRail?.buffer, market?.corridorBook?.totals.buffer, market?.corridorBook?.own.buffer, market?.corridorBook?.apart.buffer, ...ex].filter((b): b is ArrayBuffer => !!b);
  return { msg, transfer: [seg32.buffer, board32.buffer, alight32.buffer, arrive.buffer, crush32.buffer, fareX32.buffer, baseX32.buffer, xferIn32.buffer, parts32.seg.buffer, parts32.board.buffer, parts32.alight.buffer, ...(parts32.lean ? [parts32.lean.buffer] : []), ...big] };
}

// T-1735: population a's period-q loads added to `out` (three blocks per route node of the whole network)
function addOwn(ctx: JobCtx, c: JobCluster, a: Population, q: number, out: Float32Array | Float64Array) {
  const N = ctx.nodes, map = viewOf(c, a).nodeGlobal, s = a.seg(q), b = a.board(q), l = a.alight(q);
  const t = out instanceof Float64Array ? stepOf : (x: number) => x;
  for (let k = 0; k < map.length; k++) { const g = map[k]; out[g] += t(s[k]); out[N + g] += t(b[k]); out[2 * N + g] += t(l[k]); }
}

// T-1609: the populations `fresh` of cluster c solved alone, each of this worker's periods
// through every round, crowding on the other populations' loads (T-1733: round by round as
// their last solve was priced, `trail`) plus their own, then held to the trains' room
// as `step` holds them. The others keep their figures: the result is theirs with the fresh
// populations' in place of the ones they replace. False if a newer network came.
/**
 * T-7173: single owner for a frozen population set's round loads. Reads every trail through
 * `fullTrail`, falling back to ended loads with `capRatio` when any population lacks a full trail.
 */
function frozenLoads(ctx: JobCtx, c: JobCluster, pops: readonly Population[], q: number, ratioSig: string | undefined) {
  const N = ctx.nodes;
  const trails = pops.map((a) => fullTrail(c, a, q, ctx.rounds));
  const onTrail = trails.every(Boolean);
  let ended: PartSum | null = null;
  if (!onTrail) {
    const popSet = new Set(pops);
    const pick = (a: Population) => popSet.has(a);
    const frozen = new Float64Array(3 * N);
    sumAll(ctx, [c], (a) => a.seg(q), frozen, 0, pick);
    sumAll(ctx, [c], (a) => a.board(q), frozen, N, pick);
    sumAll(ctx, [c], (a) => a.alight(q), frozen, 2 * N, pick);
    const r = ratioSig === undefined ? undefined : capRatio.get(ratioSig)?.[q];
    if (r) for (let i = 0; i < r.idx.length; i++) frozen[r.idx[i]] = stepOf(frozen[r.idx[i]] * r.v[i]);
    ended = frozen;
  }
  const at = (round: number): PartSum => {
    const out = ended ? ended.slice() : new Float64Array(3 * N);
    if (!ended) pops.forEach((a, i) => {
      const v = trails[i]![round]!, map = viewOf(c, a).nodeGlobal, nr = map.length;
      for (let b = 0; b < 3; b++) for (let k = 0; k < nr; k++) if (map[k] !== NONE) out[b * N + map[k]] += stepOf(v[b * nr + k]);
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
async function localSolve(ctx: JobCtx, c: JobCluster, fresh: Population[], o: LocalOpts): Promise<boolean | null> {
  const { ratioSig = c.sig, win, stage = 1, done, periods = state.mine, books, hl } = o;
  const N = ctx.nodes, isFresh = (a: Population) => fresh.includes(a), order = c.solveOrder.filter(isFresh);
  const trails = new Map(order.map((p) => [p, trail.get(p)]));
  setUpPops(ctx, c, setUpOrder(win ? [...order, win.sub] : order), win && c.part && win.sub.same_market(c.part) ? { sub: win.sub, part: c.part } : undefined);
  const keep = books.keptOf(c);
  keepTrails(trails, keep);
  for (const p of win ? [...fresh, win.sub] : fresh) {
    const m = p.solved_mask(), h = p === win?.sub ? undefined : heldQ.get(p);
    // (a period moved to another worker is that one's alone: held here too, it would be counted twice)
    const keeps = (q: number) => !!(keep & (1 << q)) && (!hl || p === win?.sub || hl.solvesQ(p, q));
    for (let q = 0; q < PERIODS.length; q++) if (m & (1 << q) && !keeps(q)) p.forget_period(q);
    heldQ.set(p, PERIODS.map((_, q) => (keeps(q) && h?.[q]) || ""));
  }
  c.reuse = 0;
  ready.add(c);
  const activePeriods = periods.filter((q) => !(keep & (1 << q)) && (!hl || hl.localsQ(q).includes(hl.me)));
  const lastQ = activePeriods[activePeriods.length - 1];
  const tell = (q: number, round: number, t: PartSum, tag: "local" | "refine" | "come" | "window") => {
    const peers = hl ? hl.localsQ(q).filter((w) => w !== hl.me) : [];
    if (peers.length) sendMessage({ kind: "loads", version: ctx.version, cluster: hl!.idx, period: q, round, loads: t, from: hl!.me, to: peers, tag }, [t.buffer]);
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
    state.work?.dropLocal();
    return null;
  };
  const runRounds = async (
    q: number,
    orderQ: Population[],
    freshQ: Population[],
    ownAt: (round: number) => PartSum,
    total: (round: number) => Promise<PartSum | null>,
    sourceOf: (round: number, a: Population, k: number) => string,
    fromRound: number,
    toRound: number,
  ): Promise<boolean | null> => {
    for (let round = fromRound; round <= toRound; round++) {
      // T-4433: each crowding round prices a new graph, so the round before's skims serve nobody now (each about 40 MB
      // on the real New York save; the other paths free them after every round too)
      if (round > 0) release_skims();
      const tt = round > 0 ? await total(round - 1) : null;
      if (round > 0 && !tt) return halt();
      const t = tt && toF32(tt);
      if (t) for (const a of freshQ) keepTrail(a, q, round - 1);
      for (const a of orderQ) {
        const t1 = performance.now();
        if (t === null) a.solve(q);
        else {
          let info: RefusalInfo | undefined;
          const rec = crowdOr(a, q, ownOfIn(ctx, c, a, t), "local", (k) => sourceOf(round - 1, a, k), (d) => { info = d; });
          if (rec) noteRecovered(rec, { ...info, version: ctx.version, period: q, round });
        }
        addPass(a, q, round, performance.now() - t1);
        await yieldNow();
        if (state.pending) return false;
        // T-3512: `whole` came while this worker still solves locally (another worker went
        // straight to the whole solve), so its local result can never be shown: stop here
        if (stage === 0 && state.wholeGo >= ctx.version) {
          state.work?.dropLocal();
          return null;
        }
      }
      if (t === null) for (const a of freshQ) { const b = boardsOf(a); b.free[q] = a.board(q); b.rounds[q] = undefined; }
      if (hl) tell(q, round, ownAt(round), hl.tag);
    }
    return true;
  };
  const prepQ = (q: number) => {
    const hereQ = (a: Population) => !hl || hl.solvesQ(a, q);
    const isFreshQ = (a: Population) => isFresh(a) && hereQ(a);
    const orderQ = order.filter(hereQ);
    const freshQ = fresh.filter(hereQ);
    // the others' loads as each round was priced on (`trail`), when every one holds them;
    // else as they ended, before the cap (`capRatio`)
    const others = c.pops.filter((a) => hereQ(a) && !isFresh(a));
    const frozen = frozenLoads(ctx, c, others, q, ratioSig);
    const onTrail = frozen.onTrail;
    if (import.meta.env.DEV) console.info(`T3512 v${ctx.version} local period ${q}: ${onTrail ? "on the trail" : "no full trail, the ended loads"}`); // i18n-ignore
    // (T-3373 B: under the split the holders agreed only where every one is on the trail, `trailMask`)
    if (import.meta.env.DEV && hl) console.assert(onTrail, "split local solve off the trail");
    const ownAt = (round: number) => {
      const t = frozen.at(round);
      sumAll(ctx, [c], (a) => a.seg(q), t, 0, isFreshQ); sumAll(ctx, [c], (a) => a.board(q), t, N, isFreshQ); sumAll(ctx, [c], (a) => a.alight(q), t, 2 * N, isFreshQ);
      return t;
    };
    // the cluster's (T-3373 B: every holder's, exact steps added in any order); null: stopped
    const total = async (round: number): Promise<PartSum | null> => {
      const t = ownAt(round);
      if (!hl) return t;
      const o = await heard(q, round, hl.tag);
      if (!o) return null;
      for (const v of o) addInto(t, v);
      return t;
    };
    // Refusal-only diagnostic: locate which input carried a bad entry at local index `k` of `a`.
    const sourceOf = (round: number, a: Population, k: number): string => {
      const suffix = hl ? ", split" : "";
      const { nodeGlobal: map, pads } = viewOf(c, a), nr = map.length;
      if (nr === 0) return `unknown source${suffix}`;
      const b = Math.floor(k / nr), loc = k % nr, g = map[loc];
      const effB = b === 1 && pads.includes(loc) ? 0 : b;
      const gIdx = effB * N + g;
      if (isBadLoad(frozen.at(round)[gIdx])) return `${onTrail ? "frozen trail" : "frozen ended loads"}${suffix}`;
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
    state.work?.dropLocal();
    return null;
  }
  const perQ = activePeriods.map(prepQ);
  const splitRound = o.early && o.early.round < ctx.rounds ? o.early.round : -1;
  const earlyFrac = splitRound >= 0 ? (splitRound + 1) / (ctx.rounds + 1) : 1;
  if (splitRound >= 0) {
    for (const p of perQ) {
      if (stage === 0 && state.wholeGo >= ctx.version) {
        state.work?.dropLocal();
        return null;
      }
      const exp = books.localExp(c, p.freshQ, p.q);
      state.work?.begin(stage, exp === null ? null : exp * earlyFrac, books.inView(c, stage), p.q, (p.freshQ.length || 1) * earlyFrac);
      const ok = await runRounds(p.q, p.orderQ, p.freshQ, p.ownAt, p.total, p.sourceOf, 0, splitRound);
      if (ok !== true) return ok;
      release_skims();
      state.work?.end();
      o.early!.done(p.q, p.q === lastQ);
    }
  }
  for (const p of perQ) {
    const { q, hereQ, orderQ, freshQ, ownAt, total, sourceOf } = p;
    if (stage === 0 && state.wholeGo >= ctx.version) {
      state.work?.dropLocal();
      return null;
    }
    const exp = books.localExp(c, freshQ, q), f = splitRound >= 0 ? 1 - earlyFrac : 1;
    state.work?.begin(stage, exp === null ? null : exp * f, books.inView(c, stage), q, (freshQ.length || 1) * f);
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
        for (let k = 0; k < base.length; k++) { base[k] -= stepOf(less![k]); if (base[k] < 0) base[k] = 0; }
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
      if (mAt === hl.me) tell(q, ctx.rounds, sub ? final.slice() : new Float64Array(0), "window");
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
        const [f, r] = comeRaw(ctx, [c], q, hereQ), both = new Float64Array(2 * N);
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
    state.work?.end();
    done?.(q, q === lastQ);
  }
  return true;
}

/**
 * A job's set-up of populations on its network, the readers of a cluster's figures and the local solve, made for each
 * solve. They read the job only through `ctx`; the worker state they write is that of the populations they set up and solve.
 */
export function jobTools(ctx: JobCtx) {
  return {
    setUpOrder,
    setUpPops: (c: JobCluster, pops: Population[], beside?: { sub: IntercityApi; part: IntercityApi }) => setUpPops(ctx, c, pops, beside),
    sumAll: (cs: JobCluster[], read: (a: Population) => Float32Array, out?: PartSum, at?: number, pick?: (a: Population) => boolean, step?: number) => sumAll(ctx, cs, read, out, at, pick, step),
    ownOfIn: (c: JobCluster, a: Population, total: Float32Array | Float64Array) => ownOfIn(ctx, c, a, total),
    comeRaw: (cs: JobCluster[], q: number, pick?: (a: Population) => boolean) => comeRaw(ctx, cs, q, pick),
    comeOf: (cs: JobCluster[], q: number, pick?: (a: Population) => boolean) => comeOf(ctx, cs, q, pick),
    xferDays: (cs: JobCluster[], q: number, pick?: (a: Population) => boolean) => xferDays(ctx, cs, q, pick),
    figures: (q: number, round: number, ms: number, cs: JobCluster[], part?: { at: [number, number]; noMarket: boolean }, delta?: Float32Array[]) => figures(ctx, q, round, ms, cs, part, delta),
    addOwn: (c: JobCluster, a: Population, q: number, out: Float32Array | Float64Array) => addOwn(ctx, c, a, q, out),
    frozenLoads: (c: JobCluster, pops: readonly Population[], q: number, ratioSig: string | undefined) => frozenLoads(ctx, c, pops, q, ratioSig),
    localSolve: (c: JobCluster, fresh: Population[], o: LocalOpts) => localSolve(ctx, c, fresh, o),
  };
}
