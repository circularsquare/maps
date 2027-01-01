// Demand view queries, selection squares and waiting-query queue for the demand worker (T-2374).

import { DemandApi, EverydayApi, IntercityApi, trip_length_edges } from "../wasm/demand/sim";
import { REGISTRY, cityToMarket, cityToWorld, worldToCity, type CityId } from "../game/cities";
import { AIRPORT_KIND, EVERYDAY_KEYS } from "../game/purposes";
import { PERIODS } from "../game/periods";
import { ALL_PERIODS, isKeptSelection, MARKET_POP, MARKET_QUERIES, MARKET_TRIP_LAYOUT, TRIP_LAYOUT, type FromDemand, type QueryKind, type SelSquares } from "./demandProtocol";
import { addIntercity } from "./demandSums";
import { stepOf } from "./exactSum";
import { everydayPartners } from "./demandWorkerMarket";
import { attractionRows } from "./demandWorkerPacks";
import { setupAuxCity } from "./demandWorkerPlan";
import { clearTravel, destination, travelArea } from "./demandWorkerTravel";
import { layoutMatches } from "./demandLayoutSpan";
import { bare, cities, cityGroup, died, everyday, everydayModes, groupOf, held, isHeld, isPanic, MARKET_OF, maskOf, nodeLocal, ready, roundsHeld, setOn, squares, state, sumsByRound, versions, viewOf, withNone, type JobCluster, type Population, type Query, type Squares, type Version } from "./demandWorkerState";

/** T-327: questions marked `wait` about a round (or version) this worker has not reached yet,
 * answered the moment it has, before it starts the next round */
let waiting: Query[] = [];
/** the questions whose answer reads the periods' state at a round (the others read none) */
const BY_ROUND = new Set<Query["kind"]>(["station", "flowRail", "purposes", "icSel", "icStation", "transfers", "trip", "icTrip", "tripLengths", "airLegs", "regLegs", "icEveryday", "icZone"]);

const SQUARE_M = 600, KEY_SPAN = 4096, KEY_OFFSET = 2048;
/** The pack's own cells in 600 m squares: an attraction's cell has no part in a square. */
function squaresOf(id: CityId, a: DemandApi): Squares {
  let s = squares.get(id);
  if (s) return s;
  const xy = a.cell_xy(), w = a.cell_commuters(), n = xy.length / 2, real = a.real_cells();
  const key = new Int32Array(real), total = new Map<number, [number, number]>();
  for (let c = 0; c < real; c++) {
    const p = cityToMarket(xy[2 * c], xy[2 * c + 1], id);
    const k = (Math.floor(p.x / SQUARE_M) + KEY_OFFSET) * KEY_SPAN + Math.floor(p.y / SQUARE_M) + KEY_OFFSET;
    key[c] = k;
    const t = total.get(k) ?? [0, 0];
    t[0] += w[c]; t[1] += w[n + c];
    total.set(k, t);
  }
  squares.set(id, (s = { key, total }));
  return s;
}
/** T-3503: every cell's 600 m square (an index into `xy`, the squares' centres in market metres) and
 * its share of the square at each end (`share`: home end, then destination end), as
 * `selectionSquares` with every cell picked; a square with no weight at an end shares it evenly.
 * An attraction's cell has share 0. */
function zoneSquares(id: CityId, a: DemandApi) {
  const s = squaresOf(id, a), real = s.key.length, w = a.cell_commuters(), n = w.length / 2;
  const at = new Map<number, number>(), keys: number[] = [], cnt: number[] = [];
  const sq = new Uint32Array(n);
  for (let c = 0; c < real; c++) {
    let i = at.get(s.key[c]);
    if (i === undefined) at.set(s.key[c], (i = keys.length)), keys.push(s.key[c]), cnt.push(0);
    sq[c] = i;
    cnt[i]++;
  }
  const share = new Float32Array(2 * n);
  for (let end = 0; end < 2; end++)
    for (let c = 0; c < real; c++) {
      const tot = s.total.get(s.key[c])![end];
      share[end * n + c] = tot > 0 ? w[end * n + c] / tot : 1 / cnt[sq[c]];
    }
  const xy = new Float32Array(2 * keys.length);
  keys.forEach((k, i) => {
    xy[2 * i] = (Math.floor(k / KEY_SPAN) - KEY_OFFSET + 0.5) * SQUARE_M;
    xy[2 * i + 1] = ((k % KEY_SPAN) - KEY_OFFSET + 0.5) * SQUARE_M;
  });
  return { xy, sq, share };
}
/** T-3503: a market's all-mode legs at a zone's squares (`zone_legs_day`), which need no network:
 * kept per market composition, zone, day, periods and kinds. */
const baseKept = new WeakMap<IntercityApi, Map<string, Float64Array>>();
const BASE_KEPT_BYTES = 12e6;
function baseLegs(m: IntercityApi, city: CityId, place: number, xy: Float32Array, day: number, mask: number, kinds: number): Float64Array {
  let kept = baseKept.get(m);
  if (!kept) baseKept.set(m, (kept = new Map()));
  const key = `${city}:${day}:${mask}:${kinds}:${xy.length}`;
  let v = kept.get(key);
  if (!v) {
    v = m.zone_legs_day(place, xy, day, mask, kinds, false);
    kept.set(key, v);
    let bytes = 0;
    for (const x of kept.values()) bytes += x.byteLength;
    for (const [k, x] of kept) {
      if (bytes <= BASE_KEPT_BYTES || k === key) break;
      kept.delete(k);
      bytes -= x.byteLength;
    }
  }
  return v;
}
/** A selection's squares: their centres (world metres) and the share of each that is selected; at
 * the activity end with the zone's everyday layer `e`, T-3500: every square holding airport
 * terminals (cells with airport legs at that end) with their legs and the selected part. */
function selectionSquares(id: CityId, a: DemandApi, end: number, cells: Uint32Array, e?: EverydayApi, day = 0, shown = false): SelSquares {
  const s = squaresOf(id, a), real = s.key.length;
  const w = a.cell_commuters(), n = w.length / 2;
  const picked = new Map<number, number>();
  for (const c of cells) if (c < real) picked.set(s.key[c], (picked.get(s.key[c]) ?? 0) + w[end * n + c]);
  const xy = new Float32Array(2 * picked.size), share = new Float32Array(picked.size);
  const centre = (k: number, out: Float32Array, at: number) => {
    out[at] = (Math.floor(k / KEY_SPAN) - KEY_OFFSET + 0.5) * SQUARE_M;
    out[at + 1] = ((k % KEY_SPAN) - KEY_OFFSET + 0.5) * SQUARE_M;
  };
  let i = 0;
  for (const [k, sel] of picked) {
    const tot = s.total.get(k)![end];
    centre(k, xy, 2 * i);
    share[i] = tot > 0 ? Math.min(1, sel / tot) : 1;
    i++;
  }
  if (end !== 1 || !e || AIRPORT_KIND < 0 || AIRPORT_KIND >= e.purpose_count()) return { xy, share };
  const m = e[shown ? "shown_cell_modes_of_day_terminals" : "cell_modes_of_day_terminals"](AIRPORT_KIND, day);
  if (m.length !== 8 * n) return { xy, share };
  const chosen = new Set(cells);
  const by = new Map<number, [number, number]>();
  for (let c = 0; c < real; c++) {
    const v = m[3 * n + c] + m[4 * n + c] + m[5 * n + c];
    if (!(v > 0)) continue;
    const t = by.get(s.key[c]) ?? by.set(s.key[c], [0, 0]).get(s.key[c])!;
    t[0] += v;
    if (chosen.has(c)) t[1] += v;
  }
  const air = new Float32Array(4 * by.size);
  i = 0;
  for (const [k, [tot, sel]] of by) {
    centre(k, air, 4 * i);
    air[4 * i + 2] = tot;
    air[4 * i + 3] = sel;
    i++;
  }
  return { xy, share, air };
}

/** Where a trip answer's pair and route counts sit (`count`, the routes' next), and its pairs' two
 * route nodes (`node`): `DemandApi.trip`'s (trip.rs) and `IntercityApi.market_trip`'s (market_trip.rs). */
const TRIP_NODES = { ...TRIP_LAYOUT, count: 24, node: 2 };
const MARKET_TRIP_NODES = { ...MARKET_TRIP_LAYOUT, LEG_LEN: TRIP_LAYOUT.LEG_LEN, count: 11, node: 0 };
/** A trip answer's route nodes from its cluster's network to the whole network's, the ones the
 * client reads: each pair's two, then each route's legs' boarding and alighting. */
function tripNodesGlobal(v: Float64Array, nodeGlobal: Uint32Array, { HEAD, PAIR_LEN, LEG_LEN, count, node }: Record<keyof typeof TRIP_NODES, number>) {
  const g = (i: number) => { if (v[i] >= 0) v[i] = nodeGlobal[v[i]]; };
  const np = v[count], nr = v[count + 1];
  for (let k = 0; k < np; k++) { g(HEAD + k * PAIR_LEN + node); g(HEAD + k * PAIR_LEN + node + 1); }
  let o = HEAD + np * PAIR_LEN;
  for (let k = 0; k < nr; k++) {
    const n = v[o + 2];
    o += 3;
    for (let i = 0; i < n; i++, o += LEG_LEN) { g(o + 1); g(o + 2); }
  }
}

// A local edit can displace one population while another still holds the same final.
function finalSource(sig: string, ...pops: Population[]) {
  if (pops.every(p => held.get(p) === sig)) return "held";
  return pops.every(p => p.shown_sig() === sig) ? "shown" : "none";
}

// cellModes can install an older network without changing the worker's current version.
const travelClusters = new WeakMap<DemandApi, { version: number; cluster: JobCluster }>();
function travelCluster(city: CityId, version: number, api: DemandApi, cluster?: JobCluster) {
  const view = setOn.get(api);
  if (cluster?.views.has(api) && (held.get(api) === cluster.sig || view === cluster.views.get(api))) return cluster;
  const cached = travelClusters.get(api);
  if (cached?.version === version && view && cached.cluster.views.get(api) === view) return cached.cluster;
  const built = setupAuxCity(city, version);
  if (built) travelClusters.set(api, { version, cluster: built });
  return built;
}

/** The demand views' queries (T-078). A solve takes them up at each population pass's yield. */
export function query(msg: Query) {
  if (msg.kind === "travel" && !msg.request) return clearTravel();
  if (msg.kind === "travel" && state.aux && (state.busy || state.pending?.version === msg.version)) return void waiting.push(msg);
  // (T-1533: and the bubbles' sums read from the live state: a weekend's, one purpose's)
  // (T-3373 B: and the squares of a selection of a zone this worker solves, `bareSquares` from a solving worker)
  const byRound = BY_ROUND.has(msg.kind) || msg.kind === "purposeModes" || (msg.kind === "subSums" && ((msg as { day?: number }).day ?? 0) !== 0) || (msg.kind === "bareSquares" && !bare.has(msg.city));
  // A morning look has round -1, also the sentinel for a period with no result yet.
  const realRound = msg.kind !== "cells" && msg.round >= 0;
  const holdsRound = realRound && msg.version === state.current && state.mine.length > 0 && state.mine.every(q => roundsHeld[q] === msg.round);
  if ((msg as { wait?: boolean }).wait && realRound && byRound && !state.aux) {
    const { version, round } = msg;
    // T-402: a zone in a later group of the solve in hand waits for that group's round
    const g = version === state.current ? cityGroup(msg.city) ?? state.stageGroup : state.stageGroup;
    // (a newer version waits only while a job is in hand or that version is pending: one dropped before it was set up never arrives)
    const behind = (version > state.current && (state.busy || state.pending?.version === version)) || (version === state.current && state.busy && (g > state.stageGroup || (g === state.stageGroup && (state.stageRound < round || (state.stageRound === round && !holdsRound)))));
    if (behind) return void waiting.push(msg);
  }
  // A city the network in hand was not set on (opened since, T-149) answers as if not opened.
  // (cells: a zone open bare answers too, T-325)
  // T-392: the city's cluster in the network asked about; while this worker holds it solved to the
  // last round, it answers for that network at once, whatever it is solving meanwhile
  const at = msg.kind === "cells" ? undefined : versions.get(msg.version);
  const cl = at?.clusters.find((c) => c.cities.includes(msg.city));
  const kept = !!cl && isHeld(cl);
  const own = msg.kind === "cells" ? undefined : state.jobCities.has(msg.city) || cl ? cities.get(msg.city) : undefined;
  // T-4063: the zone reopened at another level since that network (`openPacks`) leaves the cluster without the
  // population it solved, and the one open now has no view on it: answered as not open, never read through `viewOf`
  const a = msg.kind === "cells" ? cities.get(msg.city) ?? bare.get(msg.city)?.a : own && cl && !cl.views.has(own) ? undefined : own;
  type WithoutCity<T> = T extends {city: CityId} ? Omit<T, "city"> : T;
  // T-285: when the question was taken up (epoch ms) and how long it took, for ?debug=1's timings
  const qStart = performance.timeOrigin + performance.now();
  // `stale`: this worker holds no state of the version and round asked about (it moved on, or a job was dropped), so
  // an empty answer is out of date, not "nothing to give". The aux worker holds no rounds: it answers from what it is
  // sent, so its answers are never out of date
  const sendMessage = (reply: WithoutCity<FromDemand>, transfer: Transferable[] = []) => {
    const stale = !state.aux && (selection ? !answered(reply) : !(live || netLive || marketLive || (!byRound && sameNet)));
    postMessage({ ...reply, city: msg.city, stale, qStart, qMs: performance.timeOrigin + performance.now() - qStart, ...(split ? { pops: popsOf(reply), ...(reply.kind === "transfers" ? { of: [...covers.of], popMasks: Object.fromEntries(covers.masks) } : {}) } : {}) }, { transfer });
  };
  // T-3373 B: about a split solve, the populations the answer covers (demandProtocol `MARKET_POP`): the zone asked
  // about or the market, once answered; transfers' every one this worker added, and every one of the clusters
  // holding a route node asked about (`covers`, `of`, and per-population masks for copied units)
  const split = at?.split;
  const covers = { pops: new Set<string>(), of: new Set<string>(), masks: new Map<string, number>(), mask: ALL_PERIODS };
  const answered = (r: WithoutCity<FromDemand>) => "mask" in r ? r.mask !== 0 : r.kind === "flows" ? !!r.packed : r.kind === "bareSquares" ? !!r.xy : r.kind === "cellModes" ? !!r.modes : r.kind === "travel" && !!r.answer;
  const popsOf = (r: WithoutCity<FromDemand>): string[] => {
    if (r.kind === "transfers") return r.pairs ? [...covers.pops] : [];
    if (!answered(r)) return [];
    if (MARKET_QUERIES.has(r.kind as QueryKind)) return split?.market ? [MARKET_POP] : [];
    return cities.has(msg.city) ? [msg.city] : [];
  };
  // T-402: the rounds this worker holds are its group's; a cluster of another group has none of them
  const atRound = (c: JobCluster | undefined) => holdsRound && (!c || (groupOf.get(c) ?? state.stageGroup) === state.stageGroup);
  const live = !!a && msg.kind !== "cells" && (atRound(cl) || (kept && msg.round === at!.rounds));
  const selection = isKeptSelection(msg);
  const final = selection && !state.aux && msg.round === at?.rounds;
  const layer = selection ? everyday.get(msg.city) : undefined;
  const zoneSource = final && !live && a && cl && !(msg.kind === "icSel" && msg.sq)
    ? finalSource(cl.sig, ...(layer ? [a, layer] : [a])) : "none";
  const shown = zoneSource === "shown";
  const selectionApi = live || zoneSource !== "none" ? a : undefined;
  const selectionMask = () => selectionApi?.[shown ? "shown_mask" : "solved_mask"]() ?? 0;
  // (T-3373 B: under the split, for a worker that may hold nothing of the zone asked about's cluster, the market's
  // holder or a worker adding its own populations' transfers: the version's last round, or the round in hand; each
  // cluster then answers only if it holds that round, `transfersAt`, `clusterLive`)
  const netLive = !!at?.split && msg.kind !== "cells" && (msg.round === at.rounds || holdsRound);
  // the network's subzones, whatever round (cellModes, flows)
  const sameNet = msg.kind !== "cells" && ((msg.version === state.current && (!cl || !groupOf.has(cl) || ready.has(cl))) || kept || zoneSource === "held");
  // the regional market's state at the round asked about (its clusters may not be the city's):
  // every part of it for a selection, the station's own for a station
  const clusterLive = (c: JobCluster) => msg.kind !== "cells" && (atRound(c) || (isHeld(c) && msg.round === at!.rounds));
  // (a kept selection's by `market`: a forgotten part leaves its market cluster behind, and the surviving parts alone are
  // never the market's figures)
  const mcs = at?.clusters.filter((c) => selection ? c.market : c.part) ?? [];
  const marketLive = !selection && mcs.length > 0 && mcs.every(clusterLive);
  // The market's parts, and whether each is read from the final it keeps; null while the version's figures of one are gone
  // (a part is reused for another cluster of a newer network: its signature says whose figures it has)
  const marketSources = (): { part: IntercityApi; shown: boolean }[] | null => {
    const sources = mcs.flatMap((c) => {
      const source = !c.part ? "none" : clusterLive(c) ? "held" : final ? finalSource(c.sig, c.part) : "none";
      return source === "none" ? [] : [{ part: c.part!, shown: source === "shown" }];
    });
    return sources.length === mcs.length ? sources : null;
  };
  const sourcesMask = (sources: { part: IntercityApi; shown: boolean }[]) => sources.reduce((m, { part, shown }) => m & (shown ? part.shown_mask() : part.solved_mask()), ALL_PERIODS);
  // `airLegs`, `regLegs`: whose rail to add to the all-mode legs of the market of every open pack (none where no station
  // reaches across a zone line). No market, or a zone outside it, is an answer too: `sources` null with a mask.
  const legSources = () => {
    const place = MARKET_OF[msg.city], all = maskOf(at?.markets ?? state.mine);
    if (!at) return { place, all, sources: null, mask: 0 };
    if (!state.intercity || !(place >= 0)) return { place, all, sources: null, mask: all };
    const sources = marketSources();
    return { place, all, sources, mask: !sources ? 0 : sources.length ? sourcesMask(sources) : all };
  };
  // T-260, T-464: the day asked about (0 weekday, 1 Saturday, 2 Sunday, 3 average); every answer weighs its periods by it
  const day = (msg as { day?: number }).day ?? 0;
  try {
    if (msg.kind === "travel") {
      const api = msg.bare ? bare.get(msg.city)?.a : cities.get(msg.city);
      const network = msg.version === -1 || !api ? undefined : state.aux
        ? travelCluster(msg.city, msg.version, api, cl) : sameNet && a ? cl : undefined;
      const q = msg.request;
      const answer = !api || !q || (msg.version !== -1 && !network) ? null
        : "pin" in q ? travelArea(api, network, msg.city, msg.version, q) : destination(api, network, q);
      sendMessage({ kind: "travel", id: msg.id, answer }, answer && answer !== "noCell" ? [answer instanceof Float64Array ? answer.buffer : answer.times.buffer] : []);
    } else if (msg.kind === "cells") {
      // not open here (a focus change raced the client's wait): an empty answer, never a pool failure
      if (!a) return sendMessage({ kind: "cells", id: msg.id, xy: new Float32Array(0), h3: new BigUint64Array(0), zone: new Uint32Array(0), zoneXY: new Float32Array(1), attractions: new Uint32Array(0) });
      const rows = attractionRows.get(msg.city)!, attractions = a.attractions().map((i) => rows[i]);
      const xy = a.cell_xy(), h3 = a.cell_h3(), zone = a.cell_zone(), zoneXY = a.zone_xy();
      for (let k = 0; k < xy.length; k += 2) {
        const p = cityToWorld(xy[k], xy[k + 1], msg.city); xy[k] = p.x; xy[k + 1] = p.y;
      }
      for (let k = 1; k < zoneXY.length; k += 2) {
        const p = cityToWorld(zoneXY[k], zoneXY[k + 1], msg.city); zoneXY[k] = p.x; zoneXY[k + 1] = p.y;
      }
      sendMessage({ kind: "cells", id: msg.id, xy, h3, zone, zoneXY, attractions }, [xy.buffer, h3.buffer, zone.buffer, zoneXY.buffer, attractions.buffer]);
    } else if (msg.kind === "subSums") {
      // from the copy taken when the round was whole, not from the state now (see sumsByRound: the weekday's, and the day
      // shown for the zones on screen, T-1904), else from the round held, or the last final (T-7552)
      const copy = a && msg.version === state.current ? sumsByRound.get(`${msg.city}:${msg.round}${day ? `:${day}` : ""}`) : undefined;
      const sums = copy ? copy.sums.slice() : selectionApi?.[shown ? "shown_sub_sums_day" : "sub_sums_day"](day) ?? null;
      const extra = copy ? copy.everyday?.slice() ?? null : !selectionApi || !layer ? null : shown ? layer.shown_cell_modes_day(-1, day) : everydayModes(layer, day);
      sendMessage({ kind: "subSums", id: msg.id, version: msg.version, mask: copy ? copy.mask : selectionMask(), sums, everyday: extra }, [...(sums ? [sums.buffer] : []), ...(extra ? [extra.buffer] : [])]);
    } else if (msg.kind === "cellModes") {
      // reads the network's subzones and the sums it is given, not any period's state, so it holds
      // for the version whatever round this worker is in (T-4265: or for an older version whose subzones these are: the
      // figures on screen, from the sums the page kept, while a whole solve after an edit runs)
      // (T-7552: or on the kept final's subzones, while this worker solves a newer network)
      const api = a ?? (state.aux ? cities.get(msg.city) : undefined);
      // In the dedicated aux worker `setupAuxCity` may swap a zone's layout out of order, so judge by `layoutSpan` alone.
      let subs = (!state.aux && !!a && sameNet) || layoutMatches(api, msg.version);
      if (state.aux && api && !subs && setupAuxCity(msg.city, msg.version)) {
        subs = layoutMatches(api, msg.version);
      }
      const modes = shown ? a!.shown_cell_modes_day(msg.sums, day) : api && subs ? withNone(api.cell_modes_day(msg.sums, day), api.cell_unreach_day(msg.sums, day)) : null;
      sendMessage({ kind: "cellModes", id: msg.id, version: msg.version, modes: modes && modes.length ? modes : null }, modes ? [modes.buffer] : []);
    } else if (msg.kind === "station") {
      const packed = live ? stationRiders(at!, cl, a!, msg.station, day) : null;
      sendMessage({ kind: "station", id: msg.id, version: msg.version, mask: live ? a!.solved_mask() : 0, packed: packed && packed.length ? packed : null }, packed ? [packed.buffer] : []);
    } else if (msg.kind === "flowRail") {
      const sums = selectionApi?.[shown ? "shown_flow_rail_day" : "flow_rail_day"](msg.end, msg.cells, day) ?? null;
      // empty is a real answer on a network with no running line (no subzones, T-099)
      sendMessage({ kind: "flowRail", id: msg.id, version: msg.version, mask: selectionMask(), sums }, sums ? [sums.buffer] : []);
    } else if (msg.kind === "purposes") {
      const work = selectionApi?.[shown ? "shown_purpose_timing_day" : "purpose_timing_day"](msg.end, msg.cells, day) ?? null;
      // T-285: packed, only the far cells the selection's samples reach (demandProtocol `everyday`)
      const purposes = selectionApi && layer;
      const extra = purposes?.[shown ? "shown_selection_sparse_day" : "selection_sparse_day"](msg.end, msg.cells, day) ?? null;
      const keys = EVERYDAY_KEYS.slice(0, purposes?.purpose_count() ?? 0);
      sendMessage({ kind: "purposes", id: msg.id, version: msg.version, mask: selectionMask(), work, everyday: extra, keys }, [...(work ? [work.buffer] : []), ...(extra ? [extra.buffer] : [])]);
    } else if (msg.kind === "flows") {
      // reads the network's subzones and the sums it is given, not any period's state (as cellModes)
      const packed = a && (shown || sameNet) ? a[shown ? "shown_flows_day" : "flows_day"](msg.end, msg.cells, msg.sums, day) : null;
      sendMessage({ kind: "flows", id: msg.id, version: msg.version, packed: packed && packed.length ? packed : null }, packed ? [packed.buffer] : []);
    } else if (msg.kind === "icSel") {
      const sources = marketSources();
      const ok = !!state.intercity && !!sources?.length && (!!msg.sq || !!selectionApi);
      const sq = !ok ? null : msg.sq ?? selectionSquares(msg.city, selectionApi!, msg.end, msg.cells, layer, day, shown);
      // T-409, T-377: the all-mode trips and the zones once, from the market of every open pack,
      // then every part's rail
      let packed: Float64Array | null = null;
      if (sq) {
        const place = MARKET_OF[msg.city];
        // (T-2747: packed, only the far zones the selection reaches)
        const air = sq.air ?? new Float32Array(0);
        packed = state.intercity!.selection_all_day(place, sq.xy, sq.share, air, day, maskOf(at?.markets ?? state.mine));
        for (const { part, shown } of sources!) {
          const rail = part[shown ? "shown_selection_rail_day" : "selection_rail_day"](place, sq.xy, sq.share, air, day);
          packed = addIntercity("icSel", packed, rail, REGISTRY.market.places.length);
        }
      }
      sendMessage({ kind: "icSel", id: msg.id, version: msg.version, mask: ok ? sourcesMask(sources!) : 0, packed }, packed ? [packed.buffer] : []);
    } else if (msg.kind === "icStation") {
      const sc = mcs.find((c) => (c.stLocal[msg.station] ?? -1) >= 0);
      const ok = (live || netLive) && (!sc || clusterLive(sc)) && !!state.intercity;
      const packed = ok ? (marketStationFlows(at!, sc, state.intercity!, msg.station, day)) : null;
      sendMessage({ kind: "icStation", id: msg.id, version: msg.version, mask: ok ? (sc?.part ?? state.intercity!).solved_mask() : 0, packed: packed && packed.length ? packed : null }, packed ? [packed.buffer] : []);
    } else if (msg.kind === "purposeModes") {
      // one everyday purpose's legs (T-158); a city without that purpose answers empty, not null
      const modes = !selectionApi ? null : !layer || msg.purpose >= layer.purpose_count() ? new Float32Array(0)
        : msg.terminals ? layer[shown ? "shown_cell_modes_of_day_terminals" : "cell_modes_of_day_terminals"](msg.purpose, day)
        : shown ? layer.shown_cell_modes_day(msg.purpose, day) : withNone(layer.cell_modes_of_day(msg.purpose, day), layer.cell_unreach_day(msg.purpose, day));
      sendMessage({ kind: "purposeModes", id: msg.id, version: msg.version, mask: selectionMask(), modes }, modes ? [modes.buffer] : []);
    } else if (msg.kind === "transfers") {
      if (split) {
        // T-3373 B: every population this worker holds, whether or not it holds the zone asked about
        const pairs = netLive ? transfersAt(at!, holdsRound, msg.nodes, day, covers) : null;
        sendMessage({ kind: "transfers", id: msg.id, version: msg.version, mask: pairs ? covers.mask : 0, pairs }, pairs ? [pairs.buffer] : []);
      } else {
        const pairs = live ? transfersAt(at!, holdsRound, msg.nodes, day) : null;
        sendMessage({ kind: "transfers", id: msg.id, version: msg.version, mask: live ? a!.solved_mask() : 0, pairs }, pairs ? [pairs.buffer] : []);
      }
    } else if (msg.kind === "trip") {
      // T-195: the trip as a commute, or as an everyday purpose (T-586), each period this worker
      // holds; the cells back in world metres
      // (T-979: a zone open bare is answered by the aux worker's copy, every period solved on no network)
      // (T-4103: in a solving worker that is the aux worker too, a zone it does not solve)
      const b = state.aux || (state.bareToo && !live) ? bare.get(msg.city) : undefined;
      const api = b ? b.a : live ? a! : null;
      const answers: Float64Array[] = [], periods: number[] = [];
      if (api) {
        const o = worldToCity(msg.from[0], msg.from[1], msg.city), d = worldToCity(msg.to[0], msg.to[1], msg.city);
        const c = b ? undefined : cl;
        const k = msg.purpose ?? -1, layer = b ? b.e : everyday.get(msg.city);
        const qs = b ? PERIODS.map((_, i) => i) : split ? state.mine.filter((q) => (api.solved_mask() & (1 << q)) !== 0) : state.mine;
        const everydayOf = layer && k < layer.purpose_count() ? layer : null, at = msg.cells;
        const read = (q: number) => k < 0
          ? at ? api.trip_cells(q, at[0], at[1]) : api.trip(q, o.x, o.y, d.x, d.y)
          : !everydayOf ? new Float64Array(35) : at ? everydayOf.trip_cells(k, q, at[0], at[1]) : everydayOf.trip(k, q, o.x, o.y, d.x, d.y);
        for (const q of qs) {
          const v = read(q);
          if (v[0] === 1) {
            const p0 = cityToWorld(v[27], v[28], msg.city), p1 = cityToWorld(v[29], v[30], msg.city);
            v[27] = p0.x; v[28] = p0.y; v[29] = p1.x; v[30] = p1.y;
            if (c) tripNodesGlobal(v, viewOf(c, api).nodeGlobal, TRIP_NODES);
          }
          answers.push(v);
          periods.push(q);
        }
      }
      sendMessage({ kind: "trip", id: msg.id, version: msg.version, mask: api ? api.solved_mask() : 0, periods, answers: api ? answers : null }, answers.map((v) => v.buffer));
    } else if (msg.kind === "icTrip") {
      // T-866: each period from the market part with the most rail (each part's rail is its own
      // network's); with no part, an answer with no rail (T-3632: why 6), and with parts but none
      // that solved the period, one the client reads as not answered (7). T-5906: with nobody riding on any, the first with a route
      const ok = marketLive || (mcs.length === 0 && !!state.intercity && (live || netLive));
      // T-885: a near place or 6 km zone instead of cells
      const near = ok ? msg.near : undefined;
      const sq = !ok || near ? null : msg.sq ?? (a ? selectionSquares(msg.city, a, msg.end, msg.cells) : null);
      const go = !!near || !!sq;
      const answers: Float64Array[] = [], periods: number[] = [];
      if (go) {
        const place = MARKET_OF[msg.city];
        for (const q of at?.markets ?? state.mine) {
          let best: Float64Array | null = null;
          const riders = (v: Float64Array) => v[3] + v[20] + v[23];
          for (const c of mcs) {
            const v = near ? c.part!.market_trip_between(q, day, near.place, near.gid, msg.end, msg.far, msg.farGid) : c.part!.market_trip(q, day, place, sq!.xy, sq!.share, msg.end, msg.far, msg.farGid);
            if (v[0] !== 1) continue;
            if (!best || riders(v) > riders(best) || (riders(v) === riders(best) && v[12] > 0 && best[12] === 0)) { tripNodesGlobal(v, viewOf(c, c.part!).nodeGlobal, MARKET_TRIP_NODES); best = v; }
          }
          if (!best) { best = new Float64Array(MARKET_TRIP_LAYOUT.HEAD); best[0] = 1; best[14] = mcs.length ? 7 : 6; best[13] = 1; best[6] = best[7] = best[24] = best[25] = best[26] = best[29] = -1; }
          answers.push(best);
          periods.push(q);
        }
      }
      const mask = !go ? 0 : mcs.length ? mcs.reduce((m, c) => m & c.part!.solved_mask(), ALL_PERIODS) : maskOf(at?.markets ?? state.mine);
      sendMessage({ kind: "icTrip", id: msg.id, version: msg.version, mask, periods, answers: go ? answers : null }, answers.map((v) => v.buffer));
    } else if (msg.kind === "bare") {
      // T-325: no network in it, so any version and round; the everyday legs per solving worker's
      // periods, as each would have sent them, so the main thread adds them up as it does those
      const b = bare.get(msg.city);
      const f0 = new Float32Array(0);
      const commute = !b ? null : msg.purpose < 0 ? withNone(b.a.cell_modes_day(f0, day), b.a.cell_unreach_day(f0, day)) : f0;
      const e = msg.purpose === -2 ? null : b?.e;
      const has = !!e && msg.purpose < e.purpose_count();
      // each part its own buffer, even empty: every one is transferred
      const parts = !e ? [] : state.groupMasks.map((m) => has ? (msg.terminals ? e.cell_modes_of_mask_day_terminals(msg.purpose, m, day) : withNone(msg.purpose === -1 ? e.cell_modes_mask_day(m, day) : e.cell_modes_of_mask_day(msg.purpose, m, day), e.cell_unreach_mask_day(msg.purpose, m, day))) : new Float32Array(0));
      sendMessage({ kind: "bare", id: msg.id, commute, masks: parts.length ? state.groupMasks : [], parts }, [...(commute ? [commute.buffer] : []), ...parts.map((p) => p.buffer)]);
    } else if (msg.kind === "bareFlows") {
      // T-336: a bare zone's selection with no rail: the commuters' far end as `flows` gives it
      // (no subzones, so no rail sums), and per solving worker's periods what its `purposes` would
      const b = bare.get(msg.city);
      const packed = b ? b.a.flows_day(msg.end, msg.cells, new Float32Array(0), day) : null;
      const work = b ? state.groupMasks.map((m) => b.a.purpose_timing_mask_day(msg.end, msg.cells, m, day)) : [];
      const e = b?.e;
      const extra = e ? state.groupMasks.map((m) => e.selection_sparse_mask_day(msg.end, msg.cells, m, day)) : [];
      const keys = EVERYDAY_KEYS.slice(0, e?.purpose_count() ?? 0);
      const out = packed && packed.length ? packed : null;
      sendMessage({ kind: "bareFlows", id: msg.id, packed: out, masks: b ? state.groupMasks : [], work, everyday: extra, keys }, [...(out ? [out.buffer] : []), ...work.map((v) => v.buffer), ...extra.map((v) => v.buffer)]);
    } else if (msg.kind === "bareSquares") {
      // T-336: the solving workers hold the market but not the zone: its squares come from here
      // (T-3373 B: under the split, a zone this worker solves, for the market's holder: at the round asked about, as
      // its everyday layer's airport legs come from it)
      const b = bare.get(msg.city);
      const sq = b ? selectionSquares(msg.city, b.a, msg.end, msg.cells, b.e ?? undefined, day) : split && selectionApi ? selectionSquares(msg.city, selectionApi, msg.end, msg.cells, layer, day, shown) : null;
      sendMessage({ kind: "bareSquares", id: msg.id, xy: sq?.xy ?? null, share: sq?.share ?? null, ...(sq?.air ? { air: sq.air } : {}) });
    } else if (msg.kind === "airLegs") {
      // T-3500: the all-mode legs over this worker's periods, then every part's rail
      const { place, all, sources, mask } = legSources();
      const legs = (end: number, xy: Float32Array, w: Float32Array) => {
        if (!sources) return mask ? new Float64Array(0) : null;
        const v = state.intercity!.airport_legs_day(place, end, xy, w, day, all, false);
        for (const { part, shown } of sources) {
          const r = shown ? part.shown_airport_legs_day(place, end, xy, w, day) : part.airport_legs_day(place, end, xy, w, day, part.solved_mask(), true);
          for (let k = 0; k < v.length; k++) v[k] += r[k];
        }
        return v;
      };
      const legs0 = legs(0, msg.xy0, msg.w0), legs1 = legs(1, msg.xy1, msg.w1);
      sendMessage({ kind: "airLegs", id: msg.id, version: msg.version, mask, legs0, legs1 }, [...(legs0 ? [legs0.buffer] : []), ...(legs1 ? [legs1.buffer] : [])]);
    } else if (msg.kind === "zoneSquares") {
      // T-3503: a solving worker's copy of the zone, or the aux worker's of a zone open bare
      const za = cities.get(msg.city) ?? bare.get(msg.city)?.a;
      const r = za ? zoneSquares(msg.city, za) : null;
      sendMessage({ kind: "zoneSquares", id: msg.id, xy: r?.xy ?? null, sq: r?.sq ?? null, share: r?.share ?? null }, r ? [r.xy.buffer, r.sq.buffer, r.share.buffer] : []);
    } else if (msg.kind === "regLegs") {
      // T-3503: as `airLegs` (the all-mode legs kept: they need no network)
      const { place, all, sources, mask } = legSources();
      const legs = sources ? baseLegs(state.intercity!, msg.city, place, msg.xy, day, all, msg.kinds).slice() : mask ? new Float64Array(0) : null;
      for (const { part, shown } of sources ?? []) {
        const r = shown ? part.shown_zone_legs_day(place, msg.xy, day, msg.kinds) : part.zone_legs_day(place, msg.xy, day, part.solved_mask(), msg.kinds, true);
        for (let k = 0; k < legs!.length; k++) if (k % 4) legs![k] += r[k];
      }
      sendMessage({ kind: "regLegs", id: msg.id, version: msg.version, mask, legs }, legs ? [legs.buffer] : []);
    } else if (msg.kind === "icEveryday") {
      // T-4610: the market parts' answers over this worker's periods, each part's rail added
      const ok = marketLive;
      const periods = at?.markets ?? state.mine;
      const legs = ok ? everydayPartners(mcs.map((c) => c.part!), periods, msg.place) : null;
      const mask = !ok ? 0 : mcs.reduce((m, c) => m & c.part!.solved_mask(), maskOf(periods));
      sendMessage({ kind: "icEveryday", id: msg.id, version: msg.version, mask, legs }, legs ? [legs.buffer] : []);
    } else if (msg.kind === "icZone") {
      // T-4753: a zone's position is the same in every part
      const periods = at?.markets ?? state.mine;
      const zone = marketLive ? mcs[0].part!.zone_near(msg.place, msg.x, msg.y, msg.max) : null;
      const mask = !zone ? 0 : split ? ALL_PERIODS : mcs.reduce((m, c) => m & c.part!.solved_mask(), maskOf(periods));
      sendMessage({ kind: "icZone", id: msg.id, version: msg.version, mask, zone }, zone ? [zone.buffer] : []);
    } else if (msg.kind === "tripLengths") {
      // T-2365: a zone open bare from the aux worker's copy, its periods solved on no network
      const b = msg.bare ? bare.get(msg.city) : undefined;
      const ok = msg.bare ? !!b : live;
      const api = b ? b.a : a, layer = b ? b.e : everyday.get(msg.city);
      const mask = !ok ? 0 : b ? (1 << PERIODS.length) - 1 : a!.solved_mask();
      const commute = ok ? api!.trip_lengths_day(day, mask) : null;
      const ev = ok && layer ? layer.trip_lengths_day(day, mask) : null;
      const kinds = ok && layer ? layer.trip_lengths_kinds_day(day, mask) : null;
      sendMessage({ kind: "tripLengths", id: msg.id, version: msg.version, mask, edges: trip_length_edges(), commute, everyday: ev, kinds }, [...(commute ? [commute.buffer] : []), ...(ev ? [ev.buffer] : []), ...(kinds ? [kinds.buffer] : [])]);
    }
  } catch (err) {
    // a failed query answers with nothing; the pool itself carries on (after a panic, with this
    // worker replaced)
    if (isPanic(err)) return died(err);
    console.error("demand query:", err);
    if (msg.kind === "subSums" || msg.kind === "station") sendMessage({ kind: msg.kind, id: msg.id, version: msg.version, mask: 0, ...(msg.kind === "subSums" ? { sums: null, everyday: null } : { packed: null }) } as FromDemand);
    else if (msg.kind === "travel") sendMessage({ kind: "travel", id: msg.id, answer: null });
    else if (msg.kind === "purposes") sendMessage({kind: "purposes", id: msg.id, version: msg.version, mask: 0, work: null, everyday: null, keys: []});
    else if (msg.kind === "cellModes") sendMessage({ kind: "cellModes", id: msg.id, version: msg.version, modes: null });
    else if (msg.kind === "flowRail") sendMessage({ kind: "flowRail", id: msg.id, version: msg.version, mask: 0, sums: null });
    else if (msg.kind === "flows") sendMessage({ kind: "flows", id: msg.id, version: msg.version, packed: null });
    else if (msg.kind === "icSel" || msg.kind === "icStation") sendMessage({ kind: msg.kind, id: msg.id, version: msg.version, mask: 0, packed: null });
    else if (msg.kind === "purposeModes") sendMessage({ kind: "purposeModes", id: msg.id, version: msg.version, mask: 0, modes: null });
    else if (msg.kind === "transfers") sendMessage({ kind: "transfers", id: msg.id, version: msg.version, mask: 0, pairs: null });
    else if (msg.kind === "trip") sendMessage({ kind: "trip", id: msg.id, version: msg.version, mask: 0, periods: [], answers: null });
    else if (msg.kind === "icTrip") sendMessage({ kind: "icTrip", id: msg.id, version: msg.version, mask: 0, periods: [], answers: null });
    else if (msg.kind === "bare") sendMessage({ kind: "bare", id: msg.id, commute: null, masks: [], parts: [] });
    else if (msg.kind === "bareFlows") sendMessage({ kind: "bareFlows", id: msg.id, packed: null, masks: [], work: [], everyday: [], keys: [] });
    else if (msg.kind === "bareSquares") sendMessage({ kind: "bareSquares", id: msg.id, xy: null, share: null });
    else if (msg.kind === "airLegs") sendMessage({ kind: "airLegs", id: msg.id, version: msg.version, mask: 0, legs0: null, legs1: null });
    else if (msg.kind === "zoneSquares") sendMessage({ kind: "zoneSquares", id: msg.id, xy: null, sq: null, share: null });
    else if (msg.kind === "regLegs") sendMessage({ kind: "regLegs", id: msg.id, version: msg.version, mask: 0, legs: null });
    else if (msg.kind === "icEveryday") sendMessage({ kind: "icEveryday", id: msg.id, version: msg.version, mask: 0, legs: null });
    else if (msg.kind === "icZone") sendMessage({ kind: "icZone", id: msg.id, version: msg.version, mask: 0, zone: null });
    else if (msg.kind === "tripLengths") sendMessage({ kind: "tripLengths", id: msg.id, version: msg.version, mask: 0, edges: new Float32Array(0), commute: null, everyday: null, kinds: null });
  }
}

/** T-327: ask the waiting questions again; those still ahead of this worker wait on. */
export function answerWaiting() {
  const w = waiting;
  waiting = [];
  for (const m of w) query(m);
}

/**
 * Transfers with either end at one of `nodes` (T-176): every population of the job, every period
 * this worker holds, each (arriving, leaving) route node pair once. Asked for one station complex
 * on selection, so the answer is a few thousand numbers, never the whole network's. The totals are
 * in whole steps in an f64, by route node pair, so the page's sum over workers is the same however they hold the
 * populations (the clock's platform crowds read it).
 */
function transfersAt(at: Version, allLive: boolean, nodes: Uint32Array, day: number, covers?: { pops: Set<string>; of: Set<string>; masks: Map<string, number>; mask: number }): Float64Array {
  const sum = new Map<number, number>(), jobNodes = at.nodes;
  // (T-3373 B `covers`: the populations added here, and every one of the clusters holding an asked node, added here
  // or not; a cluster's market part as `market:k`, the clusters split alike in every worker)
  const asked = covers ? new Set(nodes) : null;
  at.clusters.forEach((c, k) => {
    if (covers && c.nodeGlobal.some((g) => asked!.has(g))) {
      for (const id of c.cities) covers.of.add(id);
      if (c.market) covers.of.add(`${MARKET_POP}:${k}`);
    }
    // T-392: a cluster mid-solve has no figures for this network yet (T-402: nor one of a later group)
    if (!isHeld(c) && !(allLive && (groupOf.get(c) ?? state.stageGroup) === state.stageGroup)) return;
    if (covers) {
      for (const id of c.cities) { const p = cities.get(id); if (p && c.pops.includes(p)) { covers.pops.add(id); covers.masks.set(id, p.solved_mask()); } }
      if (c.part && c.pops.includes(c.part)) { const mk = `${MARKET_POP}:${k}`; covers.pops.add(mk); covers.masks.set(mk, c.part.solved_mask()); }
      for (const p of c.pops) covers.mask &= p.solved_mask();
    }
    for (const p of c.pops) {
      const view = viewOf(c, p), local = nodeLocal(view, jobNodes);
      const sel = new Uint8Array(view.nodeGlobal.length);
      let any = false;
      for (const r of nodes) {
        const l = r < jobNodes ? local[r] : -1;
        if (l >= 0) (sel[l] = 1), (any = true);
      }
      if (!any) continue;
      const v = p.transfers_day(sel, day);
      for (let k = 0; k + 2 < v.length; k += 3) {
        const key = view.nodeGlobal[v[k]] * jobNodes + view.nodeGlobal[v[k + 1]];
        sum.set(key, (sum.get(key) ?? 0) + stepOf(v[k + 2]));
      }
    }
  });
  const out = new Float64Array(3 * sum.size);
  let o = 0;
  for (const [key, riders] of [...sum].sort((x, y) => x[0] - y[0])) {
    out[o++] = Math.floor(key / jobNodes); out[o++] = key % jobNodes; out[o++] = riders;
  }
  return out;
}

/**
 * T-326: a station's riders from one city, on its own network (T-756). A station outside it
 * gets the answer a population set on the whole network gives for a station it cannot reach: no
 * riders, every zone listed (`DemandApi.station_riders_day`).
 */
function stationRiders(at: Version, c: JobCluster | undefined, a: DemandApi, station: number, day: number): Float32Array {
  const view = c?.views.get(a);
  const ls = view && view.net.lineN.length ? view.stLocal[station] ?? -1 : -1;
  if (ls >= 0) return a.station_riders_day(ls, day);
  return at.railed && station < at.stations ? new Float32Array(4 + 2 * a.info()[1]) : new Float32Array(0);
}
/** The same for the market's longer trips (`IntercityApi.station_flows_day`), from the part of
 * the station's cluster `c` (T-409); `m` answers for a station in no market cluster. */
function marketStationFlows(at: Version, c: JobCluster | undefined, m: IntercityApi, station: number, day: number): Float64Array {
  const ls = c ? c.stLocal[station] ?? -1 : -1;
  if (ls >= 0) return c!.part!.station_flows_day(ls, day);
  return station < at.stations ? m.no_station_flows() : new Float64Array(0);
}
