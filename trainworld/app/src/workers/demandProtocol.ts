import type { CityId } from "../game/cities";
import type { CorridorBook, CorridorRows } from "../game/demand";
import type { FrameSpec } from "../game/frame";
import type { FareArea } from "../game/fareCurve";
import type { AttractionPoints } from "../game/attractions";
import { PERIODS } from "../game/periods";
import type { AsideAnswer, AsideShown, Snapshot } from "./demandShown";

/** `DemandApi.trip`'s answer layout (sim/src/demand/trip.rs `HEAD`, `PAIR_LEN`, `LEG_LEN`). */
export const TRIP_LAYOUT = { HEAD: 48, PAIR_LEN: 20, LEG_LEN: 16 } as const;
/** `IntercityApi::market_trip`'s answer: `MT_HEAD` and `MT_PAIR_LEN` in market_trip.rs. */
export const MARKET_TRIP_LAYOUT = { HEAD: 27, PAIR_LEN: 7 } as const;
/** T-2879: the crowding round shown early before refining to `ROUNDS` (3). */
export const EARLY_ROUND = 2;
// Messages between the main thread and the demand workers (T-026, T-021; notes/T-026.md).
//
// Each worker owns a copy of the city (parsed from the pack it is sent once) and a fixed set of
// the day's five periods (game/periods.ts). A `solve` carries the whole network, packed; the
// worker answers with one `result` per period and round as each lands (round 0 = the free-flow
// first estimate, then crowding rounds), then `done`. A worker solves each cluster of the network
// on its own (T-326, demandClusters.ts); every answer is in the whole network's stations and route
// nodes. A newer `solve` arriving mid-way supersedes
// the running one at the next period boundary: the old version's remaining results are never
// sent.

/**
 * The network packed for `DemandApi.set_network` (sim/src/demand/api.rs). Stations are indices
 * into the snapshot's station list; lines are in the snapshot's order.
 */
export interface DemandNetwork {
  /** the world frame of `stXY` (T-125): the loaded game's */
  frame: FrameSpec;
  /** x, y per station in that frame; each pack receives a copy in its own frame */
  stXY: Float32Array;
  /** each station's complex (T-161, `DemandApi.set_complexes`): equal numbers are one complex */
  complex: Uint32Array;
  /** each station's upgrades (T-1281, `DemandApi.set_upgrades`), absent where none has any */
  ups?: Uint8Array;
  /** station pairs joined by a passage, flat (T-1281, `DemandApi.set_passages`), absent where none */
  passages?: Uint32Array;
  /** station pairs the player separated, flat (T-4048, `DemandApi.set_apart`), absent where none */
  apart?: Uint32Array;
  /** stops per line */
  lineN: Uint32Array;
  /** station index of every stop, line after line */
  stops: Uint32Array;
  /** T-3348 (`DemandApi.set_back_stops`): parallel to `stops`, the station run 1 stops at there (the
   * stop's own where it is the same); absent where every line stops alike both ways */
  back?: Uint32Array;
  /**
   * Riding seconds, 6 per stop: for each line, per run (0 = stops in order, 1 = reversed) and
   * demand level (high, medium, low), `n` values indexed by stop k in the line's own order.
   * Run 0: stop k to k + 1 (0 at the last stop); run 1: stop k to k - 1 (0 at the first).
   * Includes the dwell at the stop the train leaves.
   */
  times: Float32Array;
  /** trains an hour, 3 per line: high, medium, low */
  tph: Float32Array;
  /** cars per train, per line */
  cars: Float32Array;
  fare: {
    base: number;
    perKm: number;
    nodes?: [number, number][];
    scales?: Record<string, number>;
    byCity?: boolean;
    cityScales?: Record<string, number>;
    hsr?: number;
    ferry?: number;
    ferrySmall?: number;
    ferryLarge?: number;
    bus?: number;
    brt?: number;
    transfer?: number;
    lines?: Record<string, number>;
    zones?: FareArea[];
  };
  /** T-4632: a sandbox's border table (game/borderTable.ts `bordersJson`), which every market part is composed with;
   * absent where it is empty */
  borders?: string;
  /** T-3740 (`DemandApi.set_fare_zones`): each station's fare zone code (game/fareZones.ts, the fare area's id), 0
   * for none; absent where none has one */
  fz?: Uint32Array;
  /** T-3758 (`set_fare_zones`): per route node (as `hopKm`) 1 where its line pays the distance fare; absent with no
   * `fz` or none */
  fzDist?: Uint8Array;
  /** T-3758: per route node the fare zone codes of the stations its trains pass to the next stop without stopping,
   * `fzPass[fzPassOff[r]..fzPassOff[r + 1]]`; absent with no `fz` or none */
  fzPassOff?: Uint32Array;
  fzPass?: Uint32Array;
  /** km per route node: each line's forward stops then reverse stops, 0 at each end */
  hopKm: Float32Array;
  /** T-1626 (`DemandApi.set_fare_mul`): each route node's fare multiplier, as `hopKm`; absent: all 1 */
  fareW?: Float32Array;
  /** T-3578 (`DemandApi.set_base_mul`): each route node's line's own fare multiplier, which the base takes
   * too, as `hopKm`; absent: all 1 */
  baseW?: Float32Array;
  /** T-3748, T-3753: each population's curve extra and base extra come back in its own dollars (the market's in the
   * curve's, a city's at its country's multiple); each route node's is charged at the multiple of the stop it leaves,
   * `fareS` the extra's and `baseS` the base's (`stopFareScales`), as `hopKm`. Read only by the figures' sums, never
   * sent to a solve; absent: all 1 */
  fareS?: Float32Array;
  baseS?: Float32Array;
  /** T-842 (`DemandApi.set_span`): per period and route node (`q * route nodes + r`, route nodes
   * as `hopKm`), the share of riders with a train due within their tolerance; empty or absent:
   * 1 everywhere */
  span?: Float32Array;
  /** T-4514 (`DemandApi.set_gaps`): per period and route node as `span`, the factor on the evenly spaced wait of the
   * shared stretch the route node leaves on; absent: 1 everywhere */
  gaps?: Float32Array;
  /** T-3978 (`DemandApi.set_islands`): per route node as `hopKm`, its island platform id (0 for none); absent: none */
  islands?: Uint32Array;
  /** T-1464 (`DemandApi.set_bus`): per stop (parallel to `stops`) the points of its stretch of
   * bus route, 0 for none, and their x, y after one another in `frame`; absent with no buses */
  catchN?: Uint32Array;
  catchXY?: Float32Array;
  /** T-2196 (`EverydayApi.set_ferry`): 1 for each ferry line, 0 for the rest; absent with none */
  ferry?: Uint8Array;
  /** T-2926 (`DemandApi.set_tram_lines`): 1 for each tram line, 0 for the rest; absent with none */
  tram?: Uint8Array;
  /** T-3888 (`set_stairs`): 1 for each ferry line, whose trips pay no stairs; absent with none */
  pierLines?: Uint8Array;
  /** T-4041 (`set_stairs`): per stop (as `stops`), 1 at a tram stop on the street, where a trip pays no boarding cost; absent with none */
  streetStops?: Uint8Array;
}

/** T-377: a zone's part of the world market (`data/packs/<id>.market.json`). */
export interface MarketPack { id: CityId; pack: string | Uint8Array }

/** T-776: the world market's rows (app/src/game/market-rows.json), as text or UTF-8 bytes; given
 * with or before a worker's first market pack, which cannot open without them. */
export type MarketRows = string | Uint8Array;

/** T-492: a pack a worker could not open: the zone, whether it was its market pack, and why */
export interface OpenRejected { id: CityId; market: boolean; error: string }

/** T-1255: the riders coming to the platforms per route node: the free-flow pass's boardings, at
 * least the rounds' (before the cap), into `free` */
export function comeMax(free: Float32Array, rounds: Float32Array): Float32Array {
  for (let k = 0; k < free.length; k++) free[k] = Math.max(free[k], rounds[k]);
  return free;
}
/** The account's riders coming (`result.arrive`): everyone who would ride where the queue turned
 * riders away (their trains carry no more), the riders who ride elsewhere, so the account's
 * boardings stay demand's; worked out into `come` (`comeMax`) */
export function arriveOf(come: Float32Array, rounds: Float32Array, board: Float32Array): Float32Array {
  for (let k = 0; k < come.length; k++) come[k] = board[k] < 0.999 * rounds[k] ? Math.max(come[k], board[k]) : board[k];
  return come;
}
/**
 * T-1607: one side of a period shared by two workers (its cities' populations in one, its market
 * in the other): that side's segment loads, boardings and alightings after `round`, summed on the
 * whole network's route nodes (3 x nodes), for cluster `cluster` (index in the job's clusters).
 * The page passes it on to the other side's worker.
 */
export type Loads = { kind: "loads"; version: number; cluster: number; period: number; round: number; side: "cities" | "market" | "held"; loads: Float32Array | Float64Array;
  /** T-3373 B (`solve.split`, side "held"): the sending worker, and the workers holding the cluster's other populations */
  from?: number; to?: number[];
  /** T-3373 B stage 6: loads of an edit's local solve or a refine's, not the whole solve's (`local`, `refine`); the
   * riders coming to the platforms, free flow then the last round, 2 x nodes (`come`); a window's final (`window`) */
  tag?: "local" | "refine" | "come" | "window" };
/** T-3373 B stage 6 (`solve.split`): what a holder knows of each cluster of a solve before setting it up (`pre`, by
 * cluster index, null where it holds none of it), or the periods it keeps of cluster k after (`keep:<k>`), so every
 * holder decides alike. To `to`, else every other solving worker; the page passes it on */
export type Facts = { kind: "facts"; version: number; key: string; from: number; to?: number[]; data: (ClusterFacts | null)[] | number };
/** T-3373 B stage 6: one holder's part of a cluster's keep and local-solve tests (demand.worker.ts `agree`) */
export interface ClusterFacts {
  /** its populations of the cluster; whether it holds the cluster's market part */
  pops: number; part: boolean;
  /** every one holds the cluster's `sig` (T-326) and (under `refresh`) no local period (T-2188); every one is kept within noise of it (T-1862) */
  same: boolean; noise: boolean;
  /** the periods every one holds from the last whole solve on these inputs (T-3512 `keptOf`) */
  kept: number;
  /** T-1733: its zones the edit touched, their populations, whether the rest may stay frozen, the touched and all
   * populations' pass ms per period in the last whole solve (-1 where one has none), the periods its frozen
   * populations hold a full trail of, (the market's holder) whether the market's window opens, and (a holder with
   * the market or a frozen city) whether this is an intercity edit (T-2188) */
  edit?: { zones: CityId[]; n: number; ok: boolean; ms: number[]; all: number[]; trail: number; window: boolean; intercity?: boolean };
  /** T-1609: its zones opened again at another level, their populations, whether one is the market, whether the
   * others hold their periods frozen, and the periods those hold a full trail of */
  refine?: { zones: CityId[]; n: number; market: boolean; frozen: boolean; trail: number };
}
/** T-3373 B (`solve.split`): the market's 6 km zones as its holder composed them for `version` (`IntercityApi.zone_boxes`,
 * empty: no market), which the workers holding no market split their clusters by. The page passes it on. */
export type Zones = { kind: "zones"; version: number; zones: Float64Array };
/** T-3373 B stage 3/8: a solve's holding plan (`?split=1`). Every zone the solve covers in the registry's order with
 * its cells' box, its primary solving holder (`by`) and optional per-period solver array (`solver`, length 5, when copied),
 * the market's primary holder (`market`, null: no market open) and optional `marketSolver`, the workers that
 * hold anything (a part's index is a worker's place among them) and this worker's index */
export interface SplitPlan { cities: { id: CityId; box: [number, number, number, number] | null; by: number; solver?: number[]; kinds: number }[]; market: number | null; marketSolver?: number[]; active: number[]; me: number }
/** T-3373 B stage 2: a part's sums before rounding to f32, whole steps (`exactSum.ts`), so the page adds parts
 * exactly: the result's arrays of the same names, and `come` */
export interface ExactParts {
  seg: Float64Array;
  board: Float64Array;
  alight: Float64Array;
  loadOfCrush: Float64Array;
  fareX: Float64Array;
  baseX: Float64Array;
  xferIn: Float64Array;
  come?: [Float64Array, Float64Array];
  parts: { seg: Float64Array; board: Float64Array; alight: Float64Array; lean?: Float64Array };
}

/** T-336: a selection as the regional market's squares: their centres (market metres) and the share
 * of each selected; T-3500: `air`, the zone's airport terminals' squares, four numbers each (x, y,
 * the terminals' weight, of it selected; `IntercityApi.selection`) */
export interface SelSquares { xy: Float32Array; share: Float32Array; air?: Float32Array }

/** Bit q set for every period q: a question answered for the whole day */
export const ALL_PERIODS = (1 << PERIODS.length) - 1;

/** The questions for the demand views, `ToDemand`'s and `FromDemand`'s kinds alike */
const QUERY_KIND_LIST = ["cells", "subSums", "cellModes", "station", "flowRail", "flows", "purposes", "icSel", "icStation", "purposeModes", "transfers", "trip", "icTrip", "bare", "bareFlows", "bareSquares", "tripLengths", "airLegs", "zoneSquares", "regLegs", "icEveryday", "icZone"] as const;
export type QueryKind = (typeof QUERY_KIND_LIST)[number];
const QUERY_KINDS: ReadonlySet<string> = new Set(QUERY_KIND_LIST);
export const isQuery = <T extends { kind: string }>(m: T): m is Extract<T, { kind: QueryKind }> => QUERY_KINDS.has(m.kind);
/**
 * T-3373 B (`solve.split`): who answers a question about a split solve. A zone's own questions go to its solving
 * holder (`bareSquares` there: the squares of a selection of a zone it solves, at the round asked about); the
 * market's to the market's holder; `transfers` to every solving worker, whose answers add. The rest, and any
 * question the page names a worker for (the aux worker's), go as without the split.
 */
export const ZONE_QUERIES: ReadonlySet<QueryKind> = new Set<QueryKind>(["subSums", "station", "flowRail", "purposes", "flows", "purposeModes", "trip", "tripLengths", "bareSquares"]);
export const MARKET_QUERIES: ReadonlySet<QueryKind> = new Set<QueryKind>(["icSel", "icStation", "icTrip", "airLegs", "regLegs", "icEveryday", "icZone"]);
/** T-3373 B: an answer about a split solve lists the populations it covers (`pops`): zone ids, and this for the
 * market (every cluster's part), each over the periods of the answer's `mask` */
export const MARKET_POP = "market";

export type ToDemand =
  /** start the WASM with the periods this worker solves; city packs (header text and .bin) and
   * zones' market packs may come here or in `open`s after it (T-149) */
  | { kind: "init"; packs: { id: CityId; header: string; bin: ArrayBuffer }[]; intercity?: MarketPack[]; rows?: MarketRows; periods: number[]; aux?: boolean;
      /** T-173: open a small synthetic everyday layer first (`everyday_warm_up`), before `ready` */
      warmEveryday?: boolean;
      /** T-2802: the least the WASM memory grows by, bytes (`heapStep` in deviceMemory.ts) */
      heapStep?: number;
      /** T-2868: declared maximum WebAssembly memory, bytes (`demandMaxMemory` in deviceMemory.ts); absent on 64-bit */
      maxMemory?: number;
      /** T-4696: the page sends the attractions (`attractions`) after this, one download for every worker; without it the worker loads the file itself */
      attractionsFollow?: boolean;
      /** T-325, the aux worker: each solving worker's periods, in worker order, so a zone it holds
       * alone answers period group by period group as the solving workers would */
      groups?: number[][];
      /** T-4103: a solving worker that also holds the zones open bare and answers the aux worker's questions (a phone's
       * pool has no aux worker, `phoneLoad`); `groups` as for the aux worker */
      bareToo?: boolean;
      /** T-1607: the periods whose market this worker solves in a solve with the barrier (`share`
       * true in every solving worker when any market sits apart from its period's cities) */
      markets?: number[]; share?: boolean;
      /** T-3373 B stage 2 `?exactSum=1`: sums across populations in whole steps (`exactSum.ts`); dev
       * `?sumOrder=reverse` (`reverseSums`): their populations taken in reverse order */
      exactSum?: boolean; reverseSums?: boolean }
  /** open more city packs and/or zones' market packs (T-149, T-377); answered by `opened`. A
   * market pack is its text or, from the page, its UTF-8 bytes (T-180: decoded in the worker; the
   * aux worker, which never opens one, gets empty bytes). `bare` (T-325, aux worker only): a zone
   * no station reaches, opened for its bubbles and city figures alone (no rail, so no solve needs
   * it); a later `open` of the same pack without `bare` adds it to the solves as well. `drives`
   * (T-279): the routed drives (market-drives.bin), with the rows, and `corridors` (T-4199) the corridor file. `first` (T-1533): the zone in
   * view's pack, opened ahead of the opens waiting and on its own. A pack's `level` (T-1223, `lod::COARSE` 1;
   * fine when absent): a solving worker holding the zone at another level opens it again at this one
   * (once the solve in hand ends, if it covers the zone); the aux worker opens every zone fine */
  | {
      kind: "open";
      packs: { id: CityId; header: string; bin: ArrayBuffer; level?: number }[];
      intercity?: MarketPack[];
      rows?: MarketRows;
      drives?: Uint8Array;
      corridors?: Uint8Array;
      bare?: boolean;
      first?: boolean;
      /** T-4632: with `rows`, the border table the solves will have (`DemandNetwork.borders`), so the worker's first
       * composition is made with it */
      borders?: string }
  /** T-301: close city packs and zones' market packs (`markets`) no longer needed, freeing their
   * WASM memory for the next pack; `bare`: the aux worker's bare copies. A pack the solve in hand
   * covers closes when that solve ends, unless an `open` of it comes first. Answered by `closed`. */
  | { kind: "close"; ids: CityId[]; markets?: CityId[]; bare?: boolean }
  /** solve every period of this worker on `net`: free flow, then `rounds` crowding rounds */
  | { kind: "solve"; version: number; net: DemandNetwork; rounds: number;
      /** T-4343: a load's crowding rounds each take this much of the first round's time (the browser's last measured ratio), sizing the units no passes time yet */
      later?: number;
      /** T-327: start each crowding round only once `go` allows it */
      barrier?: boolean;
      /** T-326 `?perfOff=clusters`: solve the network as one cluster */
      whole?: boolean;
      /** T-409 `?perfOff=oneMarket`: the market's zones as one, so its clusters merge through it */
      oneMarket?: boolean;
      /** T-756 `?perfOff=reach`: every population on its whole cluster, not its reach */
      wide?: boolean;
      /** T-780, T-874 `?perfOff=chunks`: the market and the commutes solve every zone pair, none sampled */
      exactMarket?: boolean;
      /** T-2641 `?perfOff=farChunks`: the market deals a far trip's end zones in T-780's chunk at every distance */
      nearChunks?: boolean;
      /** T-124 `?perfOff=periods`: a cluster solved solves every period, none kept */
      fresh?: boolean;
      /** T-393: the city in view: its cluster is solved first */
      first?: CityId;
      /** T-2453: zones whose clusters come next, in order (the zone the city view shows) */
      next?: CityId[];
      /** T-2459: the zone in view is solved elsewhere (the focus pool): with the barrier, `next`'s
       * clusters go before `first`'s */
      focused?: boolean;
      /** T-1533: a rough solve of these zones alone (no market), while the packs a whole solve needs
       * still open: it starts ahead of the opens waiting, which wait for it */
      only?: CityId[];
      /** T-2045: the focus pool's solve of `only`: kept once solved, though its free flow was
       * estimated (no whole solve ever reuses it there), so its zone answers after the next solve */
      keep?: boolean;
      /** T-1538 `?perfOff=estimate`: no period's first figures estimated from another's */
      exact0?: boolean;
      /** T-1543: this solving worker's part k of n: a free-flow round shown before it is solved (a
       * rough solve's, the zone in view's preview after an edit) is one period solved in n parts of
       * its origins, every period estimated from each part, sent as `result`s with `part` that the
       * page adds up */
      part?: [number, number];
      /** T-1174: every market part made afresh from the newest composition, as a worker started
       * now has them (sent after a worker is replaced, so all workers' parts are alike again) */
      freshParts?: boolean;
      /** T-1862 `?perfOff=noise`: a cluster keeps its result only on exactly the network it solved */
      exactKeep?: boolean;
      /** T-2624 `?perfOff=steps`: a local result's periods sent together once all are solved, not each as it ends */
      oneSend?: boolean;
      /** T-2624 `?perfOff=wholeSteps`: an edit's whole solve of the zone in view's cluster round after round, not period after period */
      roundFirst?: boolean;
      /** T-2624: no free-flow preview after the edit (`?perfOff=preview` sends one): every line has the stops the shown
       * figures were solved on, so the page would take nothing from it */
      noPreview?: boolean;
      /** T-3512, dev `?localShare=a,b`: solving worker i's own `LOCAL_SHARE_MAX`, so two workers can be
       * made to disagree (one solving locally, one going straight to the whole solve) */
      localShare?: number[];
      /** T-1733: the network's line ids (`lineN` order) and station ids (`stXY` order), so a worker
       * can carry what it holds solved over to the next network's route nodes */
      ids?: { lines: string[]; stations: string[] };
      /** T-3373 B stage 3 (`?split=1`): this worker solves only the zones and market it holds, every period, and
       * trades each round's loads with the other holders of a cluster through the page */
      split?: SplitPlan;
      /** T-2188: the idle refresh, a whole solve of the network solved last: the clusters holding a period from a
       * local solve (an edit's that ended there, a T-1609 refine) are solved whole in those periods */
      refresh?: boolean;
      /** T-4220: before its whole solve's first set-up, send what is on screen (`shown`) */
      snap?: boolean;
      /** T-4220 stage 4, a focus worker: a side job, the zones `aside` plans fresh for `net` against the figures on screen
       * (the snapshot of generation `gen`, `shown` when the worker does not hold it; `cities` as `aside`'s) solved here
       * in the periods it solves, each period's `result` sent as it ends (`cluster.aside`), then the fresh zones' `sums`
       * and `asideDone`. Of the other fields it takes `version`, `net`, `ids`, `rounds`, `fresh`, `exactMarket` and
       * `nearChunks` */
      aside?: { gen: number; cities: CityId[]; shown?: AsideShown } }
  /** T-327: every worker has finished `round - 1` of `version`, so this worker may start `round`.
   * A worker ahead waits at the boundary holding its last round, so every worker holds the round
   * after the published one at some moment, and a question about it can be answered (the final
   * waits on the slowest worker either way). `group` (T-402, 0 when absent): the solve's group of
   * clusters the round is of, as `plan.ahead` says (0 the cluster solved ahead, 1 the rest) */
  | { kind: "go"; version: number; round: number; group?: number }
  /** T-1733: every worker's local result after an edit is shown and a moment has passed: the whole solve of `version` may start */
  | { kind: "whole"; version: number;
      /** T-4220 stage 8: sent as the plans came in (a worker solves nothing locally, T-1733): no local result of the
       * solve is shown */
      early?: true }
  /** T-2188: every solving worker's local stage of `version` opens no market window (`plan.final`): each ends the
   * solve at its local results, its edited clusters left holding them, with no whole solve after */
  | { kind: "endLocal"; version: number }
  /** T-1533: the zone in view changed: its pack, if still waiting to open, goes ahead of the others */
  | { kind: "first"; id: CityId }
  /** T-1904: the kind of day shown (`day` as a query's) and the zones whose bubbles are drawn (the
   * zone in view and the nearby zones; none while the bubbles are off): a solve's `sums` for those
   * zones carry that day's too */
  | { kind: "view"; day: number; zones: CityId[] }
  /** T-1008: the page has lost the corridor books sent: the next results carry theirs again */
  | { kind: "corridorsAgain" }
  /** T-2136: the table rows of the market whose book has `key` touching `place` */
  | { kind: "rows"; id: number; key: string; place: number }
  /** T-1174, dev server only (`twDemand.client.debugPanic`): make this worker's WASM panic, `now`
   * or in the running solve's next step */
  | { kind: "debugPanic"; when: "now" | "solve" | "stall"; oom?: boolean }
  /** T-4696, T-3160: the world's attractions as typed columns (`init`'s `attractionsFollow`) */
  | { kind: "attractions"; rows: AttractionPoints }
  /** T-1205: the pool has shrunk: this worker's periods from now on (`init`'s `periods`, `groups`) */
  | { kind: "periods"; periods: number[]; groups?: number[][]; markets?: number[]; share?: boolean }
  /** T-1607: a period's loads from the worker solving the other side of it (`FromDemand` "loads") */
  | Loads
  /** T-4220 stage 3, a focus worker: plan a side job for `net` (the newest network) against the figures on screen,
   * answered by `asidePlan`. `cities`: the zones the main pool's solve of `net` covers, in the registry's order; `gen`:
   * the snapshot's (`shown`, sent when the worker does not hold that generation); `fresh` as `solve.fresh` */
  | { kind: "aside"; version: number; net: DemandNetwork; ids: { lines: string[]; stations: string[] }; rounds: number; cities: CityId[]; gen: number; shown?: AsideShown; fresh?: boolean }
  | Zones
  | Facts
  // Queries for the demand views (T-078, notes/T-078.md, `QUERY_KINDS`), answered between periods.
  // `id` matches the reply; `version` is the solve they ask about: a worker that has moved on to a
  // newer network answers with nulls. Every query also carries `day` (T-260, game/ui.ts `shownDay`,
  // 0 when absent): the day its answer weighs the periods for (0 weekday, 1 Saturday, 2 Sunday, 3 the
  // average day, T-464, T-262). A question that reads the periods' state may also carry `wait`
  // (T-327): if this worker has not yet reached `round` of `version`, it is answered as soon as it
  // has, just before that round's last `result`.
  /** the city's cells and zones (static; any worker); `frame`: the world frame the answer's
   * coordinates are wanted in (T-125) */
  | { kind: "cells"; id: number; city: CityId; frame: FrameSpec }
  /** rail trips by subzone over this worker's periods (`DemandApi.sub_sums`) */
  | { kind: "subSums"; id: number; city: CityId; version: number; round: number }
  /** commuters a day per cell by mode from every worker's `subSums` added up (one worker) */
  | { kind: "cellModes"; id: number; city: CityId; version: number; round: number; sums: Float32Array }
  /** one station's riders over this worker's periods (`DemandApi.station_riders`); `station`
   * indexes the solve's station list (`DemandNetwork.stXY`) */
  | { kind: "station"; id: number; city: CityId; version: number; round: number; station: number }
  /** a selection's rail trips over this worker's periods (`DemandApi.flow_rail`, T-098); `end`
   * 0 homes, 1 jobs; `cells` pack cell ids */
  | { kind: "flowRail"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array }
  | { kind: "purposes"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array }
  /** the selection's commuters by mode spread over the far end, from every worker's `flowRail`
   * added up (`DemandApi.flows`, one worker) */
  | { kind: "flows"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array; sums: Float32Array }
  /** longer trips (T-118) of a bubble selection's cells over this worker's periods
   * (`IntercityApi.selection_flows`); `end` 0 homes, 1 jobs; `cells` pack cell ids of `city` */
  | { kind: "icSel"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array;
      /** T-336: the selection's squares, from the aux worker's `bareSquares`, for a zone open bare
       * there (this worker does not hold it); `cells` and `end` are then unread */
      sq?: SelSquares }
  /** a station's longer-trip rail riders over this worker's periods (`IntercityApi.station_flows`) */
  | { kind: "icStation"; id: number; city: CityId; version: number; round: number; station: number }
  /** one everyday purpose's local trip legs per cell by mode over this worker's periods
   * (`EverydayApi.cell_modes_of`, T-158); `purpose` indexes `EVERYDAY_KEYS` (game/purposes.ts) */
  | { kind: "purposeModes"; id: number; city: CityId; version: number; round: number; purpose: number;
      /** T-4658: the airport's terminals alone at the activity end (`EverydayApi.cell_modes_of_day_terminals`), not its visitors' ends counted as destinations */
      terminals?: boolean }
  /** transfers over this worker's periods (T-176), every population and purpose together, with
   * either end at one of `nodes` (route nodes, the result arrays' order) */
  | { kind: "transfers"; id: number; city: CityId; version: number; round: number; nodes: Uint32Array }
  /** the trip explorer (T-195): one trip from `from` to `to` (world metres) in every period this
   * worker holds, as a commute (`DemandApi.trip`), or with `purpose` (T-586: an index into
   * `EVERYDAY_KEYS`) as that everyday purpose (`EverydayApi.trip`; answers 0 for a city without it) */
  | { kind: "trip"; id: number; city: CityId; version: number; round: number; from: [number, number]; to: [number, number]; purpose?: number }
  /** T-866: the trip explorer between zones, in every period this worker holds
   * (`IntercityApi.market_trip`): the longer trips of a selection's cells (as `icSel`) with place
   * `far`, or its 6 km zone `farGid` (-1 the whole place) */
  | { kind: "icTrip"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array; far: number; farGid: number;
      sq?: { xy: Float32Array; share: Float32Array };
      /** T-885: the near end is place `place` (or its 6 km zone `gid`) rather than `cells`
       * (`IntercityApi.market_trip_between`) */
      near?: { place: number; gid: number } }
  /** T-325, the aux worker: a bare zone's legs per cell with no rail, any version. `purpose` -1:
   * commutes and every everyday purpose, -2: commutes alone, k >= 0: everyday kind k alone */
  | { kind: "bare"; id: number; city: CityId; version: number; round: number; purpose: number; terminals?: boolean }
  /** T-336, the aux worker: a bubble selection of a bare zone, as `flows` and `purposes` answer
   * for a solved one; any version */
  | { kind: "bareFlows"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array }
  /** T-336, the aux worker: a bare zone's selection as the regional market's squares, for the
   * solving workers' `icSel` */
  | { kind: "bareSquares"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array }
  /** T-3500: the airport trips across zone lines over this worker's periods at points of the zone
   * (market metres, `IntercityApi.airport_legs_day`): `xy0`, `w0` its homes with airport trips and
   * their weight, `xy1`, `w1` its terminals */
  | { kind: "airLegs"; id: number; city: CityId; version: number; round: number; xy0: Float32Array; w0: Float32Array; xy1: Float32Array; w1: Float32Array }
  /** T-3503: the zone's 600 m squares and each cell's square and share of it at each end, from a
   * worker holding the zone (the aux worker's copy for a zone open bare) */
  | { kind: "zoneSquares"; id: number; city: CityId; version: number; round: number }
  /** T-3503: the regional layer's legs with other places at the zone's squares (market metres) over
   * this worker's periods (`IntercityApi.zone_legs_day`); `kinds`: bit 0 longer trips, bit 1
   * commutes, bit 2 + k everyday kind k */
  | { kind: "regLegs"; id: number; city: CityId; version: number; round: number; xy: Float32Array; kinds: number }
  /** T-4610: a zone place's everyday outings across its lines by partner place over this worker's periods
   * (`IntercityApi.everyday_partner_legs`) */
  | { kind: "icEveryday"; id: number; city: CityId; version: number; round: number; place: number }
  /** T-4753: the open 6 km zone of market place `place` nearest (x, y), market metres, within `max` m
   * (`IntercityApi.zone_near`); the point and `max` in the market frame */
  | { kind: "icZone"; id: number; city: CityId; version: number; round: number; place: number; x: number; y: number; max: number }
  /** T-2365: the zone's trips by length over this worker's periods (`DemandApi.trip_lengths_day`,
   * `EverydayApi.trip_lengths_day`); `bare`: the aux worker's for a zone open bare, every period */
  | { kind: "tripLengths"; id: number; city: CityId; version: number; round: number; bare?: boolean };

/** T-1205: the WASM heap in use and the most it has been since the worker's last solve began
 * (`wasm_heap_bytes`, `wasm_heap_peak`), bytes */
export type Heap = [live: number, peak: number];

/** T-325: a bare zone's figures per period (index q), as a solve's `result` would carry them:
 * `citySummary`'s numbers and `cityParts`'s, the latter in the order of its own `keys`. */
export interface BareFigures { summary: number[][]; parts: number[][]; keys: string[] }

export type FromDemand =
  | {
      kind: "ready";
      cityInfo: Record<CityId, number[]>;
      /** WASM start and pack parse + gravity rebuild, ms */
      wasmMs: number;
      openMs: number;
      /** a solve on a small network, so V8 has optimised the kernel before the first real one */
      warmMs: number;
      /** demand_periods(): 6 numbers per period (from, to, level, to-work share, to-home share, peak-hour factor) */
      periods: number[];
      /** T-260 `day_factors()`: load factor per kind of day, purpose and period, then each day's
       * trip rate per purpose (sim/src/demand/days.rs) */
      days: number[];
      /** `airport_visitors()`: the visitors' share of an airport's trip ends (sim/src/demand/everyday.rs) */
      airportVisitors: number;
      /** WASM linear memory, bytes */
      memBytes: number;
      /** T-2868: declared maximum WebAssembly memory actually used, bytes (32-bit browsers only) */
      maxMemBytes?: number;
      heap?: Heap;
    }
  /** T-1195: one pack of an `open` is in (a zone's, or with `market` its market pack): the loading
   * bar's progress through a batch, which may take minutes */
  | { kind: "packOpened"; id: CityId; market?: boolean }
  /** an `open` is done: its cities' info as `ready`'s, and the zones whose market packs it opened */
  | { kind: "opened"; cityInfo: Record<CityId, number[]>; markets: CityId[]; openMs: number; warmMs: number; memBytes: number; heap?: Heap;
      /** T-3373 B: each city pack opened's cells' box (`cellBox`), which a worker not holding it joins clusters by */
      boxes?: Record<CityId, [number, number, number, number] | null>;
      /** T-3373 B: each city pack opened's everyday purposes (`EverydayApi.purpose_count`, 0 without the layer) */
      kinds?: Record<CityId, number>;
      /** T-325: the packs were opened bare (aux worker), with each one's figures */
      bare?: Record<CityId, BareFigures>;
      /** T-492: packs of this `open` that did not open (left out of `cityInfo`, `markets`, `bare`) */
      rejected?: OpenRejected[] }
  /** T-301: a `close` is done (WASM memory never shrinks: the freed space is reused) */
  | { kind: "closed"; memBytes: number; heap?: Heap }
  | { kind: "failed"; error: string }
  /** T-1174: the WASM panicked (or ran out of memory): every object it holds may be left borrowed,
   * so the worker does nothing more and the page replaces it. `panic`: `last_panic()`'s text */
  | { kind: "dead"; error: string; panic: string; memBytes: number }
  | {
      kind: "result";
      version: number;
      period: number;
      /** DemandApi.summary(): round, trips, rail, walk, ms, pairs, crowding stats; driving is
       * trips minus rail, walk and (index 13, T-2214) the trips no way serves */
      summary: number[];
      /** T-1300: rail trips per curve dollar dearer on every fare (negative), local and the market's,
       * then each one's reach: its sensitivity-weighted mean trip km over its rider-weighted one */
      fareSense?: [number, number, number, number];
      citySummary: Record<CityId, number[]>;
      /** T-260: per city, trips, rail trips and walked trips of each purpose (`parts.keys` order,
       * the market's longer trips left out), so a weekend's split can be worked out */
      cityParts?: Record<CityId, number[]>;
      intercitySummary: number[];
      /** T-276: IntercityApi.part_summary(): longer trips and rail, then commute legs between
       * zones and rail (both in `intercitySummary`), then (T-1175) everyday legs across a zone
       * line, their rail and walking legs, and their walking legs with no rail */
      intercityParts?: number[];
      /** T-1008: the market's corridor table this result's corridors are of (`CorridorBook.key`);
       * its book rides along the first time this worker sends its key (T-2136) */
      corridorKey?: string;
      corridorBook?: CorridorBook;
      /** T-1008: the period's factors of the table's longer trips and commute legs */
      corridorShares?: [number, number];
      /** the table rows with rail, six numbers each: corridor, rail trips, commute rail legs, its two
       * places, its share flying as a `shareCode` (T-2136) */
      corridorRail?: Float64Array;
      /** T-378: per place, its longer trips in the period with places that have no zone, each way */
      elsewhere?: number[];
      /** T-3503: the everyday outings across a zone line with another place in the period, four
       * numbers a place with any: place, legs with an end there, rail legs, walking legs */
      everydayPlaces?: number[];
      /** per route node (line by line, run 0 stops then run 1 stops): riders in the period */
      seg: Float32Array;
      board: Float32Array;
      alight: Float32Array;
      /** T-1255: per route node, the riders coming to the platform in the period: at least `board`,
       * those beyond it riders who would ride if the trains had room (the free-flow pass's), whom
       * the boarding account turns away from a full platform */
      arrive?: Float32Array;
      /** busiest-hour load on the segment leaving the node, share of crush capacity */
      loadOfCrush: Float32Array;
      /** per route node, US$ in the period: the fare curve's extra on the trips first boarding there
       * (T-1143, the sims' `fare_extra`; all 0 for a straight line) */
      fareX?: Float32Array;
      /** T-3578: per route node, US$ in the period: what the lines' own multiples add past one base (below 0
       * under 1), on the km ridden (the sims' `base_extra`); all 0 while no line has one. Income adds it to the base
       * fares it shares out (game/money.ts `baseTrips`), not to any line */
      baseX?: Float32Array;
      /** riders boarding at each route node after changing lines in the period, every purpose
       * (T-1530, the sims' `transfers_in`), one block of route nodes per kind of day
       * (`DEMAND_DAYS` order), each population's scaled as its `transfers_day` scales its pairs:
       * the stations' transfers without a query */
      xferIn?: Float32Array;
      /**
       * The same `seg`, `board` and `alight` split by trip purpose (T-158, the map's purpose
       * filter): `keys` (game/purposes.ts `PurposeKey`) and, per key in that order, one block of
       * one value per route node. The purposes add up to the totals. Crowding is never split.
       * `lean` (T-1373): the longer trips times their pair's lean, a block each of seg, board and
       * alight; a going-out day's longer trips are theirs plus it, a coming-back day's less it.
       */
      parts?: { keys: string[]; seg: Float32Array; board: Float32Array; alight: Float32Array; lean?: Float32Array };
      /** this stage in the worker, ms, and set_network's ms when this was the version's first stage */
      ms: number;
      setupMs: number;
      memBytes: number;
      /** T-392: one cluster's final figures alone, sent the moment it is solved while the solve goes
       * on with other clusters: its cities (only theirs in `citySummary`), whether the market is in it
       * (else the intercity fields are empty), its lines (indices into the network's); every array
       * still the whole network's, zero off the cluster. T-402: in a solve with the barrier, the
       * cluster solved ahead (`plan.ahead`) sends one per round, the round in `summary[0]`.
       * T-1733 `local`: the cluster after an edit with only `cities` (the zones the edit touched)
       * solved, against the others' frozen loads, ahead of its whole solve; its lines' figures carry
       * every population's riders, the market's as last solved. T-2624 `step`: one period's final of an edit's
       * whole solve of the cluster, sent as it lands, before the cluster's others */
      cluster?: { cities: CityId[]; market: boolean; lines: Uint32Array; local?: boolean; step?: boolean;
        /** T-4220 stage 4: a side job's, with `local`: the fresh zones solved against the figures on screen, every other
         * population's figures as shown */
        aside?: true };
      /** T-2045: in a solve of `only` zones, the lines it gives figures (indices into the network's) */
      onlyLines?: Uint32Array;
      /** T-1543: one worker's part k of n of the period's origins (`solve.part`): every figure is the
       * part's, to be added to the other parts', the market's only in the worker holding the period.
       * `fareRaw`: the sums `fareSense`'s local reach is worked out from (rail trips per curve
       * dollar, the same times km, rail trips, their km), which add up where reaches do not */
      part?: [number, number];
      fareRaw?: [number, number, number, number];
      /** T-1607: a part's boardings summed as `arrive` reads them (the free-flow pass's, the last
       * round's before the cap), so the page works `arrive` out again from the added parts */
      come?: [Float32Array, Float32Array];
      /** T-3373 B stage 2 (`exactSum`): with `part`, the part's sums before rounding */
      exact?: ExactParts;
    }
  | Loads
  | Zones
  | Facts
  /** T-392: at a solve's start, the cities of each cluster it solves (in order) and of those it
   * keeps. `ahead` (T-402, a solve with the barrier): the cities of the cluster in view, stepped
   * through its rounds alone (group 0) before the other clusters together (group 1) */
  | { kind: "plan"; version: number; solving: CityId[][]; kept: CityId[]; ahead?: CityId[];
      /** T-1733: how many clusters this worker solves locally first, after an edit */
      local?: number;
      /** T-2188: none of those opens a market window (T-1735: a city edit), so its local result may be final */
      final?: boolean }
  /** `clusters` (T-326): how many kept their result, and how many were solved; `periods` (T-124):
   * of this worker's periods in the clusters solved, how many were kept and how many solved */
  /** T-2729: an edit's solve's units on this worker, done and planned by stage (0 its local solve, 1
   * the whole solve), the stage of the unit begun or ended, whether one is in hand (`busy`) and each
   * stage's mean unit time, ms (0: not known). T-3599: `left`, each stage's units not ended by their
   * expected ms from the last passes; `blind`, the size (populations) of those with none; `cur`, the unit
   * in hand's (null: none), `curSize` its size; `sizeMs`, this solve's ms a population (from its units with
   * none once one has ended); T-4343: `blindLate`, `viewBlindLate`, `curLate` and `sizeMsLate` the same for the units of the crowding rounds after the first, each timed by its own round once one has ended, `sizedLate` their size ended (T-4211); `ran`, `ranExp` and `ranN`, this solve's units ended with one, their ms as run
   * and as expected and how many; `viewLeft`, `viewBlind` and `curView` the same for the units before the
   * zone in view's figures; `leftQ`, `ranQ`, `expQ`, `nQ` and `curQ` the whole solve's by period; T-4361: `gapLeft` and `viewGapLeft`, the ms between units still to come
   * (those to the end and to the view's figures), at the mean gap this solve's units had in their stage so far (0 before one has shown) */
  /** T-3781: a barrier solve's period `period` of round `round` started here (its `result` ends it); a report's
   * diagnosis names the period a quiet worker is in */
  | { kind: "unit"; version: number; round: number; period: number }
  | {
      kind: "work";
      version: number;
      stage: 0 | 1;
      busy: boolean;
      done: [number, number];
      of: [number, number];
      unitMs: [number, number];
      left: [number, number];
      blind: [number, number];
      cur: number | null;
      curSize: number;
      sizeMs: [number, number];
      blindLate: [number, number];
      viewBlindLate: [number, number];
      curLate: boolean;
      sizeMsLate: [number, number];
      sizedLate: [number, number];
      ran: [number, number];
      ranExp: [number, number];
      ranN: [number, number];
      viewLeft: [number, number];
      viewBlind: [number, number];
      curView: boolean;
      leftQ: number[];
      ranQ: number[];
      expQ: number[];
      nQ: number[];
      curQ: number;
      gapLeft: [number, number];
      viewGapLeft: [number, number];
    }
  /** `localHeld` (T-2188): a cluster here holds a period from a local solve no whole solve has replaced since;
   * `unitMs` (T-3373 B stage 8): measured pass ms per period for each unit this worker solved (-1 for periods not solved here) */
  | { kind: "done"; version: number; memBytes: number; heap?: Heap; clusters?: [number, number]; periods?: [number, number]; local?: CityId[]; localHeld?: boolean; unitMs?: Record<string, number[]> }
  /** T-4220 (`solve.snap`): what this worker holds of the figures on screen, before the whole solve sets any of it up */
  | { kind: "shown"; version: number; snap: Snapshot }
  /** T-4220 stage 3: a side job's plan (`aside`) */
  | { kind: "asidePlan"; version: number; gen: number; plan: AsideAnswer }
  /** T-4220 stage 4: a side job (`solve.aside`) has ended: as planned (`plan.refused` absent; `sums`, the zones whose
   * bubble sums it sent), refused, or `stale` (a newer job came first); `ms` from its start here */
  | { kind: "asideDone"; version: number; gen: number; plan: AsideAnswer; ms: number; stale?: true; sums?: CityId[] }
  /** a worker's `sub_sums` for one city once all its periods have `round` (sent unasked, T-119);
   * `local` (T-2532): an edit's local result's, which its whole solve's of the same round replace */
  | { kind: "sums"; version: number; round: number; city: CityId; mask: number; sums: Float32Array; everyday: Float32Array | null; day?: number; local?: true;
      /** T-4220 stage 4: a side job's (`solve.aside`) */
      aside?: true }
  | { kind: "cells"; id: number; city: CityId; xy: Float32Array; h3: BigUint64Array; zone: Uint32Array; zoneXY: Float32Array }
  /** T-2136: null when this worker holds no market with that book */
  | { kind: "rows"; id: number; rows: CorridorRows | null }
  /** `mask`: bit q set for each period included; null sums: no network, or not `version` */
  | { kind: "subSums"; id: number; city: CityId; version: number; mask: number; sums: Float32Array | null; everyday: Float32Array | null }
  /** `everyday`: per purpose kind 30 timing values, m, then m far cells, their rail, walk,
   * drive and no-way legs (`EverydayApi.selection_sparse_day`, T-285, T-2256) */
  | { kind: "purposes"; id: number; city: CityId; version: number; mask: number; work: Float32Array | null; everyday: Float32Array | null; names: string[] }
  /** eight blocks of one value per cell (home rail, walk, drive, work rail, walk, drive, then No route at
   * home and at work, T-2215: demand.worker.ts `withNone`) */
  | { kind: "cellModes"; id: number; city: CityId; version: number; modes: Float32Array | null }
  | { kind: "station"; id: number; city: CityId; version: number; mask: number; packed: Float32Array | null }
  | { kind: "flowRail"; id: number; city: CityId; version: number; mask: number; sums: Float32Array | null }
  /** `[rail, walk, drive, cut rail, cut walk, cut drive, n, n cells.., rail.., walk.., drive.., none, cut none, none..]` */
  | { kind: "flows"; id: number; city: CityId; version: number; packed: Float32Array | null }
  /** `mask` as `subSums`; `packed` as `IntercityApi.selection_flows` (null: no network, or not `version`) */
  | { kind: "icSel"; id: number; city: CityId; version: number; mask: number; packed: Float64Array | null }
  /** `packed` as `IntercityApi.station_flows` */
  | { kind: "icStation"; id: number; city: CityId; version: number; mask: number; packed: Float64Array | null }
  /** eight blocks of one value per cell as `cellModes`, trip legs; empty when the city has no such
   * purpose; null: no network, or not `version` and `round` */
  | { kind: "purposeModes"; id: number; city: CityId; version: number; mask: number; modes: Float32Array | null }
  /** triples (route node arriving, route node leaving, riders), each pair once, summed over this
   * worker's periods (f64 in whole steps with `exactSum`); null: no network, or not `version` and `round` */
  | { kind: "transfers"; id: number; city: CityId; version: number; mask: number; pairs: Float32Array | Float64Array | null }
  /** one `DemandApi.trip` answer per period in `periods` (the cells' x, y turned into world
   * metres); null: no network, or not `version` and `round` */
  | { kind: "trip"; id: number; city: CityId; version: number; mask: number; periods: number[]; answers: Float64Array[] | null }
  /** T-866: one `IntercityApi.market_trip` answer per period in `periods`, from the market part
   * with the most rail (its route nodes the whole network's); null as `trip` */
  | { kind: "icTrip"; id: number; city: CityId; version: number; mask: number; periods: number[]; answers: Float64Array[] | null }
  /** T-325: `commute` as `cellModes`'s eight blocks (commuters, not legs); `parts` one block set per
   * solving worker's periods (`masks`), the everyday legs as that worker's `sums` message would
   * carry them (empty arrays for a kind the zone lacks; none without an everyday layer). Null
   * `commute`: not open bare here */
  | { kind: "bare"; id: number; city: CityId; commute: Float32Array | null; masks: number[]; parts: Float32Array[] }
  /** T-336: `packed` as `flows`'s (null: not open bare here); per solving worker's periods
   * (`masks`), `work` and `everyday` as that worker's `purposes` answer would carry them
   * (`everyday` empty without an everyday layer) */
  | { kind: "bareFlows"; id: number; city: CityId; packed: Float32Array | null; masks: number[]; work: Float32Array[]; everyday: Float32Array[]; names: string[] }
  /** T-336: the squares' centres in the market frame and the share of each selected; null: not
   * open bare here, or outside the regional market */
  | { kind: "bareSquares"; id: number; city: CityId; xy: Float32Array | null; share: Float32Array | null; air?: Float32Array }
  /** T-3500: per point of each end, legs, rail legs and walking legs (`airport_legs_day`, the
   * market's all-mode legs and its parts' rail added); null: no market, or not `version` and `round` */
  | { kind: "airLegs"; id: number; city: CityId; version: number; mask: number; legs0: Float64Array | null; legs1: Float64Array | null }
  /** T-3503: `xy` the squares' centres, `sq` each cell's square, `share` each cell's share of it
   * (home end, then destination end); null: the zone is not held here */
  | { kind: "zoneSquares"; id: number; city: CityId; xy: Float32Array | null; sq: Uint32Array | null; share: Float32Array | null }
  /** T-3503: per square, legs, rail legs and walking legs at the home end, then at the destination
   * end; null: no market, or not `version` and `round` */
  | { kind: "regLegs"; id: number; city: CityId; version: number; mask: number; legs: Float64Array | null }
  /** T-4610: four numbers a partner place with any outings (place, legs, rail legs, walking legs) over the periods
   * in `mask`; null: no network, or not `version` and `round` */
  | { kind: "icEveryday"; id: number; city: CityId; version: number; mask: number; legs: Float64Array | null }
  /** T-4753: the zone's global id, then its distance in m; empty: none within reach; null: not answered here */
  | { kind: "icZone"; id: number; city: CityId; version: number; mask: number; zone: Float64Array | null }
  /** T-2365: eight blocks of `trip_length_edges` bins each (trips, rail, walking, no way, then their
   * km); null: not `version` and `round` (or not held here); `everyday` null for a zone without the layer */
  | { kind: "tripLengths"; id: number; city: CityId; version: number; mask: number; edges: Float32Array; commute: Float64Array | null; everyday: Float64Array | null; kinds: Float64Array | null };
/** T-3373 B: a question's answer as it arrives, with the populations it covers when the solve asked about was split
 * (`MARKET_POP`); transfers' also every population of the clusters holding a route node asked about (`of`), a cluster's
 * market part as `market:<cluster>`, and `popMasks` when a worker holds populations with different period masks */
export type Answer = Extract<FromDemand, { kind: QueryKind }> & { pops?: string[]; of?: string[]; popMasks?: Record<string, number> };
