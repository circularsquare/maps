import type { CityId } from "../game/cities";
import type { CorridorBook, CorridorRows } from "../game/demand";
import type { FareArea } from "../game/fareCurve";
import type { PieceId } from "../game/loadLeft";
import type { AttractionPoints } from "../game/attractions";
import { PERIODS } from "../game/periods";
import type { PurposeKey } from "../game/purposes";

/** `DemandApi.trip`'s answer layout (sim/src/demand/trip.rs `HEAD`, `PAIR_LEN`, `LEG_LEN`). */
export const TRIP_LAYOUT = { HEAD: 48, PAIR_LEN: 20, LEG_LEN: 16 } as const;
/** `IntercityApi::market_trip`'s answer: `MT_HEAD` and `MT_PAIR_LEN` in market_trip.rs. */
export const MARKET_TRIP_LAYOUT = { HEAD: 30, PAIR_LEN: 7 } as const;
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

/** What is left of an object once its fields are taken apart by name: anything left fails the typecheck, so a new
 * field can't be left out of the list unseen */
export const allNamed = (_rest: Record<string, never>) => {};

/**
 * The network packed for `DemandApi.set_network` (sim/src/demand/api.rs). Stations are indices
 * into the snapshot's station list; lines are in the snapshot's order.
 */
export interface DemandNetwork {
  /** x, y per station in world metres; each pack receives a copy in its own frame */
  stXY: Float32Array;
  /** each station's complex (T-161, `NetIn.complex`): equal numbers are one complex */
  complex: Uint32Array;
  /** each station's upgrades (T-1281, `NetIn.ups`), absent where none has any */
  ups?: Uint8Array;
  /** station pairs joined by a passage, flat (T-1281, `NetIn.passages`), absent where none */
  passages?: Uint32Array;
  /** station pairs the player separated, flat (T-4048, `NetIn.apart`), absent where none */
  apart?: Uint32Array;
  /** each station's group of riders who can ride back (`NetIn.way_back`), set by the worker for the whole network
   * (`withWayBack`), never by `packService`; empty or absent where every station is in one */
  wayBack?: Uint32Array;
  /** stops per line */
  lineN: Uint32Array;
  /** station index of every stop, line after line */
  stops: Uint32Array;
  /** T-3348 (`NetIn.back`): parallel to `stops`, the station run 1 stops at there (the
   * stop's own where it is the same); absent where every line stops alike both ways */
  back?: Uint32Array;
  /** T-6632 (`NetIn.on`): two entries per line (dir 0, dir 1), each `2 * line + dir`
   * whose first stop trains carry on into from this direction's last stop, or `0xFFFFFFFF`; absent when none */
  on?: Uint32Array;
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
    maglev?: number;
    ferry?: number;
    ferrySmall?: number;
    ferryLarge?: number;
    bus?: number;
    brt?: number;
    transfer?: number;
    perStop?: number;
    lines?: Record<string, number>;
    zones?: FareArea[];
  };
  /** T-4632: a sandbox's border table (game/borderTable.ts `bordersJson`), which every market part is composed with;
   * absent where it is empty */
  borders?: string;
  /** T-3740 (`FareIn`): each station's fare zone code (game/fareZones.ts, the fare area's id), 0
   * for none; absent where none has one */
  fz?: Uint32Array;
  /** T-3758 (`FareIn`): per route node (as `hopKm`) 1 where its line pays the distance fare; absent with no
   * `fz` or none */
  fzDist?: Uint8Array;
  /** T-3758: per route node the fare zone codes of the stations its trains pass to the next stop without stopping,
   * `fzPass[fzPassOff[r]..fzPassOff[r + 1]]`; absent with no `fz` or none */
  fzPassOff?: Uint32Array;
  fzPass?: Uint32Array;
  /** km per route node: each line's forward stops then reverse stops, 0 at each end */
  hopKm: Float32Array;
  /** T-1626 (`FareIn.mul`): each route node's fare multiplier, as `hopKm`; absent: all 1 */
  fareW?: Float32Array;
  /** T-3578 (`FareIn.base_mul`): each route node's line's own fare multiplier, which the base takes
   * too, as `hopKm`; absent: all 1 */
  baseW?: Float32Array;
  /** T-6525: per station (parallel to `stXY`), the stop's rate and base fare multiples (`cityFareScales`),
   * used by `setUpPops` so riders weigh the exact fares charged at each stop; absent: all 1 */
  fareS?: Float32Array;
  baseS?: Float32Array;
  /** T-842 (`NetIn.span`): per period and route node (`q * route nodes + r`, route nodes
   * as `hopKm`), the share of riders with a train due within their tolerance; empty or absent:
   * 1 everywhere */
  span?: Float32Array;
  /** T-4514 (`NetIn.gaps`): per period and route node as `span`, the factor on the evenly spaced wait of the
   * shared stretch the route node leaves on; absent: 1 everywhere */
  gaps?: Float32Array;
  /** `NetIn.stay_s`: per period and route node as `span`, the seconds of the stop there beyond the line's normal stop,
   * in `times` too, which only the riders staying aboard pay; absent: 0 everywhere */
  stayS?: Float32Array;
  /** T-3978 (`NetIn.islands`): per route node as `hopKm`, its island platform id (0 for none); absent: none */
  islands?: Uint32Array;
  /** T-1464 (`NetIn.bus_n` and `bus_pts`): per stop (parallel to `stops`) the points of its stretch of
   * bus route, 0 for none, and their x, y after one another in world metres; absent with no buses */
  catchN?: Uint32Array;
  catchXY?: Float32Array;
  /** LineKind per line, omitted for trains alone. */
  kind?: Uint8Array;
  /** T-4041 (`NetIn.street`): per stop (as `stops`), 1 at a tram stop on the street, where a trip pays no boarding cost; absent with none */
  streetStops?: Uint8Array;
}

/** T-377: a zone's part of the world market (`data/packs/<id>.market.json`). `detours` (T-7520): its block of
 * market-zones.bin, inflated; empty or absent for a zone the drives table lists none for. */
export interface MarketPack { id: CityId; pack: string | Uint8Array; detours?: Uint8Array }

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
/** A holder's segment loads, boardings and alightings on the whole network for the cluster's other holders. */
export type Loads = { kind: "loads"; version: number; cluster: number; period: number; round: number; loads: Float64Array;
  /** T-3373 B (`solve.split`): the sending worker, and the workers holding the cluster's other populations */
  from: number; to: number[];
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
  /** T-1733: its zones the edit touched, their populations, the periods every one of its populations keeps once those
   * are set up (T-3512, `keptIn`), whether the rest may stay frozen, each touched zone's and all
   * populations' pass ms per period in their last solve (-1 where one has none), the periods its frozen
   * populations hold a full trail of, (the market's holder) whether the market's window opens, and (a holder with
   * the market or a frozen city) whether this is an intercity edit (T-2188) */
  edit?: { zones: CityId[]; n: number; kept: number; ok: boolean; ms: number[][]; all: number[]; trail: number; window: boolean; intercity?: boolean };
  /** T-1609: its zones opened again at another level, their populations, the periods kept as `edit`'s, whether one is
   * the market, whether the others hold their periods frozen, and the periods those hold a full trail of */
  refine?: { zones: CityId[]; n: number; kept: number; market: boolean; frozen: boolean; trail: number };
}
/** T-3373 B (`solve.split`): the market's 6 km zones as its holder composed them for `version` (`IntercityApi.zone_boxes`,
 * empty: no market), which the workers holding no market split their clusters by. The page passes it on. */
export type Zones = { kind: "zones"; version: number; zones: Float64Array };
/** T-3373 B stage 3/8: a solve's holding plan. Every zone the solve covers in the registry's order with
 * its cells' box, its primary solving holder (`by`) and optional per-period solver array (`solver`, length 5, when copied),
 * where an edit left its periods off that (`now`, `evenOut`),
 * the market's primary holder (`market`, null: no market open) and optional `marketSolver`, the workers that
 * hold anything (a part's index is a worker's place among them) and this worker's index */
export interface SplitPlan { cities: { id: CityId; box: [number, number, number, number] | null; by: number; solver?: number[]; now?: number[]; kinds: number }[]; market: number | null; marketSolver?: number[]; active: number[]; me: number }
/** T-3373 B stage 2: a part's sums before rounding to f32, whole steps (`exactSum.ts`), so the page adds parts
 * exactly: the result's arrays of the same names */
export interface ExactParts {
  seg: Float64Array;
  board: Float64Array;
  alight: Float64Array;
  loadOfCrush: Float64Array;
  fareX: Float64Array;
  baseX: Float64Array;
  xferIn: Float64Array;
  arrive: Float64Array;
  parts: { seg: Float64Array; board: Float64Array; alight: Float64Array; lean?: Float64Array };
}

/** T-336: a selection as the regional market's squares: their centres (market metres) and the share
 * of each selected; T-3500: `air`, the zone's airport terminals' squares, four numbers each (x, y,
 * the terminals' weight, of it selected; `IntercityApi.selection`) */
export interface SelSquares { xy: Float32Array; share: Float32Array; air?: Float32Array }

/** Bit q set for every period q: a question answered for the whole day */
export const ALL_PERIODS = (1 << PERIODS.length) - 1;

const LOCAL_SELECTION = ["flowRail", "flows", "purposes"] as const;
/** The questions a solving worker answers from the last final it keeps while it solves a newer network (`finalSource`) */
const KEPT_SELECTION = [...LOCAL_SELECTION, "icSel", "bareSquares", "subSums", "cellModes", "purposeModes", "airLegs", "regLegs"] as const;
export const isKeptSelection = <T extends { kind: QueryKind }>(m: T): m is Extract<T, { kind: typeof KEPT_SELECTION[number] }> => KEPT_SELECTION.some(k => k === m.kind);
/** The questions for the demand views, `ToDemand`'s and `FromDemand`'s kinds alike */
const QUERY_KIND_LIST = ["cells", "travel", "subSums", "cellModes", "station", ...LOCAL_SELECTION, "icSel", "icStation", "purposeModes", "transfers", "trip", "icTrip", "bare", "bareFlows", "bareSquares", "tripLengths", "airLegs", "zoneSquares", "regLegs", "icEveryday", "icZone"] as const;
export type QueryKind = (typeof QUERY_KIND_LIST)[number];
const QUERY_KINDS: ReadonlySet<string> = new Set(QUERY_KIND_LIST);
export const isQuery = <T extends { kind: string }>(m: T): m is Extract<T, { kind: QueryKind }> => QUERY_KINDS.has(m.kind);
/**
 * T-3373 B (`solve.split`): who answers a question about a split solve. A zone's own questions go to its solving
 * holder (`bareSquares` there: the squares of a selection of a zone it solves, at the round asked about); the
 * market's to the market's holder; `transfers` to every solving worker, whose answers add. The rest, and any
 * question the page names a worker for (the aux worker's), go as without the split.
 */
export const ZONE_QUERIES: ReadonlySet<QueryKind> = new Set<QueryKind>(["subSums", "station", ...LOCAL_SELECTION, "purposeModes", "trip", "tripLengths", "bareSquares"]);

export interface TravelPoint { x: number; y: number; city: CityId }
export interface TravelPin extends TravelPoint {
  cell: number;
  /** Whole-network snapshot order, or empty for walks alone. */
  times: Float32Array;
  /** perceived minutes to park there, as the trip explorer's */
  park: number;
}
export interface TravelArea {
  /** minutes by car with the trip explorer's Parking, in place of the network's and a walk's: for the pin's own city */
  byCar?: true;
  pin: TravelPin;
  res: number;
  west: number; south: number; east: number; north: number;
  road: number; pinRoad: number;
}
export type TravelRequest = TravelPoint | TravelArea;
/** Longitude, latitude, minutes and travelKey (commutersProtocol.ts) per visible group. */
export type TravelAnswer = TravelPin | "noCell" | Float64Array;
export const MARKET_QUERIES: ReadonlySet<QueryKind> = new Set<QueryKind>(["icSel", "icStation", "icTrip", "airLegs", "regLegs", "icEveryday", "icZone"]);
/** T-3373 B: an answer about a split solve lists the populations it covers (`pops`): zone ids, and this for the
 * market (every cluster's part), each over the periods of the answer's `mask` */
export const MARKET_POP = "market";

/** A zone's pack as the page sends it: at level of detail `level`, with the rows of the world's attractions that are the
 * zone's (`zoneAttractions`). Every worker must get the same rows, as they number the zone's last cells. */
export interface CityPack { id: CityId; header: string; bin: ArrayBuffer; level?: number; attractions: Uint32Array }

export type ToDemand =
  /** start the WASM with the periods this worker solves; city packs (header text and .bin) and
   * zones' market packs may come here or in `open`s after it (T-149) */
  | { kind: "init"; packs: CityPack[]; intercity?: MarketPack[]; rows?: MarketRows; periods: number[]; aux?: boolean;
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
      bareToo?: boolean }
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
      packs: CityPack[];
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
      looks?: boolean;
      /** T-327: start each crowding round only once `go` allows it */
      barrier?: boolean;
      /** T-409: the market's zones as one, so its clusters merge through it */
      oneMarket?: boolean;
      /** T-124, T-7606: every cluster solves every period, nothing kept from an earlier solve: a network whose figures
       * came with a hole, asked for again */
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
      /** T-1862: a cluster keeps its result only on exactly the network it solved */
      exactKeep?: boolean;
      /** T-2624: no free-flow preview after the edit: every line has the stops the shown
       * figures were solved on, so the page would take nothing from it */
      noPreview?: boolean;
      /** T-3512, dev `?localShare=a,b`: solving worker i's own `LOCAL_SHARE_MAX`, so two workers can be
       * made to disagree (one solving locally, one going straight to the whole solve) */
      localShare?: number[];
      /** T-1733: the network's line ids (`lineN` order) and station ids (`stXY` order), so a worker
       * can carry what it holds solved over to the next network's route nodes */
      ids?: { lines: string[]; stations: string[] };
      /** T-3373 B stage 3: this worker solves only the zones and market it holds, every period, and
       * trades each round's loads with the other holders of a cluster through the page */
      split?: SplitPlan;
      /** T-2188: the idle refresh, a whole solve of the network solved last: the clusters holding a period from a
       * local solve (an edit's that ended there, a T-1609 refine) are solved whole in those periods */
      refresh?: boolean;
      /** T-7552: the solves whose figures are on screen: their networks are kept however many newer ones there are, so a
       * question about them is answered from the last final a worker keeps */
      onScreen?: number[] }
  /** T-327: every worker has finished `round - 1` of `version`, so this worker may start `round`.
   * A worker ahead waits at the boundary holding its last round, so every worker holds the round
   * after the published one at some moment, and a question about it can be answered (the final
   * waits on the slowest worker either way). `group` (T-402, 0 when absent): the solve's group of
   * clusters the round is of, as `plan.ahead` says (0 the cluster solved ahead, 1 the rest) */
  | { kind: "go"; version: number; round: number; group?: number }
  /** T-1733: every worker's local result after an edit is shown and a moment has passed: the whole solve of `version` may start */
  | { kind: "whole"; version: number;
      /** sent as the plans came in (a worker solves nothing locally, T-1733): no local result of the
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
  | { kind: "debugPanic"; when: "now" | "solve"; oom?: boolean }
  /** T-4696, T-3160: the world's attractions as typed columns (`init`'s `attractionsFollow`) */
  | { kind: "attractions"; rows: AttractionPoints }
  /** T-1205: the pool has shrunk: this worker's periods from now on (`init`'s `periods`, `groups`) */
  | { kind: "periods"; periods: number[]; groups?: number[][] }
  | Loads
  | Zones
  | Facts
  // Queries for the demand views (T-078, notes/T-078.md, `QUERY_KINDS`), answered between periods.
  // `id` matches the reply; `version` is the solve they ask about: a worker that has moved on to a
  // newer network answers with nulls. Every query also carries `day` (T-260, game/ui.ts `shownDay`,
  // 0 when absent): the day its answer weighs the periods for (0 weekday, 1 Saturday, 2 Sunday, 3 the
  // average day, T-464, T-262). A question that reads the periods' state may also carry `wait`
  // (T-327): if this worker has not yet reached `round` of `version`, it is answered as soon as it
  // has, just before that round's last `result`.
  /** the city's cells and zones (static; any worker) in world metres */
  | { kind: "cells"; id: number; city: CityId }
  | { kind: "travel"; id: number; city: CityId; version: number; round: number; request: TravelRequest | null; bare: boolean }
  /** rail trips by subzone over this worker's periods (`DemandApi.sub_sums_day`) */
  | { kind: "subSums"; id: number; city: CityId; version: number; round: number }
  /** commuters a day per cell by mode from every worker's `subSums` added up (one worker) */
  | { kind: "cellModes"; id: number; city: CityId; version: number; round: number; sums: Float32Array }
  /** one station's riders over this worker's periods (`DemandApi.station_riders_day`); `station`
   * indexes the solve's station list (`DemandNetwork.stXY`) */
  | { kind: "station"; id: number; city: CityId; version: number; round: number; station: number }
  /** a selection's rail trips over this worker's periods (`DemandApi.flow_rail_day`, T-098); `end`
   * 0 homes, 1 jobs; `cells` pack cell ids */
  | { kind: "flowRail"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array }
  | { kind: "purposes"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array }
  /** the selection's commuters by mode spread over the far end, from every worker's `flowRail`
   * added up (`DemandApi.flows_day`, one worker) */
  | { kind: "flows"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array; sums: Float32Array }
  /** longer trips (T-118) of a bubble selection's cells over this worker's periods
   * (`IntercityApi.selection_all_day` + `selection_rail_day`); `end` 0 homes, 1 jobs; `cells` pack cell ids of `city` */
  | { kind: "icSel"; id: number; city: CityId; version: number; round: number; end: number; cells: Uint32Array;
      /** T-336: the selection's squares, from the aux worker's `bareSquares`, for a zone open bare
       * there (this worker does not hold it); `cells` and `end` are then unread */
      sq?: SelSquares }
  /** a station's longer-trip rail riders over this worker's periods (`IntercityApi.station_flows_day`) */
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
  /** `cells`: the two cells where known, asked about in place of the points */
  | { kind: "trip"; id: number; city: CityId; version: number; round: number; from: [number, number]; to: [number, number]; purpose?: number; cells?: [number, number] }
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
   * commutes, bit 2 + k everyday kind k, and past those (selection.rs `LONG_HOLIDAYS`, `LONG_REST`) bit 9 only the
   * holidays of the longer trips, bit 10 only the rest */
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
  | { kind: "look"; version: number; city: CityId; figures: BareFigures; days: { day: number; mask: number; sums: Float32Array; everyday: Float32Array | null }[] }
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
       * trip rate per purpose, then each day's longer-trip lean and tilt (sim/src/demand/days.rs) */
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
   * so the worker does nothing more and the page replaces it. `panic`: the failed allocation, else `last_panic()`'s text */
  | { kind: "dead"; error: string; panic: string; memBytes: number }
  /** T-7173: a crowding or capacity call was refused and recovered in place; English line for twstats */
  | { kind: "recovered"; line: string }
  | ({
      kind: "result";
      version: number;
      period: number;
      /** T-7606: what is missing from these figures (`holeIn`), in words for twstats: `DemandClientSolve.refuse` */
      hole?: string;
      /** DemandApi.summary(): round, trips, rail, walk, ms, pairs, crowding stats; driving is
       * trips minus rail, walk and (index 13, T-2214) the trips no way serves */
      summary: number[];
      /** T-1300: rail trips per curve dollar dearer on every fare (negative), local and the market's,
       * then each one's reach: its sensitivity-weighted mean trip km over its rider-weighted one */
      fareSense?: [number, number, number, number];
      citySummary: Record<CityId, number[]>;
      /** T-260: per city, a row for each purpose (`parts.keys` order, the market's longer trips left out): trips, by
       * rail, walking, no way, so a weekend's split can be worked out */
      cityParts?: Record<CityId, number[]>;
      intercitySummary: number[];
      /** `cityParts`' rows for the market, every one of `PURPOSE_KEYS`: `IntercityApi.part_summary()` */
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
      /** T-3503: the everyday outings across a zone line with another place in the period, by place and purpose with any:
       * the place, the purpose (`PURPOSE_KEYS` index), then its row as `cityParts`' */
      everydayPlaces?: number[];
      /** per route node (line by line, run 0 stops then run 1 stops): riders in the period */
      seg: Float32Array;
      board: Float32Array;
      alight: Float32Array;
      /** T-1255, T-5901: per route node, the riders coming to the platform in the period: `board` and
       * those demand's hold turned away there because this line's own trains were full (its boardings
       * before the hold less after), whom the boarding account turns away from a full platform */
      arrive?: Float32Array;
      /** busiest-hour load on the segment leaving the node, share of crush capacity */
      loadOfCrush: Float32Array;
      /** Distance and zone adjustments after the trip limit, plus transfer fares, US$ per period. */
      fareX?: Float32Array;
      /** Line multiples and the trip limit adjust the shared base pool, US$ per period. */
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
       * alight; a going-out day's longer trips are theirs plus it, a coming-back day's less it. Then
       * (T-5958) the same three blocks times their pair's touristiness, which a day's longer trips
       * add times its tilt (`dayWeights`). Then (T-7842) the same three times their pair's holiday share.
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
      cluster?: { cities: CityId[]; market: boolean; lines: Uint32Array; local?: boolean; step?: boolean };
      /** T-2045: in a solve of `only` zones, the lines it gives figures (indices into the network's) */
      onlyLines?: Uint32Array;
    } & (
      | { part?: never; exact?: never; fareRaw?: never }
      /** Add unrounded sums across workers before rounding once. Fare reach needs the raw
       * local totals (rail trips per curve dollar, those times km, rail trips, their km). */
      | { part: [number, number]; exact: ExactParts; fareRaw: [number, number, number, number] }
    ))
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
      final?: boolean;
      /** T-3373 B: the solve's zones whose periods it leaves off `SplitPlan.cities[].solver`, each with the worker of each */
      now?: Record<CityId, number[]> }
  /** `clusters` (T-326): how many kept their result, and how many were solved; `periods` (T-124):
   * of this worker's periods in the clusters solved, how many were kept and how many solved */
  /** T-2729: an edit's solve's units on this worker, done and planned by stage (0 its local solve, 1
   * the whole solve), the stage of the unit begun or ended, whether one is in hand (`busy`) and each
   * stage's mean unit time, ms (0: not known). T-3599: `left`, each stage's units not ended by their
   * expected ms from the last passes; `blind`, the size (populations) of those with none; `cur`, the unit
   * in hand's (null: none), `curSize` its size; `sizeMs`, this solve's ms a population (from its units with
   * none once one has ended); `ran`, `ranExp` and `ranN`, this solve's units ended with one, their ms as run
   * and as expected and how many; `viewLeft`, `viewBlind` and `curView` the same for the units before the
   * zone in view's figures; `leftQ`, `ranQ`, `expQ`, `nQ` and `curQ` the whole solve's by period; T-4361: `gapLeft` and `viewGapLeft`, the ms between units still to come
   * (those to the end and to the view's figures), at the mean gap this solve's units had in their stage so far (0 before one has shown) */
  /** T-3781: a barrier solve's period `period` of round `round` started here (its `result` ends it); a report's
   * diagnosis names the period a quiet worker is in */
  | { kind: "unit"; version: number; round: number; period: number }
  /** T-7916: a whole solve in step's time left (game/loadLeft.ts): every piece this worker will calculate each pass, in
   * order; each cluster's number, stations and line stops; and the number of the one solved ahead (`plan.ahead`) */
  | { kind: "pieces"; version: number; pieces: PieceId[]; groups: [number, number, number][]; ahead: number | null }
  /** one of them run in round `round`, in `ms` */
  | { kind: "pass"; version: number; round: number; piece: PieceId; ms: number }
  /** after `round` of a cluster's period, which of its pieces here the next rounds would skip (`rests`), maybe none;
   * round -1: kept from an earlier solve, so never run */
  | { kind: "rests"; version: number; round: number; cluster: number; period: number; pieces: PieceId[] }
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
   * `unitMs` (T-3373 B stage 8): measured pass ms per period for each unit this worker solved (-1 for periods not solved or not timed here) */
  | { kind: "done"; version: number; memBytes: number; heap?: Heap; clusters?: [number, number]; periods?: [number, number]; local?: CityId[]; localHeld?: boolean; unitMs?: Record<string, number[]> }
  /** a worker's `sub_sums_day` for one city once all its periods have `round` (sent unasked, T-119);
   * `local` (T-2532): an edit's local result's, which its whole solve's of the same round replace */
  | { kind: "sums"; version: number; round: number; city: CityId; mask: number; sums: Float32Array; everyday: Float32Array | null; day?: number; local?: true }
  /** `attractions`: for each of the last cells, its attraction's row in the world's list */
  | { kind: "cells"; id: number; city: CityId; xy: Float32Array; h3: BigUint64Array; zone: Uint32Array; zoneXY: Float32Array; attractions: Uint32Array }
  | { kind: "travel"; id: number; city: CityId; answer: TravelAnswer | null }
  /** T-2136: null when this worker holds no market with that book */
  | { kind: "rows"; id: number; rows: CorridorRows | null }
  /** `mask`: bit q set for each period included; null sums: no network, or not `version` */
  | { kind: "subSums"; id: number; city: CityId; version: number; mask: number; sums: Float32Array | null; everyday: Float32Array | null }
  /** `everyday`: per purpose kind 30 timing values, m, then m far cells, their rail, walk,
   * drive and no-way legs (`EverydayApi.selection_sparse_day`, T-285, T-2256) */
  | { kind: "purposes"; id: number; city: CityId; version: number; mask: number; work: Float32Array | null; everyday: Float32Array | null; keys: PurposeKey[] }
  /** eight blocks of one value per cell (home rail, walk, drive, work rail, walk, drive, then No route at
   * home and at work, T-2215: demand.worker.ts `withNone`) */
  | { kind: "cellModes"; id: number; city: CityId; version: number; modes: Float32Array | null }
  | { kind: "station"; id: number; city: CityId; version: number; mask: number; packed: Float32Array | null }
  | { kind: "flowRail"; id: number; city: CityId; version: number; mask: number; sums: Float32Array | null }
  /** `[rail, walk, drive, cut rail, cut walk, cut drive, n, n cells.., rail.., walk.., drive.., none, cut none, none..]` */
  | { kind: "flows"; id: number; city: CityId; version: number; packed: Float32Array | null }
  /** `mask` as `subSums`; `packed` as `IntercityApi.selection_all_day` / `selection_rail_day` (null: no network, or not `version`) */
  | { kind: "icSel"; id: number; city: CityId; version: number; mask: number; packed: Float64Array | null }
  /** `packed` as `IntercityApi.station_flows_day` */
  | { kind: "icStation"; id: number; city: CityId; version: number; mask: number; packed: Float64Array | null }
  /** eight blocks of one value per cell as `cellModes`, trip legs; empty when the city has no such
   * purpose; null: no network, or not `version` and `round` */
  | { kind: "purposeModes"; id: number; city: CityId; version: number; mask: number; modes: Float32Array | null }
  /** triples (route node arriving, route node leaving, riders), each pair once, summed over this
   * worker's periods (f64 in whole steps); null: no network, or not `version` and `round` */
  | { kind: "transfers"; id: number; city: CityId; version: number; mask: number; pairs: Float64Array | null }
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
  | { kind: "bareFlows"; id: number; city: CityId; packed: Float32Array | null; masks: number[]; work: Float32Array[]; everyday: Float32Array[]; keys: PurposeKey[] }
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
export type ResultPart = Extract<FromDemand, { kind: "result"; exact: ExactParts }>;

/** T-3373 B: a question's answer as it arrives, with the populations it covers when the solve asked about was split
 * (`MARKET_POP`); transfers' also every population of the clusters holding a route node asked about (`of`), a cluster's
 * market part as `market:<cluster>`, and `popMasks` when a worker holds populations with different period masks */
export type Answer = Extract<FromDemand, { kind: QueryKind }> & { pops?: string[]; of?: string[]; popMasks?: Record<string, number> };
