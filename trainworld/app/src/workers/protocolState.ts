// Messages from the clock worker to the main thread: state rows, money, patches, and replies (T-025).

import type { BuildingInput, DailyTrains, KeepInput, OuterGroup } from "../game/types";
import type { ProfileMeta } from "../map/profiles";
import type { BusSize } from "../game/buses";
import type { LineShape } from "../game/lineShape";
import type { Loan } from "../game/loan";
import type { FareArea } from "../game/fareCurve";
import type { Vehicle } from "../game/vehicle";
import type { TrainType } from "../game/trainTypes";
import type { Achieved, DayLedger, GameMode, GuideSave, HourLedger, NewHeadways, SaveSlot, SlotBackup } from "./saveFile";
import type { DrawnEdge, NetworkBuffers } from "../map/networkTypes";
import type { PlatformSpan } from "../map/stationGeometry";
import type { RunRows } from "../map/runRows";
import type { DiagramGraph } from "../diagram/graph";
import type { ValuePatch } from "./valuePatch";
import type { LedgerChanges } from "./ledgerStore";
import type { NetworkSnapshot } from "./protocolDemand";
import type { WorkedFigures } from "./protocolWorked";
import type { TurnShown } from "./turn";

/** T-3734: why the game in hand isn't written to its slot (slots.ts `writeBlock`) */
export type WriteBlock = "watching" | "failed" | "storage" | "otherDevice" | "viewing" | "testPage" | "otherTab" | "noLease" | "switching";

export type { DayLedger, HourLedger };

/** T-531: each region's today and this hour, as the "cash" message carries them. */
export type RegionNow = Record<string, { today: DayLedger; hour: HourLedger }>;

/** Money as the worker keeps it (T-028), US$M unless said. */
export interface MoneyState {
  cash: number;
  /** T-2271: seconds ahead of the clock of the local time the ledgers' days run on (the start zone's) */
  dayShift: number;
  /** T-728: a sandbox refuses nothing for money and hides the cash */
  mode: GameMode;
  /** T-3115: a copy of a shared network: it plays as normal and never ranks */
  copy?: boolean;
  /** T-5494: the worker's count of its own inputs to the money figures (`WorkedFigures.inputs`) */
  inputs?: number;
  /** T-3707: played in a page that is not the published game, or with a mod (`SaveHeader.modded`): never ranks */
  modded?: string[];
  /** T-4617: a sandbox's border multipliers (`SaveHeader.borders`), absent for none */
  borders?: Record<string, number>;
  /** T-3734: the game this money is (the worker's load count, `loaded`'s `game`). A load sends the new game's money
   * before the slot list says it is playing, so the page scores a game only while this is the slot list's `game`
   * (T-3687). */
  game: number;
  /** vehicles owned, and those the running lines need, one pool a kind (spares of one never serve another), by the
   * sim's fleet number (money.rs `FLEET_ROWS`); game/fleets.ts reads a pool */
  fleets: number[];
  fleetsNeeded: number[];
  /** US$M per car, US$ per car-km and per train-km (the real figures) (sim/src/track/params.rs) */
  carPrice: number;
  runCostCarKm: number;
  runCostTrainKm: number;
  /** the same for high-speed cars (T-817) */
  hsCarPrice: number;
  hsRunCostCarKm: number;
  hsRunCostTrainKm: number;
  /** T-867: upkeep a day, real US$, per km of double track and per station, and single and
   * high-speed track's upkeep over double track's */
  upkeepTrackKm: number;
  /** T-1931: the same per km of viaduct, cut and cover and bored tunnel (`upkeepTrackKm` is the ground's) */
  upkeepViaductKm: number;
  upkeepCutKm: number;
  upkeepBoredKm: number;
  upkeepStation: number;
  /** T-2619: an underground station's (-1 to -3); `upkeepStation` is any other's */
  upkeepStationUnder: number;
  /** a one-platform station's share of either station figure */
  upkeepOnePlatform: number;
  /** a tram stop's and a bus station's */
  upkeepStop: number;
  upkeepBusStation: number;
  /** real US$ each time a rider boards or disembarks at a station or port, a tram stop and a bus station */
  upkeepRider: number;
  upkeepRiderStop: number;
  upkeepRiderBus: number;
  upkeepSingle: number;
  upkeepHsr: number;
  /** T-867: the network's flat upkeep a game day, US$M, as the clock charges it (`TrackApi.upkeep`); what riders add is
   * `Income.use` */
  upkeep: { total: number };
  /** T-3922: upkeep a game day of what is bought on a station (upgrades, passages, buildings) over its price (0.002) */
  upkeepUpgradeShare: number;
  /** T-1464: a bus route's upkeep a road-km a day (real US$) and its price a road-km US$M; a bus's own figures are in
   * game/trackSpecs.ts `BUS_TYPES` */
  upkeepBusKm: number;
  busRouteKm: number;
  /** T-3892: Small and Large boats' prices US$M and running costs a boat-km (real US$); Medium's, `boatPrice` and
   * `runCostBoatKm`, are below */
  smallBoatPrice: number;
  runCostSmallBoatKm: number;
  largeBoatPrice: number;
  runCostLargeBoatKm: number;
  /** T-3907: BRT's price a road-km US$M, its upkeep a road-km a day in place of a bus route's (real US$), and its
   * buses' least moving speed, km/h */
  brtRouteKm: number;
  upkeepBrtKm: number;
  brtKmh: number;
  /** T-2193: a boat's price US$M, its running cost a boat-km (real US$), a port's upkeep a day (real US$) and its
   * price US$M */
  boatPrice: number;
  runCostBoatKm: number;
  upkeepPort: number;
  portPrice: number;
  /** fares and running costs count this many times over in a game day (T-081, `ECONOMY`) */
  economy: number;
  /** T-1661, T-2022: the loan out, null for none */
  loan: Loan | null;
  fares: {
    base: number;
    perKm: number;
    nodes: [number, number][];
    scales?: Record<string, number>;
    byCity?: boolean;
    cityScales?: Record<string, number>;
    baseline?: string;
    basis?: "usd";
    income?: number;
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
    zoneNext?: number;
  };
  /** recent game days, oldest first; the last is today so far (as of the last whole hour; the
   * "cash" message carries today as fares land, T-284) */
  ledger: DayLedger[];
  /** recent game hours, oldest first, the last this hour so far (T-447) */
  hours: HourLedger[];
  /** T-531: the same per region (a zone id; "" outside every zone) */
  regions: Record<string, { ledger: DayLedger[]; hours: HourLedger[] }>;
  /** T-2787: each line's recent days, by line id: [day, fares, running cost] flattened, US$M, oldest
   * first, the day now last (as of the last whole hour) */
  lineDays: Record<string, number[]>;
  /** T-685: stars earned, per region the game second it was earned */
  stars: Record<string, number>;
  /** T-1437: the higher goals reached, per region and share (%) the game second it was reached */
  goals: Record<string, Record<string, number>>;
  /** T-2124: the achievement steps earned; absent until an older save's have been worked out */
  achievements?: Record<string, Achieved>;
  bought?: string[];
  /** T-706: each line's station note and the city it was chosen in (see `SaveHeader.notes`) */
  notes: Record<string, [number, string]>;
  /** T-1822: the Getting started card's progress; absent where the game has no card */
  guide?: GuideSave;
}

export interface ClockEdge {
  id: number;
  a: number;
  b: number;
  tracks: number;
  built: boolean;
  /** a blueprint switched off (T-333) */
  off: boolean;
  /** high-speed track (T-817), on any of its tracks */
  hsr: boolean;
  /** the tracks of a high-speed piece that are ordinary (`TrackApi::ordinary_tracks`), a bit per slot. Absent: none */
  ordinary?: number;
  /** `TrackApi.edge_kind`: 0 rail, 1 high speed, 2 street tram, 3 tram (T-2926) */
  kind: number;
  /** one-way single track (T-3094): 0 both ways, 1 a to b only, 2 b to a only */
  oneWay: 0 | 1 | 2;
  /** T-3137 / T-7286: the track of double track single track's linked ends join (`TrackApi::join_edges`), a's + 4 x b's:
   * 0 none, 1 left, 2 right, looking out from the node along the piece; only joins that count */
  join: number;
  /** T-3137 C4: the way the player stored (`TrackApi::edge_oneway`): 0 automatic, 1 a to b, 2 b to a, 3 both ways pinned */
  setWay: 0 | 1 | 2 | 3;
  /** T-3137 C4: the way the edge's run takes by itself (`TrackApi::edge_infer`): 0 both, 1 a to b, 2 b to a */
  autoWay: 0 | 1 | 2;
  crossover?: boolean;
  lengthM: number;
  /** US$M */
  cost: number;
  vminKmh: number;
  /** a ramp, not a curve, sets `vminKmh` */
  slowRamp: boolean;
  /** T-3405: the player's speed limit on it, km/h (`TrackApi::edge_limits`); 0 none */
  limit: number;
  /** T-3893: the ramp length per level its ramps aim for, m (`TrackApi::edge_ramps`); 0 the default */
  ramp: number;
  /** T-3949: the bundle it is in (`TrackApi::edge_bundles`), 0 none; its slot there */
  bundle: number;
  slot: number;
  /** T-3955: per track (`TrackApi.track_rows`, in id order) its offset from the centre line, then the offset it is
   * drawn at where it meets the node at a and at b; metres, left looking from a to b. Absent: on the centre line,
   * or 2 m either side for double track */
  offsets?: number[];
  /** T-4828: its tracks pushed apart at stations, for their platforms (`TrackApi::spreads`), 5 numbers per moved track:
   * its index in `offsets`' order, from and to (shares of the piece from a: the platforms, where it is moved all the
   * way), how far it moves (m, left looking a to b) and each S's length (a share of the piece). Absent: none */
  spread?: number[];
  /** T-4038: on a piece of two or more tracks running ways of their own (`TrackApi::own_way_pieces`), each slot's way
   * from the left looking a to b: 1 a to b, 2 b to a, 3 both. Such a piece is drawn track by track. Absent: by the
   * running side */
  ways?: number[];
  /** T-4085: on constructed track, its tracks still in the blueprint (`TrackApi::planned_tracks`): each one's index in
   * `offsets`' order, drawn as blueprint. Absent: none */
  planned?: number[];
  /** the same tracks' slots, from the left looking a to b (`ways`' order) */
  plannedSlots?: number[];
  /** T-4067: its track ends that connect to nothing across their node (`TrackApi::loose_track_ends`), per track in
   * `offsets`' order: 1 at a, 2 at b. Absent: none */
  loose?: number[];
  /** T-4775, T-6082, T-6108: on 2+ tracks, the slots whose way the player set (`TrackApi::set_way_tracks`). Absent: none */
  setSlots?: number[];
  /** Stored directions alone cannot tell a widened double from an alternating quad. True for right-hand running. */
  side?: boolean;
  /** Platform walk at [a, b] from TrackApi.platform_continues. Peer id or -1 end/station, -2 junction, -3 family, -4 tracks part. Defaults to [-1, -1]. */
  platNext?: [number, number];
  plannedJoints?: number[];
  levelMin: number;
  levelMax: number;
}

export interface ClockNode {
  complex?: number;
  dots?: number;
  id: number;
  x: number;
  y: number;
  lng: number;
  lat: number;
  level: number;
  ports: number;
  builtPorts: number;
  flying: boolean;
  /** two moves through it can cross at its level (T-3103): the flat-junction badge */
  crosses?: true;
  /** T-5245: geometric flat junction even when no active running lines cross; shown while placing track */
  geomCrosses?: true;
  /** T-3164: one-way single track no train can use: 1 pointing in with no way on, 2 pointing out
   * with no way in, 3 both */
  unusable?: 1 | 2 | 3;
  /** T-8401: where that mark stands at a station, on the track itself */
  unusableAt?: readonly [lng: number, lat: number];
  platform: number;
  stationBuilt: boolean;
  /** a blueprint station switched off (T-333) */
  stationOff: boolean;
  /** the station's upgrades, `UPGRADE` bits (T-1281) */
  upgrades: number;
  /** T-3740: the station's fare zone code (game/fareZones.ts), only where it has one */
  fare?: number;
  /** T-3332: a one-track station: 1 on double track (`oneHeading` its trains' way), 2 on single track, where trains cannot pass */
  one?: 1 | 2;
  /** T-3332: the heading of a one-track station's trains on double track, rad, counter-clockwise from east */
  oneHeading?: number;
  /** one platform track (a one way station, or a stop on single track with no passing loop): pays `upkeepOnePlatform` of the station upkeep */
  onePlatform?: true;
  /** T-4037: a station inside a piece of track (no track end at it): the piece, which its platform is drawn along */
  anchor?: number;
  /** on an anchor, where along `anchor` it stands, m from end a (`TrackApi.station_slot_place`) */
  anchorM?: number;
  /** T-5429: a station at a track end whose platforms name their tracks: the piece its `slots` count on (`TrackApi.station_slot_place`) */
  slotsOn?: number;
  /** T-5429: where its platforms name their tracks, each platform's key (a line button's `place`) and its slot on
   * `anchor` / `slotsOn` from the left looking a to b, in pairs (`TrackApi.station_slot_place`) */
  placeSlots?: number[];
  /** T-4857, T-5063: an anchor's non-blueprint platform slots, from the left looking a to b (`TrackApi.station_slots`),
   * drawn as one box per contiguous run (`anchorSpans` / `platformSpans`) */
  slots?: number[];
  /** Drawn lateral offsets (m, left looking a to b) of every slot of `anchor` / `slotsOn` at the station (`TrackApi.station_slot_offs`) */
  slotOffs?: number[];
  /** Where the next track on another piece lies left and right of an anchor along its whole platform, in `slotOffs`' frame,
   * null for none within reach (`TrackApi.station_besides`); absent with none on either side */
  beside?: [number | null, number | null];
  /** T-5066: on a constructed anchor, the slots of platforms added as blueprint (`TrackApi.station_planned_slots`),
   * drawn as blueprint boxes beside the built station until Construct */
  plannedSlots?: number[];
  plannedFrame?: { at?: Pick<ClockNode, "x" | "y" | "lng" | "lat" | "heading">; slotOffs: number[]; faces: number[]; line?: Float32Array; lineOffs?: Float32Array; beside?: [number | null, number | null] };
  /** T-5092, T-4998: a home-piece station's platforms' laid faces, `(slot, faces)` pairs (`TrackApi.station_faces`), bit
   * 0 left and bit 1 right looking a to b (0 on legacy single track), for drawing platform strips and
   * one-platform boxes; bits 2-3 (left edge) and 4-5 (right edge) are the map's edge marks, where every line and
   * direction stopping there is boarding only (1) or disembarking only (2) */
  faces?: number[];
  /** T-5226: legacy unfaced anchor station whose platforms can be upgraded to take up space */
  legacy?: true;
  /** T-3922: the upkeep a game day of its upgrades, its share of its passages and building, US$; only where some */
  upgradeUpkeep?: number;
  /** the name it shows (T-3759, `StateRows.foldNames`): its own while unbound, else its complex's */
  name: string;
  /** the player typed the name (T-2683) */
  named?: true;
  /** T-3759: not bound to its complex's name: the name it shows, its own */
  own?: string;
  /** T-3759: its complex's name, where that is not the name it shows */
  hub?: string;
  /** track heading through it, rad, counter-clockwise from east */
  heading: number;
  /** a station's platform line (T-1859, `StationInput.line`, workers/platformLines.ts) */
  line?: Float32Array;
  lineOffs?: Float32Array;
  /** `TrackApi.node_kind` where it is a tram's (2 or 3, T-2926); absent for rail */
  kind?: number;
  /** T-1464: a bus stop that is no station (`ClockBus.stops`), listed so a line's stops all have a
   * row; no track, no platform, never picked or snapped to */
  bus?: true;
  /** T-2194: a port (a station for ferries, no track) and its berth, longitude and latitude */
  port?: [number, number];
  /** T-3378: a BRT station: no track, beside a road along `heading`; any bus line can stop there */
  brtStation?: true;
}

export interface ClockLine {
  id: number;
  name: string;
  letter: string;
  /** the line's group, 0 for none, and the group's name, "" for its oldest line's (T-1791) */
  group: number;
  groupName: string;
  /** T-1813: the group's bullet text and colour ("#rrggbb") set by hand, "" for none */
  groupSymbol: string;
  groupColour: string;
  /** T-3423: the groups around `group`, nearest first */
  outer: OuterGroup[];
  colour: string;
  ok: boolean;
  running: boolean;
  /** T-7505: built, and not running because it runs through an inactive city */
  inactive?: true;
  broken: boolean;
  /** T-5414: sim `check_line` failure variant name (e.g. `"NoWayBack"`) when broken, absent otherwise */
  issue?: string;
  /** trains an hour per level */
  tph: [number, number, number];
  cars: number;
  /** the train length the player set, cars, 0 for the most its shortest platform fits (T-733) */
  carsSet: number;
  lengthM: number;
  lapM: number;
  turnEnds: number;
  stopDwellS: number;
  roundTrip: [number, number, number];
  /** trains needed per level, the whole line's (as `tph`) */
  trains: [number, number, number];
  /** headway in seconds per level when the trains follow it (T-625), else null; the whole line's */
  auto: [number, number, number] | null;
  delay: [number, number, number];
  dwell: number;
  turnaround: number;
  /** the stops its trains serve (its plan) */
  stops: number[];
  /** `edge << 1 | direction`, first stop to last, of `stops` */
  path: number[];
  /** T-4811: each run's track as the sim runs it, and where trains carry on forward at a run's end (`TrackApi.line_run_rows`, `map/runRows.ts`); absent for a bus, a ferry or a line not running; only the way back while its timetable is owed (`withWayBack`) */
  runRows?: RunRows;
  /** T-3348: the return run's stations, first stop to last, where one is a platform beside the
   * line's own stop on the return run's track */
  backStops?: number[];
  backRun?: number[];
  /** run 0, per demand level: arrival at each stop from the start, s */
  fromStart: number[][];
  stopS: [number[], number[]];
  /** the type of train it runs (`TrackApi.line_type`), none for a bus or boat */
  type: TrainType | undefined;
  /** a line on tram track (T-2926) */
  tram: boolean;
  /** its share of the upkeep of the track and stations it uses, US$M a game day (T-867), its shares' with it */
  upkeep: number;
  /** per stretch between stops of run 0: top speed reached, the limit there (km/h), what sets
   * the limit (`TrackApi::line_stretch_speeds`, T-817) */
  stretchSpeeds: number[];
  /** longest unbroken water run along the line's path at any level, m (`TrackApi::line_water_m`, T-2150) */
  waterM: number;
  /** seconds its local time runs ahead of the game clock: its first stop's region's (T-309) */
  shift: number;
  /** the stations it passes between stops, `[gap, node]` pairs (`TrackApi::passed_stations`, T-646) */
  passed: number[];
  /** the stops (indices into `stops`) where its trains reverse partway (`TrackApi::line_reversals`, T-797) */
  reversals: number[];
  /** the bare track ends (nodes) where its trains reverse between stops (`TrackApi::line_end_turns`, T-797 B3) */
  endTurns: number[];
  /** T-3122: `[node, heading]` per station it serves one way only, the heading in radians, world frame (`TrackApi::line_stop_ways`) */
  ways: number[];
  /** T-3711: the stops the player made one way with a shift-click (`TrackApi::line_one_stops`) */
  oneStops: number[];
  /** T-4929, T-4984, T-5175: the rail line's waypoints, six numbers each: piece, slot, share along the piece, place on the line (`LineVia.n`), hop gap, run (`TrackApi::line_vias`); absent for none */
  vias?: number[];
  /** T-4013: `[station, kind]` pairs, kind 1 boarding only, 2 getting off only (`TrackApi::line_stop_only`); absent for none */
  stopOnly?: number[];
  /** T-5892: `[station, runs]` pairs where not both runs stop (bit 0 run 0, bit 1 run 1, `TrackApi::line_stop_runs`); absent when all stops have both */
  stopRuns?: number[];
  /** T-4896: on exact stops (`TrackApi::line_exact`); absent when not */
  exact?: true;
  /** T-5244, T-5416: a rail line's stops per run in running order, seven numbers each (`TrackApi::line_visits`: run,
   * place, node, place on the line, side, platform place, pin 1 Pinned / 0 Auto); absent for none */
  visits?: number[];
  /** a loop (`TrackApi::line_loop`, T-798): 0 none, 1 a circle, 2 a balloon */
  loopKind: number;
  /** T-6855: per run, the run it carries on into (`TrackApi::line_runs_on`), or -1; absent when neither carries on */
  runsOn?: [number, number];
  /** T-2981: a loop that runs one way (`TrackApi::line_one_way`) */
  oneWay: boolean;
  /** Whether a two-way loop's two sets share same-direction track (`TrackApi::line_loop_meet`); absent when false */
  loopMeet?: true;
  /** T-2987: the line's speed limit, km/h; 0 for none (`TrackApi::line_limit`) */
  limit: number;
  /** T-3758: its rides pay the distance fare where the game has fare zones (`TrackApi::line_fare_dist`); absent:
   * zone fares */
  fareDist?: true;
  /** T-3521: the line's weekends (`TrackApi::line_weekend`): its percent, 1 where its counts are set
   * by hand, then its whole trains on weekends, high, medium, low; absent: the weekdays' at 100% */
  weekend?: number[];
  /** T-3521: the line's trains an hour on weekends, high, medium, low, as settled for them
   * (`TrackApi::line_tph_rest`) */
  restTph?: number[];
  /** T-3542: its trains an hour in each of the five periods, weekdays (`TrackApi::line_tph_by_period`) */
  tphP: number[];
  /** its running cost, US$ a game hour at world prices, in each period on weekdays, then on weekends (`TrackApi::line_run_rates`) */
  runRates: number[];
  saving?: number;
  /** T-3542: the rows it sets its trains in (3, 4 or 5; `line_period_count`) and its own choice (0:
   * the game's; `line_periods_own`) */
  periods: number;
  periodsOwn: number;
  /** T-3542: the hours it splits its day at, five (`line_hours`), and whether they are its own
   * (`line_hours_own`) */
  hours: number[];
  hoursOwn: boolean;
  /** on an Exact timetable: its trains a day by run, weekdays then weekends (`TrackApi::line_daily_deps`); absent on Simple */
  daily?: [DailyTrains, DailyTrains];
  /** T-3542: per row in the day's order (3, 4 or 5 rows) its figures (`line_rows`, `ROW_FIGS_STRIDE` each), its headways
   * (`line_row_headways`, absent on counts), its weekends (`line_row_weekend`, empty for a line never given trains) and
   * the numbers full track took off it (`line_rows_lost`, absent for none) */
  rows: { figs: number[]; auto?: number[]; weekend: number[]; was?: number[] };
  /** T-1464: a bus line's route and stops; absent for a rail line, whose `path` this replaces
   * (a bus line's `path` is empty, its `stops` its `bus.stops`' ids) */
  bus?: ClockBus;
}

/** T-1464: a bus line (sim/src/track/bus.rs). Positions in world metres, as `ClockNode.x, y`. */
export interface ClockBus {
  /** constructed: paid for and running */
  built: boolean;
  /** the route, x, y flat: along the roads where they were found, straight elsewhere */
  route: number[];
  /** per route point, `bus::K_CORNER` (1: a point the player clicked), `K_ROAD` (2: the route up to
   * it follows roads), `K_TRUNK` (4: trunk road) and `K_BUSWAY` (8: routed along a busway) */
  kinds: number[];
  /** road length, m: the drawn length, times 1.2 on the straight stretches */
  roadM: number;
  /** T-7662: the share of the road outside the inactive cities, which alone is paid upkeep (`TrackApi.bus_paid_share`);
   * absent for 1 */
  paidShare?: number;
  /** the stops demand sees, in run 0's order: kind 0 an end, 1 a train station (`station` its
   * node), 2 a stop between, 3 where it crosses another bus route; `station` -1 for no station. Every
   * stop is on the route (T-2982); at a station `at` is the station's own longitude and latitude */
  stops: { id: number; x: number; y: number; lng: number; lat: number; kind: number; station: number; at?: [number, number]; mark?: number; name?: string; old?: true }[];
  /** the street stops between, drawn only, x, y flat */
  street: number[];
  /** T-2885: how far apart the player set the stops, m; 0: they place themselves */
  spacing: number;
  /** T-2891: the player places the stops */
  hand: boolean;
  /** T-4380: on a by-hand line the route's start is no stop */
  firstOff: boolean;
  /** T-3907: bus lanes along the whole route (BRT), constructed on a constructed line */
  brt: boolean;
  /** T-3944: a constructed line's BRT lanes in the blueprint (`brt` false till Construct) */
  brtBp: boolean;
  /** T-3944: its BRT lanes on the map, runs of [kind, points, lng, lat, ...] flat: kind 0 new lanes in the blueprint,
   * 1 in the blueprint on lanes a constructed BRT line has, 2 constructed; empty off BRT */
  lanes: number[];
  /** T-3907: road metres in town for BRT (where a plain bus moves under BRT's floor), on BRT or not */
  townM: number;
  /** T-3378: of `townM`, the road metres no other BRT line has lanes on (constructed ones, for a constructed
   * line): what switching it on pays for */
  newM: number;
  /** T-3378: its part of the lanes' upkeep, road metres (a lane two lines share, half each); 0 off BRT */
  laneM: number;
  /** Each pass of the route within reach of a station: node, the route point for that pass, and whether construction is pending on a running line. */
  reach: { node: number; x: number; y: number; lng: number; lat: number; unbuilt: boolean }[];
  /** `route` and `street` as longitude, latitude pairs, flat */
  routeLL: number[];
  streetLL: number[];
  /** T-5565: its bus size (game/buses.ts); absent for Standard */
  size?: BusSize;
  /** piece ids of the busways its route is marked along (`TrackApi.bus_busways`); absent for none and on ferries */
  busways?: number[];
  buswayM?: number;
  plannedBuswayM?: number;
  /** T-2194: a ferry line, which has a bus line's row so that everything treating a bus as no rail
   * treats a ferry so too: `kinds` are then `ferry::K_*` (0 route, 1 a port's berth, 2 a waypoint),
   * `roadM` its route's ground metres, `stops` its ports and `street` empty */
  ferry?: FerryRow;
}

/** T-2194: what a ferry line's row adds to a bus line's */
export interface FerryRow {
  /** per route point, the most a boat may do there, m/s */
  speeds: number[];
  /** per port in route order: its node and its landing, longitude and latitude, then its berth's */
  ports: { node: number; landing: [number, number]; berth: [number, number] }[];
  /** T-3892: its boat size (0 Small, 1 Medium, 2 Large) */
  boat: 0 | 1 | 2;
}

/** T-5473: a piece's rails (`rail_polylines`, world units, x, y, height each, a to b): per track in id order (`offsets`'
 * order) its points and its key (T-5854: a line row names its track by key), per slot from the left its track's index in
 * them (the sim's slot), and its single-lead links with built flag, closed track key (-1 none), and piece end (0 a, 1 b). `rounds`: `PlaneRails`'. */
export interface EdgeRails { tracks: Float64Array[]; keys: number[]; order: number[]; leads: Float64Array[]; leadKind?: number[]; leadBuilt: boolean[]; leadClose: number[]; leadEnd: number[]; rounds?: Float64Array[] }

/** T-5854: one `line_polylines` row as the map draws it (workers/railPolylines.ts `LineEntryRow`), its points in world
 * units, x, y, height each, a to b; `drawnBy` (T-6004) the index in `LineRails.strokes` of the stroke row drawing it, -1
 * where it draws itself */
export interface DrawnLineRow { run: number; entry: number; piece: number; key: number; dir: number; from: number; to: number; flags: number; appEntry: number; stretch: number; branch: number; drawnBy: number; places?: Int16Array; across: Float32Array; lane: number | Uint8Array; pts: Float64Array }
/** T-5854: a rail line's drawn rows: its routed rows (`rows`, each on its own rail) and (T-6004, track-rules E19) its
 * stroke rows, one per stretch of track two or more routed rows run over; `key` the clock worker's kept buffer they were
 * read from, the same array while the line's rows are, at whatever draw anchor. Never changed: new rows or places make a
 * new object. With places, the points have more among them than the sim's. */
export interface LineRails { key: Float64Array; rows: readonly DrawnLineRow[]; strokes: readonly DrawnLineRow[] }

/** Edges, rails and samples stay in world units until posted (map/geo.ts). */
export interface ClockRender {
  /** T-1029: each edge's points (x, y, height m triples) on its own, in `ClockState.edges` order (in
   * the clock worker only: the same arrays while an edge is unchanged, never posted) */
  edgeParts?: Float64Array[];
  /** each edge's geometry speed limit km/h per segment, indexed as its vertices */
  edgeSpeedParts?: (Float32Array | undefined)[];
  /** T-5473: each edge's tracks as the sim draws them (`TrackApi.rail_polylines`), in `ClockState.edges` order (clock
   * worker only; the same object while the piece's rails are); absent: drawn on its centre line */
  edgeRails?: (EdgeRails | undefined)[];
  /** T-5854: each rail line's drawn rows by line id (clock worker only); absent: lines drawn on their pieces */
  lineRails?: ReadonlyMap<number, LineRails>;
  /** `NetworkBuffers.placeFigures` */
  placeFigures?: number;
  /** keyframes (notes/T-040.md): phases (t, s, v, a), per profile (first, count, trip s, length
   * m), run 0 of each line resampled (x, y, world units), per line id (first sample, count,
   * length m, step m). Only service posts need phases and meta here. The network carries the full tables. */
  phases: Float32Array;
  meta: ProfileMeta;
  samples: Float64Array;
  sampleSide?: Float32Array;
  lineTable: Float32Array;
  /** T-3966, in the clock worker only (never posted): each line's own table within `phases`, the same array while its
   * numbers are, so a line's tables are known unchanged when another's moved */
  tables?: ReadonlyMap<number, Float32Array>;
  /** T-4075, per sample and per bend point: `NetworkBuffers.sampleBend` and `bends` */
  sampleBend?: Float32Array;
  bends?: Float32Array;
}

/** A busy resource (SPEC 6.2: 75% and up), local units. `kind` comes from
 * `Capacity::display_kind` in sim/src/track/capacity.rs, with words in game/capacityKinds.ts. */
export interface CapacityMarker {
  x: number;
  y: number;
  rho: number;
  delayS: number;
  kind: number;
  /** trains an hour through it */
  tph: number;
  /** full, with some line's trains waiting at its ends for room (T-517) */
  held: boolean;
  /** why its trains turn on one platform (`END_WHY` in game/endWhy.ts), 0 for no reason */
  why: number;
}

export interface RowsDelta<T> {
  ids: number[] | null;
  rows: T[];
}

/** T-4149: `ClockState.touched` */
export interface EditTouched {
  all?: true;
  edges: number[];
  nodes: number[];
  lines: number[];
  paths: number[];
  /** T-4280: the lines whose phase tables may differ from those of the last state posted that carried them (a network's or
   * a train count's) */
  phases: number[];
}

/** Worker-side money record without the three ledgers (workers/ledgerStore.ts posts those as keyed changes). */
export type MoneyBody = Omit<MoneyState, "ledger" | "hours" | "regions">;

/** T-3803: the money record (the last one posted is `base`) as its changes (workers/valuePatch.ts), null when none,
 * plus the ledgers' own keyed changes (workers/ledgerStore.ts). */
export interface MoneyPatch {
  base: number;
  serial: number;
  patch: ValuePatch | null;
  ledgers?: LedgerChanges;
}

export interface ClockState {
  /** Last worker change included when the rows were read, even if posting the state waited. */
  upTo: number;
  version: number;
  /** busy resources per demand period (T-3542: five, `PERIODS`; periods served by one slot share one array) */
  markers: CapacityMarker[][];
  /** Worker only, in pack metres until posted at the requested draw anchor. */
  loads?: { markers: Float64Array[]; flatLoads: Float64Array[] };
  /** T-4794: per demand period, every flat junction and crossing with trains through it as `markers` has them, at any
   * utilisation (`TrackApi.flat_loads_in`), for their marks' hover */
  flatLoads: CapacityMarker[][];
  /** T-819: per demand period, track sections at capacity, `TrackApi.full_track_in`: per edge on one
   * edge id, utilisation, trains an hour */
  fullTrack: Float64Array[];
  /** T-4178: `TrackApi.turn_limits`: `[line, node, most trains an hour]` for each turn partway that limits its line */
  turnLimits: Float64Array;
  /** T-3542: the rows (3, 4 or 5) lines following the game's set their trains in (`TrackApi.game_periods`) */
  periods: number;
  /** T-3542: the hours lines following the game's split their day at (`TrackApi.game_hours`) */
  hours: number[];
  /** US$M */
  cash: number;
  builtCost: number;
  blueprintCost: number;
  canUndo: boolean;
  canRedo: boolean;
  edges: ClockEdge[];
  nodes: ClockNode[];
  lines: ClockLine[];
  /** T-1029: the edges, nodes and lines that changed since the last state posted, with every id in
   * order (null: as last posted); `edges`, `nodes` and `lines` are then posted empty and the client
   * rebuilds them from its last ones before anything reads the state */
  delta?: { edges: RowsDelta<ClockEdge>; nodes: RowsDelta<ClockNode>; lines: RowsDelta<ClockLine> };
  /** `?patch=check`: the rows in full, for the client to compare its rebuilt ones with */
  checkRows?: { edges: ClockEdge[]; nodes: ClockNode[]; lines: ClockLine[] };
  /** the clock worker only (T-4291): the number of the rows read its edges, nodes and lines are (workers/rowLog.ts) */
  rowsRead?: number;
  /** Worker only. A network with the previous trains leaves their changes pending for the next post. */
  trainsKept?: boolean;
  /** Dev only: the track model still owed services when these rows were read (`TrackApi.owes`), so `runRows` can still hold the old service's way back. */
  servicesOwed?: boolean;
  /** T-4149: what the edits since the last state posted touched, the one list a reader patches by: the ids of the edges,
   * nodes and lines whose rows changed or are gone, the lines whose drawn run samples or bends differ from the last network
   * posted's (`paths`), and those whose phase tables may (`phases`). `all`: everything may have changed, the state or its
   * network posted whole (a load, an anchor move). */
  touched?: EditTouched;
  /** stations the player linked into one complex (T-197): node id pairs, flat */
  links: number[];
  /** T-4048: stations the player separated: node id pairs, flat */
  apart?: number[];
  /** T-3964: each stop node of a joined station after its first, with the first: node id pairs, flat */
  joins?: number[];
  /** T-3979 / T-5166: derived island/wedge stretches (`TrackApi.station_islands`): flat 9-tuples `[nodeA, nodeB, turned, slotA, slotB, a0, a1, b0, b1]` */
  wedges?: number[];
  /** the station buildings (T-2217, game/buildings.ts) */
  buildings?: BuildingInput[];
  /** T-4080: the named bus stops (`namedKeeps`); absent when none */
  keeps?: KeepInput[];
  /** the clock worker only: each node's station complex (0xffffffff none), for drawing one waiting
   * room and car park per complex (T-1528) */
  complexOf?: Uint32Array;
  /** the clock worker only: each of `buildings`' corners as lng, lat pairs, for drawing them (T-2219) */
  buildingLL?: number[][];
  /** the clock worker only: per line id, its `runRows.alt` then `runRows.walks` points in world units (`worldXY`) */
  wayWorld?: Map<number, Float64Array[]>;
  render: ClockRender;
  /** where two tracks cross at one height (T-629), 5 numbers each: x, y (world units), kind (0
   * flat, 1 bad, 2 flat with a line on one of its tracks only: T-2761, 3 inactive flat: T-5245), level, built (1 when both tracks are) */
  crossings?: Float64Array;
  /** cable towers, 7 numbers each: x, y (world units), heading along the cable (rad), built (1/0), level, half the turn of the bend
   * it stands in (rad, + to the left, 0 for none), that bend's radius (m) */
  towers?: Float64Array;
  /** T-1966: the flat crossings and crossing junction moves trains are held at on screen
   * (`TrackApi.guard_conflicts`) */
  conflicts?: Float64Array;
  /** T-3202: each run's passes over the two-way single-track stretches trains of opposite directions keep off
   * together on screen (`TrackApi.guard_singles`) */
  singles?: Float64Array;
  /** T-5801: each running rail line's platform spans along its live runs (`TrackApi.guard_platforms`) */
  platforms?: Float64Array;
  /** T-3297: the running side, false where trains keep left (`TrackApi.right_hand`); absent: right */
  rightHand?: boolean;
  /** T-8405: the same for buses, the other side where `SaveHeader.busesOpposite` */
  busRightHand?: boolean;
  /** T-4774: the game has a piece of 3 or more tracks, so the station bar shows its track count; absent: as last posted */
  wide?: boolean;
  /** absent as posted when `moneyPatch` carries it: the client puts it back before anything reads the state */
  money?: MoneyState;
  /** the clock worker only: the money record without its ledgers until `postState` attaches `money` or `moneyPatch` */
  moneyBody?: MoneyBody;
  /** T-3803: the money record's serial (`money` posted whole), or its changes from the last one posted */
  moneySerial?: number;
  moneyPatch?: MoneyPatch;
  /** `?patch=check`: the money record whole, for the client to compare its rebuilt one with */
  checkMoney?: MoneyState;
  /** the renderer's buffers, built in the worker from the rest (T-063); the arrays are shared with
   * `render` */
  net?: NetworkBuffers;
  /** worker ms: building the state, building `net` */
  ms?: number[];
  /** only the service changed (a train count, T-229): no geometry moved, so `net` is not built and
   * the renderer keeps its buffers, taking only the new phase tables and profile meta */
  service?: boolean;
  /** T-1071: the game time a train count or headway edit takes effect, a moment ahead of the
   * clock; the renderer draws this state and its trips from then, not before */
  effectiveAt?: number;
  /** T-3655: its trips come first without loads and again with them once the boarding account is worked out; the
   * renderer draws it once the loaded ones are here (at most STAGE_WAIT_MS late) */
  loadsFollow?: boolean;
  /** T-1407: no trips follow it (blueprint track), so it is taken as it comes, not held for them */
  noTrips?: boolean;
  /** T-1407: the state of an edit answered ahead of it (`early`): taken after the next paint, so
   * the ghost asked meanwhile is drawn first */
  ghostFirst?: boolean;
  /** T-2766: the rows alone, ahead of a stop click's answer: the world and money are taken, the renderer keeps
   * its network (`render` is empty) until the full state after it */
  rows?: boolean;
  /** T-4864: pending geometry moves for built track and stations, with the rails they lay (`TrackApi.move_plan_rows`); absent when empty */
  movePlanRows?: Float64Array;
  /** Built rails and boxes moved by held stations (`TrackApi.held_rails_rows`); absent when nothing to update */
  heldPatch?: ReturnType<typeof import("./heldRails").parseHeldRails>;
  /** the draw anchor its local units are relative to (T-307, map/geo.ts) */
  anchor?: { lng: number; lat: number; version: number; round: boolean };
}

/** T-3844: what a paid edit paid for, so its money lands in that region when the world shows no change
 * (a stop click's new trains: the line; an upgrade on a built station: the station; a rebuilt piece: the edge) */
export type PaidFor = { line?: number; nodes?: number[]; edges?: number[] };

/** One box of the station tool's hover (`TrackApi::preview_boxes`): the piece it stands on, its platform (m), its rows
 * of the pick (`rows` of them from row `first`), the next track past them (`left`, `right`, in their offsets, NaN for
 * none), and its platform's middle `at` (local units) with the centre line as `2 * PLATFORM_POINTS` offsets from it */
export interface PreviewBox { edge: number; plat: number; first: number; rows: number; left: number; right: number; at: [number, number]; way: Float32Array }

/** T-4145: a station's box drawn ahead of the network: the station tool's ghost (`tk.lastBox`): its node in local units,
 * the track leaving it each way (local polylines from the node), local units a metre, platform metres, which side of
 * a one-platform station the bulge sits on (0 none), tram; built: drawn as built, else as blueprint; span: over which
 * tracks of a piece (T-4857) */
export interface StationBox { lx: number; ly: number; ways: ArrayLike<number>[]; perM: number; plat: number; side: number; look: number; built?: boolean; span?: PlatformSpan | null; spans?: readonly PlatformSpan[]; /** T-5770: platform centre line from `TrackApi::platform_way`, `2 * PLATFORM_POINTS` local `(dx, dy)` offsets from `(lx, ly)` */ way?: ArrayLike<number> }
/** T-4145: how an edge is drawn ahead: built (blueprint no more), switched off or on, its level at each end, its track count */
export interface EdgeLook {
  built?: boolean; off?: boolean; level?: [number, number]; tracks?: number;
  kind?: import("../game/trackKinds").TrackSpec["id"];
  /** the tracks `kind` is for, a bit per slot (absent: all) */
  slots?: number;
  /** T-4148: one-way single track's way, as the track model stores it (0 the run's own, 1 a to b, 2 b to a, 3 both) */
  oneWay?: 0 | 1 | 2 | 3;
  /** the edge's end nodes, a and b, with `oneWay` (its chevrons are laid in runs of joined pieces) */
  ends?: [number, number];
  /** T-5816: stretches a removal took, as fractions along the edge as drawn: not drawn (`tracks` 0) or drawn with that
   * many tracks; the rest of the edge as drawn. A later stretch over an earlier one wins. */
  spans?: EdgeSpan[];
}
export interface EdgeSpan { from: number; to: number; tracks: number }
/** T-5442: the `tracks` look for a piece going from `was` tracks to `now`, or none: a look draws a piece's strokes single
 * or double (map/lineAhead.ts `withLook`), and a piece of 3 or more is drawn as one stroke per track, so only a change
 * between one track and more can be drawn ahead */
export const tracksLook = (was: number, now: number): number | undefined => ((was >= 2) !== (now >= 2) ? now : undefined);
/** T-4214 stage C: the records the edits since the last state read touched, as the model has them right after an edit
 * (workers/clockPatch.ts): rows as the next state's, each live edge's points in local units at draw anchor `anchor`
 * (its version), and the ids gone. The page patches the map its tools click on with it until the next state. */
/** `movePlanRows`: the pending moves `pts` were read with, undefined for none; absent where the patch has no points.
 * `heldPatch`: the waiting station pushes the edits reached, as the next state brings them. */
/** `lines`: the paths of lines whose path the edits moved (a station on their track splits an edge), as their rows have them */
export interface MapPatch { edges: ClockEdge[]; nodes: ClockNode[]; goneEdges: number[]; goneNodes: number[]; pts: Float32Array[]; draw?: (DrawnEdge | null)[]; movePlanRows?: Float64Array; heldPatch?: ClockState["heldPatch"]; anchor: number; lines?: PatchLine[]; goneLines?: number[]; newLines?: ClockLine[] }
export interface PatchLine { id: number; path: number[]; back?: number[]; broken?: true; ok?: boolean; running?: boolean }
/** T-4145: what an applied edit changed, as the page draws it (ids are the ones drawn now unless said); every part optional */
export interface EditWord {
  picture?: { id: number; data: Float64Array };
  canRedo?: boolean;
  /** a rail line's strokes now draw these edges (its plan's path and its return run's); null: the line is gone */
  lines?: { line: number; edges: Uint32Array | null }[];
  /** edges not drawn (their track and the line strokes on them) until the next network */
  hideEdges?: number[];
  /** edges drawn with this look: their network strokes redrawn from the same segments, the look changed */
  edges?: ({ edge: number } & EdgeLook)[];
  /** station node ids not drawn */
  hideStations?: number[];
  /** a line's colour, 0-255 */
  colours?: { line: number; rgb: [number, number, number] }[];
  /** what the edit cost, in the cash's units (0: nothing, in place of a price guessed at the click) */
  charge?: number;
  /** T-4181: an undo right after takes back less than this edit, or nothing: none is drawn at that undo's click */
  noUndo?: true;
}

/** Both ends must compare the next network against the colour already drawn, even when undo restores the original. */
export function applyColours(net: Pick<NetworkBuffers, "lineColours"> | null, word: EditWord) {
  if (!net || !word.colours) return;
  // The GPU upload compares against the previous array by identity and then by bytes.
  net.lineColours = net.lineColours.slice();
  for (const { line, rgb } of word.colours) {
    const at = line * 4;
    if (net.lineColours[at + 3]) net.lineColours.set(rgb, at);
  }
}

/** T-5054: counts and US$M costs returned by `finalize_line_crossovers`. */
export interface CrossoverFinalize { built: number; cost: number; unpaid: number; unpaidCost: number }
/** T-5054: pending manual crossover offer returned when a line edit needs crossovers with auto-build off. */
/** T-5054 / T-5055: pending crossover offer with blueprint S-curve vertices (`[x, y, radius, level]` x 4 per crossover).
 * `savedS > 0` indicates a detour offer (line edit already succeeded); omitted for unreachable-track offers. */
export interface CrossoverOffer { line: number; count: number; price: number; verts: number[]; savedS?: number }

/** T-5477: one broken runtime invariant (`Break` in sim/src/track/invariants.rs): `line`/`node` null where it has none */
export interface InvariantBreak {
  inv: string; line: number | null; node: number | null; detail: string; name: string;
  cause?: string;
  size?: { value: number; unit: "m" | "px" };
  at?: [number, number]; // longitude, latitude
  opening?: boolean;
}

export type ClockDelivery = Extract<FromClock, { kind: "state" }> | (Exclude<FromClock, { kind: "state" }> & { upTo: number });

export interface VehiclePurchase { cost: number; vehicle: Vehicle }

/** A check to send in `inMs` and then every `everyMs`, by account `acct` only. */
export interface TurnAsk { map: string; acct: string; n: number; inMs: number; everyMs: number; turn: string; want: boolean; done: boolean }
export type FromClock =
  | { kind: "ready"; initMs: number; drawParams?: number[] }
  | WorkedFigures
  /** T-5477: runtime invariants broken (only sent when the page asked for them on `init`) */
  | { kind: "invariants"; breaks: InvariantBreak[] }
  /** an edit's answer; `issues` are the track model's problem kinds (`TrackApi.issue_kinds`);
   * `ms`: the worker's time on the edit by step (T-229, for `?debug=1`); `node` after addBuilding: the building's id */
  /** T-4145: an edit applied, sent before anything else it sends (rows, state, answer): what the map and panels can
   * show of it until the first network (or rows) after this message (notes/T-4145.md) */
  /** T-4214: a change outside an edit, with the clickable map's patch when it can be patched: stations named after their
   * edit (`stationName`), ground that re-priced track the page holds patched (T-4506, clockPatch.ts `patchOutside`) */
  | { kind: "outside"; patch?: MapPatch }
  | { kind: "networkAbandoned"; seq: number }
  | { kind: "snapshotUnchanged"; through: number }
  | {
      kind: "applied";
      seq: number;
      word: EditWord;
      /** The clock still has to check or send the network for demand. */
      demand?: boolean;
      /** T-4170: no network follows (a service edit, a rename, a fare or loan edit) */
      noNet?: true;
      /** T-4214: the clickable map's patch, when the edit can be patched */
      patch?: MapPatch;
    }
  | {
      kind: "edited";
      noop?: boolean;
      seq: number;
      ok: boolean;
      issues: string[];
      issueNodes?: number[];
      charge: number;
      purchase?: VehiclePurchase;
      line?: number;
      node?: number;
      /** station node ids placed by addStation (`TrackApi.last_stations`) */
      stations?: number[];
      paid?: PaidFor;
      skipped?: number;
      /** T-8607: a change of type's `TrackApi.last_taken_out` */
      takenOut?: number[];
      ms?: Record<string, number>;
      early?: boolean;
      /** T-1447: a pasteClip's `TrackApi.last_paste` */
      pasted?: number[];
      /** T-5054: built/unpaid crossover summary from `finalizeLineCrossovers` */
      crossovers?: CrossoverFinalize;
      /** T-5054: pending manual crossover offer when `NeedCrossovers` is emitted */
      crossoverOffer?: CrossoverOffer;
      /** T-5223: why turning auto-space on moved no trains (`TrackApi.autospace_noop_reason`) */
      autoSpaceWhy?: string;
      /** T-7163: `[tier, node]` of the committed stop click (`TrackApi.last_click_tier`) */
      clickTier?: [number, number];
    }
  | {
      kind: "preview";
      seq: number;
      /** not worked out: a newer preview was wanted (T-1039); nothing else in it means anything */
      stale?: boolean;
      ok: boolean;
      /** US$M */
      cost: number;
      lengthM: number;
      /** the track's price over its length at the base price (level, water and terrain averaged, T-085) */
      mult: number;
      /** metres of a route preview on flat, rolling, hilly and mountain ground where the terrain is
       * charged (T-1270, `TrackApi.preview_ground`), over water (T-1887), the roads it crosses
       * at ground level, weighted, and their price in US$M (T-1929), then the terrain surcharge
       * actually charged (in preview units) for the roughest charged class */
      ground?: number[];
      issues: string[];
      /** per vertex: x, y (local units; the middle of its curve), radius m (0 = no arc), speed
       * limit km/h */
      verts: Float64Array;
      /** x, y (local units), height m */
      pts: Float32Array;
      /** Geometry km/h per consecutive point pair, for a route/edge/node preview. */
      speeds?: Float32Array;
      /** lane width per segment, as `speeds`: 0 single (or each track of a piece drawn track by track), 255 a 4 m double */
      lanes?: Uint8Array;
      /** T-5171: whether the preview drew individual tracks of a 3+ track or wide/spread double piece (`F_MEMBER`) */
      member?: true;
      /** A route rail end was moved off its line, which the page's tangent ghost cannot reproduce. */
      offLine?: true;
      /** Per-slot offsets and start ramps for ghost_tangent. */
      startRows?: Float64Array;
      /** T-3137 / T-5171: per piece of the route in order drawn, its way (0 both, 1 along the drawing, 2 against) for one-way chevrons */
      ways?: Uint8Array;
      /** T-6080: per-slot effective ways (1 forward, 2 back, 3 two-way, left to right) of the previewed route */
      slotWays?: number[];
      /** a tangent route's circle (T-418): centre x, y (local units), ground radius m, 0 */
      arc?: Float64Array;
      /** T-3092: a junction the route makes stays flat for want of room for a flyover */
      noFlyover?: true;
      /** T-3168: each flyover crossing leg's slowest curve, as `verts` (x, y local units, radius, km/h) */
      legs?: Float64Array;
      /** T-3027: each ramp that holds trains under the track's top speed: x, y (local units, its middle), km/h */
      ramps?: Float32Array;
      /** T-4994: the tracks of a wider piece the route joins (`TrackApi::preview_dots`): x, y (local units), end (0 start, 1 end) */
      dots?: Float32Array;
      /** I-6028: an edge preview's reshape squares as the trial draws them (`TrackApi::preview_corners`): x, y
       * pack metres per PI, not anchor relative */
      corners?: Float64Array;
      /** the draw anchor version `verts`, `pts`, `arc` and `marks` are relative to (T-307) */
      anchor?: number;
      /** where the track makes a crossing or a flat junction (T-629): x, y (local units), then 1 for a
       * junction, or for a crossing its tram tracks as `packCross(0, trams)` (0, 0.04 or 0.08; T-3535), per mark */
      marks?: Float32Array;
    }
  /** `timing`: DEV builds, the worker's laps for this state since its edit (workers/clockState.ts `timing`; edit_bench --steps) */
  | { kind: "state"; state: ClockState; timing?: Record<string, number> }
  /** trips drawn in [epoch, epoch + 3600): profile index, departure - epoch (notes/T-040.md);
   * `ends`, per trip, when it stops being drawn - epoch (its train takes its next departure from
   * the terminal or leaves service, T-206); `nexts`, per trip, the profile of the trip its train
   * runs next, drawn from that end (`nextTrip`), NaN when it leaves service (T-245); `board`, once demand's riders are known: that hour of the boarding account, lined up with
   * `trips` (`TrackApi.boarding_hour_kept`, game/boarding.ts reads it; T-164), the ms it took, the
   * lines worked out again since the last, and the ms spent stepping through them (all, longest) */
  | {
      kind: "trips";
      version: number;
      epoch: number;
      trips: Float32Array;
      ends?: Float32Array;
      nexts?: Float32Array;
      bays?: Float32Array;
      board?: Float32Array;
      boardMs?: number;
      redone?: number;
      prepMs?: number;
      prepMax?: number;
      timing?: Record<string, number>;
    }
  /** `why` (T-4585): what sent it, for the diagnostics ("load", "edit <op>", "streets <zones>", ...) */
  | { kind: "snapshot"; snapshot: NetworkSnapshot; why?: string }
  /** T-2159: the network diagram's graph, after a network state while the diagram is shown */
  /** one graph per region of the network (T-3448), each in a frame of its own */
  /** T-3409: `cut`: the graphs are of the chosen cities alone; `whole`: the whole network's, when asked for */
  | { kind: "diagramGraph"; cities: string; graphs: DiagramGraph[]; ms: number; cut?: boolean; whole?: DiagramGraph[]; ask?: number }
  /** money changed without a network change (an hour settled, fares set) */
  | { kind: "money"; money?: MoneyState; moneySerial?: number; moneyPatch?: MoneyPatch; checkMoney?: MoneyState }
  /** T-284: the cash and today's ledger as fares land and running costs drain, several times a wall
   * second while the clock runs; the rest of MoneyState comes with "money" when an hour turns */
  | { kind: "cash"; cash: number; today: MoneyState["ledger"][number]; hour: HourLedger; regions: RegionNow }
  /** T-5630: answered with a "clock" message, up to which the money is then settled */
  | { kind: "clockAsk" }
  /** a slice of an edit's follow-up done with more to do, at most once a second (`ClockClient.unansweredSince`) */
  | { kind: "working" }
  /** T-4272: trains bought for a click's services once they were worked out, after its answer: what they cost, US$M, and
   * what they were ("train" when of several kinds), for the page's notice */
  | ({ kind: "trainsBought" } & VehiclePurchase)
  /** a game was loaded or started (`from`), at game time `clock`; a failed import says why in
   * `error` and changes nothing;
   * `converted`: its save was in an older frame and was
   * converted to the world's on the way in (T-308); `game` counts the worker's loads: the stamp of the game now in
   * hand (T-715, T-3734), which "clock", "money", "saveSlots" and stop edits carry; `slot`, the
   * slot the game goes into (a file's new slot is made active only after this message, T-2552) */
  // (`reason` "rebuilt", T-2848: the same game, on a model rebuilt after a panic; `skipLegacyPrompt`: the legacy station
  // redraw is not offered, as this save was offered it already (T-5258), is a network viewed from Community (T-5325) or
  // isn't from v0.4; `changes`: `TrackApi::load_changes` of any save, a viewed one's too; `bought`: the cars the
  // game opened short of, already paid for)
  | { kind: "loaded"; from: "autosave" | "file" | "new"; clock: number; error?: string; why?: string; converted?: boolean; game: number; slot?: string; reason?: "rebuilt"; sameNumbers?: true; skipLegacyPrompt?: true; skipTypesPrompt?: true; v04?: true; changes?: number[]; bought?: VehiclePurchase }
  /** T-3773: the game the page started with did not open (`error` a message key or text, `why` a panic's): the worker
   * holds no slot and the page goes to the start menu. `slot`: the saved game's slot, `from` what was opened, `name` it */
  | { kind: "openFailed"; from: "slot" | "file" | "restore" | "view" | "new"; slot?: string; name: string; error: string; why?: string }
  /** T-6180: the worker's start ended without throwing (after "openFailed" too): the game it opened is in hand, a file's
   * or backup's new slot written (or its failure told), so the page's pending load can go */
  | { kind: "openEnded" }
  /** T-1196: "leave" done (the page may reload), or why the game in hand could not be saved */
  | { kind: "left"; error?: string }
  /** T-889: a save being loaded: its built stations' x, y in world metres, before its network is worked out;
   * `lines` (T-7916): each line's stops as places in that list; `fine` (T-1223), `built` (T-2153): the save's `demandFine` and `demandBuilt`, null where it has none;
   * `home` (T-2395): the save's home, where the camera goes in place of the stations' fit */
  | { kind: "stationsAhead"; xy: Float64Array; lines: number[][]; fine: string[] | null; built: string[][] | null; home?: string; costs?: Record<string, number[]> | null }
  /** T-1539: the save being loaded: the key of its network's inputs (demandCache.ts `saveNetKey`); T-5453: `saved`,
   * the game just written's, sent when it changed */
  | { kind: "netAhead"; key: string; saved?: true }
  | { kind: "redraw"; net: NetworkBuffers; anchor: NonNullable<ClockState["anchor"]>; markers: CapacityMarker[][]; flatLoads: CapacityMarker[][] }
  | { kind: "trackAhead"; net: NetworkBuffers; anchor: NonNullable<ClockState["anchor"]> }
  /** T-2901: a terrain block in the view (a `.terrain` file), for the map's tint and hillshade */
  | { kind: "terrain"; key: number; bytes: ArrayBuffer }
  /** blocks the page need no longer hold */
  | { kind: "terrainDrop"; keys: number[] }
  /** `index.bin`: which blocks have a file */
  | { kind: "terrainIndex"; bytes: ArrayBuffer }
  /** T-3913: a pack's in-town squares for BRT as polygons (`TrackApi.last_town_outline`), for the bus tool's road hint */
  | { kind: "town"; id: string; outline: Float64Array }
  /** the street speeds were dropped (a new model after a panic): every pack's polygons go */
  | { kind: "townClear" }
  /** T-2613: terrain grids and water masks on their way, and those whose last fetch failed */
  | { kind: "ground"; pending: number; failed: number; why: string[] }
  /** T-1929: road tiles just put in the track model: a preview asked before them is out of date */
  | { kind: "roads" }
  /** The ground under the blueprint is complete, so estimates can be replaced. */
  | { kind: "blueprintGround" }
  /** T-729: the opened zones of the game in hand, sent before its snapshot; null for a save from
   * before T-729; `start`, its start zone (T-728), whose realm shows (T-975) */
  | { kind: "opened"; zones: string[] | null; start?: string }
  /** T-1813: the loaded game's hand order of lines and of stations, sent with "opened" */
  | { kind: "listOrder"; lines: number[]; stations: number[] }
  /** T-3319: the game's line shapes (`SaveHeader.shapes`), sent with "opened" and after a line is copied */
  | { kind: "lineShapes"; shapes: Record<string, LineShape> }
  /** T-3543: the game's new-line headways (`SaveHeader.newHeadway`), sent with "opened" */
  | { kind: "newHeadway"; seconds: NewHeadways }
  /** T-3420: the game's hidden lines (`SaveHeader.hidden`), sent with "opened" */
  | { kind: "hiddenLines"; lines: string[] }
  /** T-3409: the game's schematic cities, on a load */
  | { kind: "currency"; code?: string }
  | { kind: "diagramCities"; cities: string[] }
  | { kind: "drawings"; lines: number[][] }
  /** T-7505: the inactive cities of the game being opened, before anything of its network */
  | { kind: "inactiveCities"; ids: string[] }
  /** T-2395: the home of the game in hand (`SaveHeader.home`), sent with "opened" */
  | { kind: "home"; home: string | null }
  /** the save file, for the player to keep: `bytes` for a share, else in `parts` (T-3869: never one buffer); `error`
   * (a message key) when it could not be made */
  | { kind: "exported"; bytes?: Uint8Array; parts?: Uint8Array[]; day: number; share?: true; error?: string }
  /** T-1447: "copyTo" stored its clip (`ok`); `left`: picked pieces and stations left out of it, `why` (T-5458) the
   * refusals that left them out as `issue_kinds` kinds */
  | { kind: "copied"; seq: number; ok: boolean; left: number; why: string[] }
  /** T-3869: a save found no memory: the page replaces its demand workers, giving back what they hold, and answers
   * "roomMade" */
  | { kind: "room" }
  /** a station placement's check (T-311): `issues` as an edit's; `cost` what it adds to the
   * blueprint, US$M */
  | { kind: "stationCheck"; seq: number; ok: boolean; issues: string[]; cost: number; /** T-3963: `TrackApi::preview_station_pick` rows, ends in local units */ pick?: number[]; /** the hover's boxes */ boxes?: PreviewBox[]; /** `TrackApi::preview_island`: the island between two of them */ island?: number[];/** T-5858: open-ground station's sim rails (in slot order, local units) and its station's `station_slot_offs` */ drawn?: { rails: Float32Array[]; offs: Float64Array }; /** the draw anchor version `drawn.rails` are relative to */ anchor?: number }
  /** a query's answer, in the track model's flat layout (pack metres); `ms`, the worker's own time for it (T-3801) */
  | { kind: "answer"; seq: number; data: Float64Array; ms?: number; skipped?: true; failed?: true }
  /** an autosave was written (Date.now()), its size, and worker ms to encode and to write */
  | { kind: "saved"; at: number }
  /** the answer to a save by hand (T-1251): when it was written, or why not */
  | { kind: "savedByHand"; at?: number; error?: string }
  /** T-1826: the player changed the game while nothing can write it (the page asks before closing) */
  | { kind: "unsaved"; on: boolean }
  /** `backups`: the active slot's (T-744), newest first */
  /** `viewing` (T-3257): the game in hand is a network viewed from Community, in no slot: its card, `key` "" */
  /** `game` (T-3734): the game `active` holds, as `loaded`'s `game`; during a load into another slot still the game
   * being left */
  | { kind: "saveSlots"; slots: SaveSlot[]; active: string; game: number; writable: boolean; at: number; block?: WriteBlock; reason?: string; error?: string; backups: SlotBackup[]; viewing?: SaveSlot }
  | { kind: "error"; message: string }
  /** T-988: the server refused the session's token (the main thread signs out) */
  | { kind: "accountGone"; token: string }
  /** the turn on the shared map in hand: what the page shows, `why` the map can't be changed, and the check it sends until
   * the next of these (`ask` null: none; absent: as before). `last`: a turn to give back in one check of its own. `alone`: the turn in
   * `ask` can go back without a save, should the page close. `tell`: notices, as `whyText` reads them; `why`, and what an own copy
   * tells, as `workerText` does */
  | { kind: "turn"; shows?: TurnShown; why?: string; tell?: string[]; ask?: TurnAsk | null; alone?: boolean; last?: { map: string; acct: string; turn: string } }
  /** T-1007: the track model panicked and was rebuilt from the game's last edit (or, `down`, could
   * not be: the player is asked to reload). `detail` is for the console, `notice` for the player. */
  | { kind: "recovered"; detail: string; notice: string; down?: boolean }
  /** an edit, save or download asked of a track model that is down: the player is told again */
  | { kind: "refused"; notice: string }
  /** T-950: the worker's start (its WASM, the first game) threw; no game will come */
  | { kind: "failed"; error: string; detail?: string }
  /** T-2710: the worker's script has loaded, its first message */
  | { kind: "booted" }
  /** T-4072: the game load's step in the worker (a wait, by name), for a report on a load that never ends */
  | { kind: "loadStep"; step: string; count?: { unit: "stations" | "lines"; done: number; of: number } };
