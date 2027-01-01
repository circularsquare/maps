// Game data as the main thread sees it. Two kinds, kept apart on purpose:
//
// - `Save`: what the player made, shaped like the save file (SPEC 11). The clock worker owns the
//   real copy (SPEC 6.5); the main thread holds a read-only snapshot and changes it only by
//   sending edit operations (game/world.ts -> workers/clockClient.ts).
// - `*Stats`: results the workers compute from it (run times, trains needed, money). Never saved.
//
// `WorldView` bundles the newest snapshot of both, rebuilt by workers/clockClient.ts from each
// state message of the clock worker (T-025). Demand results (riders, the mode split) are in
// game/demand.ts.
//
// Ids: the track model's numeric ids. Lines and stations are also keyed by `String(id)` (the UI
// and the demand module use strings); `num` holds the number.

import maxVehicles from "./maxVehicles.json";
import type { PlaneRails } from "../workers/railPolylines";

export type LineId = string;
export type StationId = string;
export type EdgeId = number;
export type NodeId = number;
/** A height in levels, `LEVEL_M` apart, in fifths: -LEVEL_CAP to +LEVEL_CAP (T-4711, T-4754). */
export type Level = number;
/** The level buttons' levels, top first (T-3691: -5 to +5); each has its own colour and Show levels toggle, which
 * also stand for the levels past them (`LEVEL_MAX`). */
export const LEVELS: readonly Level[] = [5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5];
export const LEVEL_MAX = 5;
/** T-4711: the farthest up or down, Settings' Any level: the sim's `MAX_LEVEL`. */
export const LEVEL_CAP = 30;
/** Height of one level, m: the sim's `LEVEL_H`. */
export const LEVEL_M = 8;
/** T-4754: a height in levels brought to the nearest fifth, the sim's `Lv` step (0.2 of a level). */
export const fifths = (l: number): number => Math.round(l * 5) / 5;
/** The level buttons' levels with Settings' Track levels at -3 to +3 (`DisplaySettings.trackLevels`), the sim's `BASE_REACH`. */
export const BASE_LEVELS: readonly Level[] = [3, 2, 1, 0, -1, -2, -3];
export const BASE_REACH = 3;

/** Scheduling bands (SPEC 6.3): high = the two peaks, medium = midday and evening, low = night. */
export type Demand = "high" | "medium" | "low";
export const DEMANDS: Demand[] = ["high", "medium", "low"];
export const DEMAND_INDEX: Record<Demand, number> = { high: 0, medium: 1, low: 2 };
/** Trains an hour per demand level. */
export type Tph = Record<Demand, number>;

// ---------- the save: player inputs ----------

export interface StationInput {
  complex?: number;
  dots?: number;
  id: StationId;
  /** the track model's node id */
  num: number;
  name: string;
  lng: number;
  lat: number;
  /** world metres east and north of the frame's origin (game/frame.ts) */
  x: number;
  y: number;
  level: Level;
  /** platform length, m (SPEC 6.1: 60-400 in 20 m steps) */
  length: number;
  /** constructed; false = blueprint (SPEC 6.4) */
  built: boolean;
  /** a blueprint switched off (T-333): Construct skips it */
  off?: boolean;
  /** its upgrades, `UPGRADE` bits (game/upgrades.ts, T-1281) */
  upgrades?: number;
  /** T-3740: its fare zone's code (game/fareZones.ts), only where it has one; its area may be gone */
  fare?: number;
  /** the player typed its name (T-2683): a complex shows it above the others' */
  named?: true;
  /** T-3759: not bound to its complex's name: `name` is its own */
  unbound?: true;
  /** T-3759: its complex's name, where that is not `name` (`complexTitle`) */
  hub?: string;
  /** track heading through it, rad, counter-clockwise from east */
  heading: number;
  /** its platform's centre line along its track, as drawn: x, y offsets from x, y in world units
   * (T-1859, workers/platformLines.ts); absent: straight along `heading` */
  line?: ArrayLike<number>;
  /** T-2194: a port, for ferries (no track or platform), and its berth, longitude and latitude */
  port?: [number, number];
  /** T-3378: a BRT station beside a road (no track), where any bus line can stop */
  brt?: true;
  kind?: number;
  /** a tram stop: tram track's own 20-80 m platform (T-2926) */
  tram?: true;
  /** T-3332: a one-track station: 1 on double track (`oneHeading` its trains' way, rad, counter-clockwise from east), 2 on single track, where trains cannot pass */
  one?: 1 | 2;
  oneHeading?: number;
  /** one platform track: pays a share of the station upkeep (`MoneyState.upkeepOnePlatform`) */
  onePlatform?: true;
  /** T-5226: legacy unfaced anchor station whose platforms can be upgraded to take up space */
  legacy?: true;
  /** T-3922: the upkeep a game day of its upgrades and its share of its passages and building, US$ */
  upgradeUpkeep?: number;
}

/** T-3423: a group around a line's own group: its number, name ("" for its oldest line's) and bullet
 * text and colour set by hand ("" for none) */
export interface OuterGroup { group: number; name: string; symbol: string; colour: string }

export interface LineInput {
  id: LineId;
  num: number;
  /** one or two characters on the line's chip */
  letter: string;
  /** the symbol the player set, "" while none: the chip then shows the name's first letter (T-305) */
  symbol?: string;
  name: string;
  /** "#rrggbb", from the saturated line palette or player-set */
  colour: string;
  /** the line's stops (its plan) */
  stops: StationId[];
  tph: Tph;
  /** T-3542: trains an hour in each of the five periods (`PERIODS`), weekdays */
  tphP: number[];
  /** its running cost in each of the five periods, weekdays, US$ a game hour at world prices (`TrackApi.line_run_rates`) */
  runCost: number[];
  /** the player's line group (T-1791), absent for none, and its name, "" for its oldest line's */
  group?: number;
  groupName?: string;
  /** T-1813: the group's bullet text and colour set by hand, absent or "" for none */
  groupSymbol?: string;
  groupColour?: string;
  /** T-3423: the groups `group` sits in, nearest first; absent for none */
  outer?: OuterGroup[];
}

/** A stretch of track between two nodes (SPEC 6.2). */
export interface TrackEdge {
  id: EdgeId;
  a: NodeId;
  b: NodeId;
  tracks: number;
  built: boolean;
  /** a blueprint switched off (T-333): Construct skips it */
  off?: boolean;
  /** high-speed track (T-817): always double */
  hsr?: boolean;
  /** on a high-speed piece, its tracks that are ordinary, a bit per slot (`trackAt`); absent none */
  ordinary?: number;
  /** `TrackApi.edge_kind`: 2 street tram, 3 tram (T-2926); absent for rail */
  kind?: number;
  /** one-way single track (T-3094): 1 trains run a to b only, 2 b to a only; absent both ways */
  oneWay?: 1 | 2;
  /** T-3137: the track of double track its ends join (`ClockEdge.join`), a's + 4 x b's; absent none */
  join?: number;
  /** T-3137 C4: the stored way (`ClockEdge.setWay`) and the automatic one (`autoWay`); absent 0 */
  setWay?: 1 | 2 | 3;
  autoWay?: 1 | 2;
  crossover?: boolean;
  lengthM: number;
  /** build cost, US$ */
  cost: number;
  /** lowest curve speed limit on it, km/h (the kind's cap at most; never the player's limit) */
  vminKmh: number;
  /** a ramp, not a curve, sets `vminKmh` */
  slowRamp?: boolean;
  /** T-3405: the player's speed limit on it, km/h; absent for none */
  limit?: number;
  /** T-3893: the ramp length per level its ramps aim for, m; absent for the default. Pieces join only when equal. */
  ramp?: number;
  /** T-4038: each slot's way on a piece running ways of its own (`ClockEdge.ways`: 1 a to b, 2 b to a, 3 both),
   * from the left looking a to b; absent by the running side */
  ways?: number[];
  /** T-4085: on constructed track, the slots of its tracks still in the blueprint (`ClockEdge.plannedSlots`) */
  plannedSlots?: number[];
  /** T-4067: its track ends connected to nothing across their node (`ClockEdge.loose`); absent none */
  loose?: number[];
  /** T-4775, T-6082: on 2+ tracks, the slots whose way the player set (`ClockEdge.setSlots`); absent none */
  setSlots?: number[];
  /** Stored directions alone cannot tell a widened double from an alternating quad. True for right-hand running. */
  side?: boolean;
  /** Platform walk at both ends, as in ClockEdge.platNext. */
  platNext?: readonly [number, number];
  plannedJoints?: readonly number[];
  /** its tracks' offsets as drawn (`ClockEdge.offsets`), absent where drawn as by default; by slot: the sim's rails (`pieceDrawn`) */
  offsets?: number[];
  /** T-4828: its tracks pushed apart at stations (`ClockEdge.spread`); absent none */
  spread?: number[];
  /** T-3949: the bundle it is in (quad's two pairs), absent none; its slot there */
  bundle?: number;
  slot?: number;
  levelMin: Level;
  levelMax: Level;
  /** lines whose rail path or way back uses it, or bus lines routed along it */
  lines: LineId[];
}

export interface TrackNode {
  id: NodeId;
  /** pack metres */
  x: number;
  y: number;
  lng: number;
  lat: number;
  level: Level;
  /** edge ends here, and how many of them are constructed */
  ports: number;
  builtPorts: number;
  flying: boolean;
  /** station platform, 0 = none */
  platform: number;
  /** T-1464: a bus stop that is no station: no track, never picked or snapped to */
  bus?: true;
  /** T-2194: a port: a station with no track, so no place to snap track to */
  port?: true;
  /** T-3378: a BRT station: a station beside a road on no track, so no place to snap track to */
  brtStation?: true;
  /** `TrackApi.node_kind` where it is a tram's (2 or 3, T-2926); absent for rail */
  kind?: number;
  /** T-4037, T-4671: a station inside a piece of track (no track end at it): the piece it stands in */
  anchor?: number;
  /** on an anchor, where along `anchor` it stands, m from end a (`ClockNode.anchorM`) */
  anchorM?: number;
  /** T-5429: a station at a track end whose platforms name their tracks: the piece its `slots` count on (`ClockNode.slotsOn`) */
  slotsOn?: number;
  /** T-5429: its platforms' (key, slot) pairs on `anchor` / `slotsOn` (`ClockNode.placeSlots`) */
  placeSlots?: number[];
  /** T-4857: on a piece of 3 tracks or more, the slots its platforms are on (`ClockNode.slots`) */
  slots?: number[];
  /** Drawn lateral offsets (m, left looking a to b) of every slot of `anchor` / `slotsOn` at the station (`ClockNode.slotOffs`) */
  slotOffs?: number[];
  /** The next track on another piece, left and right (`ClockNode.beside`) */
  beside?: [number | null, number | null];
  lineOffs?: Float32Array;
  /** Laid platform faces `(slot, faces)` pairs on `anchor` / `slotsOn` (`ClockNode.faces`) */
  faces?: number[];
}

export interface Save {
  /** US$ */
  cash: number;
  stations: StationInput[];
  lines: LineInput[];
  /** stations the player linked into one complex (T-197), each pair once */
  links: [StationId, StationId][];
  /** T-4048: stations the player separated, which the complex distance rule does not join; absent when none */
  apart?: [StationId, StationId][];
  /** T-3964: each stop node of a joined station after its first, with the first (the complexes take them as
   * passages); absent when none */
  joins?: [StationId, StationId][];
  /** the station buildings (T-2217, game/buildings.ts) */
  buildings?: BuildingInput[];
  /** T-4080: the bus stops the player named (kept stops with a name), absent when none */
  keeps?: KeepInput[];
}

/** A kept bus stop (T-4080, `TrackApi.keeps`): a spot with a name, connections (T-4083) or both, world metres. The bus
 * stops within `KEEP_M` of it are that stop. */
/** the sim's `u32::MAX` for no kept stop: an edit given it makes a new one where it asks */
export const NO_KEEP = 0xffffffff;

export interface KeepInput {
  id: number;
  x: number;
  y: number;
  /** "" for none */
  name: string;
  /** its connections that hold, made from either side (`TrackApi.keep_links`): kind (0 a station, 1 a kept stop), then
   * the station's node or the kept stop's id, flat */
  links: number[];
}

/** A station building as the track model lists it (T-2217, `TrackApi.buildings_info`). */
export interface BuildingInput {
  id: number;
  name: string;
  members: StationId[];
  /** corners, x, y pairs, world units, in the order drawn */
  corners: number[];
}

// ---------- results from the workers ----------

export type LineStatus =
  /** The route is known but its trains are still being worked out. */
  | "owed"
  /** carries trains */
  | "running"
  /** stops and path fine, some of it still blueprint */
  | "planned"
  /** T-7505: all built, but it runs through an inactive city, so its trains don't run */
  | "inactive"
  /** its path lost track, or a stop went */
  | "broken";

/** T-4013, T-4333: what riders may do at a stop in one direction, beside both: board only, or disembark only (sim `BOARD_ONLY`, `ALIGHT_ONLY`) */
export const BOARD_ONLY = 1, ALIGHT_ONLY = 2;
export type StopOnly = typeof BOARD_ONLY | typeof ALIGHT_ONLY;
/** T-4333: read run `r`'s stop-only kind (0 both, 1 boarding only, 2 disembarking only) from a packed byte. */
export const onlyFor = (packed: number | undefined, r: 0 | 1): 0 | StopOnly => (((packed ?? 0) >> (r ? 2 : 0)) & 3) as 0 | StopOnly;
/** T-4929, T-4984, T-5175: a waypoint of a rail line, as `TrackApi::line_vias` lists it; `n` is its place on the line (`PlaceRef`), `gap` its exact hop index in `run` (0 forward, 1 return; -1 if none) */
export interface LineVia { edge: number; slot: number; at: number; n: number; gap: number; run: number }

/** an Exact line's trains a day on run 0 and run 1 */
export type DailyTrains = readonly [number, number];

export interface LineStats {
  status: LineStatus;
  /** T-5414: sim `check_line` failure variant name (e.g. `"NoWayBack"`) when broken, absent otherwise */
  issue?: string;
  km: number;
  lapKm: number;
  turnEnds: number;
  stopDwellS: number;
  /** time from the start of the line to each stop, s, dwells included (the first is 0), at the
   * demand level now in force */
  fromStartS: number[];
  /** the same per demand level (high, medium, low) */
  fromStartByLevel: number[][];
  /** whole round trip including dwells and turnarounds, s, at the level now in force */
  roundTripS: number;
  /** per demand level: round trip s, trains needed, capacity delay over the round trip s */
  roundTripByLevel: [number, number, number];
  trainsNeeded: [number, number, number];
  /** headway in seconds per level when the trains follow it (T-625, 0: no service), else null */
  autoS: [number, number, number] | null;
  delayS: [number, number, number];
  /** cars per train it runs, and the length the player set (T-733: 0 for the most its shortest platform fits) */
  cars: number;
  carsSet: number;
  /** the type of train it runs (`TrackApi.line_type`), none for a bus or boat */
  type: import("./trainTypes").TrainType | undefined;
  /** a line on tram track (T-2926) */
  tram: boolean;
  /** its share of the upkeep of the track and stations it uses, US$ a game day (T-867), its shares' with it */
  upkeep: number;
  /** per stretch between stops, run 0: the top speed reached and the limit there, km/h, and what
   * sets the limit (0 the trains, 1 ordinary track, 2 curves) */
  stretches: { reached: number; limit: number; why: number }[];
  /** longest unbroken water run along the line's path at any level, m (T-2150) */
  waterM: number;
  /** where each stop is along run 0's and run 1's path, m */
  stopS: [number[], number[]];
  /** its edges first stop to last, `edge << 1 | direction` (T-2420) */
  path: number[];
  /** the return run's path where it is not `path` backward, last stop to first (T-3117), else absent */
  back?: number[];
  /** a rail line's runs track by track, as the map draws them */
  runRows?: import("../map/runRows").RunRows;
  /** normal dwell at an intermediate stop, and the layover at each end, s */
  dwellS: number;
  turnaroundS: number;
  /** seconds the line's local time runs ahead of the game clock (T-309, game/localTime.ts) */
  shift: number;
  /** the stations it passes without stopping, in path order; gap i lies between stop i and i + 1 (T-646) */
  passed: { gap: number; node: number }[];
  /** the stops (indices) where its trains reverse partway, standing the turnaround (T-797) */
  reversals: number[];
  /** the bare track ends (node ids) where its trains reverse between stops, standing the turnaround (T-797 B3) */
  endTurns: number[];
  /** T-3122: the stations it serves one way only (station id to the heading of its trains there, radians, world
   * frame, `TrackApi::line_stop_ways`): the half dots, the stop list and the hover chevrons all read this */
  oneWayAt: Record<string, number>;
  /** T-3348: the stations the return run stops at, first stop to last, where one is a platform beside
   * the listed stop (`TrackApi::line_back_stops`) */
  backStops?: string[];
  backRun?: string[];
  /** T-3711: the stops the player made one way with a shift-click; absent for none */
  oneStops?: string[];
  /** T-4929: the waypoints a rail line passes without stopping, in running order; absent for none. `edge` the piece,
   * `slot` its track (0 for single track), `at` the share along the piece from its first end */
  vias?: LineVia[];
  /** T-4013, T-4333: the stops where riders only board or only disembark, by stop id (`TrackApi::line_stop_only`),
   * packed per direction (sim `pack_only(run0, run1)`, read with `onlyFor`); absent for none */
  stopOnly?: Record<string, number>;
  /** T-5892: bitmask of runs whose trains stop at each stop where not both do (bit 0 run 0, bit 1 run 1,
   * `TrackApi::line_stop_runs`); absent means both */
  stopRuns?: Record<string, number>;
  /** T-4896: on exact stops (`ClockLine.exact`); absent when not */
  exact?: true;
  /** T-5416: its stops per run, Pinned or Auto (`ClockLine.visits`, read with `exactRows`); absent for none */
  visits?: number[];
  /** a loop (T-798): its last stop is its first; a circle carries on round there, a balloon turns
   * back. Run both ways, each way has its own trains, half the line's (`loopHalves`). */
  loop: "circle" | "balloon" | null;
  /** T-6855: per run, the run it carries on into (`TrackApi::line_runs_on`), or -1; absent when neither carries on */
  runsOn?: [number, number];
  /** T-2981: a loop that runs one way, round in the direction it was drawn, with all its trains */
  oneWay: boolean;
  /** Whether a two-way loop's two sets share same-direction track (`ClockLine.loopMeet`); absent when false */
  loopMeet?: true;
  /** T-2987: the player's speed limit for the line's trains, km/h; 0 for none */
  limit: number;
  /** Fraction of running cost saved where its trains don't reach their top speed. */
  saving?: number;
  /** T-3758: its rides pay the distance fare where the game has fare zones; absent: zone fares */
  fareDist?: true;
  /** T-3521: the line's weekends (`ClockLine.weekend`): its percent, 1 where its counts are set by
   * hand, then its whole trains on weekends, high, medium, low, then the headways stepped to in
   * seconds (0 none); absent: the weekdays' at 100% */
  weekend?: number[];
  /** T-3521: trains an hour on weekends, high, medium, low (`ClockLine.restTph`) */
  restTph?: number[];
  /** T-3542: the rows it sets its trains in (3, 4 or 5) and its own choice (0: the game's) */
  periods: number;
  periodsOwn: number;
  /** T-3542: the hours it splits its day at (five, `Cuts`), and whether they are its own */
  hours: number[];
  hoursOwn: boolean;
  /** on an Exact timetable: its trains a day by run, weekdays then weekends (`ClockLine.daily`); absent on Simple */
  daily?: [DailyTrains, DailyTrains];
  /** T-3542: its figures per row in the day's order (`RowFigs`), 3, 4 or 5 rows */
  rows: RowFigs;
  /** T-1464: a bus line's route and stops (its stops that are no station are in `nodes` only,
   * never in the save's stations); absent for a rail line */
  bus?: import("../workers/protocol").ClockBus;
}

/** T-3542: every line's figures per row in the day's order (sim `line_rows`, `line_row_headways`,
 * `line_row_weekend`). A row over several slots shows the longest round trip, the most trains and
 * delay, and the fewest trains an hour of them. */
export interface RowFigs {
  roundTrip: number[];
  /** trains the service runs (as `LineStats.trainsNeeded`) */
  trains: number[];
  delay: number[];
  /** trains an hour on weekdays, its shares' with it (as `restTph` on weekends) */
  tph: number[];
  restTph: number[];
  /** the parts of `roundTrip` trains wait at the line's last stop and at its first for faster trains, s */
  endWaits: [number, number][];
  /** headway in seconds when the trains follow it, else null (as `autoS`) */
  auto: number[] | null;
  /** weekends as `LineStats.weekend`: percent, 1 set by hand, counts per row, headways per row */
  weekend: number[];
  /** T-8484: the number each row had before full track lowered it (sim `line_rows_lost`): weekday rows, then weekend rows,
   * trains positive, headways negative (s), 0 none; last the percent the weekends followed. Absent on a line that lost none */
  was?: number[];
}

export interface ModeSplit {
  train: number;
  walk: number;
  drive: number;
  /** T-2215: trips no way serves (between two land parts, not by rail), "Not traveling"; absent as 0 */
  none?: number;
}

/** A loop run both ways (T-798, T-2981): its round trip is two laps, its trains half each way. */
export function loopHalves(st: Pick<LineStats, "loop" | "oneWay">): boolean {
  return !!st.loop && !st.oneWay;
}

/** The most vehicles a line runs at a level, by count or by headway (T-3152); the sim reads the
 * same file. */
export const MAX_TYPED_VEHICLES: number = maxVehicles;

/** The split of `trips` with `rail`, `walk` and `none` (T-2215) of them, % of trips; driving is
 * the rest. */
export function splitOf(trips: number, rail: number, walk: number, none: number): ModeSplit {
  const pct = (v: number) => (trips > 0 ? (100 * v) / trips : 0);
  const n = pct(none);
  return { train: pct(rail), walk: pct(walk), drive: Math.max(0, 100 - pct(rail) - pct(walk) - n), none: n };
}

/** Construction totals. Cash, trains, fares and running costs: game/money.ts (T-028). */
export interface MoneyStats {
  /** what is constructed cost, and what the blueprint would, US$ */
  builtValue: number;
  blueprintCost: number;
}

/** Construction model's grouped quote, US$ (game/quotes.ts asks for it). Track quantities are
 * metres; others are counts. */
export interface BlueprintItem {
  kind: number;
  level: Level;
  tracks: number;
  wet: boolean;
  /** a track row's terrain class (T-1839: ramps are not told apart), 0 for the rest */
  ground: number;
  quantity: number;
  cost: number;
}

export interface MovePlanEdge {
  id: EdgeId;
  root: number;
  off: boolean;
  tracks: number;
  /** raw TrackKind from the simulation */
  kind: number;
  /** pack metres, x, y, z triples */
  pts: Float64Array;
  /** km/h on each stretch between them */
  speeds: Float32Array;
}

export interface MovePlanNode {
  id: NodeId;
  root: number;
  off: boolean;
  /** pack metres */
  x: number;
  y: number;
  level: Level;
  heading: number;
  platformLen: number;
  slotOffs: number[];
}

export interface MovePlanAnchor extends MovePlanNode {
  piece: EdgeId;
  mid: number;
  /** its platform way as the plan lays it (`TrackApi.platform_way`'s layout), pack metres; empty when none */
  way: Float64Array;
}

export type HeldBox = (MovePlanNode | MovePlanAnchor) & { faces: number[]; beside?: [number | null, number | null] };
export interface HeldOverlay {
  rails: Map<EdgeId, PlaneRails>;
  boxes: HeldBox[];
}

export interface MovePlanView {
  groupCount: number;
  edges: Map<EdgeId, MovePlanEdge>;
  nodes: Map<NodeId, HeldBox>;
  anchors: Map<NodeId, HeldBox & MovePlanAnchor>;
  /** Affected boxes outside the move groups. */
  stations: Map<NodeId, HeldBox>;
  lines: Map<number, Float64Array>;
  /** The rail lines that run only after Construct. */
  waiting: ReadonlySet<number>;
  /** the rails of every piece the plan changes, its stations' pushes included, by piece (pack metres) */
  rails: Map<EdgeId, PlaneRails>;
}

export interface WorldView {
  /** the clock worker's state version */
  version: number;
  /** busy resources per demand period (SPEC 6.2; T-3542: five, `PERIODS`), local units */
  capacity: { x: number; y: number; rho: number; delayS: number; kind: number; tph: number; held: boolean; why: number }[][];
  /** T-4794: per demand period, every flat junction and crossing with trains through it, as `capacity` has them, at any
   * utilisation */
  flatLoads: WorldView["capacity"];
  /** T-819: per demand period, the edges whose track is at capacity, with the fuller direction's
   * utilisation and trains an hour */
  fullTrack: Map<EdgeId, { rho: number; tph: number }>[];
  /** T-4178: per line, the nodes where its trains reverse partway and that turn limits it (`TrackApi.turn_limits`),
   * with the most trains an hour it lets the line run */
  turnLimits: Map<LineId, Map<number, number>>;
  /** T-3542: the rows (3, 4 or 5) lines following the game's set their trains in */
  periods: number;
  /** T-3542: the hours lines following the game's split their day at (five, `Cuts`) */
  hours: number[];
  save: Save;
  lineStats: Record<LineId, LineStats>;
  edges: TrackEdge[];
  nodes: Map<NodeId, TrackNode>;
  money: MoneyStats;
  canUndo: boolean;
  canRedo: boolean;
  /** T-4864: pending geometry moves for built track and stations; absent when empty */
  movePlan?: MovePlanView;
  /** Built rails and boxes as Construct will lay them, by held station. */
  heldRails?: ReadonlyMap<NodeId, HeldOverlay>;
}

// ---------- selection ----------

/** The demand bubbles' end: trips from homes, to destinations, or both together (T-1903). */
export type BubbleEnd = "home" | "work" | "both";
/** A bubble selection taken one way, for the trip explorer, which counts trips from homes or to destinations. */
export type CommutersOneWay = Extract<Selection, { kind: "commuters" }> & { end: "home" | "work" };

/** What the inspector shows. `null` = nothing selected, and the inspector is empty. */
export type Selection =
  | { kind: "line"; line: LineId }
  /** a line group's view (T-1791): its group number */
  | { kind: "group"; group: number }
  /** T-2949, T-3890: a bus stop that is no train station's: its id and where it is drawn (stops are placed
   * again on every edit, so the panel finds it again by place) */
  | { kind: "busStop"; stop: string; at: [number, number] }
  | { kind: "station"; station: StationId }
  /** T-4341: a station building with no station inside, picked on its floor (one with stations picks their complex) */
  | { kind: "building"; id: number }
  | { kind: "track"; edge: EdgeId }
  | { kind: "junction"; node: NodeId }
  /** a train: its profile (line, run, demand level) and departure, absolute game seconds */
  | { kind: "train"; line: LineId; profile: number; dep: number }
  /** commuter bubbles picked on the map (T-097): the cells (city pack order) of `areas` bubbles,
   * at the homes or the jobs end, or both (T-1903) */
  | { kind: "commuters"; end: BubbleEnd; cells: number[]; areas: number }
  /** a city's longer-trips bubble picked zoomed far out (T-186): the registry's city id */
  | { kind: "city"; city: string }
  /** T-2395: the all cities view, the Cities tab's first row */
  | { kind: "world" }
  /** T-4631: a country's view, opened from the Cities tab's countries list; ISO 3166 alpha-2 */
  | { kind: "country"; country: string }
  /** T-2124: the achievements, opened from the Cities tab */
  | { kind: "achievements" }
  /** the trip explorer (T-195): where a trip starts and ends, world metres; `to` null until the
   * second click. An end picked by clicking a station (T-221) is at the station's position and
   * names it. */
  | { kind: "trip"; from: [number, number]; to: [number, number] | null; fromStation?: StationId; toStation?: StationId;
      /** T-866: the far end is another zone's: a market place, or one of its 6 km zones (`gid`, -1
       * the whole place); the trips are the regional market's */
      far?: { place: number; gid: number };
      /** T-885: the near end is a market place or 6 km zone too, rather than the focused zone's cells */
      near?: { place: number; gid: number } }
  | null;
