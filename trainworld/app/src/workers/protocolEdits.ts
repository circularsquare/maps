// Messages from the main thread to the clock worker: edits, previews, queries, and settings (T-025).

import type { BusSize } from "../game/buses";
import type { Currency } from "../game/currency";
import type { Channel } from "../game/trackBuild";
import type { TrainType } from "../game/trainTypes";
import type { EdgeId, Level, NodeId } from "../game/types";
import type { LineShape } from "../game/lineShape";
import type { FareArea } from "../game/fareCurve";
import type { Achieved, GuideSave, NewGameSpec, NewHeadways, Pending } from "./saveFile";
import type { CloudContext, TurnCheck } from "./cloud";
import type { PackedOutlines } from "../map/coarseOutlines";
import type { LineWidths } from "../map/trafficHold";
import type { DemandFeed } from "./protocolWorked";

/** A called-off trial can leave changes without a price. A refusal alone still explains the red track. */
export function hasRebuildQuote(answer: Float64Array | null): answer is Float64Array {
  if (!answer?.[0]) return false;
  const [, price, edges, stations, refused] = answer;
  return price > 0 || (!edges && !stations && refused > 0);
}

/** A point of intersection (PI), pack metres: a point the player clicked, where the track turns
 * with a circular curve that cuts the corner (SPEC 6.1, T-092). */
export interface CornerInput {
  x: number;
  y: number;
  /** player-set radius in m; auto when absent (SPEC 6.1) */
  radius?: number;
}

/** A drawn route's corner: the level it was clicked at too. */
export interface PiInput extends CornerInput {
  level: Level;
}

/** Where a drawn route starts or ends: a new node, an existing node, splitting an edge, or (T-4214 stage D) the node a
 * track run goes on from after route edit `seq`, for its next segment sent before that edit's answer (workers/clockRunEnds.ts). */
export type RouteEnd =
  | { kind: "free"; x: number; y: number; level: Level }
  | { kind: "node"; node: NodeId }
  | { kind: "edge"; edge: EdgeId; x: number; y: number }
  | { kind: "endOf"; seq: number };

/** Where a station goes: on a node, on an edge near a point (the edge left whole, T-4037), or on open ground with a
 * straight piece of new track from (x0, y0) to (x1, y1) under it (T-794). */
export type StationAt = (
  | { kind: "node"; node: NodeId }
  | { kind: "edge"; edge: EdgeId; x: number; y: number }
  | { kind: "free"; x0: number; y0: number; x1: number; y1: number; level: Level; /** the piece's tracks (2, or More's 3 or more, T-3968) */ tracks: number; track?: number }
) & {
  /** T-3332: a one-track station, its platform on the track nearer this point (sim x, y) */
  one?: { x: number; y: number };
  /** T-3963, T-6316: the station tool's template (`StationTemplate`: 0 Side platforms, 1 Island, 2 Single platform, 3 Outer) and the
   * pointer (sim x, y) that picks its tracks (`TrackApi::add_station_as`); `one` is not read with it. T-4774: `count`, the
   * tracks Side platforms, Outer and an island cover on 3 or more */
  pick?: { template: 0 | 1 | 2 | 3; count: number; x: number; y: number };
};

/** T-4989: where a station on no track goes, for its ghost's check (`TrackApi::preview_brt_station`, `preview_port`): a BRT
 * station beside a road, a port on a shore with its berth in the water. Pack metres. */
export type RoadStationAt = { kind: "brt"; x: number; y: number; heading: number } | { kind: "port"; x: number; y: number; bx: number; by: number };

/** The most tracks side by side one piece, station or tool covers (the sim's `MAX_TRACKS`). */
export const MAX_TRACKS = 16;

/** In an edit's `parts`, the whole piece (the track model's `WHOLE`); any other value names a part of it (T-4608). */
export const WHOLE_PIECE = 0xffffffff;

/** T-5172 (Slice 4): exact track identity picked under the pointer at a route end (`TrackApi::set_route_pick`):
 * the piece, its track slot from the left looking a to b, chainage in ground metres from the piece's end a, and
 * optional second slot `slot2` when a multi-track pick hovers the gap between two neighbouring rails. */
export interface RouteTrackPick { piece: EdgeId; slot: number; s: number; slot2?: number }

/** A route turning at the clicked points `pis`; a junction it makes is flat (T-080). `tracks`: 1 to 16 side by side
 * (T-3968; a busway is always 2). `through` (T-418): a route with no PIs from a heading to open ground is one tangent
 * arc. `design` (T-817): the design speed its curves are laid out for, km/h; 160 when absent. */
export interface RouteAsk {
  from: RouteEnd;
  to: RouteEnd;
  pis: PiInput[];
  tracks: number;
  through?: boolean;
  design?: number;
  /** TrackKind, regular when omitted. */
  track?: number;
  /** The street followed by street tram track, longitude and latitude pairs. */
  streetLine?: number[];
  ramp?: boolean;
  beside?: [number, number];
  /** T-5172 (Slice 4): exact track identity picked at the route's start and end (`TrackApi::set_route_pick`); null for automatic */
  pick?: [RouteTrackPick | null, RouteTrackPick | null];
  /** T-3169: the flyover target max speed, km/h (`TrackApi::set_flyover_speed`); 80 when absent */
  flyover?: number;
  /** T-4865: centre-to-centre spacing between parallel tracks, m (`TrackApi::set_track_spacing`); 4 when absent */
  spacing?: number;
  /** T-6080: per-slot directions for new track (`TrackApi::set_route_ways`): 0 automatic, 1 forward, 2 back, 3 two-way */
  ways?: number[] }

/** T-2194: a ferry line's port as the tool sends it: a port the network has, or a new one (its landing
 * on the shore and its berth in the water, world metres) added before the line; `again`: the port at that
 * index of the list once more, a loop's closing port (T-2899) */
export type FerryPortIn = { node: number } | { x: number; y: number; bx: number; by: number; name: string } | { again: number };

/** One place of a rail line, a stop or a waypoint, by its number in `TrackApi::line_visits` and `line_vias` (`Circuit::nth`).
 * `out`: the one taken off. */
export type PlaceOut = { op: "linePlace"; line: number; out: number };
/** A stop put in next to place `by`, after it unless `before` (`TrackApi::put_stop_by`). */
export type PlaceStop = { op: "linePlace"; line: number; by: number; before?: boolean; station: NodeId; side: number; place: number };
/** A waypoint on the track in `slot` of piece `edge`, `at` its share of the way along it: next to place `by`, or the one at
 * `out` moved there (`TrackApi::put_via`), or where the line passes it at least cost (`TrackApi::add_line_via`). One trains can't reach
 * leaves the line broken. */
export type PlaceVia = { op: "linePlace"; line: number; out?: number; by?: number; before?: boolean; edge: number; slot: number; at: number };

/** One edit. Blueprint edits are undoable; construct and removing constructed things are final
 * (SPEC 6.4). Line ids are the track model's numbers. */
export type EditOp =
  | ({ op: "route" } & RouteAsk)
  | { op: "removeEdge"; edge: EdgeId }
  /** reshape blueprint track (T-064): its PIs replaced (moved, or a radius set), same ends;
   * `design` (T-1898): as a route's, for the corners it moves or adds */
  | { op: "edgePis"; edge: EdgeId; pis: CornerInput[]; design?: number; track?: number }
  /** move a blueprint node (T-093) to pack metres x, y; the blueprint track there follows */
  | { op: "moveNode"; node: NodeId; x: number; y: number; design?: number; track?: number }
  /** The spot in pack metres projects onto the planned alignment when a move is pending. */
  | { op: "addPoint"; edge: EdgeId; x: number; y: number }
  /** move several blueprint nodes together by dx, dy pack metres (T-475) */
  | { op: "moveNodes"; nodes: NodeId[]; dx: number; dy: number; design?: number; track?: number }
  /** several blueprint stretches on one level, shape kept, one undoable edit (T-815); pieces that cannot
   * change are left out, counted in the answer's `skipped` */
  | { op: "edgesLevel"; edges: EdgeId[]; level: Level }
  /** Both edits encode TrackKind + 1 so a level-only rebuild can keep the type with zero. */
  /** `tracks`: of each of `edges` the tracks changed, a bit per slot (absent: all) */
  | { op: "edgesKind"; edges: EdgeId[]; kind: number; tracks?: number[] }
  | { op: "rebuild"; edges: EdgeId[]; stations: NodeId[]; level: Level | null; kind: number; tracks?: number[] }
  /** remove several pieces at once (T-829): undoable when all blueprint, else final. The Delete tool can name
   * a part between stations for each edge, with WHOLE_PIECE for any it takes in full. */
  | { op: "removePieces"; edges: EdgeId[]; stations: NodeId[]; parts?: number[]; take?: undefined }
  | { op: "removePieces"; edges: EdgeId[]; stations: NodeId[]; take: true }
  /** T-1447: the clip stored under `key` (saveFile.ts `Clip`) added as blueprint, one undoable edit; answered with `pasted` */
  | { op: "pasteClip"; key: string }
  | { op: "flying"; node: NodeId; flying: boolean }
  | { op: "stationUpgrade"; nodes: NodeId[]; bit: number; on: boolean }
  /** T-4214: `ticket`, a station sent at its click: `name` is "" and the name follows as "stationName" (workers/clockNames.ts) */
  | { op: "addStation"; at: StationAt; platform: number; name: string; ticket?: number }
  /** T-3378: a blueprint BRT station at x, y (world metres) on no track, its platform along a road on `heading` (radians) */
  | { op: "addBrtStation"; x: number; y: number; heading: number; name: string; ticket?: number }
  /** T-3999: a blueprint port on no ferry line, its landing at x, y and its berth at bx, by (world metres) */
  | { op: "addPort"; x: number; y: number; bx: number; by: number; name: string; ticket?: number }
  /** T-4024, T-7175: one more track on each segment of the picked pieces (or, with `station`, only along that station's platform box), on `side` of the first (1 left, -1 right looking a to b, 0 the side with more room); loose at the segments' ends; on constructed track paid at once */
  | { op: "addTrack"; edges: EdgeId[]; side: -1 | 0 | 1; station?: NodeId }
  /** single track run one way (`dirs` 1 a to b, 2 b to a) or both (0), the lines that ran against it taking another way in the same edit (T-3094), or showing broken when they have none */
  | { op: "oneWays"; edges: EdgeId[]; dirs: (0 | 1 | 2 | 3)[] }
  /** T-3956, T-3957, T-5123: the track in slot `slots[k]` (from the left looking a to b) of each piece removed in
   * one edit; with `parts`, only those parts between stations. Lines are moved, or shown broken, as "oneWays" is */
  /** T-5430: `at`, the station clicked at, whose stretch the tracks go through (`TrackApi::delete_station_track`) */
  | { op: "deleteTracks"; edges: EdgeId[]; slots: number[]; parts?: number[]; at?: NodeId; take?: undefined }
  | { op: "deleteTracks"; edges: EdgeId[]; slots: number[]; take: true; stations?: NodeId[] }
  | { op: "deleteTracks"; edges: EdgeId[]; side: -1 | 1; take: true; stations: NodeId[] }
  /** T-4038: track `slots[k]` of piece `edges[k]` run `ways[k]` (1 a to b, 2 b to a, 3 both, 0 its default), spread
   * to the junctions as "oneWays" is; lines are moved, or shown broken, as it is */
  | { op: "trackWays"; edges: EdgeId[]; slots: number[]; ways: (0 | 1 | 2 | 3)[] }
  /** T-3405: a speed limit on pieces of track, km/h, 0 for none; free */
  | { op: "pieceLimit"; edges: EdgeId[]; kmh: number }
  /** a station's platform; a `name` other than the one it shows renames it as `renameStation` does */
  | { op: "stationProps"; node: NodeId; platform: number; name: string }
  /** T-3759: rename a station: an unbound one alone, a bound one renames its complex */
  | { op: "renameStation"; node: NodeId; name: string }
  /** the line panel's Rename stations: each of `nodes` renamed to `names[i]` as `renameStation` does, one undo */
  | { op: "renameStations"; nodes: NodeId[]; names: string[] }
  /** T-4080: name a bus stop (empty: clear it). `stops` are its place's plain stops, its own first; the name goes to the first
   * one with a kept stop, else to a new one at (x, y), the first stop's place. */
  | { op: "renameBusStop"; stops: number[]; x: number; y: number; name: string }
  // T-4083: connect a bus stop (its place's `stops`, at x, y) to a station (kind 0, `target` its node) or to another kept
  // stop (kind 1: `target` its id, or NO_KEEP for the bus stop at tx, ty); and take a connection off
  | { op: "connectBusStop"; stops: number[]; x: number; y: number; kind: 0 | 1; target: number; tx: number; ty: number }
  | { op: "disconnectBusStop"; keep: number; kind: 0 | 1; target: number }
  /** T-3759: rename the complex station `node` is in (its unbound stations keep their names) */
  | { op: "renameComplex"; node: NodeId; name: string }
  /** T-3759: bind a station to its complex's name, or unbind it */
  | { op: "bindStation"; node: NodeId; bound: boolean }
  /** T-3759: bind every station to its complex's name, one undo */
  | { op: "bindAll" }
  /** T-3794: unbind these stations, each keeping the name it shows now (`names[i]` for `nodes[i]`), one undo */
  | { op: "unbindAll"; nodes: NodeId[]; names: string[] }
  /** T-3332: a station's platforms on one track (`one`) or both; a constructed one pays the difference to both, nothing back to one */
  | { op: "stationTracks"; node: NodeId; one: boolean }
  | { op: "stationWay"; node: NodeId; heading: number }
  /** T-3977, T-5183, T-5229: what a platform's two edges are for (the station panel's picture: `right` its first number, `up` and `down` each 0 no
   * edge, 1 boarding and disembarking, 2 boarding only, 3 disembarking only); `key` moves the platform to another track on the same piece, or adds a new platform on `key` when `platform < 0` */
  | { op: "platformEdges"; node: NodeId; platform: number; right: number; up: number; down: number; key?: number }
  /** T-5226: free upgrade of a legacy unfaced anchor station (and its side-by-side legacy partners) to faced platforms */
  | { op: "upgradeLegacyStation"; node: NodeId }
  /** T-5226: free upgrade of all legacy unfaced anchor stations that have room to spread */
  | { op: "upgradeAllLegacyStations" }
  | { op: "removeStation"; node: NodeId }
  /** `buses` (T-1464): bus lines whose routes to construct */
  | { op: "construct"; edges: EdgeId[]; stations: NodeId[]; buses?: number[] }
  /** T-1464: a planned bus line over a route (world metres, x, y and the point's kind per point, flat),
   * its stops placed by the sim; answered with its `line` */
  | { op: "addBusLine"; route: number[]; name: string; colour: string }
  /** T-1464: a bus line's route drawn again (final and charged when it is constructed) */
  | { op: "busRoute"; line: number; route: number[] }
  /** T-2885: how far apart a bus line's stops are, m; 0 leaves them to place themselves */
  | { op: "busSpacing"; line: number; spacing: number }
  /** T-2891: the player places a bus line's stops, from none between its ends; `busSpacing` leaves it */
  | { op: "busHand"; line: number }
  /** T-3907: a bus line on BRT or off it; switching on a constructed line is paid at once */
  | { op: "busBrt"; line: number; on: boolean }
  /** T-5565: a bus line's bus size */
  | { op: "busSize"; line: number; size: BusSize }
  /** T-2891: a stop on a by-hand bus line put where the route is nearest (x, y), or (`on` false) the stop there taken out;
   * `station`: at that station's node, where it stays; `exact`: never a station's; `shift`: with Shift held, put on for one
   * direction (that of the route under the pointer, plane heading `toward`), or the stop there turned to its next */
  | { op: "busHandStop"; line: number; x: number; y: number; on: boolean; exact?: boolean; station?: number; shift?: true; toward?: number }
  /** T-2194: a planned ferry line over its ports in route order (a port's node, or a new one added
   * first) and its route (world metres, x, y, kind, m/s per point, flat: notes/T-2177.md "F2 -> F3");
   * answered with its `line` */
  | { op: "addFerryLine"; ports: FerryPortIn[]; route: number[]; name: string; colour: string }
  /** T-2194: a ferry line's ports and route drawn again (free; new ports on a constructed line are paid now) */
  | { op: "ferryRoute"; line: number; ports: FerryPortIn[]; route: number[] }
  /** T-3892: a ferry line's boat size (0 Small, 1 Medium, 2 Large), with that size's dwell and turnaround */
  | { op: "ferryBoat"; line: number; boat: 0 | 1 | 2 }
  | { op: "constructAll" }
  /** T-4864: construct, discard or toggle one connected MovePlan group by its root id */
  | { op: "constructMoveGroup"; root: number }
  | { op: "discardMoveGroup"; root: number }
  | { op: "movePlanOff"; root: number; off: boolean }
  /** switch blueprint track and stations off or on (T-333): Construct and the quote skip what is off; one undoable edit */
  | { op: "blueprintOff"; edges: EdgeId[]; stations: NodeId[]; off: boolean }
  | { op: "constructLine"; line: number }
  /** `autoFast` (T-1899, on addLine and the stop edits): a new line's trains become high-speed
   * when more than half its route's km is high-speed track, ordinary otherwise */
  | { op: "addLine"; stops: NodeId[]; name: string; colour: string; autoFast?: boolean }
  | { op: "copyLine"; line: number; name?: string }
  | { op: "setStops"; line: number; stops: NodeId[]; autoFast?: boolean }
  /** T-3711, a shift-click in the line tool: the station made a stop served one way only (added where toggleStop
   * puts it if it is no stop yet), or such a stop served both ways again; refused as toggleStop */
  | { op: "oneWayStop"; line: number; station: NodeId; autoFast?: boolean }
  /** T-4749, a platform button in the line tool: that platform of the station (`side` as `linePlatforms` lists it) on
   * or off for the line, its other platform as it was (`TrackApi::platform_stop`); `place` the platform's key from
   * `linePlatforms`, which moves the line's pick on a side with several platforms (T-4773); refused as toggleStop */
  | { op: "platformStop"; line: number; station: NodeId; side: number; place: number; autoFast?: boolean }
  /** T-4114, the line tool's plain click: the station taken out of the line's plan, every visit of it (a loop that loses
   * its first stop closes again on its new first stop, T-3050), when it is a stop then, else put in where the line tool's
   * search fits it best (`TrackApi::add_stop`, T-648), refused with "InsertStop" when no track joins it in. The worker reads the stops it holds, so a click is sent without waiting for the one before it. */
  | { op: "toggleStop"; line: number; station: NodeId; autoFast?: boolean }
  | { op: "toggleStops"; line: number; stations: NodeId[]; autoFast?: boolean }
  /** T-4013, T-4333, T-8160: riders at the line's stop `station` in direction `run` made `kind` (0 both, 1 boarding only, 2 disembarking only) */
  | { op: "stopOnly"; line: number; station: NodeId; run: 0 | 1; kind: number }
  /** T-3962, the track chip: the line's stop `station`, for its run heading `heading` (radians, world frame), stops at
   * station `at` (its own platform or one beside serving that way) */
  | { op: "stopPick"; line: number; station: NodeId; heading: number; at: NodeId }
  /** T-1791, the group view's stop edits, all keeping the line's path: every visit of `station` out (an end's removal cuts the path back), the line ended at stop `index` (the stops past it toward the nearer end go), a station the line passes made a stop; refused with "LinePath" */
  | { op: "dropStop"; line: number; station: NodeId }
  | { op: "endLineAt"; line: number; index: number }
  | { op: "stopPassed"; line: number; station: NodeId }
  /** T-4896: the line on exact stops or back on simple stops (`TrackApi::set_line_exact`): one edit, no route moves */
  | { op: "lineExact"; line: number; on: boolean }
  | PlaceOut | PlaceStop | PlaceVia
  /** T-5049: finalize auto-placed blueprint crossovers on exiting Edit stops (promotes built-host crossovers and cleans up stale blueprints) */
  | { op: "finalizeLineCrossovers"; line: number }
  /** T-5054: accept the pending manual crossover offer and apply its line edit in one undoable edit (`TrackApi::accept_crossover_offer`) */
  | { op: "acceptCrossoverOffer" }
  /** T-6127 / T-5834: drop whichever proposed blueprint auto crossover of `line` passes through plane spot `at` so the game never lays one through that spot for `line` again (`TrackApi::drop_auto_crossover`) */
  | { op: "dropCrossover"; line: number; at: [number, number] }
  /** T-3021: the line's end turned round the loop past `station`, the stop before the branch, run one way (`TrackApi::turn_end`); `openLoop` makes a loop line open again: a circle less its closing stop, a turned line less its way back (`open_loop`). An offered turn is refused only for one-way track the wrong way. */
  | { op: "turnEnd"; line: number; station: NodeId }
  | { op: "openLoop"; line: number }
  | { op: "setTrainCount"; line: number; trains: [number, number, number] }
  /** T-625: the line's trains follow a headway in seconds per level (0: no service), or null: counts by hand */
  | { op: "setHeadway"; line: number; seconds: [number, number, number] | null }
  /** T-3521: a line's weekends at a percent of its weekdays (`TrackApi.set_line_weekend_share`), its
   * counts set by hand dropped. Undoable, and charged for the trains it makes the line need */
  | { op: "weekendShare"; line: number; share: number }
  /** T-3521: every line's weekends at a percent of its weekdays, as one edit
   * (`TrackApi.set_weekend_share_all`) */
  | { op: "weekendShareAll"; share: number }
  /** T-3542: the rows (3, 4 or 5) the lines set their trains in: the game's (no `line`) or one line's
   * own (0: the game's), rows joined taking the most of theirs (`TrackApi.set_game_periods`,
   * `set_line_periods`); and one line's whole trains or headways per row, in the day's order
   * (`set_line_row_trains`, `set_line_row_headways`) */
  | { op: "setPeriods"; line?: number; rows: number }
  | { op: "setRowTrains"; line: number; trains: number[] }
  | { op: "setRowHeadways"; line: number; seconds: number[] }
  /** T-3542: the hours the lines split their day at, five (where the morning, midday, afternoon, evening
   * and night start; game/periods.ts `Cuts`): the game's (no `line`) or one line's own (empty: the game's;
   * `TrackApi.set_game_hours`, `set_line_hours`) */
  | { op: "setHours"; line?: number; cuts: number[] }
  /** T-3542: a line of four or five rows' weekend trains per row by hand, and the headways stepped
   * to (empty: kept where the count did not change; `TrackApi.set_line_row_weekend`) */
  | { op: "rowWeekend"; line: number; counts: number[]; headways: number[] }
  /** T-3742: row `row` of a rail line (its rows in the day's order) nudged `by` seconds later, earlier when
   * negative, within half its headway (`TrackApi.nudge_row`). Undoable; buys nothing */
  | { op: "nudgeRow"; line: number; row: number; by: number; weekend?: boolean }
  /** T-4597: line `line`'s train of run `run` leaving at `dep` in its pattern (`lineTrips`' `at`) moved `by` seconds later,
   * earlier when negative, as far as it and the trains timed with it may go (`TrackApi.move_train`). Exact edits the daily list and can buy vehicles.
   * Simple is refused at a limit with `TrainMove:<why>:<limit>:<node>:<at>` (`TrackApi.move_refusal`) */
  | { op: "moveTrain"; line: number; share?: number; run: number; dep: number; by: number }
  /** T-4612: every train the player moved on line `line` back to its pattern, as one edit (`TrackApi.reset_moves`). Undoable */
  | { op: "resetMoves"; line: number }
  /** T-4558: line `line`'s auto-space on or off (`TrackApi.set_line_autospace`). Undoable */
  | { op: "autoSpace"; line: number; on: boolean }
  /** T-5116: switch line `line` into or out of Exact daily train count mode (`TrackApi.set_line_daily_mode`). Undoable */
  | { op: "setStopTime"; line: number; run: number; stop: number; seconds: number }
  | { op: "setDailyMode"; line: number; on: boolean }
  /** T-5116: set line `line` to `count` daily trains on `run` (`TrackApi.set_line_daily_count`). Undoable */
  | { op: "setDailyCount"; line: number; run: number; count: number; weekend?: boolean }
  /** T-7587: `by` more daily trains on `run` on line `line`, fewer when negative (`TrackApi.step_line_daily_count`). Undoable */
  | { op: "stepDailyCount"; line: number; run: number; by: number; weekend?: boolean }
  /** T-5116: add one daily departure on `run` at local second `sec` (`TrackApi.add_daily_train`). Undoable */
  | { op: "addDailyTrain"; line: number; run: number; sec: number; weekend?: boolean }
  /** T-5116: remove one daily departure on `run` at local second `sec` (`TrackApi.remove_daily_train`). Undoable */
  | { op: "removeDailyTrain"; line: number; run: number; sec: number; weekend?: boolean }
  /** T-5116: move one daily departure on `run` from `fromSec` to `toSec` (`TrackApi.move_daily_train`). Undoable */
  | { op: "moveDailyTrain"; line: number; run: number; fromSec: number; toSec: number; weekend?: boolean }
  /** T-5116: set whether exact daily line `line`'s weekends match weekdays (`TrackApi.set_daily_weekend_same`). Undoable */
  | { op: "setDailyWeekendSame"; line: number; same: boolean }
  /** a field left out keeps the line's own as the worker has it now, so an edit never carries a stale
   * name, colour or symbol over one still on its way (T-1812); `letter` is the symbol set by hand, "" for none */
  | { op: "lineLook"; line: number; name?: string; colour?: string; letter?: string }
  | { op: "removeLine"; line: number }
  /** a line's train length in cars, 0 for the most its shortest platform fits (T-733) */
  | { op: "lineCars"; line: number; cars: number }
  | { op: "lineType"; line: number; type: TrainType }
  | { op: "lineTypes"; lines: number[]; type: TrainType }
  | { op: "lineOneWay"; line: number; oneWay: boolean }
  /** T-2987: a rail line's speed limit in km/h, 0 for none */
  | { op: "lineLimit"; line: number; kmh: number }
  /** T-3758: a line (any kind) pays the distance fare where the game has fare zones, or zone fares */
  | { op: "lineFareDist"; line: number; dist: boolean }
  /** T-1791, T-3423: put lines and groups straight in a group (0 for none); "new" makes one inside `parent` (0: at the top), and
   * `groupName` names one ("" for its oldest line's name); one undoable edit, no service change */
  | { op: "groupMembers"; lines: number[]; groups: number[]; group: number | "new"; parent: number }
  | { op: "groupName"; group: number; name: string }
  /** T-1813: a group's bullet text ("" for its name's) and colour (null for its lines') */
  | { op: "groupLook"; group: number; symbol: string; colour: string | null }
  /** the fare curve (T-883, game/fareCurve.ts): its nodes, or a base and rate as two nodes; not undoable, a setting */
  | { op: "fares"; perStop?: number; base?: number; perKm?: number; nodes?: [number, number][] }
  /** T-1277: a country's fare scale (ISO alpha-2), null for its income's again; not undoable, a setting */
  | { op: "fareScale"; country: string; scale: number | null }
  /** T-3766: a city's fare scale (zone id), kept as a country's; null for its default again */
  | { op: "fareCityScale"; city: string; scale: number | null }
  /** T-3766: fares by city (each city its own multiple) or by country */
  | { op: "fareByCity"; on: boolean }
  /** T-2679: the reference country, whose fares the Money tab's multiples are of; changes no fare */
  | { op: "fareRef"; country: string }
  /** T-1626: the fare multiplier on high-speed lines */
  | { op: "fareRail"; railFare: import("../game/fareCurve").RailFare; mul: number }
  /** T-2194: the fare multiplier on ferry lines; T-3892: of one boat size (game/fareCurve.ts `Boat`), Medium if none */
  | { op: "fareFerry"; mul: number; boat?: 0 | 1 | 2 }
  /** T-3028: the fare multiplier on bus lines; T-3915: on BRT lines with `brt` */
  | { op: "fareBus"; mul: number; brt?: true }
  /** T-3567: line `line`'s own fare multiplier, 0 to 3 (1: none); refused for a line that is gone */
  | { op: "fareLine"; line: number; mul: number }
  | { op: "fareTransfer"; usd: number }
  /** T-4617: a sandbox's border multiplier for a country pair ("DE|FR"), the long-trip factor 0 to 1, null for the pair's
   * own again; a setting, not undoable in the sim (game/fareUndo.ts keeps its steps) */
  | { op: "border"; pair: string; value: number | null }
  /** T-3740: the fare areas as a whole (game/fareZones.ts), and at least this next id; a setting, not undoable */
  | { op: "fareZones"; zones: FareArea[]; zoneNext?: number }
  /** T-3740: stations' fare zone codes (one each, or one for all; 0 none), one undoable edit */
  | { op: "stationFares"; nodes: NodeId[]; codes: number[] }
  /** T-1661: take a loan of `amount` US$M (one of `LOAN_AMOUNTS`, none out), or pay off what is left of it; refused otherwise */
  | { op: "borrow"; amount: number }
  | { op: "repay" }
  /** link two stations into one complex, or undo a link (T-197): node ids; not undoable, a setting */
  | { op: "link"; a: NodeId; b: NodeId; on: boolean }
  /** T-4048: remove a connection, one undoable edit, free: the passage between `a` and `b` if any, and the
   * distance pairs across the cut in the drawn joins (node ids, flat) */
  | { op: "separate"; a: NodeId; b: NodeId; drawn: NodeId[] }
  /** T-3964: Join to station (`node`'s station takes `to`'s, `TrackApi.join_station`) and Make a separate station
   * (stop node `node` gets a station of its own); one undoable edit each, free */
  | { op: "joinStation"; node: NodeId; to: NodeId }
  | { op: "separateStation"; node: NodeId }
  /** T-2218: station buildings (game/buildings.ts), paid at once and not undoable, as passages are;
   * corners are pack x, y pairs, flat; a name "" takes the first built member's */
  | { op: "addBuilding"; corners: number[]; name: string }
  | { op: "reshapeBuilding"; id: number; corners: number[] }
  | { op: "renameBuilding"; id: number; name: string }
  | { op: "removeBuilding"; id: number }
  /** `after` (T-4145): the newest edit unanswered when the player asked; refused quietly when that edit was refused
   * and nothing was accepted since, so the step under it is not taken back instead (clockClient fills it) */
  | { op: "undo"; after?: number }
  | { op: "redo"; after?: number };

/** The line tool's edits a hover asks for as a dry run ("editPath"). */
export type HoverEdit = Extract<EditOp, { op: "toggleStop" }> | PlaceOut | PlaceVia;

/** Whether two edits are the same but for `autoFast`, which moves no stop. */
export function sameOp(a: EditOp, b: EditOp): boolean {
  const [x, y] = [a, b].map((op) => ({ ...op, autoFast: undefined }) as Record<string, unknown>);
  return [...Object.keys(x), ...Object.keys(y)].every((k) => x[k] === y[k]);
}

/** How wide Traffic draws each line, for its places: in line widths, by line number, with the
 * stops they are between. The network posted with those places says `figures` (`NetworkBuffers.placeFigures`). */
export interface TrafficWidths {
  kind: "trafficWidths";
  /** `gameStamp`: another game's are dropped, and a load or a repair clears these */
  game: number;
  /** counts up with each message */
  figures: number;
  widths: ReadonlyMap<number, LineWidths>;
  /** of a line without figures */
  plain: number;
  /** of a stretch no trains run on yet */
  faded: number;
}

/** T-8359: the player's settings that building in the simulation reads, in every game. */
export interface BuildSettings {
  /** new stations start bound to their complex's name (T-3759) */
  bindNew: boolean;
  /** how far up or down levels go, the game's own tools too: 3, 5 or 30 (T-3691, T-4711) */
  levelReach: number;
  /** editing stops lays the crossovers a line needs, and leaving Edit stops builds them (T-5054) */
  autoCrossovers: boolean;
  /** four tracks run two and two by direction */
  quadByDirection: boolean;
}

export type ToClock =
  | { kind: "freezeTrace"; port: MessagePort }
  /** `pack`: the city pack's URL without extension (".../packs/nyc"), absolute. `fresh`: start a
   * new game even if there is an autosave (`?new=1`). `testPage`: the page is a check page
   * (`?new=1`, T-320): it never writes a slot until the player
   * saves a copy; `fresh` also does not read one. `newSlot`: the start menu's New game beside
   * saved games (T-677): an empty game in a new slot of that name, written once something changes.
   * `backupMs`: wall ms of the first backup step, 10 minutes, the others scaled with it (T-744, T-1826; `?backupMs=` for checks). `game`: how a
   * new game (`fresh` or `newSlot`) starts (T-728). `patch`: `?patch=` (T-1029: "check" changes
   * compared with whole builds). */
  | { kind: "init"; pack: string; terrain: string; data: string;
      /** the worker's end of the page's data files (game/dataFiles.ts): a file both threads read is downloaded once */
      files: MessagePort;
      /** (with the start, as opening a save reads it) */
      build: BuildSettings;
      browserCurrency: Currency;
      fresh?: boolean; testPage?: boolean; slot?: string; newSlot?: string; backupMs?: number; game?: NewGameSpec;
      /** T-1196, T-6180: the id of the pending load (`?p=`) the page opens */
      pending?: string; patch?: string;
      /** T-1822: a new normal game starts with the Getting started card (this browser has not finished it) */
      guide?: boolean;
      /** T-4072 (`?debug=1&maskWaitMs=N`): the load's wait for its water masks, ms, so a check sees them land late */
      maskWaitMs?: number;
      /** T-2802: the least the WASM memory grows by, bytes (`heapStep` in deviceMemory.ts) */
      heapStep?: number;
      channel: Channel;
      published?: boolean;
      /** T-5477: the track model's runtime invariants checked (`INVARIANTS_ON` in game/runtimeInvariants.ts) */
      invariants?: boolean }
  /** T-3869: the page has replaced its demand workers for a save that found no memory (answering "room"), outside
   * the queue */
  | { kind: "roomMade" }
  /** T-2802: every zone's coarse outline, the page's parse of `packs/outlines.json` (null: unavailable), after init */
  | { kind: "outlines"; packed: PackedOutlines | null }
  /** T-1822: the Getting started card's progress, to keep in the save */
  | { kind: "guide"; guide: GuideSave }
  | { kind: "drawings"; lines: number[][] }
  /** T-2395: the game's home, a zone id or `WORLD_HOME`; null for none */
  | { kind: "home"; home: string | null }
  /** T-5258: the legacy station redraw modal has been offered for this save */
  | { kind: "legacyAsked" }
  /** T-7985: the v0.6 train-type notice/offer has been handled for this save; `silent` marks it dirty without saving at once */
  | { kind: "typesAsked"; silent?: true }
  /** T-1029: the client could not take a state as changes to the last: post the next whole */
  | { kind: "wholeState" }
  /** T-2159: the network diagram is shown (its graph follows every network state) or hidden */
  | { kind: "diagram"; on: boolean; whole?: boolean; /** echoed on the graphs from then on (T-8524) */ ask?: number }
  /** T-3409: the schematic's chosen cities (zone ids, none for the whole network, kept in the save) and the station nodes
   * and bus and ferry stops in them; `whole` on "diagram": while cities are chosen, the whole network's graphs too (a share) */
  | { kind: "currency"; code: Currency }
  | { kind: "diagramCut"; cities: string[]; stations: number[]; stops: number[] }
  /** T-1196: the page reloads into another game: save the one in hand, keep `pending` (the game the
   * reloaded page opens, when not a slot) and let go of the slot; answered with "left". T-7505: `inactive`: the save
   * written has these inactive cities (a viewed network is given a slot, as Save does); if it can't be written the
   * game goes on with the ones it has */
  | { kind: "leave"; pending?: Pending; finalizeLine?: number; inactive?: string[] }
  /** T-4408: the page stopped waiting for a leave and plays on: the slot is held again */
  | { kind: "stay" }
  /** T-3479: fetch the terrain and water that failed again now (the status tag clicked) */
  | { kind: "retryGround" }
  /** the view's bounds in degrees after a move (T-302): water masks near it are fetched ahead, but
   * not those of `skip`, the zones of realms not shown (T-975) */
  | { kind: "view"; w: number; s: number; e: number; n: number; skip?: string[] }
  /** the theme the player is in (T-543): a save's thumbnail is drawn in it */
  | { kind: "shade"; shade: "light" | "dark" }
  /** T-1929: the basemap's zoom 14 tile URL template, where the worker fetches the roads track crosses */
  | { kind: "roadTiles"; template: string }
  /** `early` (T-1407, the track tool's blueprint segments): a route edit that changes no line for
   * demand is answered before its state is built, so the next ghost is not kept waiting */
  /** `rows` (T-2766, the line tool's stop clicks): the world's rows are posted and the edit answered at once, its
   * network, trips and boarding once no stop click has come for a moment; a stop click before then joins them */
  /** `game` (T-3734): the game the edit was made in, `loaded`'s `game` when it was made; one of another game is refused
   * unapplied. Only edits queued behind others carry it (stop edits); an edit without one is the game in hand's. `sent`
   * (T-4281): when the page posted it (wall ms, `performance.timeOrigin` + now), so its answer says what it waited behind.
   * `sign`: where the worker sees whether its train work is called off (`signForEdit` in workers/stopSign.ts) */
  | { kind: "edit"; seq: number; op: EditOp; early?: boolean; rows?: boolean; click?: boolean; game?: number; sent?: number; sign?: string;
      picture?: { node: number; id: number; stations: number[] } }
  /** what a route would cost and whether it can be built; answered with "preview" */
  | ({ kind: "preview"; seq: number } & RouteAsk)
  /** what giving blueprint track new PIs would do (T-064); answered with "preview" */
  | { kind: "previewEdge"; seq: number; edge: EdgeId; pis: CornerInput[]; design?: number; track?: number }
  /** what moving a blueprint node would do (T-093); answered with "preview", one part per edge */
  | { kind: "previewNode"; seq: number; node: NodeId; x: number; y: number; design?: number; track?: number }
  /** the same for several nodes moved together (T-475) */
  | { kind: "previewNodes"; seq: number; nodes: NodeId[]; dx: number; dy: number; design?: number; track?: number }
  /** previews up to `seq` are no longer wanted (a newer one waits, or the run ended): one not yet
   * started, or waiting for water masks, is answered `stale` at once (T-1039); handled outside
   * the queue */
  | { kind: "previewStale"; seq: number }
  /** T-4214: the name for the stations sent with `ticket` (workers/clockNames.ts), made in game `game` (`gameStamp`) */
  | { kind: "stationName"; ticket: number; name: string; game: number }
  | { kind: "busStopNames"; names: [number, string][]; game: number }
  /** whether `addStation` with these arguments would succeed, nothing changed (T-311, the
   * placement ghost's colour); answered with "stationCheck" */
  | { kind: "previewStation"; seq: number; at: StationAt | RoadStationAt; platform: number }
  /** the render epoch the main thread is in (start of the game hour, s): send its trips and the
   * next hour's */
  | { kind: "epoch"; epoch: number }
  /** the draw anchor moved (T-307, map/geo.ts): rebuild every drawn position relative to it and send
   * a full state */
  | { kind: "anchor"; lng: number; lat: number; version: number; round: boolean }
  /** the game clock (main thread, game/clock.ts) whenever it is set, paused, resumed or changes
   * speed, and when the worker asks ("clockAsk"): game seconds `t` at wall time `at` (performance.timeOrigin + performance.now(), the
   * clock game/clock.ts runs on, never Date.now(): T-488), moving `rate` game s per wall s (0
   * when stopped). The worker settles money up to `t` and no further (T-028, T-5630). `game`: the
   * last "loaded" message's `game` the main thread had seen; the worker drops a clock from before
   * its latest load (T-715). */
  | { kind: "clock"; t: number; rate: number; at: number; game: number }
  | DemandFeed
  | { kind: "shop"; action: "buy" | "return"; item: string }
  /** T-2124: achievement steps met (game/achievements.ts keys), each kept from the first time at the
   * game second it lands; the first of an older save marks its achievements worked out */
  | { kind: "achieve"; got: Record<string, Omit<Achieved, "at">> }
  /** T-706: notes chosen for lines that had none; kept from the first time */
  | { kind: "lineNotes"; notes: Record<string, [number, string]> }
  /** T-531: how edit `seq`'s charge divides between regions */
  | { kind: "chargeShares"; seq: number; build: [string, number][]; trains: [string, number][] }
  /** demand's riders for the boarding account (T-164): `TrackApi.set_riders`'s packing, built by
   * game/boarding.ts `packRiders` from the demand result, for one kind of day (T-260). `game`: the `gameStamp` whose line
   * numbers it is in; another game's is dropped */
  | { kind: "riders"; game: number; packed: Float32Array; day: number; /** T-1255: `TrackApi.set_arrivals`'s packing, `packArrivals` */ arrive?: Float32Array }
  /** `platformTransfers` for the solve shown (T-554), packed for `TrackApi.set_transfers`
   * with line, run, stop and station node at each end, then daily riders; `game` as for `riders` */
  | { kind: "transfers"; game: number; packed: Float32Array }
  | TrafficWidths
  /** write the autosave now if anything changed (the page is being hidden or, `closing`, closed) */
  | { kind: "flush"; finalizeLine?: number; closing?: boolean }
  /** T-988: the account the slots sync with (null: signed out, or no server); `settle` asks the
   * worker to settle every slot again (after the sign-in question's Add) */
  | { kind: "account"; ctx: CloudContext | null; settle?: boolean }
  /** the answer to the check sent for `TurnAsk` `n` of shared map `map` (null: none came), and the line being edited */
  | { kind: "turnAnswer"; map: string; n: number; got: TurnCheck | null; line?: number }
  /** the player asks for the turn on the shared map in hand, stops asking, or gives it back */
  | { kind: "turnAct"; act: "ask" | "stop" | "give"; line?: number }
  /** the account's `game` is shared map `map` */
  | { kind: "turnShared"; game: string; map: string }
  /** T-1007, dev server only: make the track model panic, now (`now` holds its borrow, `read`
   * does not), on the next track preview or on the next edit once it is applied; `memory` runs it out of memory */
  | { kind: "debugPanic"; when: "now" | "read" | "afterEdit" | "preview" | "memory" }
  /** T-2766, dev server only: set the cash, US$M, and with `fleet` own only the cars in use (a check's
   * refusal for want of money) */
  | { kind: "debugCash"; cash: number; fleet?: boolean }
  /** T-1447: the picked track and stations copied into game `origin` as a clip, named after this game (`from`); answered
   * with "copied" */
  | { kind: "copyTo"; seq: number; origin: string; from: string; edges: EdgeId[]; stations: NodeId[] }
  /** the game as a file: answered with "exported" */
  | { kind: "export"; /** T-3115: for a Community share, not a download */ share?: true }
  /** load a save file (T-029) into the running worker, sent by checks and tools only (a player's file reloads the
   * page); answered with "loaded". It starts a slot named `name` (T-743): no slot is ever written over with another game */
  | { kind: "import"; bytes: ArrayBuffer; name?: string }
  /** T-728: make this normal game a sandbox, for good */
  | { kind: "sandbox" }
  /** T-3707: this page is not the published game, or runs a mod (game/modded.ts): the game in hand and every game
   * loaded or started after are marked modded, for good. `why`: the page's reasons, all of them each time */
  | { kind: "modded"; why: string[] }
  /** T-3851: this page opened its game without calculating trips: money is not settled while it runs */
  | { kind: "moneyFrozen" }
  /** T-3297: every train, tram and bus to the other side (`TrackApi.flip_right_hand`), answered with "answer": the
   * sites, two numbers each (sim `FLIP_*`: 1 single track turned round, an edge; 2 a line moved, 3 a line left
   * broken; 4 a junction now crossing flat, 5 one-way track no train can use, a node) */
  | { kind: "flipSide"; seq: number }
  /** T-729: the zones this game has opened, the whole list in order (game/openedZones.ts) */
  | { kind: "opened"; zones: string[] }
  /** T-1223: the zones demand holds fine, and T-2153 the last two builds' zones, for the save's header */
  | { kind: "demandFine"; zones: string[]; built: string[][] }
  /** T-3373 B stage 8: per-population measured costs (zone id or "market": [p0..p4, open?, memMB?]) for the save's header */
  | { kind: "demandCosts"; costs: Record<string, number[]> }
  /** T-1813: the Lines (0) or Stations (1) tab's hand order, ids first first; empty for none */
  | { kind: "listOrder"; list: 0 | 1; ids: number[] }
  /** T-3319: a line's own bullet shape, null for its mode's; outside the undo history */
  | { kind: "lineShape"; line: string; shape: LineShape | null }
  /** T-3543: the headways (seconds at high, medium, low) new lines start with, null for the game's counts; outside the undo history */
  | { kind: "newHeadway"; seconds: NewHeadways }
  /** T-8359: the player's settings for building, all of them on each change of one and after each load */
  | ({ kind: "buildSettings" } & BuildSettings)
  /** T-5054: discard any pending manual crossover offer (`TrackApi::clear_crossover_offer`) */
  | { kind: "clearCrossoverOffer" }
  /** T-3420: the line ids the player hid on the map; outside the undo history */
  | { kind: "hideLines"; lines: string[] }
  | { kind: "saveSlot"; action: "refresh" | "earned" | "save" | "create" | "rename" | "delete"; key?: string; name?: string }
  /** inspector queries (T-031), answered with "answer": a junction's moves
   * (`TrackApi.junction_info`), where a line waits in a demand period (`line_delays_in`), a blueprint
   * stretch's PIs with their curves (`edge_pis`, T-064), a flyover's price (`[US$M]`, T-080), or
   * what adding a track adds to the blueprint (`[US$M]`, or `[-1, ...]` and the refusal's
   * kinds as character codes, joined by newlines; T-708), or what removing pieces does to lines
   * (`removal_report`, T-859), the blueprint quote (`blueprint_quote`, US$M left unbuilt then
   * seven numbers per row) or a planned line's [build, trains, ...line_plan_info] (US$M), both prefixed by
   * 1 for complete ground or 0 for an estimate, its pieces' prices (`blueprint_piece_costs`, five a row, T-2269),
   * or the gaps in the requested lines. `sign`: where the worker sees whether it is called off (workers/stopSign.ts) */
  | {
      kind: "query";
      seq: number;
      sign?: string;
      q:
        /** what the click that sends `op` would do (`TrackApi::click_path` has the answer's form) */
        | { what: "editPath"; op: HoverEdit }
        | { what: "trackReach"; edge: number; slot: number; at: number }
        | { what: "stopTiers"; line: number }
        | { what: "markerTiers"; line: number }
        /** `clicked`: for a right click, not for a tag */
        | { what: "loopTiers"; line: number; clicked: boolean }
        | { what: "linePlatformsAgainst"; line: number }
        | { what: "linePlatforms"; line: number }
        | { what: "lineTurnSigns"; line: number }
        | { what: "linePlatformUsers"; line: number }
        | { what: "linePlatformVisits"; line: number }
        | { what: "platformReach"; line: number; station: number; side: number; place: number; path?: boolean }
        | { what: "routeFaults"; lines: number[]; stations: number[] }
        | { what: "lineDetours"; line: number }
        | { what: "passedStations"; line: number }
        | { what: "droppableCrossovers"; line: number }
        | { what: "junction"; node: number }
        | { what: "lineDelays"; line: number; period: number }
        | { what: "lineFollowSegments"; line: number; period: number; weekend: boolean }
        | { what: "lineWaits"; line: number; period: number }
        | { what: "lineHeld"; line: number; weekend?: boolean }
        | { what: "lineNudges"; line: number; weekend?: boolean }
        | { what: "lineMoveCount"; line: number }
        | { what: "lineAutospace"; line: number }
        | { what: "fasterLines"; from: TrainType; to: TrainType }
        | { what: "lineTypesCars"; lines: number[]; type: TrainType }
        | { what: "lineStopTimes"; line: number }
        | { what: "lineDaily"; line: number; weekend?: boolean }
        /** [fleet after the move, fleet now] in the same timetable, empty for an invalid departure move. */
        | { what: "movedFleet"; line: number; run: number; fromSec: number; toSec: number; weekend: boolean }
        | { what: "trainRoom"; line: number; share?: number; run: number; dep: number }
        | { what: "lineMarks"; line: number }
        | { what: "lineStopPicks"; line: number }
        | { what: "lineProfile"; line: number }
        | { what: "lineRelated"; line: number }
        | { what: "lineTrips"; line: number; t0: number; t1: number }
        | { what: "runVisits"; line: number }
        | { what: "exactSlots"; line: number }
        | { what: "stationDeps"; line: number; node: number; t0: number; t1: number }
        | { what: "stationTimetable"; nodes: number[]; t0: number; t1: number }
        | { what: "stationDepCounts"; nodes: number[]; t0: number; t1: number }
        | { what: "stationWait"; line: number; node: number; q: number }
        | { what: "edgePis"; edge: number }
        | { what: "flyover"; node: number }
        | { what: "upgradeCost"; node: number }
        | { what: "terminalWhys"; nodes: number[]; lines: number[] }
        | { what: "stationPicture"; node: number }
        | { what: "stationLayout"; node: number }
        | { what: "upgradeCosts"; nodes: number[]; bit: number }
        | { what: "platformCost"; nodes: number[]; platform: number }
        | { what: "addTrack"; edges: number[]; side: number; station?: number }
        | { what: "oneWays"; edges: number[]; dirs: number[] }
        | { what: "oneWayReach"; edges: number[] }
        | { what: "trackWays"; edges: number[]; slots: number[]; ways: number[] }
        | { what: "trackWayReach"; edges: number[]; slots: number[] }
        | { what: "agreedWays"; edges: number[]; slots: number[] }
        | { what: "traceTrack"; edge: number; slot: number }
        | { what: "lineAccount"; line: number; day: number }
        | { what: "linePeriods"; line: number; day: number }
        | { what: "lineAlight"; line: number; run: number; dep: number }
        | { what: "patternDep"; line: number; run: number; dep: number }
        | { what: "lineCrowdingDetail"; line: number; day: number }
        | { what: "linesPeriods"; lines: number[]; day: number }
        | { what: "today" }
        | { what: "pastFares" }
        /** [the game's latest player change, ms, 0 for none] (T-8524) */
        | { what: "editedAt" }
        | { what: "removal"; edges: number[]; stations: number[]; parts?: number[]; slots?: number[]; at?: number; take?: undefined }
        | { what: "removal"; edges: number[]; stations: number[]; slots?: number[]; take: true }
        | { what: "pickStations"; edges: number[]; slots?: number[] }
        | { what: "outerTrack"; edges: number[]; side: -1 | 1 }
        | { what: "deleteStretches"; edges: number[] }
        | { what: "busStopTry"; line: number; x: number; y: number; exact?: boolean; station?: number; toward?: number; turn?: true }
        | { what: "busQuote"; line: number; route: number[] }
        | { what: "rebuildQuote"; edges: number[]; stations: number[]; level: number | null; kind: number; tracks?: number[] }
        | { what: "blueprintQuote" }
        | { what: "blueprintPieces" }
        | { what: "movePlanGroups" }
        | { what: "constructCost"; target: { kind: "line" | "move"; id: number } | { kind: "pick"; edges: EdgeId[]; stations: NodeId[] } }
        | { what: "buildingQuote"; id: number | null; corners: number[] };
    };
