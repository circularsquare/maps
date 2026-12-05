// Messages from the main thread to the clock worker: edits, previews, queries, and settings (T-025).

import type { EdgeId, Level, NodeId } from "../game/types";
import type { LineShape } from "../game/lineShape";
import type { FareArea } from "../game/fareCurve";
import type { Achieved, GuideSave, NewGameSpec, NewHeadways, PendingLoad } from "./saveFile";
import type { CloudContext } from "./cloud";
import type { PackedOutlines } from "../map/coarseOutlines";

/** A point of intersection (PI), pack metres: a point the player clicked, where the track turns
 * with a circular curve that cuts the corner (SPEC 6.1, T-092). */
export interface PiInput {
  x: number;
  y: number;
  level: Level;
  /** player-set radius in m; auto when absent (SPEC 6.1) */
  radius?: number;
}

/** Where a drawn route starts or ends: a new node, an existing node, splitting an edge, or (T-4214 stage D) the node route
 * edit `seq` ended at, for a track run's next segment sent before that edit's answer (workers/clockRunEnds.ts). */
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
  | { kind: "free"; x0: number; y0: number; x1: number; y1: number; level: Level; /** the piece's tracks (2, or More's 3 or more, T-3968) */ tracks: number; hsr?: boolean; tram?: boolean }
) & {
  /** T-3332: a one-track station, its platform on the track nearer this point (sim x, y) */
  one?: { x: number; y: number };
  /** T-3963: the station tool's template (`StationTemplate`: 0 Side platforms, 1 Island, 2 Single platform) and the
   * pointer (sim x, y) that picks its tracks (`TrackApi::add_station_as`); `one` is not read with it. T-4774: `count`, the
   * tracks Side platforms and an island cover on 3 or more */
  pick?: { template: 0 | 1 | 2; count: number; x: number; y: number };
};

/** T-4989: where a station on no track goes, for its ghost's check (`TrackApi::preview_brt_station`, `preview_port`): a BRT
 * station beside a road, a port on a shore with its berth in the water. Pack metres. */
export type RoadStationAt = { kind: "brt"; x: number; y: number; heading: number } | { kind: "port"; x: number; y: number; bx: number; by: number };

/** The most tracks side by side one piece, station or tool covers (the sim's `MAX_TRACKS`). */
export const MAX_TRACKS = 16;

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
  hsr?: boolean;
  tram?: boolean;
  /** T-3378: an off-road busway (kind 4) */
  busway?: boolean;
  /** T-2927: tram track that follows the streets (street tram track), along `streetLine` (lng, lat pairs, flat) */
  street?: boolean;
  streetLine?: number[];
  ramp?: boolean;
  beside?: [number, number];
  /** T-5172 (Slice 4): exact track identity picked at the route's start and end (`TrackApi::set_route_pick`); null for automatic */
  pick?: [RouteTrackPick | null, RouteTrackPick | null];
  /** T-3169: the flyover target max speed, km/h (`TrackApi::set_flyover_speed`); 80 when absent */
  flyover?: number;
  /** T-4865: centre-to-centre spacing between parallel tracks, m (`TrackApi::set_track_spacing`); 4 when absent */
  spacing?: number }

/** T-2194: a ferry line's port as the tool sends it: a port the network has, or a new one (its landing
 * on the shore and its berth in the water, world metres) added before the line; `again`: the port at that
 * index of the list once more, a loop's closing port (T-2899) */
export type FerryPortIn = { node: number } | { x: number; y: number; bx: number; by: number; name: string } | { again: number };

/** One edit. Blueprint edits are undoable; construct and removing constructed things are final
 * (SPEC 6.4). Line ids are the track model's numbers. */
export type EditOp =
  | ({ op: "route" } & RouteAsk)
  | { op: "removeEdge"; edge: EdgeId }
  /** reshape blueprint track (T-064): its PIs replaced (moved, or a radius set), same ends;
   * `design` (T-1898): as a route's, for the corners it moves or adds */
  | { op: "edgePis"; edge: EdgeId; pis: PiInput[]; design?: number; hsr?: boolean }
  /** move a blueprint node (T-093) to pack metres x, y; the blueprint track there follows */
  | { op: "moveNode"; node: NodeId; x: number; y: number; design?: number; hsr?: boolean }
  /** a plain node on blueprint track where pack metres x, y project onto it, or halfway along
   * without them (T-2951); the shape is unchanged */
  | { op: "addPoint"; edge: EdgeId; x?: number; y?: number }
  /** move several blueprint nodes together by dx, dy pack metres (T-475) */
  | { op: "moveNodes"; nodes: NodeId[]; dx: number; dy: number; design?: number; hsr?: boolean }
  /** a whole blueprint stretch on one level, shape kept */
  | { op: "edgeLevel"; edge: EdgeId; level: Level }
  /** several blueprint stretches on one level, one undoable edit (T-815); pieces that cannot
   * change are left out, counted in the answer's `skipped` */
  | { op: "edgesLevel"; edges: EdgeId[]; level: Level; parts?: number[] }
  /** several blueprint pieces made high-speed or regular track, one undoable edit (T-1898); single
   * track, crossovers and constructed track are left out, counted in `skipped` */
  | { op: "edgesKind"; edges: EdgeId[]; kind: 1 | 2 | 3; parts?: number[] }
  /** blueprint track made single (T-3321) or double (T-3296), one undoable edit; pieces that cannot are counted in
   * `skipped`, and the answer's issues then say why. T-4518: `parts[k]`, where given, the part of `edges[k]` between the
   * stations on it (`TrackApi::part_at`; 2^32 - 1 the whole piece), cut out of it in the same edit; `parts` on edgesLevel, edgesKind and
   * rebuild the same */
  | { op: "edgesTracks"; edges: EdgeId[]; tracks: number; parts?: number[] }
  /** constructed track and stations changed in place to `level` (null: kept), a track type (0 kept, 1 regular,
   * 2 high speed, 3 tram: T-3088) and a track count (0 kept, 1..=16 tracks: T-5220), final and
   * paid at the full new price (T-3059); pieces the track model refuses are left as they are, counted in `skipped` */
  | { op: "rebuild"; edges: EdgeId[]; stations: NodeId[]; level: Level | null; kind: 0 | 1 | 2 | 3; tracks: number; parts?: number[] }
  /** remove several pieces at once (T-829): undoable when all blueprint, else final. T-4627: `parts` as on edgesTracks,
   * only the track of those parts going */
  | { op: "removePieces"; edges: EdgeId[]; stations: NodeId[]; parts?: number[] }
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
  /** T-4024: one more track on each segment of the picked pieces, on `side` of the first (1 left, -1 right looking a to b, 0 the side with more room); loose at the segments' ends; on constructed track paid at once */
  | { op: "addTrack"; edges: EdgeId[]; side: -1 | 0 | 1 }
  /** single track run one way (`dir` 1 a to b, 2 b to a) or both (0), the lines that ran against it taking another way in the same edit (T-3094); refused with "OneWayNoWay:<line>" */
  | { op: "oneWay"; edge: EdgeId; dir: 0 | 1 | 2 | 3 }
  | { op: "oneWays"; edges: EdgeId[]; dirs: (0 | 1 | 2 | 3)[] }
  /** T-3956, T-3957, T-5123: the track in slot `slots[k]` (from the left looking a to b) of each piece removed in
   * one edit; with `parts`, only those parts between stations. Lines are rerouted, refused as "oneWay" is */
  /** T-5430: `at`, the station clicked at, whose stretch the tracks go through (`TrackApi::delete_station_track`) */
  | { op: "deleteTracks"; edges: EdgeId[]; slots: number[]; parts?: number[]; at?: NodeId }
  /** T-4038: track `slots[k]` of piece `edges[k]` run `ways[k]` (1 a to b, 2 b to a, 3 both, 0 its default), spread
   * to the junctions as "oneWays" is, refused as it is */
  | { op: "trackWays"; edges: EdgeId[]; slots: number[]; ways: (0 | 1 | 2 | 3)[] }
  /** T-3973: track `slots[k]` of piece `edges[k]` open only to the lines `lines` (sim line ids), or to any line (`any`);
   * lines on it that are not among them are rerouted, refused (`PurposeLine`) naming one with no other way */
  | { op: "trackPurpose"; edges: EdgeId[]; slots: number[]; lines: number[]; any: boolean }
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
  /** T-3332: a one-track station on double track turned round, its platform on the other track */
  | { op: "reverseStation"; node: NodeId }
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
  /** T-2891: a stop on a by-hand bus line put where the route is nearest (x, y), or (`on` false) the stop there taken out */
  | { op: "busHandStop"; line: number; x: number; y: number; on: boolean; exact?: boolean }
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
  /** `autoFast` (T-1899, on addLine, setStops and insertStop): a new line's trains become high-speed
   * when more than half its route's km is high-speed track, ordinary otherwise */
  | { op: "addLine"; stops: NodeId[]; name: string; colour: string; autoFast?: boolean }
  | { op: "copyLine"; line: number; name?: string }
  | { op: "setStops"; line: number; stops: NodeId[]; autoFast?: boolean }
  /** T-648: the station put in where the line tool's search fits it best (`TrackApi::insert_stop`),
   * then set as `setStops`; refused with "InsertStop" when no track joins it in */
  | { op: "insertStop"; line: number; station: NodeId; autoFast?: boolean }
  /** T-3711, a shift-click in the line tool: the station made a stop served one way only (added where insertStop
   * puts it if it is no stop yet), or such a stop served both ways again; refused as insertStop */
  | { op: "oneWayStop"; line: number; station: NodeId; autoFast?: boolean }
  /** T-4749, a platform button in the line tool: that platform of the station (`side` as `linePlatforms` lists it) on
   * or off for the line, its other platform as it was (`TrackApi::platform_stop`); `place` the platform's key from
   * `linePlatforms`, which moves the line's pick on a side with several platforms (T-4773); refused as insertStop */
  | { op: "platformStop"; line: number; station: NodeId; side: number; place: number; autoFast?: boolean }
  /** T-4114, the line tool's plain click: the station taken out of the line's plan, every visit of it (a loop that loses
   * its first stop closes again on its new first stop, T-3050), when it is a stop then, else put in as `insertStop`. The
   * worker reads the stops it holds, so a click is sent without waiting for the one before it. */
  | { op: "toggleStop"; line: number; station: NodeId; autoFast?: boolean }
  /** T-4013, T-4333: riders at the line's stop `station` per-direction packed `packOnly(run0, run1)` (0 clears both) */
  | { op: "stopOnly"; line: number; station: NodeId; kind: number }
  /** T-5274: a rail line's stop `station` in direction `run` made `kind` (0 both, 1 boarding only, 2 disembarking only),
   * and every other rail line stopping in the station's complex alike in the direction it runs the same way there */
  | { op: "stationOnly"; line: number; station: NodeId; run: 0 | 1; kind: number }
  /** T-3962, the track chip: the line's stop `station`, for its run heading `heading` (radians, world frame), stops at
   * station `at` (its own platform or one beside serving that way) */
  | { op: "stopPick"; line: number; station: NodeId; heading: number; at: NodeId }
  /** T-1791, the group view's stop edits, all keeping the line's path: stop `index` out (an end's removal cuts the path back), the line ended at stop `index` (the stops past it toward the nearer end go), a station the line passes made a stop; refused with "LinePath" */
  | { op: "dropStop"; line: number; index: number }
  | { op: "endLineAt"; line: number; index: number }
  | { op: "stopPassed"; line: number; station: NodeId }
  /** T-2895: the stops in the order the player dragged them to, which the line then keeps (`TrackApi::order_stops`); refused with "StopOrder:<kind>:<from>:<to>" naming the first two stops in a row with no route between them (kind 0 no track joins them, 1 only by turning back at a junction), else "LinePath". `sortStops` gives the order back to the game (`sort_stops`) */
  | { op: "orderStops"; line: number; stops: NodeId[] }
  | { op: "sortStops"; line: number }
  /** T-4896: the line on exact stops or back on simple stops (`TrackApi::set_line_exact`): one edit, no run or figure moves */
  | { op: "lineExact"; line: number; on: boolean }
  /** T-5263 / T-5244 Stage 3: remove a single exact stop at `(run, index)` (`TrackApi::remove_exact_stop`) */
  | { op: "dropExactStop"; line: number; run: number; index: number }
  /** T-5263 / T-5244 Stage 3: insert `(station, side, place)` after `(run, after)` (`TrackApi::add_exact_stop_after`) */
  | { op: "addExactStopAfter"; line: number; run: number; after: number; station: NodeId; side: number; place: number }
  /** T-5049: finalize auto-placed blueprint crossovers on exiting Edit stops (promotes built-host crossovers and cleans up stale blueprints) */
  | { op: "finalizeLineCrossovers"; line: number }
  /** T-5054: accept the pending manual crossover offer and apply its line edit in one undoable edit (`TrackApi::accept_crossover_offer`) */
  | { op: "acceptCrossoverOffer" }
  /** T-4929, T-4984, T-5175: a shift click on track in the line tool (or Exact stops "Add waypoint after"): a waypoint on
   * the track in `slot` of piece `edge`, `at` its share of the way along it, optionally pinned to exact `(run, after)` hop
   * (`TrackApi::add_line_via` / `add_line_via_at`); refused with "ViaRoute" where no route passes it. `dropVia`: the
   * waypoint at `index` among the line's (`line_vias`) taken out; `moveVia`: moved as one edit */
  | { op: "lineVia"; line: number; edge: number; slot: number; at: number; run?: number; after?: number; from?: number; to?: number }
  | { op: "dropVia"; line: number; index: number }
  | { op: "moveVia"; line: number; index: number; edge: number; slot: number; at: number }
  /** T-3021: the line's end turned round the loop past `station`, the stop before the branch, run one way (`TrackApi::turn_end`); `openLoop` makes a loop line open again: a circle less its closing stop, a turned line less its way back (`open_loop`). Refused with "LinePath" */
  | { op: "turnEnd"; line: number; station: NodeId }
  | { op: "openLoop"; line: number }
  | { op: "setTrainCount"; line: number; trains: [number, number, number]; /** T-3528: not on the undo history (the cap lowering on load) */ unrecorded?: true }
  /** T-625: the line's trains follow a headway in seconds per level (0: no service), or null: counts by hand */
  | { op: "setHeadway"; line: number; seconds: [number, number, number] | null }
  /** T-3521: a line's weekends at a percent of its weekdays (`TrackApi.set_line_weekend_share`), its
   * counts set by hand dropped. Undoable, and charged for the trains it makes the line need */
  | { op: "weekendShare"; line: number; share: number }
  /** T-3521: a line's whole trains on weekends set by hand, high, medium, low
   * (`TrackApi.set_line_weekend_counts`) */
  | { op: "weekendCounts"; line: number; counts: [number, number, number]; headways?: [number, number, number] }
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
   * earlier when negative, as far as it and the trains timed with it may go (`TrackApi.move_train`). Undoable; buys
   * nothing. Refused at a limit with `TrainMove:<why>:<limit>:<node>:<at>` (`TrackApi.move_refusal`) */
  | { op: "moveTrain"; line: number; share?: number; run: number; dep: number; by: number }
  /** T-4612: every train the player moved on line `line` back to its pattern, as one edit (`TrackApi.reset_moves`). Undoable */
  | { op: "resetMoves"; line: number }
  /** T-4558: line `line`'s auto-space on or off (`TrackApi.set_line_autospace`). Undoable */
  | { op: "autoSpace"; line: number; on: boolean }
  /** T-5116: switch line `line` into or out of Exact daily train count mode (`TrackApi.set_line_daily_mode`). Undoable */
  | { op: "setDailyMode"; line: number; on: boolean }
  /** T-5116: set line `line` to `count` evenly spaced daily trains each way (`TrackApi.set_line_daily_count`). Undoable */
  | { op: "setDailyCount"; line: number; count: number; weekend?: boolean }
  /** T-5116: add one daily departure on `run` at local second `sec` (`TrackApi.add_daily_train`). Undoable */
  | { op: "addDailyTrain"; line: number; run: number; sec: number; weekend?: boolean }
  /** T-5116: remove one daily departure on `run` near local second `sec` (`TrackApi.remove_daily_train`). Undoable */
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
  | { op: "lineFast"; line: number; fast: boolean }
  | { op: "lineOneWay"; line: number; oneWay: boolean }
  /** T-3333: run the line's trains on both pairs of quad track, or on one */
  | { op: "linePairs"; line: number; on: boolean }
  /** T-2987: a rail line's speed limit in km/h, 0 for none */
  | { op: "lineLimit"; line: number; kmh: number }
  /** T-3758: a line (any kind) pays the distance fare where the game has fare zones, or zone fares */
  | { op: "lineFareDist"; line: number; dist: boolean }
  /** T-1791: put lines in a group (a line's group number, "new" for a fresh one, 0 for none), or name one ("" for its oldest line's name); one undoable edit, no service change */
  | { op: "lineGroup"; lines: number[]; group: number | "new" }
  /** T-3423: put lines and groups straight in a group (0 for none); "new" makes one inside `parent` (0: at the top) */
  | { op: "groupMembers"; lines: number[]; groups: number[]; group: number | "new"; parent: number }
  | { op: "groupName"; group: number; name: string }
  /** T-1813: a group's bullet text ("" for its name's) and colour (null for its lines') */
  | { op: "groupLook"; group: number; symbol: string; colour: string | null }
  /** the fare curve (T-883, game/fareCurve.ts): its nodes, or a base and rate as two nodes; not undoable, a setting */
  | { op: "fares"; base?: number; perKm?: number; nodes?: [number, number][] }
  /** T-1277: a country's fare scale (ISO alpha-2), null for its income's again; not undoable, a setting */
  | { op: "fareScale"; country: string; scale: number | null }
  /** T-3766: a city's fare scale (zone id), kept as a country's; null for its default again */
  | { op: "fareCityScale"; city: string; scale: number | null }
  /** T-3766: fares by city (each city its own multiple) or by country */
  | { op: "fareByCity"; on: boolean }
  /** T-2679: the reference country, whose fares the Money tab's multiples are of; changes no fare */
  | { op: "fareRef"; country: string }
  /** T-1626: the fare multiplier on high-speed lines */
  | { op: "fareHsr"; mul: number }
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
   * complex distance rule kept from joining each pair of `apart` (node ids, flat) */
  | { op: "separate"; a: NodeId; b: NodeId; apart: NodeId[] }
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

export type ToClock =
  | { kind: "freezeTrace"; port: MessagePort }
  /** `pack`: the city pack's URL without extension (".../packs/nyc"), absolute. `fresh`: start a
   * new game even if there is an autosave (`?new=1`). `testPage`: the page is a check or stress
   * page (`?new=1`, `?synth=1`, `?demandTest=1`, T-320): it never writes a slot until the player
   * saves a copy; `fresh` also does not read one. `newSlot`: the start menu's New game beside
   * saved games (T-677): an empty game in a new slot of that name, written once something changes.
   * `backupMs`: wall ms of the first backup step, 10 minutes, the others scaled with it (T-744, T-1826; `?backupMs=` for checks). `game`: how a
   * new game (`fresh` or `newSlot`) starts (T-728). `patch`: `?patch=` (T-1029: "0" every state
   * whole, "check" changes compared with whole builds). */
  | { kind: "init"; pack: string; terrain: string; fresh?: boolean; testPage?: boolean; slot?: string; newSlot?: string; backupMs?: number; game?: NewGameSpec; pending?: boolean; patch?: string;
      /** T-2058: how lines side by side are worked out (`bandTry` in perfFlags.ts) */
      bandMode?: string;
      /** T-1822: a new normal game starts with the Getting started card (this browser has not finished it) */
      guide?: boolean;
      /** T-2703: reads of the saved game to fail on purpose, for checks (`?debug=1&readFails=N`) */
      readFails?: number;
      /** T-4072 (`?debug=1&maskWaitMs=N`): the load's wait for its water masks, ms, so a check sees them land late */
      maskWaitMs?: number;
      /** T-3773: the next game opened panics after its decode, for checks (dev server, `?debug=1&loadPanic=1`); "late": the first load after the game has opened (T-3788) */
      loadPanic?: boolean | "late";
      /** T-3869, checks (dev server, `?debug=1&saveRoom=`): the buffers a save asks for refused as a browser short of
       * memory refuses them, "big" those of 1 MB or more, "all" every one, until the page has made room ("roomMade") */
      saveRoom?: "big" | "all";
      /** T-2802: the least the WASM memory grows by, bytes (`heapStep` in deviceMemory.ts) */
      heapStep?: number;
      /** T-5215: true when the page is running the beta channel (BETA_BUILD in trackBuild.ts), which a worker can't read from its own URL */
      beta?: boolean;
      /** T-5477: the track model's runtime invariants checked (`INVARIANTS_ON` in game/runtimeInvariants.ts) */
      invariants?: boolean }
  /** T-3869: the page has replaced its demand workers for a save that found no memory (answering "room"), outside
   * the queue */
  | { kind: "roomMade" }
  /** T-2802: every zone's coarse outline, the page's parse of `packs/outlines.json` (null: unavailable), after init */
  | { kind: "outlines"; packed: PackedOutlines | null }
  /** T-1822: the Getting started card's progress, to keep in the save */
  | { kind: "guide"; guide: GuideSave }
  /** T-2395: the game's home, a zone id or `WORLD_HOME`; null for none */
  | { kind: "home"; home: string | null }
  /** T-5258: the legacy station redraw modal has been offered for this save */
  | { kind: "legacyAsked" }
  /** T-1029: the client could not take a state as changes to the last: post the next whole */
  | { kind: "wholeState" }
  /** T-2159: the network diagram is shown (its graph follows every network state) or hidden */
  | { kind: "diagram"; on: boolean; whole?: boolean }
  /** T-3409: the schematic's chosen cities (zone ids, none for the whole network, kept in the save) and the station nodes
   * and bus and ferry stops in them; `whole` on "diagram": while cities are chosen, the whole network's graphs too (a share) */
  | { kind: "diagramCut"; cities: string[]; stations: number[]; stops: number[] }
  /** T-1196: the page reloads into another game: save the one in hand, keep `pending` (the game the
   * reloaded page opens, when not a slot) and let go of the slot; answered with "left" */
  | { kind: "leave"; pending?: PendingLoad; finalizeLine?: number }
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
   * (T-4281): when the page posted it (wall ms, `performance.timeOrigin` + now), so its answer says what it waited behind. */
  | { kind: "edit"; seq: number; op: EditOp; early?: boolean; rows?: boolean; click?: boolean; game?: number; sent?: number }
  /** what a route would cost and whether it can be built; answered with "preview" */
  | ({ kind: "preview"; seq: number } & RouteAsk)
  /** what giving blueprint track new PIs would do (T-064); answered with "preview" */
  | { kind: "previewEdge"; seq: number; edge: EdgeId; pis: PiInput[]; design?: number; hsr?: boolean }
  /** what moving a blueprint node would do (T-093); answered with "preview", one part per edge */
  | { kind: "previewNode"; seq: number; node: NodeId; x: number; y: number; design?: number; hsr?: boolean }
  /** the same for several nodes moved together (T-475) */
  | { kind: "previewNodes"; seq: number; nodes: NodeId[]; dx: number; dy: number; design?: number; hsr?: boolean }
  /** previews up to `seq` are no longer wanted (a newer one waits, or the run ended): one not yet
   * started, or waiting for water masks, is answered `stale` at once (T-1039); handled outside
   * the queue */
  | { kind: "previewStale"; seq: number }
  /** T-4214: the name for the stations sent with `ticket` (workers/clockNames.ts), made in game `game` (`gameStamp`) */
  | { kind: "stationName"; ticket: number; name: string; game: number }
  /** whether `addStation` with these arguments would succeed, nothing changed (T-311, the
   * placement ghost's colour); answered with "stationCheck" */
  | { kind: "previewStation"; seq: number; at: StationAt | RoadStationAt; platform: number }
  /** the render epoch the main thread is in (start of the game hour, s): send its trips and the
   * next hour's */
  | { kind: "epoch"; epoch: number }
  /** the draw anchor moved (T-307, map/geo.ts): rebuild every drawn position relative to it and send
   * a full state */
  | { kind: "anchor"; lng: number; lat: number; version: number }
  /** the game clock (main thread, game/clock.ts) whenever it is set, paused, resumed or changes
   * speed: game seconds `t` at wall time `at` (performance.timeOrigin + performance.now(), the
   * clock game/clock.ts runs on, never Date.now(): T-488), moving `rate` game s per wall s (0
   * when stopped). The worker settles money by the game hour from it (T-028). `game`: the last
   * "loaded" message's `game` the main thread had seen; the worker drops a clock from before
   * its latest load (T-715) where it drops a stop edit's (T-3734). */
  | { kind: "clock"; t: number; rate: number; at: number; game: number }
  /** fare income in force, US$M per game hour for each of the five periods (from demand riders,
   * game/money.ts), one table per kind of day (T-260, game/days.ts `DayKind` order); `lines` the
   * same per line (T-293: each line's fares taken today) */
  | { kind: "income"; perHour: number[][]; rides: number[][]; lines?: { line: number; perHour: number[][]; rides: number[][] }[];
    /** T-4284: every line's number in order, `lines` holding only those whose entries changed since the last posted */
    order?: number[] }
  /** T-531: each running line's fares, train rides and running cost by region, [region, share] pairs
   * (game/regionMoney.ts) */
  | { kind: "regionShares"; lines: { line: number; fare: [string, number][]; ride: [string, number][]; run: [string, number][] }[]; upkeep: [string, number][] }
  /** T-684: each running line's points per game hour by region, `[region, perHour[dayKind][period]]`
   * (game/points.ts) */
  | { kind: "points"; lines: { line: number; regions: [string, number[][]][] }[];
    /** T-4284: every line's number in order, `lines` holding only those whose entries changed since the last posted */
    order?: number[] }
  /** T-685: region `zone`'s rail share has reached the star's mark, or with `share` (T-1437) that
   * higher goal; kept from the first time */
  | { kind: "star"; zone: string; share?: number }
  /** T-2124: achievement steps met (game/achievements.ts keys), each kept from the first time at the
   * game second it lands; the first of an older save marks its achievements worked out */
  | { kind: "achieve"; got: Record<string, Omit<Achieved, "at">> }
  /** T-706: notes chosen for lines that had none; kept from the first time */
  | { kind: "lineNotes"; notes: Record<string, [number, string]> }
  /** T-531: how edit `seq`'s charge divides between regions */
  | { kind: "chargeShares"; seq: number; build: [string, number][]; trains: [string, number][] }
  /** demand's riders for the boarding account (T-164): `TrackApi.set_riders`'s packing, built by
   * game/boarding.ts `packRiders` from the demand result, for one kind of day (T-260) */
  | { kind: "riders"; packed: Float32Array; day: number; /** T-1255: `TrackApi.set_arrivals`'s packing, `packArrivals` */ arrive?: Float32Array }
  /** demand's transfers between platforms (T-554): `TrackApi.set_transfers`'s packing, from
   * `platformTransfers` for the solve shown */
  | { kind: "transfers"; packed: Float32Array }
  /** write the autosave now if anything changed (the page is being hidden or closed) */
  | { kind: "flush"; finalizeLine?: number }
  /** T-988: the account the slots sync with (null: signed out, or no server); `settle` asks the
   * worker to settle every slot again (after the sign-in question's Add) */
  | { kind: "account"; ctx: CloudContext | null; settle?: boolean }
  /** T-1007, dev server only: make the track model panic, now (`now` holds its borrow, `read`
   * does not) or on the next edit once it is applied */
  | { kind: "debugPanic"; when: "now" | "read" | "afterEdit" }
  /** T-2766, dev server only: set the cash, US$M, and with `fleet` own only the cars in use (a check's
   * refusal for want of money) */
  | { kind: "debugCash"; cash: number; fleet?: boolean }
  /** T-1447: the picked track and stations copied into game `origin` as a clip, named after this game (`from`); answered
   * with "copied" */
  | { kind: "copyTo"; seq: number; origin: string; from: string; edges: EdgeId[]; stations: NodeId[] }
  /** the game as a file: answered with "exported" */
  | { kind: "export"; /** T-3115: for a Community share, not a download */ share?: true }
  /** load a save file (T-029); answered with "loaded". It and "newGame" start a slot named `name`
   * (T-743): no slot is ever written over with another game */
  | { kind: "import"; bytes: ArrayBuffer; name?: string }
  /** start again: empty city (or `game.real`'s network), `START_CASH`, day 1 07:00; answered with "loaded" */
  | { kind: "newGame"; name?: string; game?: NewGameSpec }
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
  /** T-3759: new stations start bound to their complex's name (the player's setting, `DisplaySettings.bindNew`) */
  | { kind: "bindNew"; on: boolean }
  /** T-5054: auto-build crossovers setting (`DisplaySettings.autoCrossovers` -> `TrackApi::set_auto_crossovers`) */
  | { kind: "autoCrossovers"; on: boolean }
  /** T-5054: discard any pending manual crossover offer (`TrackApi::clear_crossover_offer`) */
  | { kind: "clearCrossoverOffer" }
  /** T-3691, T-4711: `all`, how far up or down Settings' Track levels go (`levelReach`: 3, 5 or 30): the game's own
   * tools may go there too */
  | { kind: "levelReach"; all: number }
  /** T-3420: the line ids the player hid on the map; outside the undo history */
  | { kind: "hideLines"; lines: string[] }
  /** `restore`: `key` is a backup's (T-744) */
  | { kind: "saveSlot"; action: "refresh" | "save" | "create" | "open" | "rename" | "delete" | "restore"; key?: string; name?: string }
  /** inspector queries (T-031), answered with "answer": a junction's moves
   * (`TrackApi.junction_info`), where a line waits at a demand level (`line_delays`), a blueprint
   * stretch's PIs with their curves (`edge_pis`, T-064), a flyover's price (`[US$M]`, T-080), or
   * what adding a track adds to the blueprint (`[US$M]`, or `[-1, ...]` and the refusal's
   * kinds as character codes, joined by newlines; T-708), or what removing pieces does to lines
   * (`removal_lines`, T-859), the blueprint's quote rows (`blueprint_cost_items`, seven numbers a
   * row, US$M), its pieces' prices (`blueprint_piece_costs`, five a row, T-2269) or a planned line's `[build, trains]` in US$M (T-1171: priced only when a panel asks),
   * or the gap between a line and a station no track joins it to (`stop_gap`, T-1896) */
  | {
      kind: "query";
      seq: number;
      q:
        | { what: "insertStop"; line: number; station: number }
        | { what: "clickPath"; line: number; station: number }
        | { what: "stopTiers"; line: number }
        | { what: "linePlatforms"; line: number }
        | { what: "linePlatformUsers"; line: number }
        | { what: "platformReach"; line: number; station: number }
        | { what: "stopGap"; line: number; station: number }
        | { what: "passedStations"; line: number }
        | { what: "orderGaps"; line: number; from: number }
        | { what: "junction"; node: number }
        | { what: "lineDelays"; line: number; level: number; period?: number }
        | { what: "lineFollowSegments"; line: number; period: number; weekend: boolean }
        | { what: "lineWaits"; line: number; level: number; period?: number }
        | { what: "lineHeld"; line: number; rows?: boolean; weekend?: boolean }
        | { what: "lineNudges"; line: number; weekend?: boolean }
        | { what: "lineMoveCount"; line: number }
        | { what: "lineAutospace"; line: number }
        | { what: "lineDaily"; line: number; weekend?: boolean }
        | { what: "trainPartners"; line: number; share?: number; run: number; dep: number }
        | { what: "lineMarks"; line: number }
        | { what: "lineProfile"; line: number }
        | { what: "lineRelated"; line: number }
        | { what: "lineTrips"; line: number; t0: number; t1: number }
        | { what: "stationDeps"; line: number; node: number; t0: number; t1: number }
        | { what: "stationTimetable"; nodes: number[]; t0: number; t1: number }
        | { what: "stationDepCounts"; nodes: number[]; t0: number; t1: number }
        | { what: "stationWait"; line: number; node: number; q: number }
        | { what: "edgePis"; edge: number }
        | { what: "flyover"; node: number }
        | { what: "upgradeCost"; node: number }
        | { what: "stationPicture"; node: number }
        | { what: "stationLayout"; node: number }
        | { what: "upgradeCosts"; nodes: number[]; bit: number }
        | { what: "platformCost"; nodes: number[]; platform: number }
        | { what: "addTrack"; edges: number[]; side: number }
        | { what: "oneWays"; edges: number[]; dirs: number[] }
        | { what: "oneWayReach"; edges: number[] }
        | { what: "trackWays"; edges: number[]; slots: number[]; ways: number[] }
        | { what: "trackPurpose"; edges: number[]; slots: number[]; lines: number[]; any: boolean }
        | { what: "trackWayReach"; edges: number[]; slots: number[] }
        | { what: "traceTrack"; edge: number; slot: number }
        | { what: "lineAccount"; line: number; day: number }
        | { what: "linePeriods"; line: number; day: number }
        | { what: "lineCrowdingDetail"; line: number; day: number }
        | { what: "linesPeriods"; lines: number[]; day: number }
        | { what: "today" }
        | { what: "removal"; edges: number[]; stations: number[]; parts?: number[]; slots?: number[]; at?: number }
        | { what: "removalSpans"; edges: number[]; stations: number[]; parts?: number[]; slots?: number[]; one: boolean }
        | { what: "partsAt"; edges: number[]; x: number; y: number }
        | { what: "busQuote"; line: number; route: number[] }
        | { what: "rebuildQuote"; edges: number[]; stations: number[]; level: number | null; kind: number; tracks: number; parts?: number[] }
        | { what: "blueprintQuote" }
        | { what: "blueprintPieces" }
        | { what: "movePlanGroups" }
        | { what: "movePlanGroupCost"; root: number }
        | { what: "lineCost"; line: number }
        | { what: "buildingQuote"; id: number | null; corners: number[] }
        | { what: "linePairs"; line: number };
    };
