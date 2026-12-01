// Messages between the main thread and the workers (SPEC 6.5, 7).
//
// Rules: workers own their data. The main thread sends edits and settings, never waits, and
// swaps in the newest snapshot (a version number on every result). Big arrays travel as
// transferred buffers.
//
// Coordinates in edits are world metres (the loaded game's frame, game/frame.ts: the track
// model's frame); what the renderer draws comes back in local units (map/geo.ts). Money in
// messages is US$M, as in the track model.

import type { BuildingInput, EdgeId, KeepInput, Level, NodeId, OuterGroup } from "../game/types";
import type { FrameSpec } from "../game/frame";
import type { LineShape } from "../game/lineShape";
import type { Loan } from "../game/loan";
import type { FareArea } from "../game/fareCurve";
import type { Achieved, DayLedger, GameMode, GuideSave, HourLedger, NewGameSpec, PendingLoad, SaveSlot, SlotBackup } from "./saveFile";
import type { NetworkBuffers } from "../map/network";
import type { PlatformSpan } from "../map/stationGeometry";
import type { RunRows } from "../map/runRows";
import type { CloudContext } from "./cloud";
import type { DiagramGraph } from "../diagram/graph";
import type { PackedOutlines } from "../map/coarseOutlines";
import type { ValuePatch } from "./valuePatch";

export type { DayLedger, HourLedger };

// ---------- clock worker: owns the network, run times, capacity, keyframes (T-025) ----------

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
  /** T-3137: which of double track's two tracks single track joins at its start and end: a point (pack units) on that
   * track, start x, y, end x, y (`TrackApi::set_route_join`); null for the track beside the route there */
  join?: [number | null, number | null, number | null, number | null];
  /** T-3169: the flyover target max speed, km/h (`TrackApi::set_flyover_speed`); 80 when absent */
  flyover?: number;
  /** T-4865: centre-to-centre spacing between parallel tracks, m (`TrackApi::set_track_spacing`); 4 when absent */
  spacing?: number }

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
  | { op: "edgesTracks"; edges: EdgeId[]; tracks: 1 | 2; parts?: number[] }
  /** constructed track and stations changed in place to `level` (null: kept), a track type (0 kept, 1 regular,
   * 2 high speed, 3 tram: T-3088) and a track count (0 kept, 1 single and free: T-3321, 2 double: T-3296), final and
   * paid at the full new price (T-3059); pieces the track model refuses are left as they are, counted in `skipped` */
  | { op: "rebuild"; edges: EdgeId[]; stations: NodeId[]; level: Level | null; kind: 0 | 1 | 2 | 3; tracks: 0 | 1 | 2; parts?: number[] }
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
  /** T-3956, T-3957: the track in slot `slots[k]` (from the left looking a to b) of each double track piece removed in
   * one edit; each piece is single track after, its lines rerouted, refused as "oneWay" is */
  | { op: "deleteTracks"; edges: EdgeId[]; slots: number[] }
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
  /** T-3977: what a platform's two edges are for (the station panel's picture: `right` its first number, `up` and `down` each 0 no
   * edge, 1 boarding and disembarking, 2 boarding only, 3 disembarking only) */
  | { op: "platformEdges"; node: NodeId; platform: number; right: number; up: number; down: number }
  /** T-3332: a one-track station on double track turned round, its platform on the other track */
  | { op: "reverseStation"; node: NodeId }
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
  /** T-4013: riders at the line's stop `station` only board (kind 1), only get off (2), or both (0) */
  | { op: "stopOnly"; line: number; station: NodeId; kind: 0 | 1 | 2 }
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
  /** T-4929, a shift click on track in the line tool: a waypoint on the track in `slot` of piece `edge`, `at` its share
   * of the way along it, which the rail line passes without stopping (`TrackApi::add_line_via`); refused with "ViaRoute"
   * where no route passes it. `dropVia`: the waypoint at `index` among the line's (`line_vias`) taken out */
  | { op: "lineVia"; line: number; edge: number; slot: number; at: number }
  | { op: "dropVia"; line: number; index: number }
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
  | { op: "moveTrain"; line: number; run: number; dep: number; by: number }
  /** T-4612: every train the player moved on line `line` back to its pattern, as one edit (`TrackApi.reset_moves`). Undoable */
  | { op: "resetMoves"; line: number }
  /** T-4558: line `line`'s auto-space on or off (`TrackApi.set_line_autospace`). Undoable */
  | { op: "autoSpace"; line: number; on: boolean }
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
      heapStep?: number }
  /** T-3869: the page has replaced its demand workers for a save that found no memory (answering "room"), outside
   * the queue */
  | { kind: "roomMade" }
  /** T-2802: every zone's coarse outline, the page's parse of `packs/outlines.json` (null: unavailable), after init */
  | { kind: "outlines"; packed: PackedOutlines | null }
  /** T-1822: the Getting started card's progress, to keep in the save */
  | { kind: "guide"; guide: GuideSave }
  /** T-2395: the game's home, a zone id or `WORLD_HOME`; null for none */
  | { kind: "home"; home: string | null }
  /** T-1029: the client could not take a state as changes to the last: post the next whole */
  | { kind: "wholeState" }
  /** T-2159: the network diagram is shown (its graph follows every network state) or hidden */
  | { kind: "diagram"; on: boolean; whole?: boolean }
  /** T-3409: the schematic's chosen cities (zone ids, none for the whole network, kept in the save) and the station nodes
   * and bus and ferry stops in them; `whole` on "diagram": while cities are chosen, the whole network's graphs too (a share) */
  | { kind: "diagramCut"; cities: string[]; stations: number[]; stops: number[] }
  /** T-1196: the page reloads into another game: save the one in hand, keep `pending` (the game the
   * reloaded page opens, when not a slot) and let go of the slot; answered with "left" */
  | { kind: "leave"; pending?: PendingLoad }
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
  /** T-2404: the track tool's segments placed early, their state held while the pointer moves, are
   * wanted now (the run ended, or the pointer came near them) */
  | { kind: "release" }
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
  | { kind: "flush" }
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
  /** T-1813: the Lines (0) or Stations (1) tab's hand order, ids first first; empty for none */
  | { kind: "listOrder"; list: 0 | 1; ids: number[] }
  /** T-3319: a line's own bullet shape, null for its mode's; outside the undo history */
  | { kind: "lineShape"; line: string; shape: LineShape | null }
  /** T-3543: the headways (seconds at high, medium, low) new lines start with, null for the game's counts; outside the undo history */
  | { kind: "newHeadway"; seconds: import("./saveFile").NewHeadways }
  /** T-3759: new stations start bound to their complex's name (the player's setting, `DisplaySettings.bindNew`) */
  | { kind: "bindNew"; on: boolean }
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
        | { what: "stopGap"; line: number; station: number }
        | { what: "passedStations"; line: number }
        | { what: "orderGaps"; line: number; from: number }
        | { what: "junction"; node: number }
        | { what: "lineDelays"; line: number; level: number; period?: number }
        | { what: "lineWaits"; line: number; level: number; period?: number }
        | { what: "passingSpots"; line: number }
        | { what: "lineHeld"; line: number; rows?: boolean; weekend?: boolean }
        | { what: "lineNudges"; line: number; weekend?: boolean }
        | { what: "lineMoveCount"; line: number }
        | { what: "lineAutospace"; line: number }
        | { what: "trainPartners"; line: number; run: number; dep: number }
        | { what: "lineMarks"; line: number }
        | { what: "lineProfile"; line: number }
        | { what: "lineRelated"; line: number }
        | { what: "lineTrips"; line: number; t0: number; t1: number }
        | { what: "stationDeps"; line: number; node: number; t0: number; t1: number }
        | { what: "stationWait"; line: number; node: number; q: number }
        | { what: "edgePis"; edge: number }
        | { what: "flyover"; node: number }
        | { what: "upgradeCost"; node: number }
        | { what: "tracksCost"; node: number }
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
        | { what: "linesPeriods"; lines: number[]; day: number }
        | { what: "today" }
        | { what: "removal"; edges: number[]; stations: number[]; parts?: number[] }
        | { what: "removalSpans"; edges: number[]; stations: number[]; parts?: number[]; one: boolean }
        | { what: "partsAt"; edges: number[]; x: number; y: number }
        | { what: "busQuote"; line: number; route: number[] }
        | { what: "rebuildQuote"; edges: number[]; stations: number[]; level: number | null; kind: number; tracks: number; parts?: number[] }
        | { what: "blueprintQuote" }
        | { what: "blueprintPieces" }
        | { what: "lineCost"; line: number }
        | { what: "buildingQuote"; id: number | null; corners: number[] }
        | { what: "linePairs"; line: number };
    };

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
  /** T-3707: played in a page that is not the published game, or with a mod (`SaveHeader.modded`): never ranks */
  modded?: boolean;
  /** T-4617: a sandbox's border multipliers (`SaveHeader.borders`), absent for none */
  borders?: Record<string, number>;
  /** T-3734: the game this money is (the worker's load count, `loaded`'s `game`). A load sends the new game's money
   * before the slot list says it is playing, so the page scores a game only while this is the slot list's `game`
   * (T-3687). */
  game: number;
  /** cars owned, and the cars the running lines need */
  fleet: number;
  carsNeeded: number;
  /** high-speed cars owned and needed (T-817): spares of one kind never serve the other */
  fleetFast: number;
  carsNeededFast: number;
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
  upkeepSingle: number;
  upkeepHsr: number;
  /** T-867: the network's upkeep a game day, US$M (track and stations), the route-km and stations
   * behind it; T-1464: bus routes' upkeep, US$M, and their road-km */
  upkeep: { track: number; stations: number; km: number; count: number; buses: number; busKm: number; ports: number; portCount: number; upgrades: number };
  /** T-3922: upkeep a game day of what is bought on a station (upgrades, passages, buildings) over its price (0.002);
   * in the stations' and ports' figures above, and `upgrades` alone */
  upkeepUpgradeShare: number;
  /** T-1464: buses owned and needed; a bus's price US$M, its running cost a bus-km and a route's
   * upkeep a road-km a day (real US$), a route's price a road-km US$M */
  fleetBus: number;
  busesNeeded: number;
  busPrice: number;
  runCostBusKm: number;
  upkeepBusKm: number;
  busRouteKm: number;
  /** T-2193: boats owned and needed; a boat's price US$M, its running cost a boat-km (real US$), a
   * port's upkeep a day (real US$) and its price US$M */
  fleetFerry: number;
  boatsNeeded: number;
  /** T-3892: the above are Medium boats'; Small and Large boats owned and needed, their prices US$M and
   * running costs a boat-km (real US$) */
  fleetFerrySmall: number;
  boatsNeededSmall: number;
  fleetFerryLarge: number;
  boatsNeededLarge: number;
  smallBoatPrice: number;
  runCostSmallBoatKm: number;
  largeBoatPrice: number;
  runCostLargeBoatKm: number;
  /** T-3907: BRT's price a road-km US$M, its upkeep a road-km a day in place of a bus route's (real US$), and its
   * buses' least moving speed, km/h */
  brtRouteKm: number;
  upkeepBrtKm: number;
  brtKmh: number;
  /** T-2926: tram cars (20 m sections) owned and needed, and a car's price US$M */
  fleetTram: number;
  tramsNeeded: number;
  tramPrice: number;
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
    ferry?: number;
    ferrySmall?: number;
    ferryLarge?: number;
    bus?: number;
    brt?: number;
    transfer?: number;
    lines?: Record<string, number>;
    zones?: FareArea[];
    zoneNext?: number;
  };
  /** running cost per game hour in each demand period on weekdays (T-3542: five, `PERIODS`) */
  runningPerHour: number[];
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
  /** high-speed track (T-817) */
  hsr: boolean;
  /** `TrackApi.edge_kind`: 0 rail, 1 high speed, 2 street tram, 3 tram (T-2926) */
  kind: number;
  /** one-way single track (T-3094): 0 both ways, 1 a to b only, 2 b to a only */
  oneWay: 0 | 1 | 2;
  /** T-3137: the track of double track single track's ends join (`TrackApi::join_edges`), a's + 4 x b's: 0 none, 1
   * left, 2 right, looking out from the node along the piece; only joins that count */
  join: number;
  /** T-3137 C4: the way the player stored (`TrackApi::edge_oneway`): 0 automatic, 1 a to b, 2 b to a, 3 both ways pinned */
  setWay: 0 | 1 | 2 | 3;
  /** T-3137 C4: the way the edge's run takes by itself (`TrackApi::edge_infer`): 0 both, 1 a to b, 2 b to a */
  autoWay: 0 | 1 | 2;
  lengthM: number;
  /** US$M */
  cost: number;
  vminKmh: number;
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
  /** T-3973: its tracks open only to some lines (`TrackApi::track_purposes`), per track its slot, how many lines and
   * those lines' sim ids, one after another. Absent: every track is open to any line */
  purpose?: number[];
  /** T-4067: its track ends that connect to nothing across their node (`TrackApi::loose_track_ends`), per track in
   * `offsets`' order: 1 at a, 2 at b. Absent: none */
  loose?: number[];
  /** T-4775: on 3+ tracks, the slots whose way the player set (`TrackApi::set_way_tracks`), which take none from what they
   * connect to. Absent: none */
  setSlots?: number[];
  levelMin: number;
  levelMax: number;
}

export interface ClockNode {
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
  /** T-3164: one-way single track no train can use: 1 pointing in with no way on, 2 pointing out
   * with no way in, 3 both */
  unusable?: 1 | 2 | 3;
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
  /** T-4857: an anchor on a piece of 3 tracks or more: the slots its platforms are on, from the left looking a to b
   * (`TrackApi.station_slots`), which its box is drawn over (map/network.ts `anchorSpan`) */
  slots?: number[];
  /** T-5092: an anchor's platforms' laid faces, `(slot, faces)` pairs (`TrackApi.station_faces`), bit 0 left and bit 1
   * right looking a to b (0 on legacy single track), for drawing faint platform rectangles on the map */
  faces?: number[];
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
  /** `TrackApi.node_kind` where it is a tram's (2 or 3, T-2926); absent for rail */
  kind?: number;
  /** T-1464: a bus stop that is no station (`ClockBus.stops`), listed so a line's stops all have a
   * row; no track, no platform, never picked or snapped to */
  bus?: true;
  /** T-2194: a port (a station for ferries, no track) and its berth, longitude and latitude */
  port?: [number, number];
  /** T-3378: a BRT station: no track, beside a road along `heading`; only BRT lines stop there */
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
  broken: boolean;
  /** trains an hour per level; a line on both pairs of quad track has its hidden twin's added (`TrackApi::line_totals`, T-5001) */
  tph: [number, number, number];
  cars: number;
  /** the train length the player set, cars, 0 for the most its shortest platform fits (T-733) */
  carsSet: number;
  lengthM: number;
  roundTrip: [number, number, number];
  /** trains needed per level, the whole line's (as `tph`) */
  trains: [number, number, number];
  /** headway in seconds per level when the trains follow it (T-625), else null; the whole line's */
  auto: [number, number, number] | null;
  delay: [number, number, number];
  dwell: number;
  turnaround: number;
  /** the stops its trains serve: its plan, or the part of it a partly built line runs (T-3474) */
  stops: number[];
  /** `edge << 1 | direction`, first stop to last, of `stops` */
  path: number[];
  /** T-3474: its whole plan (`TrackApi.line_stops`, `line_path`) where `stops` and `path` are only
   * the part of it its trains run, and where that part starts in it; absent when they are the plan */
  planStops?: number[];
  planPath?: number[];
  stopStart?: number;
  pathStart?: number;
  /** T-3117: the return run's path, last stop to first, where it is not `path` run backward (round
   * one-way track: a flyover's other leg) */
  back?: number[];
  /** T-4034: per entry of `planPath ?? path`, the track it runs on, as its index in its piece's `ClockEdge.offsets`
   * (`TrackApi.line_path_tracks`); absent where no piece of the line is drawn track by track (more than two tracks, or T-4038 two running ways of their own) */
  tracks?: number[];
  /** T-4037: per entry of `planPath ?? path`, the stretch of its piece it runs over, `[from, to]` as fractions of the piece
   * from its end a (`TrackApi.line_path_windows`): a line ending or turning at a station placed on a piece runs only to
   * it; absent where every entry runs its whole piece */
  windows?: number[];
  /** T-4034: per entry of the return run's path (`back`, else `path` backward), its track as `tracks` gives it */
  backTracks?: number[];
  /** T-4811: each run's track as the sim runs it, and where trains carry on forward at a run's end (`TrackApi.line_run_rows`, `map/runRows.ts`); absent for a bus, a ferry or a line not running */
  runRows?: RunRows;
  /** T-3348: the return run's stations, first stop to last, where one is a platform beside the
   * line's own stop on the return run's track */
  backStops?: number[];
  /** run 0, per demand level: arrival at each stop from the start, s */
  fromStart: number[][];
  stopS: [number[], number[]];
  /** high-speed trains (T-817) */
  fast: boolean;
  /** a line on tram track (T-2926) */
  tram: boolean;
  /** its share of the upkeep of the track and stations it uses, US$M a game day (T-867), its hidden twin's with it */
  upkeep: number;
  /** per stretch between stops of run 0: top speed reached, the limit there (km/h), what sets
   * the limit (`TrackApi::line_stretch_speeds`, T-817) */
  stretchSpeeds: number[];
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
  /** T-4929: the rail line's waypoints, four numbers each: piece, slot, share along the piece, index (`TrackApi::line_vias`); absent for none */
  vias?: number[];
  /** T-4013: `[station, kind]` pairs, kind 1 boarding only, 2 getting off only (`TrackApi::line_stop_only`); absent for none */
  stopOnly?: number[];
  /** T-3962: the stops the track chip shows, flat (`TrackApi::line_stop_picks`); absent for none */
  stopPicks?: number[];
  /** T-2895: the player set its stop order by hand (`TrackApi::line_hand`) */
  hand: boolean;
  /** T-4896: on exact stops (`TrackApi::line_exact`), with its stops in running order, four numbers each (`TrackApi::line_visits`);
   * absent when not */
  exact?: { visits: number[] };
  /** a loop (`TrackApi::line_loop`, T-798): 0 none, 1 a circle, 2 a balloon */
  loopKind: number;
  /** T-2981: a loop that runs one way (`TrackApi::line_one_way`) */
  oneWay: boolean;
  /** T-3835: set both ways, it runs one way as one-way track takes it round (`TrackApi::line_one_way_by_track`) */
  oneWayByTrack: boolean;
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
  /** T-3333: the switch to run on both pairs of quad track is on: 1 it runs on both (its hidden twin runs the
   * other pair; the figures here are the whole line's), 2 on one pair for now
   * (`TrackApi::line_pairs`) */
  pairs?: 1 | 2;
  /** T-3333: a hidden twin, the line it runs the other pair for (`TrackApi::line_twin_of`) */
  twinOf?: number;
  /** T-3542: its trains an hour in each of the five periods, weekdays (`TrackApi::line_tph_by_period`) */
  tphP: number[];
  /** T-3542: the rows it sets its trains in (3, 4 or 5; `line_period_count`) and its own choice (0:
   * the game's; `line_periods_own`) */
  periods: number;
  periodsOwn: number;
  /** T-3542: the hours it splits its day at, five (`line_hours`), and whether they are its own
   * (`line_hours_own`) */
  hours: number[];
  hoursOwn: boolean;
  /** T-3542: a line of four or five rows: per row in the day's order its figures (`line_rows`), its
   * whole trains as set (`line_row_trains`), its headways (`line_row_headways`, absent on counts) and
   * its weekends (`line_row_weekend`) */
  rows?: { figs: number[]; set: number[]; auto?: number[]; weekend: number[] };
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
   * it follows roads) and `K_TRUNK` (4: the route up to it is on a trunk road) */
  kinds: number[];
  /** road length, m: the drawn length, times 1.2 on the straight stretches */
  roadM: number;
  /** the stops demand sees, in run 0's order: kind 0 an end, 1 a train station (`station` its
   * node), 2 a stop between, 3 where it crosses another bus route; `station` -1 for no station. Every
   * stop is on the route (T-2982); at a station `at` is the station's own longitude and latitude */
  stops: { id: number; x: number; y: number; lng: number; lat: number; kind: number; station: number; at?: [number, number] }[];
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
  /** T-2891: while `hand`, the stations the route can stop at, a stop or not */
  reach: { node: number; x: number; y: number; lng: number; lat: number }[];
  /** `route` and `street` as longitude, latitude pairs, flat */
  routeLL: number[];
  streetLL: number[];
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

/** T-2194: a ferry line's port as the tool sends it: a port the network has, or a new one (its landing
 * on the shore and its berth in the water, world metres) added before the line; `again`: the port at that
 * index of the list once more, a loop's closing port (T-2899) */
export type FerryPortIn = { node: number } | { x: number; y: number; bx: number; by: number; name: string } | { again: number };

/** Everything drawn, in local units (map/geo.ts). */
export interface ClockRender {
  /** T-1029: each edge's points (x, y, height m triples) on its own, in `ClockState.edges` order (in
   * the clock worker only: the same arrays while an edge is unchanged, never posted) */
  edgeParts?: Float32Array[];
  /** each edge's geometry speed limit km/h per segment, indexed as its vertices */
  edgeSpeedParts?: (Float32Array | undefined)[];
  /** keyframes (notes/T-040.md): phases (t, s, v, a), per profile (first, count, trip s, length
   * m), run 0 of each line resampled (x, y, local units), per line id (first sample, count,
   * length m, step m) */
  phases: Float32Array;
  meta: Float32Array;
  samples: Float32Array;
  lineTable: Float32Array;
  /** T-3966, in the clock worker only (never posted): each line's own table within `phases`, the same array while its
   * numbers are, so a line's tables are known unchanged when another's moved */
  tables?: ReadonlyMap<number, Float32Array>;
  /** T-4075, per sample and per bend point: `NetworkBuffers.sampleBend` and `bends` */
  sampleBend?: Float32Array;
  bends?: Float32Array;
}

/** A busy resource (SPEC 6.2: 75% and up), local units. `kind`: 0 track, 1 single track,
 * 2 platform, 3 terminus, 4 junction, 5 flat crossing, 6 a line turning on a through platform,
 * 7 track several lines share, 8 a turn across the other track (`Capacity::wire_kind` in
 * sim/src/track/capacity.rs; words in game/capacityKinds.ts). */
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

/** T-3803: the money record (the last one posted is `base`) as its changes (workers/valuePatch.ts), null when none */
export interface MoneyPatch {
  base: number;
  serial: number;
  patch: ValuePatch | null;
}

export interface ClockState {
  version: number;
  /** busy resources per demand period (T-3542: five, `PERIODS`; periods served by one slot share one array) */
  markers: CapacityMarker[][];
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
  /** T-4149: what the edits since the last state posted touched, the one list a reader patches by: the ids of the edges,
   * nodes and lines whose rows changed or are gone, the lines whose drawn run samples or bends differ from the last network
   * posted's (`paths`), and those whose phase tables may (`phases`). `all`: everything may have changed, the state or its
   * network posted whole (a load, an anchor move, `?patch=0`). */
  touched?: EditTouched;
  /** stations the player linked into one complex (T-197): node id pairs, flat */
  links: number[];
  /** T-4048: stations the player separated: node id pairs, flat */
  apart?: number[];
  /** T-3964: each stop node of a joined station after its first, with the first: node id pairs, flat */
  joins?: number[];
  /** the station buildings (T-2217, game/buildings.ts) */
  buildings?: BuildingInput[];
  /** T-4080: the named bus stops (`namedKeeps`); absent when none */
  keeps?: KeepInput[];
  /** the clock worker only: each node's station complex (0xffffffff none), for drawing one waiting
   * room and car park per complex (T-1528) */
  complexOf?: Uint32Array;
  /** the clock worker only: each of `buildings`' corners as lng, lat pairs, for drawing them (T-2219) */
  buildingLL?: number[][];
  render: ClockRender;
  /** where two tracks cross at one height (T-629), 5 numbers each: x, y (local units), kind (0
   * flat, 1 bad, 2 flat with a line on one of its tracks only: T-2761), level, built (1 when both tracks are) */
  crossings?: Float32Array;
  /** T-1966: the flat crossings and crossing junction moves trains are held at on screen
   * (`TrackApi.guard_conflicts`) */
  conflicts?: Float64Array;
  /** T-3202: the two-way single-track stretches trains of opposite directions keep off together on
   * screen (`TrackApi.guard_singles`) */
  singles?: Float64Array;
  /** T-3955: the single-lead links drawn close in (`TrackApi.track_rows`), 6 numbers each: node, the piece it runs
   * along, its end there (0 a, 1 b), the offsets (m, left of a to b) of the track it leaves at the node and the one
   * it reaches, the single track's piece */
  leads?: Float32Array;
  /** T-3297: the running side, false where trains keep left (`TrackApi.right_hand`); absent: right */
  rightHand?: boolean;
  /** T-4774: the game has a piece of 3 or more tracks, so the station bar shows its track count; absent: as last posted */
  wide?: boolean;
  /** absent as posted when `moneyPatch` carries it: the client puts it back before anything reads the state */
  money?: MoneyState;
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
  /** the draw anchor its local units are relative to (T-307, map/geo.ts) */
  anchor?: { lng: number; lat: number; version: number };
}

/** T-3844: what a paid edit paid for, so its money lands in that region when the world shows no change
 * (a stop click's new trains: the line; an upgrade on a built station: the station; a rebuilt piece: the edge) */
export type PaidFor = { line?: number; nodes?: number[]; edges?: number[] };

/** T-4145: a station's box drawn ahead of the network: the station tool's ghost (`tk.lastBox`): its node in local units,
 * the track leaving it each way (local polylines from the node), local units a metre, platform metres, which side of
 * single track (0 both), tram, a one-track station's box centred; built: drawn as built, else as blueprint; span: over which
 * tracks of a piece of 3 or more (T-4857) */
export interface StationBox { lx: number; ly: number; ways: ArrayLike<number>[]; perM: number; plat: number; side: number; tram: boolean; mid?: boolean; built?: boolean; span?: PlatformSpan | null }
/** T-4145: how an edge is drawn ahead: built (blueprint no more), switched off or on, its level at each end, its track count */
export interface EdgeLook {
  built?: boolean; off?: boolean; level?: [number, number]; tracks?: number;
  /** T-4148: the track type, as the track model numbers it (0 rail, 1 high speed, 2 street tram, 3 tram, 4 busway) */
  kind?: 0 | 1 | 2 | 3 | 4;
  /** T-4148: one-way single track's way, as the track model stores it (0 the run's own, 1 a to b, 2 b to a, 3 both) */
  oneWay?: 0 | 1 | 2 | 3;
  /** the edge's end nodes, a and b, with `oneWay` (its chevrons are laid in runs of joined pieces) */
  ends?: [number, number];
}
/** T-4148: a new piece of track the edit made, drawn as blueprint until the network holds it: the edge's points in local
 * units (x, y, z each) */
export interface NewPiece { edge: number; pts: Float32Array; tracks: number; kind: number }
/** T-4214 stage C: the records the edits since the last state read touched, as the model has them right after an edit
 * (workers/clockPatch.ts): rows as the next state's, each live edge's points in local units at draw anchor `anchor`
 * (its version), and the ids gone. The page patches the map its tools click on with it until the next state. */
/** `lines`: the paths of lines whose path the edits moved (a station on their track splits an edge), as their rows have them */
export interface MapPatch { edges: ClockEdge[]; nodes: ClockNode[]; goneEdges: number[]; goneNodes: number[]; pts: Float32Array[]; anchor: number; lines?: PatchLine[] }
export interface PatchLine { id: number; path: number[]; planPath?: number[]; back?: number[] }
/** T-4145: what an applied edit changed, as the page draws it (ids are the ones drawn now unless said); every part optional */
export interface EditWord {
  /** a rail line's strokes now draw these edges (its plan's path and its return run's); null: the line is gone */
  lines?: { line: number; edges: Uint32Array | null }[];
  /** edges not drawn (their track and the line strokes on them) until the next network */
  hideEdges?: number[];
  /** edges drawn with this look: their network strokes redrawn from the same segments, the look changed */
  edges?: ({ edge: number } & EdgeLook)[];
  /** station node ids not drawn */
  hideStations?: number[];
  stations?: StationBox[];
  /** T-4148: track the edit added (Double up's pair), drawn as blueprint */
  pieces?: NewPiece[];
  /** a line's colour, 0-255 */
  colours?: { line: number; rgb: [number, number, number] }[];
  /** what the edit cost, in the cash's units (0: nothing, in place of a price guessed at the click) */
  charge?: number;
  /** T-4181: an undo right after takes back less than this edit, or nothing: none is drawn at that undo's click */
  noUndo?: true;
}

export type FromClock =
  | { kind: "ready"; initMs: number; frame: FrameSpec }
  /** an edit's answer; `issues` are the track model's problem kinds (`TrackApi.issue_kinds`);
   * `ms`: the worker's time on the edit by step (T-229, for `?debug=1`); `node` after addBuilding: the building's id */
  /** T-4145: an edit applied, sent before anything else it sends (rows, state, answer): what the map and panels can
   * show of it until the first network (or rows) after this message (notes/T-4145.md) */
  /** T-4214: a change outside an edit, with the clickable map's patch when it can be patched: stations named after their
   * edit (`stationName`), ground that re-priced track the page holds patched (T-4506, clockPatch.ts `patchOutside`) */
  | { kind: "outside"; patch?: MapPatch }
  | {
      kind: "applied";
      seq: number;
      word: EditWord;
      /** T-4170: no network follows (a service edit, a rename, a fare or loan edit) */
      noNet?: true;
      /** T-4214: the clickable map's patch, when the edit can be patched */
      patch?: MapPatch;
    }
  | {
      kind: "edited";
      seq: number;
      ok: boolean;
      issues: string[];
      charge: number;
      line?: number;
      node?: number;
      paid?: PaidFor;
      skipped?: number;
      picked?: number[];
      ms?: Record<string, number>;
      early?: boolean;
      held?: Float32Array[];
      /** T-1447: a pasteClip's `TrackApi.last_paste` */
      pasted?: number[];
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
       * charged (T-1270, `TrackApi.preview_ground`), over water (T-1887), then the roads it crosses
       * at ground level, weighted, and their price in US$M (T-1929) */
      ground?: number[];
      issues: string[];
      /** per vertex: x, y (local units; the middle of its curve), radius m (0 = no arc), speed
       * limit km/h */
      verts: Float64Array;
      /** x, y (local units), height m */
      pts: Float32Array;
      /** Geometry km/h per consecutive point pair, for a route/edge preview. */
      speeds?: Float32Array;
      /** T-3134: its track per segment, as `speeds`: 0 single, 255 double */
      lanes?: Uint8Array;
      /** T-4776, T-4865: the tracks of the one piece a route lays, where 3 or more or a double with custom spacing (`TrackApi::route_tracks`) */
      tracks?: number;
      /** T-4865: the track spacing of the route where not 4 m (`TrackApi::route_pitch`) */
      spacing?: number;
      /** T-3134: a node drag's track per part: 0 single, 255 double */
      partLanes?: Uint8Array;
      /** T-3137: a route's `TrackApi::route_joins`: the track of double track its start and end join (0 none, 1
       * left, 2 right, looking out from that end along the route; T-4067: 3 linked to the track at the end's join
       * point), then per piece in order drawn its way (0 both, 1 along the drawing, 2 against) */
      joins?: Uint8Array;
      /** several alignments (a node drag moves every edge there, T-093): where each starts in
       * `pts`, in triples, and the end; absent = one */
      parts?: Uint32Array;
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
   * the terminal or leaves service, T-206); `nexts`, per trip, the departure - epoch its train
   * takes next (the other run's trip drawn from then), NaN when it leaves service (T-245); `board`, once demand's riders are known: that hour of the boarding account, lined up with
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
  | { kind: "diagramGraph"; graphs: DiagramGraph[]; ms: number; cut?: boolean; whole?: DiagramGraph[] }
  /** money changed without a network change (an hour settled, fares set) */
  | { kind: "money"; money?: MoneyState; moneySerial?: number; moneyPatch?: MoneyPatch; checkMoney?: MoneyState }
  /** T-284: the cash and today's ledger as fares land and running costs drain, several times a wall
   * second while the clock runs; the rest of MoneyState comes with "money" when an hour turns */
  | { kind: "cash"; cash: number; today: MoneyState["ledger"][number]; hour: HourLedger; regions: RegionNow }
  /** T-4272: trains bought for a click's services once they were worked out, after its answer: what they cost, US$M, and
   * what they were ("train" when of several kinds), for the page's notice */
  | { kind: "trainsBought"; cost: number; vehicle: import("../game/vehicle").Vehicle }
  /** a game was loaded or started (`from`), at game time `clock`; a failed import says why in
   * `error` and changes nothing;
   * `frame`: the game now in the worker; `converted`: its save was in an older frame and was
   * converted to the world's on the way in (T-308); `game` counts the worker's loads: the stamp of the game now in
   * hand (T-715, T-3734), which "clock", "money", "saveSlots" and stop edits carry; `slot`, the
   * slot the game goes into (a file's new slot is made active only after this message, T-2552) */
  // (`reason` "rebuilt", T-2848: the same game, on a model rebuilt after a panic)
  | { kind: "loaded"; from: "autosave" | "file" | "new"; clock: number; frame: FrameSpec; error?: string; why?: string; converted?: boolean; game: number; slot?: string; reason?: "rebuilt" }
  /** T-3773: the game the page started with did not open (`error` a message key or text, `why` a panic's): the worker
   * holds no slot and the page goes to the start menu. `slot`: the saved game's slot, `from` what was opened, `name` it */
  | { kind: "openFailed"; from: "slot" | "file" | "restore" | "view" | "new"; slot?: string; name: string; error: string; why?: string }
  /** T-1196: "leave" done (the page may reload), or why the game in hand could not be saved */
  | { kind: "left"; error?: string }
  /** T-889: a save being loaded: its built stations' x, y in `frame`, before its network is worked out;
   * `fine` (T-1223), `built` (T-2153): the save's `demandFine` and `demandBuilt`, null where it has none;
   * `home` (T-2395): the save's home, where the camera goes in place of the stations' fit */
  | { kind: "stationsAhead"; frame: FrameSpec; xy: Float64Array; fine: string[] | null; built: string[][] | null; home?: string }
  /** T-1539: the save being loaded: the key of its network's inputs (demandCache.ts `saveNetKey`) */
  | { kind: "netAhead"; key: string }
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
  /** T-729: the opened zones of the game in hand, sent before its snapshot; null for a save from
   * before T-729; `start`, its start zone (T-728), whose realm shows (T-975) */
  | { kind: "opened"; zones: string[] | null; start?: string }
  /** T-1813: the loaded game's hand order of lines and of stations, sent with "opened" */
  | { kind: "listOrder"; lines: number[]; stations: number[] }
  /** T-3319: the game's line shapes (`SaveHeader.shapes`), sent with "opened" and after a new line or a copy */
  | { kind: "lineShapes"; shapes: Record<string, LineShape> }
  /** T-3543: the game's new-line headways (`SaveHeader.newHeadway`), sent with "opened" */
  | { kind: "newHeadway"; seconds: import("./saveFile").NewHeadways }
  /** T-3420: the game's hidden lines (`SaveHeader.hidden`), sent with "opened" and after a new line takes a hidden one's id */
  | { kind: "hiddenLines"; lines: string[] }
  /** T-3409: the game's schematic cities, on a load */
  | { kind: "diagramCities"; cities: string[] }
  /** T-2395: the home of the game in hand (`SaveHeader.home`), sent with "opened" */
  | { kind: "home"; home: string | null }
  /** the save file, for the player to keep: `bytes` for a share, else in `parts` (T-3869: never one buffer); `error`
   * (a message key) when it could not be made */
  | { kind: "exported"; bytes?: Uint8Array; parts?: Uint8Array[]; day: number; share?: true; error?: string }
  /** T-1447: "copyTo" stored its clip (`ok`); `left`: picked pieces and stations left out of it */
  | { kind: "copied"; seq: number; ok: boolean; left: number }
  /** T-3869: a save found no memory: the page replaces its demand workers, giving back what they hold, and answers
   * "roomMade" */
  | { kind: "room" }
  /** a station placement's check (T-311): `issues` as an edit's; `cost` what it adds to the
   * blueprint, US$M */
  | { kind: "stationCheck"; seq: number; ok: boolean; issues: string[]; cost: number; /** T-3963: `TrackApi::station_pick`, its ends in local units */ pick?: number[] }
  /** a query's answer, in the track model's flat layout (pack metres); `ms`, the worker's own time for it (T-3801) */
  | { kind: "answer"; seq: number; data: Float64Array; ms?: number }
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
  | { kind: "saveSlots"; slots: SaveSlot[]; active: string; game: number; writable: boolean; at: number; reason?: string; error?: string; backups: SlotBackup[]; viewing?: SaveSlot }
  | { kind: "error"; message: string }
  /** T-988: the server refused the session's token (the main thread signs out) */
  | { kind: "accountGone" }
  /** T-1007: the track model panicked and was rebuilt from the game's last edit (or, `down`, could
   * not be: the player is asked to reload). `detail` is for the console, `notice` for the player. */
  | { kind: "recovered"; detail: string; notice: string; down?: boolean }
  /** an edit, save or download asked of a track model that is down: the player is told again */
  | { kind: "refused"; notice: string }
  /** T-950: the worker's start (its WASM, the first game) threw; no game will come. `storage` (T-2703):
   * the saved game could not be read, and was left as it is */
  | { kind: "failed"; error: string; storage?: boolean }
  /** T-2710: the worker's script has loaded, its first message */
  | { kind: "booted" }
  /** T-4072: the game load's step in the worker (a wait, by name), for a report on a load that never ends */
  | { kind: "loadStep"; step: string };

// ---------- the network as demand sees it (T-025 -> T-026) ----------

/**
 * The service demand runs on: what a passenger can ride. Built by the clock worker after every
 * service change (SPEC 6.5: a line's stops or frequency, a line starting or stopping running, or
 * a station-to-station time moving 5 s or more), debounced ~0.5 s, and delivered on the main
 * thread through `onNetworkSnapshot` in workers/clockClient.ts (the newest one is also in the
 * `networkSnapshot` signal there). notes/T-025.md.
 *
 * Only what carries trains is in it: constructed stations, and lines whose every edge and stop
 * is constructed (a line planned over blueprint track is left out until it runs).
 */
export interface NetworkSnapshot {
  /** increases with every snapshot; a newer one replaces an older one */
  version: number;
  city: string;
  /** the frame the stations' x, y are in (T-125): the loaded game's */
  frame: FrameSpec;
  stations: SnapshotStation[];
  lines: SnapshotLine[];
  /** The player's fare curve (game/fareCurve.ts): its first stretch as a base and rate, and its nodes. */
  fare?: { base: number; perKm: number; nodes?: [number, number][]; scales?: Record<string, number>; byCity?: boolean; cityScales?: Record<string, number>; zones?: FareArea[] };
  /** station pairs joined by a passage (T-1281), node ids; absent when there are none */
  passages?: [number, number][];
  /** T-4048: station pairs the player separated, node ids; absent when there are none */
  apart?: [number, number][];
}

export interface SnapshotStation {
  /** the track model's node id; stable while the station exists */
  id: number;
  name: string;
  /** world metres east and north of the frame's origin (the snapshot's `frame`, game/frame.ts) */
  x: number;
  y: number;
  level: Level;
  /** platform length, m */
  platform: number;
  /** its station complex among the snapshot's stations (T-161, game/complexes.ts with the
   * player's links): stations with the same number are one complex, and demand lets riders change
   * between any two of them on foot. Absent in snapshots made before T-161: no complexes. */
  complex?: number;
  /** its upgrades, `UPGRADE` bits (T-1281), only where it has any */
  upgrades?: number;
  /** T-3740: its fare zone's code (game/fareZones.ts), only where it has one and the fares have areas */
  fare?: number;
  /** T-1464: a bus stop that is no station (id from `bus::STOP_ID_BASE` up, platform 0), reached
   * only through its line's corridor (`SnapshotLine.catches`) */
  bus?: true;
  /** T-4041: a tram stop on street track at ground, where a trip pays no boarding cost */
  street?: true;
}

export interface SnapshotLine {
  /** the track model's line id; stable while the line exists */
  id: number;
  name: string;
  /** station ids in order, first to last (run 0); run 1 is the same stops reversed */
  stops: number[];
  /** T-3348: run 1's stations in `stops` order, where a stop's way back is at a platform beside it
   * (`TrackApi.line_back_stops`, one-way track); absent where every stop is the same both ways */
  backStops?: number[];
  /** T-3335: a hidden quad-track share/twin, the line it belongs to (`TrackApi.line_twin_of`) */
  twinOf?: number;
  /** trains an hour in each demand period (`PERIODS`, T-3542; SPEC 6.3) */
  tph: number[];
  /**
   * Per run (0 = stops in order, 1 = reversed), per demand period (`PERIODS`, T-3542):
   * seconds from leaving stop i to arriving at stop i + 1, capacity holds on the way included.
   * `hopS[run][period].length === stops.length - 1`; run 1's hops are in its own travel order.
   */
  hopS: number[][][];
  /** Actual track km per segment, in each run's travel order. Legacy snapshots omit it. */
  hopKm?: number[][];
  /** T-1626: high-speed trains, whose fares are times the high-speed multiplier */
  fast?: boolean;
  /** T-3758: its rides pay the distance fare where the game has fare zones; only while the fares have areas */
  fareDist?: boolean;
  /** T-3758: per run and hop (as `hopKm`), the fare zone codes of the stations it passes without stopping; only
   * while the fares have areas and some hop passes a station with a zone */
  passFares?: number[][][];
  /** T-2195: a ferry line, whose fares are times the ferry multiplier; its stops are ports */
  ferry?: boolean;
  /** T-3892: a ferry line's boat size when other than Medium (1), whose multiplier its fares take */
  boat?: 0 | 2;
  /** T-3915: a bus line on BRT, whose fares take the BRT multiplier in place of the bus one */
  brt?: boolean;
  /** T-2926: a line on tram track (`DemandApi.set_tram_lines`) */
  tram?: boolean;
  /** dwell at each stop, s, per run and period, in the run's own stop order (0 at both ends) */
  dwellS: number[][][];
  /** layover at each end, s */
  turnaroundS: number;
  /** a circle line (T-798): its last stop is its first and trains ride on round, standing this
   * long there, s; absent otherwise */
  wrapS?: number;
  /** cars per train (20 m each); a bus line's 0.5, its 80 riders at crush; a ferry line's its boat's (1, 2 or 8,
   * sim `ferry::Boat::cars`) */
  cars: number;
  /** T-1464, a bus line: per stop, the stretch of route whose homes walk to the route and ride
   * from that stop, x, y flat in the snapshot's frame (empty at a station) */
  catches?: number[][];
  /** T-842: per period, run and stop (`[(period * 2 + run) * n + k]`, each run's stops in its
   * travel order), the share of the period's riders there with a train due within their tolerance
   * (`TrackApi.line_span`); absent when it is 1 everywhere */
  span?: number[];
  /** T-4514: per period, run and stop as `span`, the factor on the evenly spaced wait of the shared stretch the stop
   * leaves on (`TrackApi.shared_gaps`: the real gaps between its lines' departures); absent when it is 1 everywhere */
  gaps?: number[];
}

// ---------- demand workers: a small pool per city (T-026), later one long-distance ----------
// Their messages are in workers/demandProtocol.ts; the main thread hands them each
// NetworkSnapshot through `submitNetwork` in workers/demandClient.ts. notes/T-026.md.

export type { DemandNetwork, FromDemand, ToDemand } from "./demandProtocol";
