// Inspector query dispatch extracted from workers/clock.worker.ts (T-5109).
import type { TrackApi } from "../wasm/track/sim";
import { foldRows, foldX } from "../game/frame";
import { trainTypeCode } from "../game/trainTypes";
import { packStationUpgradeCost, packUpgradeCosts } from "../game/upgrades";
import { lineProfile, type WaterDepth } from "./lineProfile";
import type { HoverEdit, ToClock } from "./protocol";
import { busQuoteLL } from "./clockDemand";
import { addTrackAnswer, buildingQuoteAnswer, rebuildQuoteAnswer } from "./clockEdits";
import { fetchWater, fetchWaterDepth, quoteGroundIn, WaterRaster, zonesOfPoints } from "./clockGround";
import { linesPeriods, pastFares, today } from "./clockMoney";
import { cs, editWaitsBehind, messageWaitsBehind, packLngLat, send, worldXY } from "./clockState";
import { LINE_PT_STRIDE, LINE_STRIDE, packed, pathTail } from "./railPolylines";
import { signsWork, underSign } from "./stopSign";

type QueryMsg = Extract<ToClock, { kind: "query" }>;
type SyncQuery = Exclude<QueryMsg["q"], { what: "lineProfile" }>;
type QueryHandlers = {
  [W in SyncQuery["what"]]: (a: TrackApi, q: Extract<SyncQuery, { what: W }>) => Float64Array;
};

function tailToWorld(data: Float64Array, prefix: number): Float64Array {
  const tail = pathTail(data, prefix);
  if (!tail || !tail.rows.length) return data;
  const rows = tail.rows, p = packed(rows, LINE_STRIDE, LINE_PT_STRIDE);
  for (let i = p.pt(0); i + 1 < rows.length; i += LINE_PT_STRIDE) {
    const [x, y] = worldXY(rows[i], rows[i + 1]);
    rows[i] = x;
    rows[i + 1] = y;
  }
  return data;
}

/** The dry run of the call `applyInner` makes for `op`. */
function editPath(a: TrackApi, op: HoverEdit): Float64Array {
  switch (op.op) {
    case "toggleStop": return a.click_path(op.line, op.station);
    case "linePlace": return "edge" in op ? a.via_path(op.line, op.edge, op.slot, op.at) : a.place_path(op.line, op.out);
  }
}

/** `station_picture` (game/stationPicture.ts reads it) with each track's place in -180 to 180. */
export function stationPicture(a: TrackApi, node: number): Float64Array {
  const d = new Float64Array(a.station_picture(node));
  for (let g = 0, k = 2; g < d[1]; g++) {
    const n = d[k + 4];
    k += 5;
    for (let i = 0; i < n; i++, k += 11 + d[k + 7]) d[k + 4] = foldX(d[k + 4]);
  }
  return d;
}

/** `line_marks` the same. */
function lineMarks(a: TrackApi, line: number): Float64Array {
  const d = a.line_marks(line);
  for (let i = 0; i + 5 < d.length; i += 6 + d[i + 5]) d[i + 3] = foldX(d[i + 3]);
  return d;
}

const QUERY_HANDLERS: QueryHandlers = {
  trackReach: (a, q) => Float64Array.from(a.track_reach(q.edge, q.slot, q.at)),
  editPath: (a, q) => tailToWorld(editPath(a, q.op), 3),
  stopTiers: (a, q) => a.stop_tiers(q.line),
  markerTiers: (a, q) => a.marker_tiers(q.line),
  loopTiers: (a, q) => a.loop_tiers(q.line),
  linePlatformsAgainst: (a, q) => a.line_platforms_against(q.line),
  linePlatforms: (a, q) => a.line_platforms(q.line),
  linePlatformUsers: (a, q) => new Float64Array(a.line_platform_users(q.line)),
  linePlatformVisits: (a, q) => new Float64Array(a.line_platform_visits(q.line)),
  platformReach: (a, q) => {
    const d = a.platform_reach_at(q.line, q.station, q.side, q.place, !!q.path);
    return q.path ? tailToWorld(d, 6) : d;
  },
  routeFaults: (a, q) => a.route_faults(new Uint32Array(q.lines), new Uint32Array(q.stations)),
  lineDetours: (a, q) => a.line_detours(q.line),
  passedStations: (a, q) => a.passed_stations(q.line),
  droppableCrossovers: (a, q) => new Float64Array(a.droppable_crossovers(q.line)).map((v, i) => (i % 3 === 1 ? foldX(v) : v)),
  junction: (a, q) => a.junction_info(q.node),
  edgePis: (a, q) => {
    // (three places a corner, `parseEdgePis`; all by the first corner's side of the world)
    const d = a.edge_pis(q.edge), first = d[0];
    foldRows(d, 9, 0, undefined, true);
    if (d[0] !== first) for (const at of [5, 7]) for (let k = at; k < d.length; k += 9) d[k] = Math.round((d[k] + (d[0] - first)) * 1000) * 0.001;
    return d;
  },
  flyover: (a, q) => new Float64Array([a.flyover_cost(q.node)]),
  upgradeCosts: (a, q) => packUpgradeCosts(q.nodes, q.bit, (n, b) => a.station_upgrade_cost(n, b), (n) => a.station_passing_state(n)),
  // T-3964: the station panel's platform picture (`TrackApi.station_picture`)
  stationPicture: (a, q) => stationPicture(a, q.node),
  // T-3982: Copy layout (`TrackApi.station_layout`)
  stationLayout: (a, q) => new Float64Array(a.station_layout(q.node)),
  upgradeCost: (a, q) => packStationUpgradeCost(q.node, (n, b) => a.station_upgrade_cost(n, b), (n) => a.station_passing_state(n)),
  terminalWhys: (a, q) => a.terminal_whys(new Uint32Array(q.nodes), new Uint32Array(q.lines)),
  platformCost: (a, q) => new Float64Array(a.platform_cost(new Uint32Array(q.nodes), q.platform)),
  addTrack: (_a, q) => addTrackAnswer(q.edges, q.side, q.station),
  oneWays: (a, q) => new Float64Array(a.oneway_effects_many(new Uint32Array(q.edges), new Uint8Array(q.dirs))),
  oneWayReach: (a, q) => new Float64Array(a.oneway_reach(new Uint32Array(q.edges))),
  trackWays: (a, q) => new Float64Array(a.track_way_effects(new Uint32Array(q.edges), new Uint8Array(q.slots), new Uint8Array(q.ways))),
  trackWayReach: (a, q) => new Float64Array(a.track_way_reach(new Uint32Array(q.edges), new Uint8Array(q.slots))),
  agreedWays: (a, q) => new Float64Array(a.agreed_ways(new Uint32Array(q.edges), new Uint8Array(q.slots))),
  traceTrack: (a, q) => new Float64Array(a.trace_track(q.edge, q.slot)),
  lineAccount: (a, q) => a.line_account(q.line, q.day),
  linePeriods: (a, q) => a.line_periods(q.line, q.day),
  lineAlight: (a, q) => a.line_alight(q.line, q.run, q.dep),
  lineCrowdingDetail: (a, q) => a.line_crowding_detail(q.line, q.day),
  linesPeriods: (a, q) => linesPeriods(a, q.lines, q.day),
  today: () => today(),
  pastFares: () => pastFares(),
  lineHeld: (a, q) => (q.weekend ? a.line_row_limits_rest(q.line) : a.line_row_held(q.line)),
  lineNudges: (a, q) => a.line_nudges(q.line, !!q.weekend),
  lineMoveCount: (a, q) => Float64Array.of(a.line_move_count(q.line)),
  lineAutospace: (a, q) => Float64Array.of(a.line_autospace(q.line) ? 1 : 0),
  fasterLines: (a, q) => new Float64Array(a.faster_lines(trainTypeCode(q.from), trainTypeCode(q.to))),
  lineTypesCars: (a, q) => new Float64Array(a.line_types_cars(new Uint32Array(q.lines), trainTypeCode(q.type))),
  lineDaily: (a, q) => a.line_daily_deps(q.line, !!q.weekend),
  trainRoom: (a, q) => a.train_room(q.line, q.run, q.dep),
  lineMarks: (a, q) => lineMarks(a, q.line),
  lineStopPicks: (a, q) => a.line_stop_picks(q.line),
  lineRelated: (a, q) => a.line_related(q.line),
  // T-2603: the line's timetable and chart, `TRIP_STRIDE` numbers a trip (`TrackApi.line_trips`, ui/inspector/lineTrips.ts)
  lineTrips: (a, q) => a.line_trips(q.line, q.t0, q.t1),
  // T-3346: a station's departures board, three numbers a departure (`TrackApi.station_departures`)
  stationDeps: (a, q) => a.station_departures(q.line, q.node, q.t0, q.t1),
  // T-3780: station or complex timetable across all running lines (`TrackApi.station_timetable`)
  stationTimetable: (a, q) => a.station_timetable(new Uint32Array(q.nodes), q.t0, q.t1),
  // T-3780: scheduled departure counts by mode (`TrackApi.station_departure_counts`)
  stationDepCounts: (a, q) => a.station_departure_counts(new Uint32Array(q.nodes), q.t0, q.t1),
  // T-4515: the wait at a stop on a shared stretch, for the board (`TrackApi.station_wait`)
  stationWait: (a, q) => a.station_wait(q.line, q.node, q.q),
  removal: (a, q) =>
    new Float64Array(
      q.take
        ? a.pick_removal_report(new Uint32Array(q.edges), new Uint8Array(q.slots ?? []), new Uint32Array(q.stations))
        : a.removal_report(new Uint32Array(q.edges), new Uint8Array(q.slots ?? []), new Uint32Array(q.parts ?? []), new Uint32Array(q.stations), q.at ?? 0xffffffff),
    ),
  outerTrack: (a, q) => a.outer_track_report(new Uint32Array(q.edges), q.side),
  pickStations: (a, q) => {
    const e = new Uint32Array(q.edges), s = new Uint8Array(q.slots ?? []);
    const gone = a.pick_stations(e, s), partial = a.pick_partial_stations(e, s);
    return new Float64Array([gone.length, ...gone, ...partial]);
  },
  // T-7763: per-piece delete stretches (red spans, metres, parts, keeping stations) for the delete tool
  deleteStretches: (a, q) => a.delete_stretches(new Uint32Array(q.edges)),
  busStopTry: (a, q) => {
    if (q.turn) return Float64Array.of(a.bus_stop_turn(q.line, q.x, q.y));
    const st = q.station ?? 0xffffffff;
    const at = (d: Float64Array) => (d.length < 3 ? [] : [d[0], foldX(d[1]), d[2], ...packLngLat(d[1], d[2])]);
    const click = at(a.bus_stop_try(q.line, q.x, q.y, !!q.exact, st));
    return new Float64Array(click.length ? [...click, ...at(a.bus_stop_shift_try(q.line, q.x, q.y, !!q.exact, st, q.toward ?? 0))] : []);
  },
  busQuote: (a, q) => busQuoteLL(a, q.line, q.route),
  rebuildQuote: (_a, q) => rebuildQuoteAnswer(q.edges, q.stations, q.level, q.kind),
  blueprintQuote: (a) => new Float64Array([+quoteGroundIn(), ...a.blueprint_quote()]),
  blueprintPieces: (a) => Float64Array.from(a.blueprint_piece_costs()),
  movePlanGroups: (a) => Float64Array.from(a.move_plan_groups()),
  constructCost: (a, { target }) => {
    switch (target.kind) {
      case "line": return Float64Array.of(+quoteGroundIn(a.line_ground(target.id)), ...a.line_costs(target.id), ...a.line_plan_info(target.id));
      case "pick": {
        const edges = Uint32Array.from(target.edges);
        const stations = Uint32Array.from(target.stations);
        const ready = quoteGroundIn(a.selection_ground(edges, stations));
        const cost = a.construct_cost(edges, stations);
        return cost === undefined ? new Float64Array() : Float64Array.of(+ready, cost);
      }
      case "move": return Float64Array.of(+quoteGroundIn(a.move_group_ground(target.id)), a.move_plan_group_cost(target.id));
    }
  },
  buildingQuote: (_a, q) => buildingQuoteAnswer(q.id, q.corners),
  lineWaits: (a, q) => a.line_waits_in(q.line, q.period),
  lineDelays: (a, q) => a.line_delays_in(q.line, q.period),
  lineFollowSegments: (a, q) => a.line_follow_segments(q.line, q.period, q.weekend),
};

/** What `ask` gives; null where the page called it off by its sign at `url` meanwhile. */
function unlessCalledOff(api: TrackApi, url: string, ask: () => Float64Array): Float64Array | null {
  const { out, off } = underSign(api, url, ask);
  return off ? null : out;
}

export async function handleQuery(msg: QueryMsg) {
  const q = msg.q;
  const hover = q.what === "editPath" || q.what === "platformReach";
  const skip = () => send({ kind: "answer", seq: msg.seq, skipped: true, data: new Float64Array(0) });
  if (msg.sign && await editWaitsBehind()) return skip();
  const a = cs.api!;
  if (q.what === "lineProfile") {
    // T-2734: worked between the other messages, and answered when done
    const seq = msg.seq;
    const masksUnder = async (xy: number[]) => (await Promise.all(zonesOfPoints(xy).map(async (id) => {
      const [m, depth] = await Promise.all([fetchWater(id).catch(() => null), fetchWaterDepth(id).catch(() => null)]);
      return m && { ...m, depth: depth ?? undefined };
    }))).filter((m): m is WaterRaster & { depth: WaterDepth | undefined } => !!m);
    void lineProfile(a, q.line, packLngLat, () => cs.api === a, masksUnder).catch(() => new Float64Array(0))
      .then((data) => send({ kind: "answer", seq, data }, [data.buffer]));
    return;
  }
  const fn = QUERY_HANDLERS[q.what] as (api: TrackApi, q: SyncQuery) => Float64Array;
  let ms = 0;
  for (;;) {
    const t0 = performance.now(), api = cs.api!;
    const data = msg.sign && signsWork() ? unlessCalledOff(api, msg.sign, () => fn(api, q)) : fn(api, q);
    ms += performance.now() - t0;
    if (!data) return skip();
    if (!hover || !api.pointer_paused()) return send({ kind: "answer", seq: msg.seq, data, ms }, [data.buffer]);
    // The track model keeps what a paused hover worked out, so the next call goes on from there.
    // (no model: a timer's panic took it, and its repair waits in the queue)
    if (await messageWaitsBehind() || !cs.api) return skip();
  }
}
