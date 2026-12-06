// Inspector query dispatch extracted from workers/clock.worker.ts (T-5109).
import type { TrackApi } from "../wasm/track/sim";
import { UPGRADE, UPGRADE_BITS } from "../game/upgrades";
import { lineProfile } from "./lineProfile";
import type { ToClock } from "./protocol";
import { busQuoteLL, complexOfNodes } from "./clockDemand";
import { addTrackAnswer, buildingQuoteAnswer, partsAtAnswer, rebuildQuoteAnswer, removalSpansAnswer } from "./clockEdits";
import { fetchWater, WaterRaster, zonesOfPoints } from "./clockGround";
import { linesPeriods, today } from "./clockMoney";
import { cs, packLngLat, send } from "./clockState";

type QueryMsg = Extract<ToClock, { kind: "query" }>;
type SyncQuery = Exclude<QueryMsg["q"], { what: "lineProfile" }>;
type QueryHandlers = {
  [W in SyncQuery["what"]]: (a: TrackApi, q: Extract<SyncQuery, { what: W }>) => Float64Array;
};

const QUERY_HANDLERS: QueryHandlers = {
  insertStop: (a, q) => a.insert_stop(q.line, q.station),
  clickPath: (a, q) => a.click_path(q.line, q.station),
  stopTiers: (a, q) => a.stop_tiers(q.line),
  linePlatforms: (a, q) => a.line_platforms(q.line),
  linePlatformUsers: (a, q) => new Float64Array(a.line_platform_users(q.line)),
  platformReach: (a, q) => new Float64Array(a.platform_reach(q.line, q.station)),
  stopGap: (a, q) => a.stop_gap(q.line, q.station),
  passedStations: (a, q) => a.passed_stations(q.line),
  orderGaps: (a, q) => a.order_gaps(q.line, q.from),
  junction: (a, q) => a.junction_info(q.node),
  edgePis: (a, q) => a.edge_pis(q.edge),
  flyover: (a, q) => new Float64Array([a.flyover_cost(q.node)]),
  upgradeCosts: (a, q) => new Float64Array(q.nodes.map((n) => a.station_upgrade_cost(n, q.bit))),
  // T-3964: the station panel's platform picture (`TrackApi.station_picture`)
  stationPicture: (a, q) => new Float64Array(a.station_picture(q.node)),
  // T-3982: Copy layout (`TrackApi.station_layout`)
  stationLayout: (a, q) => new Float64Array(a.station_layout(q.node)),
  upgradeCost: (a, q) => {
    const ps = a.station_passing_state(q.node);
    return new Float64Array([...UPGRADE_BITS.map((b) => (b === UPGRADE.passing && ps > 0 ? 0 : a.station_upgrade_cost(q.node, b))), ps]);
  },
  platformCost: (a, q) => new Float64Array([a.platform_cost(new Uint32Array(q.nodes), q.platform)]),
  addTrack: (_a, q) => addTrackAnswer(q.edges, q.side),
  oneWays: (a, q) => new Float64Array(a.oneway_effects_many(new Uint32Array(q.edges), new Uint8Array(q.dirs))),
  oneWayReach: (a, q) => new Float64Array(a.oneway_reach(new Uint32Array(q.edges))),
  trackWays: (a, q) => new Float64Array(a.track_way_effects(new Uint32Array(q.edges), new Uint8Array(q.slots), new Uint8Array(q.ways))),
  trackPurpose: (a, q) => new Float64Array(a.track_purpose_effects(new Uint32Array(q.edges), new Uint8Array(q.slots), new Uint32Array(q.lines), q.any)),
  trackWayReach: (a, q) => new Float64Array(a.track_way_reach(new Uint32Array(q.edges), new Uint8Array(q.slots))),
  traceTrack: (a, q) => new Float64Array(a.trace_track(q.edge, q.slot)),
  lineAccount: (a, q) => a.line_account(q.line, q.day),
  linePeriods: (a, q) => a.line_periods(q.line, q.day),
  lineCrowdingDetail: (a, q) => a.line_crowding_detail(q.line, q.day),
  linesPeriods: (a, q) => linesPeriods(a, q.lines, q.day),
  today: () => today(),
  lineHeld: (a, q) => (q.weekend ? a.line_row_limits_rest(q.line) : q.rows && a.line_period_count(q.line) > 3 ? a.line_row_held(q.line) : a.line_held(q.line)),
  lineNudges: (a, q) => a.line_nudges(q.line, !!q.weekend),
  lineMoveCount: (a, q) => Float64Array.of(a.line_move_count(q.line)),
  lineAutospace: (a, q) => Float64Array.of(a.line_autospace(q.line) ? 1 : 0),
  lineDaily: (a, q) => a.line_daily_deps(q.line, !!q.weekend),
  trainPartners: (a, q) => Float64Array.from(q.share ? a.train_partners_share(q.line, q.share, q.run, q.dep) : a.train_partners(q.line, q.run, q.dep)),
  lineMarks: (a, q) => a.line_marks(q.line),
  lineRelated: (a, q) => a.line_related(q.line, complexOfNodes()),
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
      q.slots?.length
        ? a.station_track_removal_lines(new Uint32Array(q.edges), new Uint8Array(q.slots), new Uint32Array(q.parts ?? []), q.at ?? 0xffffffff)
        : a.removal_parts_lines(new Uint32Array(q.edges), new Uint32Array(q.parts ?? []), new Uint32Array(q.stations)),
    ),
  // T-4870, T-5123: what the delete tool's click would remove, for its ghost (`TrackApi.removal_spans` / `track_removal_spans`)
  removalSpans: (_a, q) => removalSpansAnswer(q.edges, q.parts ?? [], q.stations, q.one, q.slots),
  partsAt: (_a, q) => partsAtAnswer(q.edges, q.x, q.y),
  busQuote: (a, q) => busQuoteLL(a, q.line, q.route),
  rebuildQuote: (_a, q) => rebuildQuoteAnswer(q.edges, q.stations, q.level, q.kind, q.tracks, q.parts),
  blueprintQuote: (a) => Float64Array.from(a.blueprint_cost_items()),
  blueprintPieces: (a) => Float64Array.from(a.blueprint_piece_costs()),
  movePlanGroups: (a) => Float64Array.from(a.move_plan_groups()),
  movePlanGroupCost: (a, q) => Float64Array.of(a.move_plan_group_cost(q.root)),
  lineCost: (a, q) => new Float64Array([a.line_build_cost(q.line), a.line_train_cost(q.line), ...a.line_plan_info(q.line)]),
  linePairs: (a, q) => new Float64Array([a.line_pairs_ok(q.line) ? 1 : 0, ...a.line_pairs_why(q.line)]),
  buildingQuote: (_a, q) => buildingQuoteAnswer(q.id, q.corners),
  lineWaits: (a, q) => (q.period !== undefined ? a.line_waits_in(q.line, q.period) : a.line_waits(q.line, q.level)),
  lineDelays: (a, q) => (q.period !== undefined ? a.line_delays_in(q.line, q.period) : a.line_delays(q.line, q.level)),
  lineFollowSegments: (a, q) => a.line_follow_segments(q.line, q.period, q.weekend),
};

export function handleQuery(msg: QueryMsg) {
  const a = cs.api!;
  const q = msg.q;
  if (q.what === "lineProfile") {
    // T-2734: worked between the other messages, and answered when done
    const seq = msg.seq;
    const masksUnder = async (xy: number[]) => (await Promise.all(zonesOfPoints(xy).map((id) => fetchWater(id).catch(() => null)))).filter((m): m is WaterRaster => !!m);
    void lineProfile(a, q.line, packLngLat, () => cs.api === a, masksUnder).catch(() => new Float64Array(0))
      .then((data) => send({ kind: "answer", seq, data }, [data.buffer]));
    return;
  }
  const t0 = performance.now();
  const fn = QUERY_HANDLERS[q.what] as (api: TrackApi, q: SyncQuery) => Float64Array;
  const data = fn(a, q);
  send({ kind: "answer", seq: msg.seq, data, ms: performance.now() - t0 }, [data.buffer]);
}
