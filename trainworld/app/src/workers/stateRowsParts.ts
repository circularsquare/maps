// Pure row types, list patchers, model-set readers, and edge/node/line row builders
// extracted from workers/stateRows.ts (T-5109).
import { heldBox } from "./railPolylines";
import { heldFrame } from "./heldRails";
import type { PlatformLine } from "../map/stationGeometry";
import type { TrackApi } from "../wasm/track/sim";
import type { ClockEdge, ClockLine, ClockNode } from "./protocol";
import type { DailyTrains, OuterGroup } from "../game/types";
import { hexOf } from "../game/palette";
import { nameSource } from "../game/complexLead";
import { trainTypeOf } from "../game/trainTypes";
import { runRowsOf, withWayBack, type RunRows } from "../map/runRows";
import type { Taken } from "./regions";
import { sameBytes, sameNumbers } from "../same";
import { EDGE_COL, LINE_COL, NODE_COL } from "./infoRows";

/** T-4113: stations per region at most (notes/T-4113.md: the curve it was picked from) */
export const REGION_CAP = 64;
/** T-4113: past this many records dirty, a read given a focus does the focus's regions first */
export const FOCUS_BUDGET = 3000;

/** what the model answers for "every one" in `take_changed_lines` and `take_name_changes` */
export const ALL = 0xffffffff;
/** `ClockEdge.offsets` of a piece drawn as without them (T-3955) */
export const NO_OFFSETS: number[] = [];
/** T-4291: a move (two path entries, `edge << 1 | dir`, run on through their node) as one number */
export const PAIR = 2 ** 26;
/** T-4291: past this many ids a list is merged whole rather than spliced one id at a time */
const SPLICE_MAX = 256;

/** T-4291: the index of row `id` in `list` (rows in id order), -1 for none */
export function indexOfId(list: readonly { id: number }[], id: number, end = list.length): number {
  let lo = 0, hi = end - 1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1, v = list[m].id;
    if (v === id) return m;
    if (v < id) lo = m + 1; else hi = m - 1;
  }
  return -1;
}

/** T-4291: the first index in `list` (rows in id order) whose id is `id` or more */
function lowerBound(list: readonly { id: number }[], id: number): number {
  let lo = 0, hi = list.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (list[m].id < id) lo = m + 1; else hi = m; }
  return lo;
}

/** T-4291: `was`, a list kept beside `old` (rows in id order, an item each), as it goes beside `now` (the same but for the
 * rows of `ids`, changed, come or gone): the items of rows gone taken out, those of rows come put in and those of the rest of
 * `ids` made again (`make`), by splices; a new list, the other items the same */
export function alignList<T>(was: readonly T[], old: readonly { id: number }[], now: readonly { id: number }[], ids: ReadonlySet<number>, make: (id: number) => T): T[] {
  const out = was.slice(), gone: number[] = [], come: number[] = [];
  for (const id of ids) {
    const k = indexOfId(old, id), j = indexOfId(now, id);
    if (k >= 0 && j < 0) gone.push(k);
    else if (j >= 0) come.push(j);
  }
  gone.sort((x, y) => y - x);
  for (const k of gone) out.splice(k, 1);
  come.sort((x, y) => x - y);
  // (in order of the place each takes in `now`: every item before it is then in place)
  for (const j of come) {
    if (indexOfId(old, now[j].id) >= 0) out[j] = make(now[j].id);
    else out.splice(j, 0, make(now[j].id));
  }
  return out;
}

/** T-4291: `list` (rows in id order) with the rows of `ids` as `by` has them now, gone where it has none: the same list
 * when none, else a new one, so a state holding the old list keeps it as it was. `reorder`: some id came or went. */
export function patchList<T extends { id: number }>(list: T[], by: ReadonlyMap<number, T>, ids: ReadonlySet<number>, reorder: boolean): T[] {
  if (!ids.size) return list;
  if (!reorder || ids.size <= SPLICE_MAX) {
    // (the list stays in id order after each step, so each place is found in it as it is then)
    const out = list.slice();
    for (const id of [...ids].sort((x, y) => x - y)) {
      const r = by.get(id), k = lowerBound(out, id), here = k < out.length && out[k].id === id;
      if (r) { if (here) out[k] = r; else out.splice(k, 0, r); }
      else if (here) out.splice(k, 1);
    }
    return out;
  }
  const live = [...ids].filter((id) => by.has(id)).sort((x, y) => x - y), out: T[] = [];
  let j = 0;
  for (const r of list) {
    if (ids.has(r.id)) continue;
    while (j < live.length && live[j] < r.id) out.push(by.get(live[j++])!);
    out.push(r);
  }
  while (j < live.length) out.push(by.get(live[j++])!);
  return out;
}

export interface RowEnv {
  /** world metres to longitude and latitude */
  lngLat(x: number, y: number): [number, number];
  /** hours a day in each demand period (T-3542) */
  periodHours: Float64Array;
  /** a bus line's row, and the nodes for its stops that are no station (`nodes` is the list so far) */
  busRow(a: TrackApi, id: number, nodes: ClockNode[]): NonNullable<ClockLine["bus"]>;
  /** a station's platform line, the same array while unchanged (T-1859, workers/platformLines.ts) */
  platformLine?(a: TrackApi, id: number, x: number, y: number, platform: number): PlatformLine | undefined;
  /** T-4214: the same right after an edit, with the edges it `changed` (their ends, null when gone), keeping nothing */
  platformLineNow?(a: TrackApi, id: number, x: number, y: number, platform: number, changed: ReadonlyMap<number, readonly [number, number] | null>): PlatformLine | undefined;
}

/** What a line row holds that costs several model calls and changes only when the line's service or
 * net does. `passed` is in the state, not asked for after it, so the line panel never draws new stops
 * with old gaps (T-648). */
export interface Heavy {
  name: string;
  letter: string;
  group: number;
  groupName: string;
  /** T-1813: the group's bullet text and colour set by hand, "" for none */
  groupSymbol: string;
  groupColour: string;
  /** T-3423: the groups around `group`, nearest first */
  outer: OuterGroup[];
  /** the stops its trains serve and the path they run (its plan) */
  stops: number[];
  path: number[];
  /** T-3348: the return run's stations where one differs from `stops` (`TrackApi.line_back_stops`), else empty */
  backStops: number[];
  backRun?: number[];
  /** T-4811: `ClockLine.runRows` */
  runRows: RunRows | undefined;
  fromStart: number[][];
  stopS: [number[], number[]];
  stretchSpeeds: number[];
  waterM: number;
  passed: number[];
  reversals: number[];
  endTurns: number[];
  ways: number[];
  oneStops: number[];
  /** T-4929: `TrackApi.line_vias` */
  vias: number[];
  /** T-4013: `[station, kind]` pairs (`TrackApi.line_stop_only`) */
  stopOnly: number[];
  /** T-5892: `[station, runs]` pairs (`TrackApi.line_stop_runs`) */
  stopRuns: number[];
  /** T-4896: on exact stops (`TrackApi.line_exact`) */
  exact: boolean;
  /** T-5416: `TrackApi.line_visits`, on every rail line (a simple line's stops are Pinned or Auto too) */
  visits: number[];
}

/** a kept line: its row, and the numbers the row was made from */
export interface LineKept {
  row: ClockLine;
  raw: Float64Array;
  heavy: Heavy;
  extra: number[];
  /** T-4113: the line's own calls as last read, kept while it is out of the read's scope */
  own: LineOwn;
}

/** what a line row is made of beyond the bulk numbers and its heavy parts, one call or more each */
export type LineOwn = Omit<LineRead, "i" | "id" | "ok" | "running" | "bus" | "prev" | "fresh" | "heavy" | "upkeep">;

/** a node's own calls (`nodeOwnOf`); `anchor`: the piece a station stands inside (T-4037) */
export type NodeOwn = { port: boolean; brtStation: boolean; kind: number; oneHeading: number | undefined; anchor: number | undefined; anchorM: number | undefined; slotsOn: number | undefined; placeSlots: number[] | undefined; slots: number[] | undefined; slotOffs: number[] | undefined; plannedSlots: number[] | undefined; plannedFrame?: ClockNode["plannedFrame"]; faces: number[] | undefined; legacy: boolean; line: Float32Array | undefined; lineOffs?: Float32Array; unusableAt?: ClockNode["unusableAt"] };
/** what a node row is made of beyond its `nodes_info` numbers and its own calls */
export type NodeFields = { complex?: number; dots?: number; beside?: [number | null, number | null]; stationOff: boolean; upgrades: number; name: string; named: boolean; own: string; one: 0 | 1 | 2; onePlatform: boolean; fare: number; upgradeUpkeep: number };

/** T-4113: a bus or ferry line's row and the stops it adds to the nodes (each once, in order), kept until its route
 * or stops are in a region a read takes, or the model says it changed */
export interface BusKept {
  raw: Float64Array;
  row: NonNullable<ClockLine["bus"]>;
  stopNodes: ClockNode[];
  /** its route's and stops' points, x, y each */
  pts: Float64Array;
  /** T-4291: the regions they are in, at the regions' `cells` */
  keys?: { cells: number; keys: ReadonlySet<number> };
}

/** T-4113: what a read takes again, from `begin` */
export interface ReadScope {
  all: boolean;
  /** every record visited (its bulk numbers compared); else only those in the scope, the rest kept as they are */
  walk: boolean;
  /** every line's own calls and heavy parts again */
  linesAll: boolean;
  ei: Float64Array;
  ni: Float64Array;
  li: Float64Array;
  /** edges and nodes whose own calls are made again */
  edges: Set<number>;
  nodes: Set<number>;
  /** lines whose own calls are made again, and those read again whole (their heavy parts, read already) */
  lines: Set<number>;
  fresh: Set<number>;
  heavies: Map<number, Heavy>;
  bus: Map<number, boolean>;
  taken: Taken;
  /** the model's changed lines (`take_changed_lines`) */
  dirty: Set<number>;
}

/** a line as read before its costs */
export interface LineRead {
  i: number;
  id: number;
  ok: boolean;
  running: boolean;
  bus: boolean;
  prev: LineKept | undefined;
  fresh: boolean;
  heavy: Heavy;
  auto: Float64Array;
  type: ClockLine["type"];
  loopKind: number;
  runsOn: [number, number] | undefined;
  oneWay: boolean;
  loopMeet: boolean;
  limit: number;
  fareDist: boolean;
  weekend: number[];
  restTph: number[];
  shift: number;
  upkeep: number;
  busRow: ClockLine["bus"];
  /** T-3542 */
  tphP: number[];
  runRates: number[];
  periods: number;
  periodsOwn: number;
  hours: number[];
  hoursOwn: boolean;
  daily?: ClockLine["daily"];
  rows: ClockLine["rows"];
}

/** T-3542: a line's trains an hour per period, its rows and its figures per row. */
export function periodsOf(a: TrackApi, id: number, rowWeekend: ArrayLike<number>): Pick<LineRead, "tphP" | "periods" | "periodsOwn" | "hours" | "hoursOwn" | "daily" | "rows"> {
  const periods = a.line_period_count(id), periodsOwn = a.line_periods_own(id), tphP = Array.from(a.line_tph_by_period(id));
  const hours = Array.from(a.line_hours(id)), hoursOwn = a.line_hours_own(id).length > 0;
  const auto = a.line_row_headways(id), was = a.line_rows_lost(id);
  const byRun = (weekend: boolean): DailyTrains => { const d = a.line_daily_deps(id, weekend); return [d[3], d[4 + d[3]]]; };
  const daily: ClockLine["daily"] = a.line_daily_mode(id) ? [byRun(false), byRun(true)] : undefined;
  return { tphP, periods, periodsOwn, hours, hoursOwn, daily, rows: { figs: Array.from(a.line_rows(id)), ...(auto.length ? { auto: Array.from(auto) } : {}), weekend: Array.from(rowWeekend), ...(was.length ? { was: Array.from(was) } : {}) } };
}

/** T-4149: `TrackApi.line_weekends` of these lines, by id: each line's `line_weekend` and `line_row_weekend`
 * fetched in one WASM call. */
export function weekendsOf(a: TrackApi, ids: readonly number[]): Map<number, [Float64Array, Float64Array]> {
  const out = new Map<number, [Float64Array, Float64Array]>();
  if (!ids.length) return out;
  const v = a.line_weekends(Uint32Array.from(ids));
  let k = 0;
  for (const id of ids) {
    const n = v[k], w = v.subarray(k + 1, k + 1 + n);
    k += 1 + n;
    const m = v[k], r = v.subarray(k + 1, k + 1 + m);
    k += 1 + m;
    out.set(id, [w, r]);
  }
  return out;
}

export function upgradesOf(a: TrackApi): Map<number, number> {
  const u = a.station_upgrades(), out = new Map<number, number>();
  for (let k = 0; k + 1 < u.length; k += 2) out.set(u[k], u[k + 1]);
  return out;
}

/** a line with no phase tables (`TrackApi.line_phases` of a line with none) */
export const NO_TABLE = new Float32Array(0);

/** a deep line's own calls before they are made (`StateRows.lines` makes them for every deep line after its first pass) */
export const NO_OWN: Omit<LineOwn, "busRow"> = { auto: new Float64Array(0), type: undefined, loopKind: 0, runsOn: undefined, oneWay: false, loopMeet: false, limit: 0, fareDist: false, weekend: [], restTph: [], shift: 0,
  tphP: [], runRates: [], periods: 0, periodsOwn: 0, hours: [], hoursOwn: false, rows: { figs: [], weekend: [] } };

/** a deep line's own calls, `w` its `weekendsOf` entry */
export function lineOwnOf(a: TrackApi, id: number, w: [Float64Array, Float64Array]): Omit<LineOwn, "busRow"> {
  const ro = a.line_runs_on(id);
  const runsOn: [number, number] | undefined = ro.length >= 2 && (ro[0] >= 0 || ro[1] >= 0) ? [ro[0], ro[1]] : undefined;
  return {
    auto: a.line_auto(id), type: trainTypeOf(a.line_type(id)), loopKind: a.line_loop(id), runsOn, oneWay: a.line_one_way(id), loopMeet: a.line_loop_meet(id), limit: a.line_limit(id), fareDist: a.line_fare_dist(id), weekend: weekendOf(w[0]), restTph: [...a.line_tph_rest(id)], shift: a.line_shift(id), runRates: Array.from(a.line_run_rates(id)),
    ...periodsOf(a, id, w[1]),
  };
}

/** why the line at `lines_info` entry `i` is broken, undefined when it is not */
export function lineIssue(a: TrackApi, li: ArrayLike<number>, i: number): string | undefined {
  return (li[i + LINE_COL.broken] === 1 && (a as TrackApi & { line_issue?: (id: number) => string }).line_issue?.(li[i])) || undefined;
}

/** a line's row from its `lines_info` entry at `i` and what was read of it (the state read's, and a patch's line new to the page) */
export function lineRowOf(li: ArrayLike<number>, i: number, r: Omit<LineRead, "i" | "bus" | "prev" | "fresh">, issue: string | undefined): ClockLine {
  const { id, ok, running, heavy, upkeep, auto, type, loopKind, runsOn, oneWay, loopMeet, limit, fareDist, weekend, restTph, shift, tphP, runRates, periods, periodsOwn, hours, hoursOwn, daily, rows, busRow } = r;
  const broken = li[i + LINE_COL.broken] === 1;
  const t3 = (k: number) => [li[i + k], li[i + k + 1], li[i + k + 2]] as [number, number, number];
  return {
    upkeep,
    id, name: heavy.name, letter: heavy.letter, group: heavy.group, groupName: heavy.groupName, groupSymbol: heavy.groupSymbol, groupColour: heavy.groupColour, outer: heavy.outer, colour: hexOf(li[i + LINE_COL.colour]), ok, running, ...(!running && li[i + LINE_COL.built] === 1 ? { inactive: true as const } : {}), broken, issue, tph: t3(LINE_COL.tph), cars: li[i + LINE_COL.carsFit] || li[i + LINE_COL.cars], carsSet: li[i + LINE_COL.cars],
    lengthM: li[i + LINE_COL.length], lapM: li[i + LINE_COL.lapM], turnEnds: li[i + LINE_COL.turnEnds],
    stopDwellS: li[i + LINE_COL.stopDwellS],
    roundTrip: t3(LINE_COL.roundTrip), trains: t3(LINE_COL.trains), auto: autoOf(auto), delay: t3(LINE_COL.delay), dwell: li[i + LINE_COL.dwell], turnaround: li[i + LINE_COL.turn],
    stops: heavy.stops, path: heavy.path,
    ...(heavy.backStops.length ? { backStops: heavy.backStops } : {}),
    ...(heavy.runRows ? { runRows: heavy.runRows } : {}),
    fromStart: heavy.fromStart,
    stopS: heavy.stopS,
    ...(heavy.backRun && { backRun: heavy.backRun }),
    type,
    tram: type === "tram",
    stretchSpeeds: heavy.stretchSpeeds,
    waterM: heavy.waterM,
    shift,
    passed: heavy.passed,
    reversals: heavy.reversals,
    endTurns: heavy.endTurns,
    ways: heavy.ways,
    oneStops: heavy.oneStops,
    ...(heavy.vias.length ? { vias: heavy.vias } : {}),
    ...(heavy.stopOnly.length ? { stopOnly: heavy.stopOnly } : {}),
    ...(heavy.stopRuns.length ? { stopRuns: heavy.stopRuns } : {}),
    ...(heavy.exact ? { exact: true as const } : {}),
    ...(heavy.visits.length ? { visits: heavy.visits } : {}),
    loopKind,
    ...(runsOn ? { runsOn } : {}),
    oneWay,
    ...(loopMeet ? { loopMeet: true as const } : {}),
    limit,
    ...(li[i + LINE_COL.saving] ? { saving: li[i + LINE_COL.saving] } : {}),
    ...(fareDist ? { fareDist: true as const } : {}),
    ...(weekend.length ? { weekend } : {}),
    restTph,
    tphP, runRates, periods, periodsOwn, hours, hoursOwn,
    ...(daily ? { daily } : {}),
    rows,
    ...(busRow ? { bus: busRow } : {}),
  };
}

/** `TrackApi.line_auto`: a headway in seconds per level, or null for a line with counts by hand */
export function autoOf(v: ArrayLike<number>): [number, number, number] | null {
  return v.length === 3 ? [v[0], v[1], v[2]] : null;
}

/** T-3521: a line's weekends (`TrackApi.line_weekend`), empty where they are the weekdays' at 100%. */
export function weekendOf(w: ArrayLike<number>): number[] {
  return w.length === 8 && (w[0] !== 100 || w[1] !== 0) ? Array.from(w) : [];
}

export const isStation = (r: ClockNode | undefined): r is ClockNode => !!r && r.platform > 0;

type NameRow = Pick<ClockNode, "id" | "name" | "named" | "own" | "port">;

/** Ports keep their own names. They can name a complex only when it has no stations. */
export function complexSource(rows: readonly NameRow[]) {
  const stations = rows.filter(r => !r.port);
  const source = nameSource(stations.length ? stations : rows, r => r.id, r => !!r.named)!;
  const size = stations.length;
  return { source, size, name: (size === 1 && source.own) || source.name };
}

export function shows(r: NameRow, complex: string | undefined): { name: string; hub: string | undefined } {
  const name = r.port ? r.name : r.own || complex || r.name;
  return { name, hub: complex !== undefined && complex !== name ? complex : undefined };
}

/** the model's sets an edge row reads, each read whole */
export function edgeSets(a: TrackApi) {
  const offEdges = new Set<number>(a.off_edges());
  const hsrEdges = new Set<number>(a.hsr_edges());
  const ow = a.oneway_edges(), oneWays = new Map<number, 1 | 2>();
  for (let k = 0; k + 1 < ow.length; k += 2) oneWays.set(ow[k], ow[k + 1] as 1 | 2);
  const jn = a.join_edges(), joins = new Map<number, number>();
  for (let k = 0; k + 1 < jn.length; k += 2) joins.set(jn[k], jn[k + 1]);
  const lm = a.edge_limits(), limits = new Map<number, number>();
  for (let k = 0; k + 1 < lm.length; k += 2) limits.set(lm[k], lm[k + 1]);
  const rp = a.edge_ramps(), ramps = new Map<number, number>();
  for (let k = 0; k + 1 < rp.length; k += 2) ramps.set(rp[k], rp[k + 1]);
  const om = a.ordinary_tracks(), ordinary = new Map<number, number>();
  for (let k = 0; k + 1 < om.length; k += 2) ordinary.set(om[k], om[k + 1]);
  return { offEdges, hsrEdges, oneWays, joins, limits, ramps, ordinary };
}

export function plannedTracks(a: TrackApi, ids?: Uint32Array) {
  // T-4085: tracks still in the blueprint on constructed pieces, by index and by slot
  const pl = ids ? a.planned_tracks_of(ids) : a.planned_tracks(), planned = new Map<number, [number[], number[]]>();
  for (let k = 0; k + 2 < pl.length; k += 3) {
    let v = planned.get(pl[k]);
    if (!v) planned.set(pl[k], (v = [[], []]));
    v[0].push(pl[k + 1]);
    v[1].push(pl[k + 2]);
  }
  return planned;
}

/** The track rework's records an edge row reads (T-3955, T-4038, T-4085), by piece: each piece's bundle and slot,
 * each track's offset and where it is drawn at the piece's ends, the ways of pieces whose tracks run ways of their own,
 * and the tracks still in the blueprint on constructed pieces */
export function trackSets(a: TrackApi, ids?: Uint32Array) {
  const bn = ids ? a.edge_bundles_of(ids) : a.edge_bundles(), bundles = new Map<number, [number, number]>();
  for (let k = 0; k + 2 < bn.length; k += 3) bundles.set(bn[k], [bn[k + 1], bn[k + 2]]);
  // T-3955: each track's offset and where it is drawn at the piece's ends, per piece in track id order
  const tr = ids ? a.track_rows_of(ids) : a.track_rows(), offsets = new Map<number, number[]>(), rowsEnd = 1 + 7 * tr[0];
  // (only pieces not drawn as `offsetsOf` draws them without: single track on its centre line, double 2 m either side)
  for (let k = 1; k + 6 < rowsEnd; k += 7) {
    const e = tr[k + 1], o = tr[k + 3];
    if (tr[k + 5] === o && tr[k + 6] === o && (k + 7 >= rowsEnd || tr[k + 8] !== e) && (k < 8 || tr[k - 6] !== e) && o === 0) continue;
    let v = offsets.get(e);
    if (!v) offsets.set(e, (v = []));
    v.push(o, tr[k + 5], tr[k + 6]);
  }
  // T-4038: pieces running ways of their own, each slot's way; drawn track by track, so their offsets stay
  const own = ids ? a.own_way_pieces_of(ids) : a.own_way_pieces(), ways = new Map<number, number[]>();
  for (let k = 0; k + 1 < own.length; k += 2 + own[k + 1]) ways.set(own[k], Array.from(own.subarray(k + 2, k + 2 + own[k + 1])));
  const sides = ids ? a.own_way_sides_of(ids) : a.own_way_sides(), side = new Map<number, boolean>();
  for (let k = 0; k + 1 < sides.length; k += 2) side.set(sides[k], sides[k + 1] === 1);
  const planned = plannedTracks(a, ids);
  // a double whose two tracks are both at their own 2 m either side is drawn as without, in the order the app assumes
  // (track 0 on the right looking a to b); left-hand running lays them the other way round, and what is told per track
  // (loose ends, planned tracks) names them by that order
  for (const [e, v] of offsets) if (!ways.has(e) && v.length === 6 && v[0] === -2 && v[3] === 2 && v[1] === v[0] && v[2] === v[0] && v[4] === v[3] && v[5] === v[3]) offsets.delete(e);
  // T-4828: tracks pushed apart at stations (`TrackApi::spreads`), per piece each push as `ClockEdge.spread` has it
  const sp = ids ? a.spreads_of(ids) : a.spreads(), spread = new Map<number, number[]>();
  for (let k = 0; k + 8 < sp.length; k += 9) {
    let v = spread.get(sp[k + 1]);
    if (!v) spread.set(sp[k + 1], (v = []));
    v.push(sp[k + 2], sp[k + 3], sp[k + 4], sp[k + 5], sp[k + 6], sp[k + 7]);
  }
  // T-4067: track ends connected to nothing across their node, per piece each track's bits in id order (1 a, 2 b)
  const lt = ids ? a.loose_track_ends_of(ids) : a.loose_track_ends(), loose = new Map<number, number[]>();
  for (let k = 0; k + 2 < lt.length; k += 3) {
    let v = loose.get(lt[k]);
    if (!v) loose.set(lt[k], (v = []));
    while (v.length <= lt[k + 1]) v.push(0);
    v[lt[k + 1]] |= 1 << lt[k + 2];
  }
  // T-4775, T-6080, T-6108: tracks of 2+ whose way the player set, per piece their slots
  const st = ids ? a.set_way_tracks_of(ids) : a.set_way_tracks(), setSlots = new Map<number, number[]>();
  for (let k = 0; k + 1 < st.length; k += 2) {
    let v = setSlots.get(st[k]);
    if (!v) setSlots.set(st[k], (v = []));
    v.push(st[k + 1]);
  }
  const joints = ids ? a.planned_joints_of(ids) : a.planned_joints(), plannedJoints = new Map<number, number[]>();
  for (let k = 0; k < joints.length; k += 2) {
    let nodes = plannedJoints.get(joints[k]);
    if (!nodes) plannedJoints.set(joints[k], (nodes = []));
    nodes.push(joints[k + 1]);
  }
  // Keep stop codes as well as peer ids (ClockEdge.platNext).
  const pc = ids ? a.platform_continues_of(ids) : a.platform_continues(), platNext = new Map<number, [number, number]>();
  for (let k = 0; k + 2 < pc.length; k += 3) platNext.set(pc[k], [pc[k + 1], pc[k + 2]]);
  const width = new TrackWidth();
  for (const v of offsets.values()) width.offset(v, 1);
  for (const v of bundles.values()) width.bundle(v, 1);
  return { bundles, offsets, ways, side, planned, loose, setSlots, spread, platNext, plannedJoints, width };
}

function setGroups(s: { complex: Map<number, number>; dots: Map<number, number> }, id: number, c: number, d: number) {
  if (c !== id) s.complex.set(id, c);
  if (d !== id) s.dots.set(id, d);
}

function setBeside(s: { besideLeft: Map<number, number>; besideRight: Map<number, number> }, id: number, left: number, right: number) {
  if (!Number.isNaN(left)) s.besideLeft.set(id, left);
  if (!Number.isNaN(right)) s.besideRight.set(id, right);
}

export function groupFields(s: NodeSets, id: number): Pick<NodeFields, "complex" | "dots" | "beside"> {
  const complex = s.complex.get(id), dots = s.dots.get(id), left = s.besideLeft.get(id), right = s.besideRight.get(id);
  return { ...(complex !== undefined ? { complex } : {}), ...(dots !== undefined ? { dots } : {}), ...(left !== undefined || right !== undefined ? { beside: [left ?? null, right ?? null] } : {}) };
}

export function nodeSets(a: TrackApi, ups: Map<number, number>) {
  const offStations = new Set<number>(a.off_stations());
  const namedStations = new Set<number>(a.named_stations());
  const unbound = new Set<number>(a.unbound_stations());
  // T-3332: one-track stations, 1 on double track, 2 on single
  const ot = a.one_track_stations(), ones = new Map<number, 1 | 2>();
  for (let k = 0; k + 1 < ot.length; k += 2) ones.set(ot[k], ot[k + 1] as 1 | 2);
  const onePlatforms = new Set<number>(a.one_platform_stations());
  // T-3740: the stations' fare zones (none in most games)
  const fz = a.station_fares(), fares = new Map<number, number>();
  for (let k = 0; k + 1 < fz.length; k += 2) fares.set(fz[k], fz[k + 1]);
  // T-3922: the upkeep of what is bought on each station, US$ a game day
  const uu = a.station_upgrade_upkeep(), upUpkeep = new Map<number, number>();
  for (let k = 0; k + 1 < uu.length; k += 2) upUpkeep.set(uu[k], uu[k + 1] * 1e6);
  const groups = { complex: new Map<number, number>(), dots: new Map<number, number>() }, g = a.station_groups();
  for (let i = 0; i < g.length; i += 3) setGroups(groups, g[i], g[i + 1], g[i + 2]);
  const beside = { besideLeft: new Map<number, number>(), besideRight: new Map<number, number>() }, sb = a.station_besides();
  for (let k = 0; k + 2 < sb.length; k += 3) setBeside(beside, sb[k], sb[k + 1], sb[k + 2]);
  return { ...groups, ...beside, offStations, namedStations, unbound, ones, onePlatforms, fares, upUpkeep, ups };
}

export type EdgeSets = ReturnType<typeof edgeSets>;
export type TrackSets = ReturnType<typeof trackSets>;
export type NodeSets = ReturnType<typeof nodeSets>;

// Several pieces can share a slot. Only its last piece leaving removes that slot.
class TrackWidth {
  private count = 0;
  private slots = new Map<number, Map<number, number>>();

  get wide() { return this.count > 0; }

  offset(v: number[] | undefined, delta: number) {
    if (v && v.length >= 9) this.count += delta;
  }

  bundle(v: [number, number] | undefined, delta: number) {
    if (!v?.[0]) return;
    const [b, slot] = v, slots = this.slots.get(b) ?? new Map<number, number>();
    const was = slots.size > 1, n = (slots.get(slot) ?? 0) + delta;
    if (n) slots.set(slot, n);
    else slots.delete(slot);
    this.count += Number(slots.size > 1) - Number(was);
    if (slots.size) this.slots.set(b, slots);
    else this.slots.delete(b);
  }
}

type TrackKey = Exclude<keyof TrackSets, "width">;
function trackKeys(sets: TrackSets) {
  return Object.keys(sets).filter(key => key !== "width") as TrackKey[];
}

function sameTrack(was: TrackSets, now: TrackSets, key: TrackKey, id: number) {
  if (key === "side") return was.side.get(id) === now.side.get(id);
  if (key === "planned") {
    const a = was.planned.get(id), b = now.planned.get(id);
    return a === b || !!a && !!b && sameNumbers(a[0], b[0]) && sameNumbers(a[1], b[1]);
  }
  return sameNumbers(was[key].get(id) ?? NO_OFFSETS, now[key].get(id) ?? NO_OFFSETS);
}

export function patchTrackSets(kept: TrackSets, now: TrackSets, ids: Uint32Array, moved: Set<number>) {
  for (const key of trackKeys(now)) for (const id of ids) {
    if (sameTrack(kept, now, key, id)) continue;
    moved.add(id);
    if (key === "offsets") {
      kept.width.offset(kept.offsets.get(id), -1);
      kept.width.offset(now.offsets.get(id), 1);
    }
    if (key === "bundles") {
      kept.width.bundle(kept.bundles.get(id), -1);
      kept.width.bundle(now.bundles.get(id), 1);
    }
    const dest: Map<number, boolean | number[] | [number[], number[]]> = kept[key], v = now[key].get(id);
    if (v !== undefined) dest.set(id, v);
    else dest.delete(id);
  }
}

export function trackDifference(kept: TrackSets, whole: TrackSets): string | null {
  for (const key of trackKeys(whole)) {
    for (const id of whole[key].keys()) if (!sameTrack(kept, whole, key, id)) return `piece ${id} ${key}`;
    for (const id of kept[key].keys()) if (!whole[key].has(id)) return `piece ${id} stale ${key}`;
  }
  return kept.width.wide === whole.width.wide ? null : "wide";
}

type EdgeOwn = Pick<ClockEdge, "kind" | "setWay" | "autoWay" | "crossover">;

/** an edge's row from its `edges_info` numbers at `ei[i]`, the sets and its own calls (T-4214: the one place a row is made) */
export function edgeRow(id: number, ei: ArrayLike<number>, i: number, s: EdgeSets, tk: TrackSets, own: EdgeOwn): ClockEdge {
  const { kind, setWay, autoWay, crossover } = own;
  const bs = tk.bundles.get(id), ways = tk.ways.get(id), pt = tk.planned.get(id), lo = tk.loose.get(id), ss = tk.setSlots.get(id), sp = tk.spread.get(id), pn = tk.platNext.get(id), joints = tk.plannedJoints.get(id);
  return { id, a: ei[i + EDGE_COL.a], b: ei[i + EDGE_COL.b], tracks: ei[i + EDGE_COL.tracks], built: ei[i + EDGE_COL.built] === 1, off: s.offEdges.has(id), hsr: s.hsrEdges.has(id), kind, oneWay: s.oneWays.get(id) ?? 0, join: s.joins.get(id) ?? 0, setWay, autoWay, ...(crossover ? { crossover } : {}), ...(s.ordinary.has(id) ? { ordinary: s.ordinary.get(id) } : {}),
    lengthM: ei[i + EDGE_COL.length], cost: ei[i + EDGE_COL.cost], vminKmh: ei[i + EDGE_COL.speed], slowRamp: ei[i + EDGE_COL.slowRamp] === 1, limit: s.limits.get(id) ?? 0, ramp: s.ramps.get(id) ?? 0,
    bundle: bs?.[0] ?? 0, slot: bs?.[1] ?? 0, offsets: tk.offsets.get(id) ?? NO_OFFSETS, ...(sp ? { spread: sp } : {}), ...(ways ? { ways } : {}), ...(pt ? { planned: pt[0], plannedSlots: pt[1] } : {}), ...(lo ? { loose: lo } : {}),...(ss ? { setSlots: ss } : {}), ...(tk.side.has(id) ? { side: tk.side.get(id) } : {}), ...(pn ? { platNext: pn } : {}), ...(joints ? { plannedJoints: joints } : {}), levelMin: ei[i + EDGE_COL.levelMin], levelMax: ei[i + EDGE_COL.levelMax] };
}

/** an edge's own calls: its kind, and on single track its crossover mark and ways */
export function edgeOwn(a: TrackApi, id: number, tracks: number): EdgeOwn {
  const k = a.edge_kind(id);
  // T-3078: 1 is high speed, which is rail
  return { kind: k >= 2 ? k : 0, crossover: tracks === 1 && a.edge_crossover(id),
    setWay: (tracks === 1 ? a.edge_oneway(id) : 0) as 0 | 1 | 2 | 3, autoWay: (tracks === 1 ? a.edge_infer(id) : 0) as 0 | 1 | 2 };
}

/** whether kept row `r` is what `edgeRow` would make now */
export function edgeSame(r: ClockEdge, ei: ArrayLike<number>, i: number, s: EdgeSets, tk: TrackSets, own: EdgeOwn): boolean {
  const { kind, setWay, autoWay, crossover } = own;
  const id = ei[i], bs = tk.bundles.get(id), pt = tk.planned.get(id);
  return r.a === ei[i + EDGE_COL.a] && r.b === ei[i + EDGE_COL.b] && r.tracks === ei[i + EDGE_COL.tracks] && r.built === (ei[i + EDGE_COL.built] === 1) && r.off === s.offEdges.has(id) && r.hsr === s.hsrEdges.has(id) && r.ordinary === s.ordinary.get(id) && r.kind === kind && r.oneWay === (s.oneWays.get(id) ?? 0)
    && r.join === (s.joins.get(id) ?? 0) && r.limit === (s.limits.get(id) ?? 0) && r.ramp === (s.ramps.get(id) ?? 0) && r.setWay === setWay && r.autoWay === autoWay && Boolean(r.crossover) === Boolean(crossover)
    && r.bundle === (bs?.[0] ?? 0) && r.slot === (bs?.[1] ?? 0) && sameNumbers(r.offsets ?? NO_OFFSETS, tk.offsets.get(id) ?? NO_OFFSETS) && sameNumbers(r.spread ?? NO_OFFSETS, tk.spread.get(id) ?? NO_OFFSETS) && sameNumbers(r.ways ?? NO_OFFSETS, tk.ways.get(id) ?? NO_OFFSETS)
    && sameNumbers(r.planned ?? NO_OFFSETS, pt?.[0] ?? NO_OFFSETS) && sameNumbers(r.plannedSlots ?? NO_OFFSETS, pt?.[1] ?? NO_OFFSETS)
    && sameNumbers(r.loose ?? NO_OFFSETS, tk.loose.get(id) ?? NO_OFFSETS)
    && r.side === tk.side.get(id)
    && sameNumbers(r.setSlots ?? NO_OFFSETS, tk.setSlots.get(id) ?? NO_OFFSETS)
    && sameNumbers(r.plannedJoints ?? NO_OFFSETS, tk.plannedJoints.get(id) ?? NO_OFFSETS)
    && sameNumbers(r.platNext ?? NO_OFFSETS, tk.platNext.get(id) ?? NO_OFFSETS)
    && Object.is(r.lengthM, ei[i + EDGE_COL.length]) && Object.is(r.cost, ei[i + EDGE_COL.cost]) && Object.is(r.vminKmh, ei[i + EDGE_COL.speed]) && r.levelMin === ei[i + EDGE_COL.levelMin] && r.levelMax === ei[i + EDGE_COL.levelMax] && r.slowRamp === (ei[i + EDGE_COL.slowRamp] === 1);
}

/** a node's own calls (T-2194: a port has no track, so no platform line) */
export function nodeOwnOf(a: TrackApi, env: RowEnv, id: number, ni: ArrayLike<number>, i: number, one: number, changed?: ReadonlyMap<number, readonly [number, number] | null>): NodeOwn {
  const platform = ni[i + NODE_COL.platform];
  const port = platform > 0 && a.is_port(id);
  const brtStation = platform > 0 && !port && a.is_brt_station(id);
  const kind = a.node_kind(id) >= 2 ? a.node_kind(id) : 0;
  const oneHeading = one === 1 ? a.station_one_heading(id) : undefined;
  // T-5429: any station whose platforms name their tracks has a piece its slots count on; with no track end at it, it
  // stands inside that piece (an anchor)
  const sp = platform > 0 && !port && !brtStation ? a.station_slot_place(id) : undefined, place = sp?.length ? sp[0] : undefined;
  const placeSlots = sp && sp.length > 2 ? Array.from(sp.subarray(2)) : undefined;
  const anchor = ni[i + NODE_COL.ports] === 0 ? place : undefined, slotsOn = ni[i + NODE_COL.ports] === 0 ? undefined : place, anchorM = anchor !== undefined ? sp![1] : undefined;
  const sl = place !== undefined ? a.station_slots(id) : undefined, slots = sl?.length ? Array.from(sl) : undefined;
  const so = place !== undefined ? a.station_slot_offs(id) : undefined, slotOffs = so?.length ? Array.from(so) : undefined;
  const psl = place !== undefined && ni[i + NODE_COL.built] === 1 ? a.station_planned_slots(id) : undefined, plannedSlots = psl?.length ? Array.from(psl) : undefined;
  const fc = place !== undefined ? a.station_faces(id) : undefined, faces = fc?.length ? Array.from(fc) : undefined;
  const legacy = anchor !== undefined && a.station_legacy(id);
  const line = platform > 0 && !port ? (changed ? env.platformLineNow?.(a, id, ni[i + NODE_COL.x], ni[i + NODE_COL.y], platform, changed) : env.platformLine?.(a, id, ni[i + NODE_COL.x], ni[i + NODE_COL.y], platform)) : undefined;
  let plannedFrame: ClockNode["plannedFrame"];
  if (plannedSlots) {
    const { station } = heldBox(a.planned_platform_box(id));
    plannedFrame = heldFrame(station);
  }
  // T-8401: asked only at a station whose track is marked
  const mark = platform > 0 && ni[i + NODE_COL.flags] >> 2 & 3 ? a.unusable_at(id) : NO_OFFSETS;
  const unusableAt = mark.length ? env.lngLat(mark[0], mark[1]) : undefined;
  return { plannedFrame, port, brtStation, kind, oneHeading, anchor, anchorM, slotsOn, placeSlots, slots, slotOffs, plannedSlots, faces, legacy, line: line?.line, lineOffs: line?.lineOffs, unusableAt };
}

/** a node's row from its `nodes_info` numbers at `ni[i]`, before names are folded (T-4214: the one place a row is made) */
export function nodeRow(a: TrackApi, env: RowEnv, id: number, ni: ArrayLike<number>, i: number, f: NodeFields, o: NodeOwn): ClockNode {
  const flying = (ni[i + NODE_COL.flags] & 1) === 1, crosses = (ni[i + NODE_COL.flags] & 2) === 2, geomCrosses = (ni[i + NODE_COL.flags] & 16) === 16, unusable = ((ni[i + NODE_COL.flags] >> 2) & 3) as 0 | 1 | 2 | 3;
  const { stationOff, upgrades, name, named, own, one, onePlatform, fare, upgradeUpkeep } = f, { port, brtStation, kind, oneHeading, anchor, anchorM, slotsOn, placeSlots, slots, slotOffs, plannedSlots, faces, legacy, line, lineOffs, unusableAt } = o;
  const [lng, lat] = env.lngLat(ni[i + NODE_COL.x], ni[i + NODE_COL.y]);
  const berth = port ? a.port_berth(id) : null;
  return { id, ...(f.complex !== undefined ? { complex: f.complex } : {}), ...(f.dots !== undefined ? { dots: f.dots } : {}), x: ni[i + NODE_COL.x], y: ni[i + NODE_COL.y], lng, lat, level: ni[i + NODE_COL.level], ports: ni[i + NODE_COL.ports], builtPorts: ni[i + NODE_COL.builtPorts], flying, ...(crosses ? { crosses: true as const } : {}), ...(geomCrosses ? { geomCrosses: true as const } : {}), ...(unusable ? { unusable } : {}), ...(unusableAt ? { unusableAt } : {}), platform: ni[i + NODE_COL.platform], stationBuilt: ni[i + NODE_COL.built] === 1, stationOff, upgrades, ...(fare ? { fare } : {}), name, heading: ni[i + NODE_COL.heading], ...(named ? { named: true as const } : {}), ...(own ? { own } : {}), ...(line ? { line } : {}), ...(lineOffs ? { lineOffs } : {}), ...(kind ? { kind } : {}),
    ...(one ? { one } : {}), ...(oneHeading !== undefined ? { oneHeading } : {}), ...(onePlatform ? { onePlatform: true as const } : {}), ...(anchor !== undefined ? { anchor, anchorM } : {}), ...(slotsOn !== undefined ? { slotsOn } : {}), ...(placeSlots ? { placeSlots } : {}), ...(slots ? { slots } : {}), ...(slotOffs ? { slotOffs } : {}), ...(plannedSlots ? { plannedSlots, plannedFrame: o.plannedFrame } : {}), ...(faces ? { faces } : {}), ...(f.beside ? { beside: f.beside } : {}), ...(legacy ? { legacy: true as const } : {}), ...(upgradeUpkeep ? { upgradeUpkeep } : {}),
    ...(berth && berth.length === 2 ? { port: env.lngLat(berth[0], berth[1]) } : {}), ...(brtStation ? { brtStation: true as const } : {}) };
}

/** whether kept row `r` is what `nodeRow` would make now from these */
export function nodeSame(r: ClockNode, ni: ArrayLike<number>, i: number, f: NodeFields, o: NodeOwn): boolean {
  const flags = ni[i + NODE_COL.flags];
  return r.complex === f.complex && r.dots === f.dots && r.beside?.[0] === f.beside?.[0] && r.beside?.[1] === f.beside?.[1] && r.x === ni[i + NODE_COL.x] && r.y === ni[i + NODE_COL.y] && r.level === ni[i + NODE_COL.level] && r.ports === ni[i + NODE_COL.ports] && r.builtPorts === ni[i + NODE_COL.builtPorts] && r.flying === ((flags & 1) === 1) && !!r.crosses === ((flags & 2) === 2) && !!r.geomCrosses === ((flags & 16) === 16)
    && (r.unusable ?? 0) === ((flags >> 2) & 3) && r.platform === ni[i + NODE_COL.platform] && r.stationBuilt === (ni[i + NODE_COL.built] === 1) && r.stationOff === f.stationOff && r.upgrades === f.upgrades && r.name === f.name && !!r.named === f.named
    && (r.plannedFrame === o.plannedFrame || (!!r.plannedFrame && !!o.plannedFrame && sameNumbers(r.plannedFrame.slotOffs, o.plannedFrame.slotOffs)
      && sameNumbers(r.plannedFrame.faces, o.plannedFrame.faces)
      && r.plannedFrame.beside?.[0] === o.plannedFrame.beside?.[0] && r.plannedFrame.beside?.[1] === o.plannedFrame.beside?.[1]
      && sameBytes(r.plannedFrame.line, o.plannedFrame.line) && sameBytes(r.plannedFrame.lineOffs, o.plannedFrame.lineOffs)))
    && (r.own ?? "") === f.own && Object.is(r.heading, ni[i + NODE_COL.heading]) && r.line === o.line && r.lineOffs === o.lineOffs && !!r.port === o.port && !!r.brtStation === o.brtStation && (r.kind ?? 0) === o.kind && (r.one ?? 0) === f.one
    && r.oneHeading === o.oneHeading && r.anchor === o.anchor && r.anchorM === o.anchorM && r.slotsOn === o.slotsOn && sameNumbers(r.placeSlots ?? NO_OFFSETS, o.placeSlots ?? NO_OFFSETS) && sameNumbers(r.slots ?? NO_OFFSETS, o.slots ?? NO_OFFSETS) && sameNumbers(r.slotOffs ?? NO_OFFSETS, o.slotOffs ?? NO_OFFSETS) && sameNumbers(r.plannedSlots ?? NO_OFFSETS, o.plannedSlots ?? NO_OFFSETS) && sameNumbers(r.faces ?? NO_OFFSETS, o.faces ?? NO_OFFSETS) && sameNumbers(r.unusableAt ?? NO_OFFSETS, o.unusableAt ?? NO_OFFSETS) && !!r.legacy === o.legacy && !!r.onePlatform === f.onePlatform && (r.fare ?? 0) === f.fare && (r.upgradeUpkeep ?? 0) === f.upgradeUpkeep;
}

/** the touched nodes and edges (`take_touched`), for the regions to move */
export function touchedIds(t: ArrayLike<number>): { nodes: Set<number>; edges: Set<number> } {
  const edges = new Set<number>(), nodes = new Set<number>(), ne = t[0];
  for (let k = 1; k <= ne; k++) edges.add(t[k]);
  for (let k = 1 + ne; k < t.length; k++) nodes.add(t[k]);
  return { nodes, edges };
}

/** T-4113: a set or map from a bulk call against the last read's: the ids whose membership or value moved */
export function setsMoved(was: Map<number, unknown> | Set<number> | undefined, now: Map<number, unknown> | Set<number>, into: Set<number>) {
  if (!was) return;
  const get = (m: Map<number, unknown> | Set<number>, k: number) => (m instanceof Map ? m.get(k) : m.has(k));
  for (const k of now.keys()) if (get(was, k) !== get(now, k)) into.add(k);
  for (const k of was.keys()) if (!now.has(k)) into.add(k);
}

/** T-4299: `edge_flags_of`'s rows (id, off, high speed, way, joins, limit, ramp, ordinary tracks) into the sets, for
 * `ids` (a gone edge has no row) */
export function patchEdgeSets(s: EdgeSets, f: ArrayLike<number>, ids: readonly number[]) {
  for (const id of ids) { s.offEdges.delete(id); s.hsrEdges.delete(id); s.oneWays.delete(id); s.joins.delete(id); s.limits.delete(id); s.ramps.delete(id); s.ordinary.delete(id); }
  for (let k = 0; k + 7 < f.length; k += 8) {
    const id = f[k];
    if (f[k + 1]) s.offEdges.add(id);
    if (f[k + 2]) s.hsrEdges.add(id);
    if (f[k + 3]) s.oneWays.set(id, f[k + 3] as 1 | 2);
    if (f[k + 4]) s.joins.set(id, f[k + 4]);
    if (f[k + 5]) s.limits.set(id, f[k + 5]);
    if (f[k + 6]) s.ramps.set(id, f[k + 6]);
    if (f[k + 7]) s.ordinary.set(id, f[k + 7]);
  }
}

/** Edge flag sets for `ids` alone via `edge_flags_of`, matching `edgeSets` on those ids without scanning the map. */
export function edgeSetsOf(a: TrackApi, ids: Uint32Array): EdgeSets {
  const s: EdgeSets = { offEdges: new Set(), hsrEdges: new Set(), oneWays: new Map(), joins: new Map(), limits: new Map(), ramps: new Map(), ordinary: new Map() };
  patchEdgeSets(s, a.edge_flags_of(ids), []);
  return s;
}

/** T-4299: `node_flags_of`'s rows (id, off, named, unbound, one track, one platform, fare zone, upgrades, upgrade upkeep, complex, dots,
 * the next track left and right, NaN for none) into the sets, for `ids` */
export function patchNodeSets(s: NodeSets, f: ArrayLike<number>, ids: readonly number[]) {
  for (const id of ids) { s.offStations.delete(id); s.namedStations.delete(id); s.unbound.delete(id); s.ones.delete(id); s.onePlatforms.delete(id); s.fares.delete(id); s.ups.delete(id); s.upUpkeep.delete(id); s.complex.delete(id); s.dots.delete(id); s.besideLeft.delete(id); s.besideRight.delete(id); }
  for (let k = 0; k + 12 < f.length; k += 13) {
    const id = f[k];
    if (f[k + 1]) s.offStations.add(id);
    if (f[k + 2]) s.namedStations.add(id);
    if (f[k + 3]) s.unbound.add(id);
    if (f[k + 4]) s.ones.set(id, f[k + 4] as 1 | 2);
    if (f[k + 5]) s.onePlatforms.add(id);
    if (f[k + 6]) s.fares.set(id, f[k + 6]);
    if (f[k + 7]) s.ups.set(id, f[k + 7]);
    setGroups(s, id, f[k + 9], f[k + 10]);
    setBeside(s, id, f[k + 11], f[k + 12]);
    if (f[k + 8] > 0) s.upUpkeep.set(id, f[k + 8] * 1e6);
  }
}

/** Node flag sets (including station upgrades) for `ids` alone via `node_flags_of`, matching `nodeSets` on those ids. */
export function nodeSetsOf(a: TrackApi, ids: Uint32Array): NodeSets {
  const s: NodeSets = { complex: new Map(), dots: new Map(), besideLeft: new Map(), besideRight: new Map(), offStations: new Set(), namedStations: new Set(), unbound: new Set(), ones: new Map(), onePlatforms: new Set(), fares: new Map(), upUpkeep: new Map(), ups: new Map() };
  patchNodeSets(s, a.node_flags_of(ids), []);
  return s;
}

export function readHeavy(a: TrackApi, id: number, ok: boolean, runRows?: Float64Array): Heavy {
  return {
    stops: [...a.line_stops(id)],
    path: [...a.line_path(id)],
    name: a.line_name(id),
    letter: a.line_symbol(id),
    group: a.line_group(id),
    groupName: a.line_group_name(id),
    groupSymbol: a.line_group_symbol(id),
    groupColour: ((c) => (c < 0 ? "" : hexOf(c)))(a.line_group_colour(id)),
    outer: [...a.line_group_outer(id)].map((group, k) => ({ group, name: a.line_group_outer_name(id, k), symbol: a.line_group_outer_symbol(id, k), colour: ((c) => (c < 0 ? "" : hexOf(c)))(a.line_group_outer_colour(id, k)) })),
    backStops: [...a.line_back_stops(id)],
    backRun: a.line_exact_asymmetric(id) ? [...a.line_back_run_stops(id)] : undefined,
    // (none are named while the line's timetable is owed on track an edit took apart: its way back is the network's)
    runRows: runRowsOf(runRows ?? a.line_run_rows(id)) ?? (ok ? withWayBack(undefined, a.line_back_path(id)) : undefined),
    fromStart: [0, 1, 2].map((lev) => [...a.stop_times(id, 0, lev)]),
    stopS: [[...a.line_stop_s(id, 0)], [...a.line_stop_s(id, 1)]],
    stretchSpeeds: ok ? [...a.line_stretch_speeds(id)] : [],
    waterM: ok ? a.line_water_m(id) : 0,
    passed: [...a.passed_stations(id)],
    reversals: [...a.line_reversals(id)],
    endTurns: [...a.line_end_turns(id)],
    ways: [...a.line_stop_ways(id)],
    oneStops: [...a.line_one_stops(id)],
    vias: [...a.line_vias(id)],
    stopOnly: [...a.line_stop_only(id)],
    stopRuns: [...a.line_stop_runs(id)],
    exact: a.line_exact(id),
    visits: [...a.line_visits(id)],
  };
}
