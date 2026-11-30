// The rows of the clock worker's state (edges, nodes, lines) read from the track model (T-1382).
//
// Every edit used to ask the model for every edge, node (a string call for each station's name) and
// line (some twenty calls each) again, though an edit touches a few. `StateRows` keeps the rows it
// made and asks only for what could have changed:
//  - an edge's or node's numbers come from one bulk call each and are compared with the kept row's;
//    an equal row is the same object, so posting the state finds it unchanged by identity;
//  - a station's name is kept by node, and read again only for the nodes the model says had a name
//    set (`take_name_changes`);
//  - a line's heavy rows (name, stops, path, timetable, stretch speeds, passed stations, reversals)
//    are kept, and read again only for the lines the model says its service rebuilt, rescheduled or
//    recomputed (`take_changed_lines`), which is every line an edit can change them for;
//  - the phase tables of the run profiles (`phases`, 10 MB on Japan) are kept per line the same way
//    and laid end to end only when a line's differ (T-1540).
// T-4113: and an edge's or node's own calls (its kind, one-way setting, platform line, port, ...) are made only for
// the records in a region an edit dirtied (workers/regions.ts), the records an edit touched (`take_touched`), the
// ends of the track whose lines changed, and those a list read whole names as changed; a line's own calls only for the
// lines the model says changed, whose bulk numbers moved or that stop in those regions, and a bus or ferry line's
// row only where its route or stops reach them. A read given a focus does the regions there first and leaves the
// rest dirty for the next read, which never drops them. T-4291: no other edge or node is visited (a load, a repricing and
// `?patch=walk` visit every one); each read's changes go in a numbered log (workers/rowLog.ts) that the post and the
// worker's derived tables patch by, and the lists are patched by id.
// The result is the same as `new StateRows().read(...)` on the same model, rows field for field
// (checks/t1382-rows.mjs, which runs it on the Asia save too; `?patch=check` compares them in the page).
import type { TrackApi } from "../wasm/track/sim";
import type { ClockEdge, ClockLine, ClockNode } from "./protocol";
import type { OuterGroup } from "../game/types";
import type { Complexes } from "../game/complexes";
import { ComplexBuilder, complexChanges, complexesDiffer, type ComplexInputs } from "../game/complexBuilder";
import { buildingMembers } from "../game/buildings";
import { nameSource } from "../game/complexLead";
import { META_PER_LINE, PROFILES_PER_LINE } from "../map/profiles";
import { runRowsOf, type RunRows } from "../map/runRows";
import { Regions, type Focus, type Taken } from "./regions";
import { RowLog } from "./rowLog";

/** T-4113: stations per region at most (notes/T-4113.md: the curve it was picked from) */
export const REGION_CAP = 64;
/** T-4113: past this many records dirty, a read given a focus does the focus's regions first */
export const FOCUS_BUDGET = 3000;

/** what the model answers for "every one" in `take_changed_lines` and `take_name_changes` */
const ALL = 0xffffffff;
/** `ClockEdge.offsets` of a piece drawn as without them (T-3955) */
const NO_OFFSETS: number[] = [];
/** T-4291: a move (two path entries, `edge << 1 | dir`, run on through their node) as one number */
const PAIR = 2 ** 26;

/** T-4291: the index of row `id` in `list` (rows in id order), -1 for none */
function indexOfId(list: readonly { id: number }[], id: number): number {
  let lo = 0, hi = list.length - 1;
  while (lo <= hi) {
    const m = (lo + hi) >> 1, v = list[m].id;
    if (v === id) return m;
    if (v < id) lo = m + 1; else hi = m - 1;
  }
  return -1;
}
/** T-4291: past this many ids a list is merged whole rather than spliced one id at a time */
const SPLICE_MAX = 256;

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
  /** hours of each demand level in a day, for `line_upkeep` */
  /** hours a day in each demand period (T-3542) */
  periodHours: Float64Array;
  /** a bus line's row, and the nodes for its stops that are no station (`nodes` is the list so far) */
  busRow(a: TrackApi, id: number, nodes: ClockNode[]): NonNullable<ClockLine["bus"]>;
  /** a station's platform line, the same array while unchanged (T-1859, workers/platformLines.ts) */
  platformLine?(a: TrackApi, id: number, x: number, y: number, platform: number, anchor?: number): Float32Array | undefined;
  /** T-4214: the same right after an edit, with the edges it `changed` (their ends, null when gone), keeping nothing */
  platformLineNow?(a: TrackApi, id: number, x: number, y: number, platform: number, changed: ReadonlyMap<number, readonly [number, number] | null>, anchor?: number): Float32Array | undefined;
  /** T-3288, T-4300: what the complexes of the station rows are made of besides them, for the one name their untyped
   * members show (absent: every station is its own) */
  complexInputs?(a: TrackApi): ComplexInputs;
}

/** T-4037: `TrackApi.line_path_windows` as `ClockLine.windows`: empty where every entry runs its whole piece */
function windowsOf(w: Float64Array): number[] {
  for (let i = 0; i < w.length; i += 2) if (w[i] > 0 || w[i + 1] < 1) return Array.from(w);
  return [];
}

/** What a line row holds that costs several model calls and changes only when the line's service or
 * net does. `passed` is in the state, not asked for after it, so the line panel never draws new stops
 * with old gaps (T-648). */
interface Heavy {
  name: string;
  letter: string;
  group: number;
  groupName: string;
  /** T-1813: the group's bullet text and colour set by hand, "" for none */
  groupSymbol: string;
  groupColour: string;
  /** T-3423: the groups around `group`, nearest first */
  outer: OuterGroup[];
  /** the stops its trains serve and the path they run: the plan, or the part of it a partly built line runs (T-3474) */
  stops: number[];
  path: number[];
  /** T-3474: the whole plan where `stops` is only part of it, and where that part starts in it; else empty */
  planStops: number[];
  planPath: number[];
  stopStart: number;
  pathStart: number;
  /** T-3117: the return run's path where it is not `path` backward (`TrackApi.line_back_path`), else empty */
  back: number[];
  /** T-3348: the return run's stations where one differs from `stops` (`TrackApi.line_back_stops`), else empty */
  backStops: number[];
  /** T-4034: `ClockLine.tracks` and `backTracks`, empty where absent */
  tracks: number[];
  backTracks: number[];
  /** T-4037: `ClockLine.windows`, empty where absent */
  windows: number[];
  /** T-4811: `ClockLine.runRows` */
  runRows: RunRows | undefined;
  fromStart: number[][];
  stopS: [number[], number[]];
  stretchSpeeds: number[];
  passed: number[];
  reversals: number[];
  endTurns: number[];
  ways: number[];
  oneStops: number[];
  /** T-4929: `TrackApi.line_vias` */
  vias: number[];
  /** T-4013: `[station, kind]` pairs (`TrackApi.line_stop_only`) */
  stopOnly: number[];
  /** T-3962: the stops the track chip shows (`TrackApi.line_stop_picks`) */
  stopPicks: number[];
  /** T-2895: the player set its stop order by hand (`TrackApi::line_hand`) */
  hand: boolean;
  /** T-4896: `TrackApi.line_visits` on an exact line, else null */
  visits: number[] | null;
}

/** a kept line: its row, and the numbers the row was made from */
interface LineKept {
  row: ClockLine;
  raw: Float64Array;
  heavy: Heavy;
  extra: number[];
  /** T-4113: the line's own calls as last read, kept while it is out of the read's scope */
  own: LineOwn;
}

/** what a line row is made of beyond the bulk numbers and its heavy parts, one call or more each */
type LineOwn = Omit<LineRead, "i" | "id" | "ok" | "running" | "bus" | "prev" | "fresh" | "heavy" | "upkeep">;

/** a node's own calls (`nodeOwnOf`); `anchor`: the piece a station stands inside (T-4037) */
type NodeOwn = { port: boolean; brtStation: boolean; kind: number; oneHeading: number | undefined; anchor: number | undefined; slots: number[] | undefined; faces: number[] | undefined; line: Float32Array | undefined };
/** what a node row is made of beyond its `nodes_info` numbers and its own calls */
type NodeFields = { stationOff: boolean; upgrades: number; name: string; named: boolean; own: string; one: 0 | 1 | 2; onePlatform: boolean; fare: number; upgradeUpkeep: number };

/** T-4113: a bus or ferry line's row and the stops it adds to the nodes (each once, in order), kept until its route
 * or stops are in a region a read takes, or the model says it changed */
interface BusKept {
  raw: Float64Array;
  row: NonNullable<ClockLine["bus"]>;
  stopNodes: ClockNode[];
  /** its route's and stops' points, x, y each */
  pts: Float64Array;
  /** T-4291: the regions they are in, at the regions' `cells` */
  keys?: { cells: number; keys: ReadonlySet<number> };
}

/** T-4113: what a read takes again, from `begin` */
interface ReadScope {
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
interface LineRead {
  i: number;
  id: number;
  ok: boolean;
  running: boolean;
  bus: boolean;
  prev: LineKept | undefined;
  fresh: boolean;
  heavy: Heavy;
  auto: Float64Array;
  fast: boolean;
  tram: boolean;
  loopKind: number;
  oneWay: boolean;
  oneWayByTrack: boolean;
  limit: number;
  fareDist: boolean;
  weekend: number[];
  restTph: number[];
  /** T-5001: the settled trains and trains an hour at each level, the line's and its hidden twin's added (`TrackApi.line_totals`) */
  totals: number[];
  shift: number;
  upkeep: number;
  busRow: ClockLine["bus"];
  /** T-3333: `line_pairs`, `line_twin_of` */
  pairs: number;
  twinOf: number;
  /** T-3542 */
  tphP: number[];
  periods: number;
  periodsOwn: number;
  hours: number[];
  hoursOwn: boolean;
  rows: ClockLine["rows"];
}

/** T-3542: a line's trains an hour per period and its rows; for four or five rows, its figures per row. */
function periodsOf(a: TrackApi, id: number, rowWeekend: ArrayLike<number>): Pick<LineRead, "tphP" | "periods" | "periodsOwn" | "hours" | "hoursOwn" | "rows"> {
  const periods = a.line_period_count(id), periodsOwn = a.line_periods_own(id), tphP = Array.from(a.line_tph_by_period(id));
  const hours = Array.from(a.line_hours(id)), hoursOwn = a.line_hours_own(id).length > 0;
  if (periods <= 3) return { tphP, periods, periodsOwn, hours, hoursOwn, rows: undefined };
  const auto = a.line_row_headways(id);
  return { tphP, periods, periodsOwn, hours, hoursOwn, rows: { figs: Array.from(a.line_rows(id)), set: Array.from(a.line_row_trains(id)), ...(auto.length ? { auto: Array.from(auto) } : {}), weekend: Array.from(rowWeekend) } };
}

/** T-4149: `TrackApi.line_weekends` of these lines, by id: each line's `line_weekend` and `line_row_weekend`. One call
 * for all: each of those alone works out every line's track limits, a pass over the whole network. */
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

/** the sets an edge row reads (`StateRows.edgeSets`) and a node row (`StateRows.nodeSets`) */
type EdgeSets = ReturnType<typeof StateRows.edgeSets>;
type TrackSets = ReturnType<typeof StateRows.trackSets>;
type NodeSets = ReturnType<typeof StateRows.nodeSets>;

/** a line with no phase tables (`TrackApi.line_phases` of a line with none) */
const NO_TABLE = new Float32Array(0);

/** a deep line's own calls before they are made (`StateRows.lines` makes them for every deep line after its first pass) */
const NO_OWN: Omit<LineOwn, "busRow"> = { auto: new Float64Array(0), fast: false, tram: false, loopKind: 0, oneWay: false, oneWayByTrack: false, limit: 0, fareDist: false, weekend: [], restTph: [], totals: [], shift: 0,
  tphP: [], periods: 0, periodsOwn: 0, hours: [], hoursOwn: false, rows: undefined, pairs: 0, twinOf: -1 };

const hex = (c: number) => "#" + c.toString(16).padStart(6, "0");

/** `TrackApi.line_auto`: a headway in seconds per level, or null for a line with counts by hand */
function autoOf(v: ArrayLike<number>): [number, number, number] | null {
  return v.length === 3 ? [v[0], v[1], v[2]] : null;
}

/** T-3521: a line's weekends (`TrackApi.line_weekend`), empty where they are the weekdays' at 100%. */
function weekendOf(w: ArrayLike<number>): number[] {
  return w.length === 8 && (w[0] !== 100 || w[1] !== 0) ? Array.from(w) : [];
}

/** a station row, whose name folds with its complex's (`foldNames`; a port's never does) */
const isStation = (r: ClockNode | undefined): r is ClockNode => !!r && r.platform > 0 && !r.port;

/** a station row as the complexes take it, the same object while the row is */
const geoOfRow = new WeakMap<ClockNode, StationGeo>();
export type StationGeo = { id: string; x: number; y: number; heading: number; length: number; line?: Float32Array };
export function rowGeo(r: ClockNode): StationGeo {
  let g = geoOfRow.get(r);
  if (!g) geoOfRow.set(r, (g = { id: String(r.id), x: r.x, y: r.y, heading: r.heading, length: r.platform, ...(r.line ? { line: r.line } : {}) }));
  return g;
}

/** T-3288, T-3759: the name station row `r` shows, and its complex's beside it where that is another (`hub`); `complex`: the
 * name of its complex when that has more than one station (its name source's stored name) */
function shows(r: ClockNode, complex: string | undefined): { name: string; hub: string | undefined } {
  const name = r.own || complex || r.name;
  return { name, hub: complex !== undefined && complex !== name ? complex : undefined };
}

function sameNumbers(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (!Object.is(a[i], b[i])) return false;
  return true;
}

export class StateRows {
  private owner: TrackApi | null = null;
  private frameKey: unknown = null;
  private edgeRows = new Map<number, ClockEdge>();
  /** T-3955: the single-lead links `edges` read last (`ClockState.leads`) */
  leads = new Float32Array(0);
  /** T-4774: whether that read had a piece of 3 or more tracks, or pieces side by side in a bundle (`ClockState.wide`) */
  wide = false;
  private nodeRows = new Map<number, ClockNode>();
  /** T-3288: the rows shown with a complex's name, by station (`foldNames`) */
  private folded = new Map<number, { from: ClockNode; name: string; hub: string | undefined; row: ClockNode }>();
  /** T-3750: each station's complex's name (`nameSource`), for the station buildings nobody named */
  private complexNames = new Map<number, string>();
  private names = new Map<number, string>();
  /** T-3759: each unbound station's own name, read once per change */
  private owns = new Map<number, string>();
  /** T-3759: each station's complex's name source (`nameSource`), by station, as the last rows read it */
  private heads = new Map<number, number>();
  /** T-3759: how many stations each station's complex has, as the last rows read it */
  private sizes = new Map<number, number>();
  /** T-3759: typed bound stations whose stored name is not their complex's, as the last rows read them
   * (an older save's, `takeOldNames`) */
  private apart = new Set<number>();
  /** T-4300: the complexes of the station rows (`isStation`), kept from what each read and patch changed: those the last
   * read folded the names by, and the stations a patch has given from the model since (the next read gives them again) */
  private cxb = new ComplexBuilder();
  private readCx: Complexes | null = null;
  private cxLive = new Set<number>();
  private lineKept = new Map<number, LineKept>();
  /** each line's phase tables (`line_phases`), by id, and all of them laid end to end as `phases`
   * answers (T-1540): the same array until a line's tables change */
  private phaseTables = new Map<number, Float32Array>();
  private phaseAll: Float32Array | null = null;
  /** T-4291: the model's stamp of each line's kept table (`line_phase_stamp`), so a line whose stamp is as kept is not read */
  private phaseStamps = new Map<number, number>();
  /** T-4280: the lines whose phase tables may differ from those last posted (`ClockState.touched.phases`), and whether
   * every line's may (the rows read whole) */
  phasesMoved = new Set<number>();
  phasesAll = true;
  /** a state carrying the phase tables was posted (a network's, or a train count's) */
  phasesPosted() { this.phasesMoved.clear(); this.phasesAll = false; }
  /** the tables changed since `phaseAll` was laid out, which of them, and whether any changed in length */
  private phaseStale = false;
  private phaseDirty = new Set<number>();
  private phaseLayout = false;
  /** lines whose tables the last `lines` found may have changed, and the lines it read */
  private phasePending = new Set<number>();
  private phaseSeen = new Set<number>();
  /** how many lines' tables the last `lines` read */
  phaseReads = 0;
  /** past this many lines to read the tables of, one call for all of them is quicker (T-1540; the
   * rows check sets it to 0 to cover that way as well) */
  static wholePhases = 48;
  /** T-4113: false makes every read call every record's own calls (the walk before regions; `?bounded=0`) */
  static bounded = true;
  /** T-4280: `?patch=check`: every other read of the phase tables takes them whole, so both ways name what changed */
  static alternate = false;
  private phaseCalls = 0;
  /** T-4113: the regions' station cap and the focus budget (the rows check sweeps them) */
  static regionCap = REGION_CAP;
  static focusBudget = FOCUS_BUDGET;
  readonly regions = new Regions(StateRows.regionCap);
  private scope: ReadScope | null = null;
  private busKept = new Map<number, BusKept>();
  /** T-4113: each node's own calls as last made */
  private nodeOwn = new Map<number, NodeOwn>();
  /** T-4113: the ends of track whose lines changed in the last read, read again in this one too (a platform's
   * ways are ordered by the lines on them as the read before left them, `PlatformLines.setLines`) */
  private carry = new Set<number>();
  /** T-4113: what the last read read again, for the notes' work counts */
  work = { edges: 0, nodes: 0, lines: 0, buses: 0, leaves: 0, left: 0, busWhy: "", foldMs: 0 };
  /** T-4291: what each read changed, numbered (workers/rowLog.ts): the post takes it instead of comparing every row */
  readonly log = new RowLog();
  /** T-4291: the read in progress (from `begin` to the end of `lines`): per kind the ids whose row in the list is another
   * object or is gone, and whether ids came, went or moved in order; `readAll` for a read that walked every record */
  private chg: [Set<number>, Set<number>, Set<number>] = [new Set(), new Set(), new Set()];
  private ord: [boolean, boolean, boolean] = [false, false, false];
  private readAll = true;
  private reading = false;
  /** T-4506: rows a patch read (`touchedRows`) since the last read began: the page may hold them patched, and a change
   * outside an edit to the records they name is patched again (clockPatch.ts `patchOutside`) */
  patchedSince = false;
  /** T-4291: the lists as the last read left them, patched by id: the edges and the model's nodes (unfolded) in id order,
   * the nodes after the names are folded, and the bus stops' nodes after them */
  private edgeList: ClockEdge[] = [];
  private rawNodes: ClockNode[] = [];
  private busTail: ClockNode[] = [];
  /** T-4299: the bus stops' nodes by id (review21: `nodeNow` found them one by one) */
  private busTailOf = new Map<number, ClockNode>();
  /** the number of the read that made the lists last handed out (`ClockState.rowsRead`) */
  get lastRead(): number { return this.log.next - 1; }
  /** T-4291: the model's node rows as the last read left them (names not folded), in id order; never to be changed */
  modelNodes(): readonly ClockNode[] { return this.rawNodes; }
  /** T-4299: whether the last read left regions for the next one (a rows state's focus): the rows outside them are the
   * model's, those in them may be from before an edit */
  get behind(): boolean { return this.regions.behind(); }
  /** T-4291: the number of the read in progress, or of the last one once it is done */
  get readNumber(): number { return this.reading ? this.log.next : this.log.next - 1; }
  /** T-4291: the ids of kind `k` (0 edges, 1 nodes, 2 lines) whose row in the list changed or went in the reads after read `n`
   * up to the one in progress; null where that is not known (a whole read among them, `n` too old) */
  changedSince(n: number, k: 0 | 1 | 2): Set<number> | null {
    const s = this.log.since(n + 1);
    if (!s) return null;
    if (this.reading) {
      if (this.readAll) return null;
      for (const id of this.chg[k]) s.ids[k].add(id);
    }
    return s.ids[k];
  }
  /** T-4291: the changes of the read in progress (or the last one): per kind (0 edges, 1 nodes, 2 lines) the ids whose row
   * in the list is another object or is gone; null for a read that walked every record */
  changes(k: 0 | 1 | 2): ReadonlySet<number> | null { return this.readAll ? null : this.chg[k]; }
  /** T-4291: the rows the last read handed out, by id: an edge's, a node's as shown (its name folded; a bus stop's too), a
   * line's */
  edgeNow(id: number): ClockEdge | undefined { return this.edgeRows.get(id); }
  nodeNow(id: number): ClockNode | undefined { return this.folded.get(id)?.row ?? this.nodeRows.get(id) ?? this.busTailOf.get(id); }
  lineNow(id: number): ClockLine | undefined { return this.lineKept.get(id)?.row; }

  /** Forget every row: the next read is a full one. */
  reset() {
    this.owner = null;
    this.edgeRows.clear();
    this.nodeRows.clear();
    this.folded.clear();
    this.complexNames.clear();
    this.names.clear();
    this.owns.clear();
    this.heads.clear();
    this.sizes.clear();
    this.apart.clear();
    this.cxb = new ComplexBuilder();
    this.readCx = null;
    this.cxLive.clear();
    this.lineKept.clear();
    this.phaseTables.clear();
    this.phaseStamps.clear();
    this.phaseAll = null;
    this.phaseStale = this.phaseLayout = false;
    this.phaseDirty.clear();
    this.phasePending.clear();
    this.phaseSeen = new Set();
    this.phasesMoved.clear();
    this.phasesAll = true;
    this.regions.reset();
    this.scope = null;
    this.busKept.clear();
    this.nodeOwn.clear();
    this.carry.clear();
    this.lastSets.clear();
    this.eSets = this.nSets = null;
    this.flagsOwed = { edgesAll: true, nodesAll: true, edges: new Set(), nodes: new Set() };
    this.lastNodes = null;
    this.nameSent.clear();
    this.namesMoved = [];
    this.edgeList = [];
    this.rawNodes = [];
    this.busTail = [];
    this.busTailOf.clear();
    this.reading = false;
    // (a reader of the rows from before compares whole)
    this.log.add(true);
  }

  /** T-4291: the read in progress goes in the log */
  private commit() {
    if (!this.reading) return;
    this.reading = false;
    this.log.add(this.readAll, this.chg, this.ord);
  }

  /** A kept model node's row (not a bus stop's). */
  nodeRow(id: number): ClockNode | undefined {
    return this.nodeRows.get(id);
  }

  /** A different model or frame than the rows were read from: start again. */
  bind(a: TrackApi, frameKey: unknown) {
    if (this.owner !== a || this.frameKey !== frameKey) {
      this.reset();
      this.owner = a;
      this.frameKey = frameKey;
    }
  }

  /** Take the model's name changes into the kept names. Called before any name is looked up. */
  private syncNames(a: TrackApi) {
    const changed = a.take_name_changes();
    if (changed.length && changed[0] === ALL) { this.names.clear(); this.owns.clear(); this.lastNodes = null; }
    else for (const id of changed) { this.names.delete(id); this.owns.delete(id); this.namesMoved.push(id); }
  }
  /** T-4113: stations named anew since the last nodes read, read again by it */
  private namesMoved: number[] = [];

  /** T-3759: a station's own name, "" while bound: kept, read once per change. */
  private own(a: TrackApi, id: number): string {
    let n = this.owns.get(id);
    if (n === undefined) {
      n = a.station_own(id);
      this.owns.set(id, n);
    }
    return n;
  }

  /** A station's name: kept, read once per change. */
  nameOf(a: TrackApi, id: number, frameKey: unknown): string {
    this.bind(a, frameKey);
    this.syncNames(a);
    return this.name(a, id);
  }

  private name(a: TrackApi, id: number): string {
    let n = this.names.get(id);
    if (n === undefined) {
      n = a.node_name(id);
      this.names.set(id, n);
    }
    return n;
  }

  /** The state's rows, a node's name or a line's heavy parts read again only where the model says
   * they changed. The nodes list is the model's nodes in order, then a bus line's stops that are no
   * station. */
  read(a: TrackApi, env: RowEnv, frameKey: unknown, ups: Map<number, number> = upgradesOf(a), focus?: Focus): { edges: ClockEdge[]; nodes: ClockNode[]; lines: ClockLine[] } {
    this.bind(a, frameKey);
    this.begin(a, focus);
    const edges = this.edges(a), nodes = this.nodes(a, env, ups);
    return { edges, nodes, lines: this.lines(a, env, nodes) };
  }

  /** T-4113: what this read takes again (`edges`, `nodes` and `lines` read it; without it they read everything):
   * the regions an edit dirtied since the last read, or with a focus past `FOCUS_BUDGET` those in it first. */
  begin(a: TrackApi, focus?: Focus) {
    this.commit();
    this.patchedSince = false;
    const li = a.lines_info();
    a.set_line_stamps(StateRows.bounded);
    const touched = a.take_touched(), changed = a.take_changed_lines();
    this.oweFlags(a.take_flag_changes());
    this.nameSent.clear();
    // every line again after a load or repricing; every edge and node after a load, the focus's first in a rows state
    const linesAll = touched[0] === ALL || (changed.length > 0 && changed[0] === ALL) || !this.lineKept.size;
    const all = !StateRows.bounded || touched[0] === ALL || !this.edgeRows.size;
    // (repricing for water or terrain moves edge prices no edit touched: every record is visited then)
    const walk = !StateRows.bounded || all || linesAll;
    const R = this.regions;
    const t = all ? undefined : this.touchedIds(touched);
    // T-4291: otherwise the model is asked for the records the edits touched alone, and the regions move by them: it lists
    // every record whose numbers an edit moves, those it works out again included (an edge's ends, a run of single track's
    // ways and their ends: `Network::derive`); what the lines move is found below (notes/T-4291.md "What names a change")
    let ei: Float64Array, ni: Float64Array;
    if (walk) {
      ei = a.edges_info();
      ni = a.nodes_info();
      R.sync(ni, ei, t);
    } else {
      ei = a.edges_info_of(Uint32Array.from(t!.edges));
      ni = a.nodes_info_of(Uint32Array.from(t!.nodes));
      R.syncTouched(ni, ei, t!);
    }
    this.reading = true;
    this.readAll = walk;
    this.chg = [new Set(), new Set(), new Set()];
    this.ord = [false, false, false];
    const nodes = new Set<number>(this.carry), edges = new Set<number>();
    /** the edit's own records' ends: their regions are the focus's */
    const own: number[] = [], mine = new Set<number>();
    this.carry = new Set();
    if (all) R.markAll();
    else {
      const ne = touched[0];
      for (let k = 1; k <= ne; k++) { R.markEdge(touched[k]); edges.add(touched[k]); mine.add(touched[k]); }
      for (let k = 1 + ne; k < touched.length; k++) { R.markNode(touched[k]); nodes.add(touched[k]); own.push(touched[k]); }
    }
    // the lines read again whole, their heavy parts now: track whose lines changed (a one-way arrow the model works
    // out from them, the order of a platform's ways, a junction's crossing moves) is read again at its ends
    const dirty = new Set<number>(linesAll ? [] : changed);
    const heavies = new Map<number, Heavy>(), bus = new Map<number, boolean>(), fresh = new Set<number>();
    const mark = (v: number) => {
      edges.add(v >> 1);
      const e = R.endsOf(v >> 1);
      if (e) { nodes.add(e[0]); nodes.add(e[1]); this.carry.add(e[0]); this.carry.add(e[1]); }
    };
    const pairs = (p: readonly number[] | undefined) => {
      const s = new Set<number>();
      if (p) for (let i = 0; i + 1 < p.length; i++) s.add(p[i] * PAIR + p[i + 1]);
      return s;
    };
    const moved = (p: readonly number[] | undefined, q: readonly number[] | undefined) => {
      const was = new Set(p ?? []), now = new Set(q ?? []);
      for (const v of was) if (!now.has(v)) mark(v);
      for (const v of now) if (!was.has(v)) mark(v);
      // T-4291: a move that came or went (two entries run on through their node) moves the node's crossing flag
      // (`conflict_nodes`) though no entry came or went
      const pw = pairs(p), pn = pairs(q);
      for (const k of pw) if (!pn.has(k)) { mark(Math.floor(k / PAIR)); mark(k % PAIR); }
      for (const k of pn) if (!pw.has(k)) { mark(Math.floor(k / PAIR)); mark(k % PAIR); }
    };
    for (let i = 0; i < li.length; i += 22) {
      const id = li[i], ok = li[i + 2] === 1, running = li[i + 3] === 1;
      const isBus = a.is_bus(id) || a.is_ferry(id);
      bus.set(id, isBus);
      const prev = this.lineKept.get(id);
      if (!(linesAll || !prev || dirty.has(id) || prev.row.ok !== ok || prev.row.running !== running)) continue;
      fresh.add(id);
      const h = this.heavy(a, id, ok);
      heavies.set(id, h);
      // (a line that stops or starts counting, ok or running, moves what its track derives from the lines, such as a
      // junction's crossing moves, with no entry of its path moving: its whole track is read again. T-4291: so does one
      // whose trains start or stop running back (one way, a loop), which takes or gives its own way back's moves)
      const flip = !!prev && (prev.row.ok !== ok || prev.row.running !== running || (!isBus && (prev.row.oneWay !== a.line_one_way(id) || prev.row.oneWayByTrack !== a.line_one_way_by_track(id) || prev.row.loopKind !== a.line_loop(id))));
      if (!isBus) for (const k of ["path", "planPath", "back"] as const) if (flip) { moved(prev.heavy[k], []); moved([], h[k]); } else moved(prev?.heavy[k], h[k]);
    }
    // a line gone: its track too
    if (this.lineKept.size) {
      const now = new Set<number>(); for (let i = 0; i < li.length; i += 22) now.add(li[i]);
      for (const [id, k] of this.lineKept) if (!now.has(id) && !k.row.bus) { moved(k.heavy.path, []); moved(k.heavy.planPath, []); moved(k.heavy.back, []); }
    }
    if (mine.size) for (let i = 0; i < ei.length; i += 10) if (mine.has(ei[i])) own.push(ei[i + 1], ei[i + 2]);
    const taken = R.take(focus ? { ...focus, nodes: [...(focus.nodes ?? []), ...own] } : undefined, StateRows.focusBudget);
    for (const n of taken.nodes) nodes.add(n);
    for (const e of taken.edges) edges.add(e);
    // lines stopping where the read reads again have their own calls made again (a twin, a pair)
    const lines = new Set<number>(fresh);
    if (!linesAll && nodes.size) for (const [id, k] of this.lineKept) if (k.row.stops.some((s) => nodes.has(s))) lines.add(id);
    // (an "everything" a focus split leaves the rest to the bulk numbers now and its regions to the next read)
    this.scope = { all: taken.all || all && (!focus || !StateRows.bounded), walk, linesAll, ei, ni, li, edges, nodes, lines, heavies, fresh, bus, taken, dirty };
    this.work = { edges: 0, nodes: 0, lines: 0, buses: 0, leaves: taken.leaves, left: taken.left, busWhy: "", foldMs: 0 };
  }

  /** the read's scope, begun now when `begin` was not called (a caller reading one part) */
  private scoped(a: TrackApi): ReadScope {
    if (!this.scope) this.begin(a);
    return this.scope!;
  }

  /** the model's sets an edge row reads, each read whole */
  static edgeSets(a: TrackApi) {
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
    return { offEdges, hsrEdges, oneWays, joins, limits, ramps };
  }

  /** The track rework's records an edge row reads (T-3955, T-4038, T-4085), each read whole: each piece's bundle and slot,
   * each track's offset and where it is drawn at the piece's ends, the ways of pieces whose tracks run ways of their own,
   * the tracks still in the blueprint on constructed pieces, and the single-lead links */
  static trackSets(a: TrackApi) {
    const bn = a.edge_bundles(), bundles = new Map<number, [number, number]>();
    for (let k = 0; k + 2 < bn.length; k += 3) bundles.set(bn[k], [bn[k + 1], bn[k + 2]]);
    // T-3955: each track's offset and where it is drawn at the piece's ends, per piece in track id order
    const tr = a.track_rows(), offsets = new Map<number, number[]>(), rowsEnd = 1 + 7 * tr[0];
    const leads = tr.slice(rowsEnd);
    // (only pieces not drawn as `offsetsOf` draws them without: single track on its centre line, double 2 m either side)
    for (let k = 1; k + 6 < rowsEnd; k += 7) {
      const e = tr[k + 1], o = tr[k + 3];
      if (tr[k + 5] === o && tr[k + 6] === o && (k + 7 >= rowsEnd || tr[k + 8] !== e) && (k < 8 || tr[k - 6] !== e) && o === 0) continue;
      let v = offsets.get(e);
      if (!v) offsets.set(e, (v = []));
      v.push(o, tr[k + 5], tr[k + 6]);
    }
    // T-4038: pieces running ways of their own, each slot's way; drawn track by track, so their offsets stay
    const own = a.own_way_pieces(), ways = new Map<number, number[]>();
    for (let k = 0; k + 1 < own.length; k += 2 + own[k + 1]) ways.set(own[k], Array.from(own.subarray(k + 2, k + 2 + own[k + 1])));
    // T-4085: tracks still in the blueprint on constructed pieces, by index and by slot
    const pl = a.planned_tracks(), planned = new Map<number, [number[], number[]]>();
    for (let k = 0; k + 2 < pl.length; k += 3) {
      let v = planned.get(pl[k]);
      if (!v) planned.set(pl[k], (v = [[], []]));
      v[0].push(pl[k + 1]);
      v[1].push(pl[k + 2]);
    }
    // a double whose two tracks are both at their own 2 m either side is drawn as without, in the order the app assumes
    // (track 0 on the right looking a to b); left-hand running lays them the other way round, and what is told per track
    // (loose ends, planned tracks) names them by that order
    for (const [e, v] of offsets) if (!ways.has(e) && v.length === 6 && v[0] === -2 && v[3] === 2 && v[1] === v[0] && v[2] === v[0] && v[4] === v[3] && v[5] === v[3]) offsets.delete(e);
    // T-4828: tracks pushed apart at stations (`TrackApi::spreads`), per piece each push as `ClockEdge.spread` has it
    const sp = a.spreads(), spread = new Map<number, number[]>();
    for (let k = 0; k + 8 < sp.length; k += 9) {
      let v = spread.get(sp[k + 1]);
      if (!v) spread.set(sp[k + 1], (v = []));
      v.push(sp[k + 2], sp[k + 3], sp[k + 4], sp[k + 5], sp[k + 6], sp[k + 7]);
    }
    // T-4067: track ends connected to nothing across their node, per piece each track's bits in id order (1 a, 2 b)
    const lt = a.loose_track_ends(), loose = new Map<number, number[]>();
    for (let k = 0; k + 2 < lt.length; k += 3) {
      let v = loose.get(lt[k]);
      if (!v) loose.set(lt[k], (v = []));
      while (v.length <= lt[k + 1]) v.push(0);
      v[lt[k + 1]] |= 1 << lt[k + 2];
    }
    // T-3973: tracks open only to some lines, per piece each one's slot, line count and lines
    const pu = a.track_purposes(), purpose = new Map<number, number[]>();
    for (let k = 0; k + 2 < pu.length; k += 3 + pu[k + 2]) {
      let v = purpose.get(pu[k]);
      if (!v) purpose.set(pu[k], (v = []));
      v.push(pu[k + 1], pu[k + 2], ...pu.subarray(k + 3, k + 3 + pu[k + 2]));
    }
    // T-4775: tracks of 3+ whose way the player set, per piece their slots
    const st = a.set_way_tracks(), setSlots = new Map<number, number[]>();
    for (let k = 0; k + 1 < st.length; k += 2) {
      let v = setSlots.get(st[k]);
      if (!v) setSlots.set(st[k], (v = []));
      v.push(st[k + 1]);
    }
    return { bundles, offsets, ways, planned, leads, loose, purpose, setSlots, spread };
  }
  /** the pieces whose `trackSets` records differ between two reads */
  private static tracksMoved(was: TrackSets, now: TrackSets, into: Set<number>) {
    const pairs = (m: Map<number, [number[], number[]]>, k: number) => { const v = m.get(k); return v ? [...v[0], -1, ...v[1]] : NO_OFFSETS; };
    const cmp = <V>(x: Map<number, V>, y: Map<number, V>, val: (m: Map<number, V>, k: number) => ArrayLike<number>) => {
      for (const k of y.keys()) if (!sameNumbers(val(x, k), val(y, k))) into.add(k);
      for (const k of x.keys()) if (!y.has(k)) into.add(k);
    };
    cmp(was.bundles, now.bundles, (m, k) => m.get(k) ?? NO_OFFSETS);
    cmp(was.offsets, now.offsets, (m, k) => m.get(k) ?? NO_OFFSETS);
    cmp(was.spread, now.spread, (m, k) => m.get(k) ?? NO_OFFSETS);
    cmp(was.ways, now.ways, (m, k) => m.get(k) ?? NO_OFFSETS);
    cmp(was.planned, now.planned, pairs);
    cmp(was.loose, now.loose, (m, k) => m.get(k) ?? NO_OFFSETS);
    cmp(was.purpose, now.purpose, (m, k) => m.get(k) ?? NO_OFFSETS);
    cmp(was.setSlots, now.setSlots, (m, k) => m.get(k) ?? NO_OFFSETS);
  }

  /** an edge's row from its `edges_info` numbers at `ei[i]`, the sets and its own calls (T-4214: the one place a row is made) */
  private static edgeRow(id: number, ei: ArrayLike<number>, i: number, s: ReturnType<typeof StateRows.edgeSets>, tk: TrackSets, kind: number, setWay: 0 | 1 | 2 | 3, autoWay: 0 | 1 | 2): ClockEdge {
    const bs = tk.bundles.get(id), ways = tk.ways.get(id), pt = tk.planned.get(id), lo = tk.loose.get(id), pu = tk.purpose.get(id), ss = tk.setSlots.get(id), sp = tk.spread.get(id);
    return { id, a: ei[i + 1], b: ei[i + 2], tracks: ei[i + 3], built: ei[i + 4] === 1, off: s.offEdges.has(id), hsr: s.hsrEdges.has(id), kind, oneWay: s.oneWays.get(id) ?? 0, join: s.joins.get(id) ?? 0, setWay, autoWay,
      lengthM: ei[i + 5], cost: ei[i + 6], vminKmh: ei[i + 7], limit: s.limits.get(id) ?? 0, ramp: s.ramps.get(id) ?? 0,
      bundle: bs?.[0] ?? 0, slot: bs?.[1] ?? 0, offsets: tk.offsets.get(id) ?? NO_OFFSETS, ...(sp ? { spread: sp } : {}), ...(ways ? { ways } : {}), ...(pt ? { planned: pt[0], plannedSlots: pt[1] } : {}), ...(lo ? { loose: lo } : {}), ...(pu ? { purpose: pu } : {}), ...(ss ? { setSlots: ss } : {}), levelMin: ei[i + 8], levelMax: ei[i + 9] };
  }
  /** an edge's own calls: its kind, and on single track its way as set and as worked out */
  private static edgeOwn(a: TrackApi, id: number, tracks: number): { kind: number; setWay: 0 | 1 | 2 | 3; autoWay: 0 | 1 | 2 } {
    const k = a.edge_kind(id);
    // T-3078: 1 is high speed, which is rail
    return { kind: k >= 2 ? k : 0, setWay: (tracks === 1 ? a.edge_oneway(id) : 0) as 0 | 1 | 2 | 3, autoWay: (tracks === 1 ? a.edge_infer(id) : 0) as 0 | 1 | 2 };
  }

  edges(a: TrackApi): ClockEdge[] {
    const sc = this.scoped(a);
    const kept = this.edgeRows;
    // T-4113: a record no edit touched whose sets are as last read is kept without a look
    const patch = !sc.walk, setMoved = new Set<number>();
    let sets: EdgeSets;
    const owed = this.flagsOwed;
    if (sc.walk || owed.edgesAll || !this.eSets) {
      sets = StateRows.edgeSets(a);
      for (const [k, v] of Object.entries(sets)) { if (patch) StateRows.moved(this.lastSets.get("e" + k), v, setMoved); this.lastSets.set("e" + k, v); }
    } else {
      // T-4299: the sets as last read, patched by the edges the model says moved
      sets = this.eSets;
      const ids = [...owed.edges];
      StateRows.patchEdgeSets(sets, a.edge_flags_of(Uint32Array.from(ids)), ids);
      for (const id of ids) setMoved.add(id);
    }
    this.eSets = sets;
    owed.edgesAll = false;
    owed.edges.clear();
    // T-3444 (a stage of the track rework): the track records are read whole each read, and the pieces whose records moved
    // join the scope, as the sets' do; the model does not yet name them
    const tk = StateRows.trackSets(a);
    this.leads = tk.leads;
    // (a piece of 3 or more has its offsets, 3 numbers a track; T-4827: or pieces side by side, the slots of a bundle)
    const slotsIn = new Map<number, Set<number>>();
    for (const [b, s] of tk.bundles.values()) if (b) slotsIn.set(b, (slotsIn.get(b) ?? new Set()).add(s));
    this.wide = [...tk.offsets.values()].some((v) => v.length >= 9) || [...slotsIn.values()].some((s) => s.size > 1);
    if (patch && this.lastTracks) StateRows.tracksMoved(this.lastTracks, tk, setMoved);
    this.lastTracks = tk;
    for (const id of setMoved) {
      sc.edges.add(id);
      // (T-4291: a way or a join that moved moves what the rows at its ends derive from the track there, the unusable ends)
      const e = this.regions.endsOf(id);
      if (e) { sc.nodes.add(e[0]); sc.nodes.add(e[1]); }
    }
    if (sc.walk) return (this.edgeList = this.walkEdges(a, sc, sets, tk));
    // T-4291: the edges in the read's scope alone, as the model has them now; every other edge's row is as last read
    const ids = Uint32Array.from([...sc.edges].sort((x, y) => x - y));
    const ei = a.edges_info_of(ids), chg = this.chg[0], live = new Set<number>();
    let order = false;
    for (let i = 0; i < ei.length; i += 10) {
      const id = ei[i];
      live.add(id);
      this.work.edges++;
      const { kind, setWay, autoWay } = StateRows.edgeOwn(a, id, ei[i + 3]);
      const r = kept.get(id);
      if (r && StateRows.edgeSame(r, ei, i, sets, tk, kind, setWay, autoWay)) continue;
      if (!r) order = true;
      kept.set(id, StateRows.edgeRow(id, ei, i, sets, tk, kind, setWay, autoWay));
      chg.add(id);
    }
    for (const id of ids) if (!live.has(id) && kept.delete(id)) { chg.add(id); order = true; }
    if (order) this.ord[0] = true;
    return (this.edgeList = patchList(this.edgeList, kept, chg, order));
  }

  /** whether kept row `r` is what `edgeRow` would make now */
  private static edgeSame(r: ClockEdge, ei: ArrayLike<number>, i: number, s: ReturnType<typeof StateRows.edgeSets>, tk: TrackSets, kind: number, setWay: number, autoWay: number): boolean {
    const id = ei[i], bs = tk.bundles.get(id), pt = tk.planned.get(id);
    return r.a === ei[i + 1] && r.b === ei[i + 2] && r.tracks === ei[i + 3] && r.built === (ei[i + 4] === 1) && r.off === s.offEdges.has(id) && r.hsr === s.hsrEdges.has(id) && r.kind === kind && r.oneWay === (s.oneWays.get(id) ?? 0)
      && r.join === (s.joins.get(id) ?? 0) && r.limit === (s.limits.get(id) ?? 0) && r.ramp === (s.ramps.get(id) ?? 0) && r.setWay === setWay && r.autoWay === autoWay
      && r.bundle === (bs?.[0] ?? 0) && r.slot === (bs?.[1] ?? 0) && sameNumbers(r.offsets ?? NO_OFFSETS, tk.offsets.get(id) ?? NO_OFFSETS) && sameNumbers(r.spread ?? NO_OFFSETS, tk.spread.get(id) ?? NO_OFFSETS) && sameNumbers(r.ways ?? NO_OFFSETS, tk.ways.get(id) ?? NO_OFFSETS)
      && sameNumbers(r.planned ?? NO_OFFSETS, pt?.[0] ?? NO_OFFSETS) && sameNumbers(r.plannedSlots ?? NO_OFFSETS, pt?.[1] ?? NO_OFFSETS)
      && sameNumbers(r.loose ?? NO_OFFSETS, tk.loose.get(id) ?? NO_OFFSETS) && sameNumbers(r.purpose ?? NO_OFFSETS, tk.purpose.get(id) ?? NO_OFFSETS)
      && sameNumbers(r.setSlots ?? NO_OFFSETS, tk.setSlots.get(id) ?? NO_OFFSETS)
      && Object.is(r.lengthM, ei[i + 5]) && Object.is(r.cost, ei[i + 6]) && Object.is(r.vminKmh, ei[i + 7]) && r.levelMin === ei[i + 8] && r.levelMax === ei[i + 9];
  }

  /** every edge visited (its bulk numbers compared), as before T-4291: a load, `?patch=walk`, repricing */
  private walkEdges(a: TrackApi, sc: ReadScope, sets: ReturnType<typeof StateRows.edgeSets>, tk: TrackSets): ClockEdge[] {
    const ei = sc.ei;
    const { offEdges, hsrEdges, oneWays, joins, limits, ramps } = sets;
    const out: ClockEdge[] = [];
    const kept = this.edgeRows;
    const seen = new Set<number>();
    for (let i = 0; i < ei.length; i += 10) {
      const id = ei[i];
      const off = offEdges.has(id), hsr = hsrEdges.has(id);
      const tracks = ei[i + 3], built = ei[i + 4] === 1, oneWay = oneWays.get(id) ?? 0, join = joins.get(id) ?? 0, limit = limits.get(id) ?? 0, ramp = ramps.get(id) ?? 0;
      let r = kept.get(id);
      // T-4113: the edge's own calls where the read takes it again, or anything bulk about it moved
      const deep = !r || sc.all || sc.edges.has(id) || (r.a !== ei[i + 1] || r.b !== ei[i + 2] || r.tracks !== tracks || r.built !== built || r.off !== off || r.hsr !== hsr || r.oneWay !== oneWay || r.join !== join || r.limit !== limit || r.ramp !== ramp);
      if (deep) this.work.edges++;
      const { kind, setWay, autoWay } = !deep ? r! : StateRows.edgeOwn(a, id, tracks);
      if (!r || !StateRows.edgeSame(r, ei, i, sets, tk, kind, setWay, autoWay)) {
        r = StateRows.edgeRow(id, ei, i, sets, tk, kind, setWay, autoWay);
        kept.set(id, r);
      }
      seen.add(id);
      out.push(r);
    }
    if (kept.size !== seen.size) for (const id of kept.keys()) if (!seen.has(id)) kept.delete(id);
    return out;
  }

  /** the model's sets a node row reads, each read whole */
  static nodeSets(a: TrackApi, ups: Map<number, number>) {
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
    return { offStations, namedStations, unbound, ones, onePlatforms, fares, upUpkeep, ups };
  }

  /** a node's own calls (T-2194: a port has no track, so no platform line) */
  private static nodeOwnOf(a: TrackApi, env: RowEnv, id: number, ni: ArrayLike<number>, i: number, one: number, changed?: ReadonlyMap<number, readonly [number, number] | null>) {
    const platform = ni[i + 7];
    const port = platform > 0 && a.is_port(id);
    const brtStation = platform > 0 && !port && a.is_brt_station(id);
    const kind = a.node_kind(id) >= 2 ? a.node_kind(id) : 0;
    const oneHeading = one === 1 ? a.station_one_heading(id) : undefined;
    // a station with no track end at it stands inside a piece
    const anchor = platform > 0 && !port && !brtStation && ni[i + 4] === 0 ? a.station_anchor(id)[0] : undefined;
    const sl = anchor !== undefined ? a.station_slots(id) : undefined, slots = sl?.length ? Array.from(sl) : undefined;
    const fc = anchor !== undefined ? a.station_faces(id) : undefined, faces = fc?.length ? Array.from(fc) : undefined;
    const line = platform > 0 && !port ? (changed ? env.platformLineNow?.(a, id, ni[i + 1], ni[i + 2], platform, changed, anchor) : env.platformLine?.(a, id, ni[i + 1], ni[i + 2], platform, anchor)) : undefined;
    return { port, brtStation, kind, oneHeading, anchor, slots, faces, line };
  }

  /** a node's row from its `nodes_info` numbers at `ni[i]`, before names are folded (T-4214: the one place a row is made) */
  private static nodeRow(a: TrackApi, env: RowEnv, id: number, ni: ArrayLike<number>, i: number, f: { stationOff: boolean; upgrades: number; name: string; named: boolean; own: string; one: 0 | 1 | 2; onePlatform: boolean; fare: number; upgradeUpkeep: number },
    o: NodeOwn): ClockNode {
    const flying = (ni[i + 6] & 1) === 1, crosses = (ni[i + 6] & 2) === 2, unusable = ((ni[i + 6] >> 2) & 3) as 0 | 1 | 2 | 3;
    const { stationOff, upgrades, name, named, own, one, onePlatform, fare, upgradeUpkeep } = f, { port, brtStation, kind, oneHeading, anchor, slots, faces, line } = o;
    const [lng, lat] = env.lngLat(ni[i + 1], ni[i + 2]);
    const berth = port ? a.port_berth(id) : null;
    return { id, x: ni[i + 1], y: ni[i + 2], lng, lat, level: ni[i + 3], ports: ni[i + 4], builtPorts: ni[i + 5], flying, ...(crosses ? { crosses: true as const } : {}), ...(unusable ? { unusable } : {}), platform: ni[i + 7], stationBuilt: ni[i + 8] === 1, stationOff, upgrades, ...(fare ? { fare } : {}), name, heading: ni[i + 9], ...(named ? { named: true as const } : {}), ...(own ? { own } : {}), ...(line ? { line } : {}), ...(kind ? { kind } : {}),
      ...(one ? { one } : {}), ...(oneHeading !== undefined ? { oneHeading } : {}), ...(onePlatform ? { onePlatform: true as const } : {}), ...(anchor !== undefined ? { anchor } : {}), ...(slots ? { slots } : {}), ...(faces ? { faces } : {}), ...(upgradeUpkeep ? { upgradeUpkeep } : {}),
      ...(berth && berth.length === 2 ? { port: env.lngLat(berth[0], berth[1]) } : {}), ...(brtStation ? { brtStation: true as const } : {}) };
  }

  nodes(a: TrackApi, env: RowEnv, given?: Map<number, number>): ClockNode[] {
    const sc = this.scoped(a);
    this.syncNames(a);
    const patch = !sc.walk;
    let sets: NodeSets;
    // (with what moved since `begin`: an older save's stations unbound between two reads of the nodes, `adopt_old_names`)
    this.oweFlags(a.take_flag_changes());
    const owed = this.flagsOwed;
    if (sc.walk || owed.nodesAll || !this.nSets) {
      sets = StateRows.nodeSets(a, given ?? upgradesOf(a));
      for (const [k, v] of Object.entries(sets)) { if (patch) StateRows.moved(this.lastSets.get("n" + k), v, sc.nodes); this.lastSets.set("n" + k, v); }
    } else {
      // T-4299: the sets as last read, patched by the nodes the model says moved
      sets = this.nSets;
      const ids = [...owed.nodes];
      StateRows.patchNodeSets(sets, a.node_flags_of(Uint32Array.from(ids)), ids);
      for (const id of ids) sc.nodes.add(id);
    }
    this.nSets = sets;
    owed.nodesAll = false;
    owed.nodes.clear();
    const ups = sets.ups;
    for (const id of this.namesMoved) sc.nodes.add(id);
    this.namesMoved = [];
    const kept = this.nodeRows;
    /** the ids whose row (names not folded) is another object or gone */
    const rows = new Set<number>();
    let order = false;
    if (sc.walk) this.rawNodes = this.walkNodes(a, env, sc, sets, ups);
    else {
      // T-4291: the nodes in the read's scope alone, as the model has them now; every other node's row is as last read
      const ids = Uint32Array.from([...sc.nodes].sort((x, y) => x - y));
      const ni = a.nodes_info_of(ids), live = new Set<number>();
      for (let i = 0; i < ni.length; i += 10) {
        const id = ni[i];
        live.add(id);
        this.work.nodes++;
        const r0 = kept.get(id), r = this.nodeRead(a, env, id, ni, i, sets, ups, r0);
        if (r === r0) continue;
        kept.set(id, r);
        rows.add(id);
        if (!r0) order = true;
      }
      for (const id of ids) {
        if (live.has(id) || !kept.delete(id)) continue;
        rows.add(id);
        order = true;
        this.nodeOwn.delete(id);
        // a station no longer there keeps no name
        this.names.delete(id);
      }
      this.rawNodes = patchList(this.rawNodes, kept, rows, order);
    }
    // T-4300: the names folded again only for the complexes this read's rows and the patches since the last read changed,
    // and for the stations whose rows did (a name, a binding, a type); a read that walks folds every one
    const tf = performance.now();
    const inp = env.complexInputs?.(a), shown = new Set(rows);
    const cx = this.lastNodes && !sc.walk && inp && this.cxb.ready(inp.frame) ? this.cxb.patch(this.stationChanges(rows), inp.links, inp.kAt, inp.frame, inp.apart, inp.buildings) : null;
    this.cxLive.clear();
    const ch = cx ? complexChanges(this.readCx, cx) : null;
    if (ch && !rows.size && !ch.size) { this.work.foldMs = performance.now() - tf; return this.lastNodes!.slice(); }
    let out: ClockNode[];
    if (cx && ch) {
      this.foldSome(cx, [...rows, ...Array.from(ch, Number)], shown);
      this.readCx = cx;
      const by = new Map<number, ClockNode>();
      for (const id of shown) { const r = this.folded.get(id)?.row ?? this.nodeRows.get(id); if (r) by.set(id, r); }
      out = patchList(this.lastNodes!, by, shown, order);
    } else {
      out = this.rawNodes.slice();
      this.foldAll(out, inp, shown);
    }
    this.work.foldMs = performance.now() - tf;
    for (const id of shown) this.chg[1].add(id);
    if (order) this.ord[1] = true;
    this.lastNodes = out;
    return out.slice();
  }

  /** T-4300: the stations among the rows a read changed, and those a patch gave from the model since the last read, as
   * the rows have them now (null where no station) */
  private stationChanges(rows: ReadonlySet<number>): [string, StationGeo | null][] {
    const out: [string, StationGeo | null][] = [];
    const put = (id: number) => { const r = this.nodeRows.get(id); out.push([String(id), isStation(r) ? rowGeo(r) : null]); };
    for (const id of rows) put(id);
    for (const id of this.cxLive) if (!rows.has(id)) put(id);
    return out;
  }

  /** a node in the read's scope: its own calls made, and its row, the kept one `r` where that is what it would be now */
  private nodeRead(a: TrackApi, env: RowEnv, id: number, ni: ArrayLike<number>, i: number, sets: ReturnType<typeof StateRows.nodeSets>, ups: Map<number, number>, r: ClockNode | undefined): ClockNode {
    const { offStations, namedStations, unbound, ones, onePlatforms, fares, upUpkeep } = sets;
    const platform = ni[i + 7];
    const stationOff = offStations.has(id), upgrades = ups.get(id) ?? 0;
    const name = platform > 0 ? this.name(a, id) : "";
    const named = platform > 0 && namedStations.has(id);
    const own = platform > 0 && unbound.has(id) ? this.own(a, id) : "";
    const onePlatform = onePlatforms.has(id), one = ones.get(id) ?? 0;
    const fare = fares.get(id) ?? 0, upgradeUpkeep = upUpkeep.get(id) ?? 0;
    const o = StateRows.nodeOwnOf(a, env, id, ni, i, one);
    this.nodeOwn.set(id, o);
    const f: NodeFields = { stationOff, upgrades, name, named, own, one, onePlatform, fare, upgradeUpkeep };
    return r && StateRows.nodeSame(r, ni, i, f, o) ? r : StateRows.nodeRow(a, env, id, ni, i, f, o);
  }

  /** whether kept row `r` is what `nodeRow` would make now from these */
  private static nodeSame(r: ClockNode, ni: ArrayLike<number>, i: number, f: NodeFields,
    o: NodeOwn): boolean {
    const flags = ni[i + 6];
    return r.x === ni[i + 1] && r.y === ni[i + 2] && r.level === ni[i + 3] && r.ports === ni[i + 4] && r.builtPorts === ni[i + 5] && r.flying === ((flags & 1) === 1) && !!r.crosses === ((flags & 2) === 2)
      && (r.unusable ?? 0) === ((flags >> 2) & 3) && r.platform === ni[i + 7] && r.stationBuilt === (ni[i + 8] === 1) && r.stationOff === f.stationOff && r.upgrades === f.upgrades && r.name === f.name && !!r.named === f.named
      && (r.own ?? "") === f.own && Object.is(r.heading, ni[i + 9]) && r.line === o.line && !!r.port === o.port && !!r.brtStation === o.brtStation && (r.kind ?? 0) === o.kind && (r.one ?? 0) === f.one
      && r.oneHeading === o.oneHeading && r.anchor === o.anchor && sameNumbers(r.slots ?? NO_OFFSETS, o.slots ?? NO_OFFSETS) && sameNumbers(r.faces ?? NO_OFFSETS, o.faces ?? NO_OFFSETS) && !!r.onePlatform === f.onePlatform && (r.fare ?? 0) === f.fare && (r.upgradeUpkeep ?? 0) === f.upgradeUpkeep;
  }

  /** every node visited (its bulk numbers compared), as before T-4291: a load, `?patch=walk`, repricing */
  private walkNodes(a: TrackApi, env: RowEnv, sc: ReadScope, sets: ReturnType<typeof StateRows.nodeSets>, ups: Map<number, number>): ClockNode[] {
    const ni = sc.ni;
    const { offStations, namedStations, unbound, ones, onePlatforms, fares, upUpkeep } = sets;
    const out: ClockNode[] = [];
    const kept = this.nodeRows;
    const seen = new Set<number>();
    for (let i = 0; i < ni.length; i += 10) {
      const id = ni[i];
      const platform = ni[i + 7];
      const stationBuilt = ni[i + 8] === 1, stationOff = offStations.has(id), upgrades = ups.get(id) ?? 0, flying = (ni[i + 6] & 1) === 1, crosses = (ni[i + 6] & 2) === 2;
      const unusable = ((ni[i + 6] >> 2) & 3) as 0 | 1 | 2 | 3;
      const name = platform > 0 ? this.name(a, id) : "";
      const named = platform > 0 && namedStations.has(id);
      const own = platform > 0 && unbound.has(id) ? this.own(a, id) : "";
      const onePlatform = onePlatforms.has(id), one = ones.get(id) ?? 0;
      const fare = fares.get(id) ?? 0, upgradeUpkeep = upUpkeep.get(id) ?? 0;
      let r = kept.get(id);
      // T-4113: the node's own calls where the read takes it again, or anything bulk about it moved
      const was = this.nodeOwn.get(id);
      const deep = !r || !was || sc.all || sc.nodes.has(id) || (r.x !== ni[i + 1] || r.y !== ni[i + 2] || r.level !== ni[i + 3] || r.ports !== ni[i + 4] || r.builtPorts !== ni[i + 5] || r.flying !== flying || !!r.crosses !== crosses || (r.unusable ?? 0) !== unusable || r.platform !== platform
        || r.stationBuilt !== stationBuilt || r.stationOff !== stationOff || r.upgrades !== upgrades || r.name !== name || !!r.named !== named || (r.own ?? "") !== own || !Object.is(r.heading, ni[i + 9]) || (r.one ?? 0) !== one || !!r.onePlatform !== onePlatform || (r.fare ?? 0) !== fare || (r.upgradeUpkeep ?? 0) !== upgradeUpkeep);
      let o: NodeOwn;
      if (deep) {
        this.work.nodes++;
        o = StateRows.nodeOwnOf(a, env, id, ni, i, one);
        this.nodeOwn.set(id, o);
      } else o = was!;
      const f: NodeFields = { stationOff, upgrades, name, named, own, one, onePlatform, fare, upgradeUpkeep };
      if (!r || !StateRows.nodeSame(r, ni, i, f, o)) {
        r = StateRows.nodeRow(a, env, id, ni, i, f, o);
        kept.set(id, r);
      }
      seen.add(id);
      out.push(r);
    }
    if (kept.size !== seen.size) for (const id of kept.keys()) if (!seen.has(id)) kept.delete(id);
    if (this.nodeOwn.size > seen.size) for (const id of this.nodeOwn.keys()) if (!seen.has(id)) this.nodeOwn.delete(id);
    // a station no longer there keeps no name
    if (this.names.size > seen.size) for (const id of this.names.keys()) if (!seen.has(id)) this.names.delete(id);
    return out;
  }

  /** T-3288, T-3750, T-3759: the name each station shows (`ClockNode.name`): an unbound one its own,
   * a bound one its complex's (`nameSource`: the oldest typed name, else the oldest station's, over
   * every member, bound or not). The model keeps every station's stored name, its part in the complex's;
   * a split complex gives each part's stations theirs back. The replaced rows are kept, so an unchanged
   * one is the same object as before. Every station's, from the complexes of every station row. */
  private foldAll(out: ClockNode[], inp: ComplexInputs | undefined, shown: Set<number>) {
    const stations = out.filter(isStation);
    const cx = inp ? this.cxb.update(stations.map(rowGeo), inp.links, inp.kAt, inp.frame, inp.apart, inp.buildings) : null;
    this.complexNames.clear();
    this.heads.clear();
    this.sizes.clear();
    this.apart.clear();
    if (cx) for (const ids of cx.members.values()) this.foldComplex(ids, shown);
    else for (const r of stations) this.foldComplex([String(r.id)], shown);
    for (const id of [...this.folded.keys()]) if (!isStation(this.nodeRows.get(id))) this.unfold(id, shown);
    for (let k = 0; k < out.length; k++) { const f = this.folded.get(out[k].id); if (f && f.from === out[k]) out[k] = f.row; }
    this.readCx = cx;
  }

  /** T-4300: the names folded again for the complexes of stations `ids` (`cx` as they are now), and taken off those no
   * longer stations: a complex no station of it changed in, joined or left keeps its names */
  private foldSome(cx: Complexes, ids: Iterable<number>, shown: Set<number>) {
    const done = new Set<number>();
    for (const id of ids) {
      if (!isStation(this.nodeRows.get(id))) { this.unfold(id, shown); continue; }
      const c = cx.of.get(String(id)), m = c === undefined ? undefined : cx.members.get(c);
      if (!m) { this.foldComplex([String(id)], shown); continue; }
      if (done.has(c!)) continue;
      done.add(c!);
      this.foldComplex(m, shown);
    }
  }

  /** the names of one complex's stations (`ids`, in node order), and what renames read of it */
  private foldComplex(ids: readonly string[], shown: Set<number>) {
    const g: ClockNode[] = [];
    for (const m of ids) { const r = this.nodeRows.get(Number(m)); if (isStation(r)) g.push(r); }
    if (!g.length) return;
    // a station alone is its own complex: the complex is called what the station shows
    if (g.length === 1) {
      const s = g[0];
      this.complexNames.set(s.id, s.own || s.name);
      this.heads.set(s.id, s.id);
      this.sizes.set(s.id, 1);
      this.apart.delete(s.id);
      this.show(s, undefined, shown);
      return;
    }
    const s = nameSource(g, (r) => r.id, (r) => !!r.named)!;
    for (const r of g) {
      this.complexNames.set(r.id, s.name);
      this.heads.set(r.id, s.id);
      this.sizes.set(r.id, g.length);
      if (r.named && !r.own && r !== s && r.name !== s.name) this.apart.add(r.id);
      else this.apart.delete(r.id);
      this.show(r, s.name, shown);
    }
  }

  /** station row `r` as shown with its complex's name `complex` (when it has other stations); `shown` is told when its
   * row in the list is another object */
  private show(r: ClockNode, complex: string | undefined, shown: Set<number>) {
    const { name, hub } = shows(r, complex);
    const f = this.folded.get(r.id);
    if (name === r.name && hub === undefined) {
      if (f) { this.folded.delete(r.id); shown.add(r.id); }
      return;
    }
    if (!f || f.from !== r || f.name !== name || f.hub !== hub) {
      this.folded.set(r.id, { from: r, name, hub, row: { ...r, name, ...(hub !== undefined ? { hub } : {}) } });
      shown.add(r.id);
    }
  }

  /** a node no longer a station: no name of a complex's */
  private unfold(id: number, shown: Set<number>) {
    this.complexNames.delete(id);
    this.heads.delete(id);
    this.sizes.delete(id);
    this.apart.delete(id);
    if (this.folded.delete(id)) shown.add(id);
  }

  /** `?patch=check` (T-4300): the complexes the last read folded by against a whole build of its station rows; what
   * differs, or null */
  complexesDiffer(a: TrackApi, env: RowEnv): string | null {
    const inp = env.complexInputs?.(a);
    if (!inp || !this.readCx) return null;
    const geo = this.rawNodes.filter(isStation).map(rowGeo);
    const members = buildingMembers(inp.buildings, geo, inp.kAt);
    const b = inp.buildings.findIndex((x, i) => this.buildingFirst(x.id) !== (members[i].length ? Number(members[i][0]) : undefined));
    if (b >= 0) return `building ${inp.buildings[b].id}'s first member ${this.buildingFirst(inp.buildings[b].id)} against ${members[b][0]}`; // i18n-ignore: diagnostics, not shown to players
    return complexesDiffer(this.readCx, geo, inp.links, inp.kAt, inp.apart, inp.buildings);
  }

  /** T-4214: fresh rows for the live edges and nodes among `edgeIds` and `nodeIds` (workers/clockPatch.ts), made as `edges` and
   * `nodes` make a record they read again, leaving the rows this keeps for the next read as they are. The stations show
   * the names the next read folds for them, and the stations not among `nodeIds` whose shown names that read moves come
   * after the nodes (`patchNames`). */
  touchedRows(a: TrackApi, env: RowEnv, edgeIds: Uint32Array, nodeIds: Uint32Array, ups: Map<number, number> = upgradesOf(a)): { edges: ClockEdge[]; nodes: ClockNode[] } {
    this.patchedSince = true;
    const edges: ClockEdge[] = [], live: ClockNode[] = [];
    /** the touched edges' ends now, null when gone (a platform line is laid along the edges at its node) */
    const changed = new Map<number, readonly [number, number] | null>(Array.from(edgeIds, (id) => [id, null]));
    if (edgeIds.length) {
      const ei = a.edges_info_of(edgeIds), sets = StateRows.edgeSets(a), tk = StateRows.trackSets(a);
      for (let i = 0; i < ei.length; i += 10) {
        const id = ei[i];
        const { kind, setWay, autoWay } = StateRows.edgeOwn(a, id, ei[i + 3]);
        edges.push(StateRows.edgeRow(id, ei, i, sets, tk, kind, setWay, autoWay));
        changed.set(id, [ei[i + 1], ei[i + 2]]);
      }
    }
    if (nodeIds.length) {
      const ni = a.nodes_info_of(nodeIds), s = StateRows.nodeSets(a, ups);
      for (let i = 0; i < ni.length; i += 10) {
        const id = ni[i], platform = ni[i + 7];
        const name = platform > 0 ? a.node_name(id) : "", own = platform > 0 && s.unbound.has(id) ? a.station_own(id) : "";
        const one: 0 | 1 | 2 = s.ones.get(id) ?? 0;
        const f = { stationOff: s.offStations.has(id), upgrades: ups.get(id) ?? 0, name, named: platform > 0 && s.namedStations.has(id), own, one, onePlatform: s.onePlatforms.has(id), fare: s.fares.get(id) ?? 0, upgradeUpkeep: s.upUpkeep.get(id) ?? 0 };
        live.push(StateRows.nodeRow(a, env, id, ni, i, f, StateRows.nodeOwnOf(a, env, id, ni, i, one, changed)));
      }
    }
    return { edges, nodes: this.patchNames(a, env, nodeIds, live) };
  }

  /** T-4271: `live` (the touched nodes' rows) with each station showing the name the next read folds for it (`foldNames`),
   * then every other station whose shown name or complex name that read moves: a station added, moved, resized or removed,
   * or a link, building or separated pair changed, can join or split a complex, or change the station it is named after,
   * for members no edit touched. T-4300: the complexes are the last read's with the touched stations as they are now
   * (kept: the next read gives them again), and only those a change since that read worked out again are named. A
   * station sent so is sent in every patch until the next read: the page lays each on the last. */
  private patchNames(a: TrackApi, env: RowEnv, nodeIds: Uint32Array, live: ClockNode[]): ClockNode[] {
    const inp = env.complexInputs?.(a);
    if (!inp || !this.readCx || !this.cxb.ready(inp.frame)) return live;
    const ids = new Set(nodeIds), now = new Map(live.map((r) => [r.id, r]));
    const changes: [string, StationGeo | null][] = [];
    for (const id of ids) {
      const r = now.get(id);
      changes.push([String(id), isStation(r) ? rowGeo(r) : null]);
      this.cxLive.add(id);
    }
    const cx = this.cxb.patch(changes, inp.links, inp.kAt, inp.frame, inp.apart, inp.buildings);
    const ch = complexChanges(this.readCx, cx);
    const touched = live.some(isStation) || Array.from(nodeIds).some((id) => isStation(this.nodeRows.get(id)));
    if (!touched && !this.nameSent.size && ch?.size === 0) return live;
    const rowOf = (id: number) => (ids.has(id) ? now.get(id) : this.nodeRows.get(id));
    // the complexes to name: the touched stations' and every station's a change since the read worked out again
    const which = new Set<number>();
    const put = (id: string) => { const c = cx.of.get(id); if (c !== undefined) which.add(c); };
    if (ch) for (const id of ch) put(id);
    else for (const c of cx.members.keys()) which.add(c);
    for (const r of live) if (isStation(r)) put(String(r.id));
    const nameOf = new Map<number, string>(), others: ClockNode[] = [];
    for (const c of which) {
      const g: ClockNode[] = [];
      for (const m of cx.members.get(c) ?? []) { const r = rowOf(Number(m)); if (isStation(r)) g.push(r); }
      if (g.length > 1) nameOf.set(c, nameSource(g, (r) => r.id, (r) => !!r.named)!.name);
      for (const r of g) if (!ids.has(r.id)) others.push(r);
    }
    const fold = (r: ClockNode): ClockNode => {
      const c = cx.of.get(String(r.id));
      const { name, hub } = shows(r, c === undefined ? undefined : nameOf.get(c));
      return name === r.name && hub === undefined ? r : { ...r, name, ...(hub !== undefined ? { hub } : {}) };
    };
    const out = live.map((r) => (isStation(r) ? fold(r) : r));
    for (const r of others) {
      const f = fold(r), was = this.folded.get(r.id);
      if (this.nameSent.has(r.id) || f.name !== (was?.name ?? r.name) || f.hub !== was?.hub) { out.push(f); this.nameSent.add(r.id); }
    }
    return out;
  }

  /** The name a station shows when that is not its stored one (`foldNames`), if it does. */
  shownName(id: number): string | undefined {
    return this.folded.get(id)?.name;
  }

  /** T-3759: the station whose stored name is its complex's (`nameSource`), as the last rows read it. */
  headOf(id: number): number | undefined {
    return this.heads.get(id);
  }

  /** T-3759: how many stations the complex of station `id` has, as the last rows read it (0: none known). */
  complexSize(id: number): number {
    return this.sizes.get(id) ?? 0;
  }

  /** T-3759: the typed stations that are bound but whose stored name is not their complex's, as the last
   * rows read them: an older save's, which showed their own names (`TrackApi.adopt_old_names`). */
  oldApart(): number[] {
    return [...this.apart].sort((x, y) => x - y);
  }

  /** `?patch=check` (T-4300): what renames and buildings read of the complexes (`headOf`, `complexSize`, `complexName`,
   * `oldApart`) where it differs from `o`'s, a whole read's; null when the same */
  namesDiffer(o: StateRows): string | null {
    for (const [k, x, y] of [["complex names", this.complexNames, o.complexNames], ["name sources", this.heads, o.heads], ["sizes", this.sizes, o.sizes]] as const) { // i18n-ignore: diagnostics, not shown to players
      if (x.size !== y.size) return `${k}: ${x.size} against ${y.size}`; // i18n-ignore: diagnostics, not shown to players
      for (const [id, v] of y as Map<number, unknown>) if ((x as Map<number, unknown>).get(id) !== v) return `${k}: station ${id}`;
    }
    if (this.apart.size !== o.apart.size || [...o.apart].some((id) => !this.apart.has(id))) return "older names kept apart"; // i18n-ignore: diagnostics, not shown to players
    return null;
  }

  /** T-3750: station building `id`'s first member (by node number), as the last rows read them; undefined for none. */
  buildingFirst(id: number): number | undefined {
    const f = this.cxb.buildingFirst(id);
    return f === undefined ? undefined : Number(f);
  }

  /** The name of the complex station `id` is in (`nameSource`), as the last rows read it. */
  complexName(id: number): string | undefined {
    return this.complexNames.get(id);
  }

  /** `nodes` must have been read just before, for the bus stops that join it. A planned line's build
   * and train costs are no part of the row: a panel asks for them (`lineCost`, T-1171). */
  lines(a: TrackApi, env: RowEnv, nodes?: ClockNode[]): ClockLine[] {
    const sc = this.scoped(a);
    this.scope = null;
    const { linesAll: all, li, dirty, heavies, fresh: freshSet, bus: busOf, lines: deepLines } = sc;
    const lu = a.line_upkeep_periods(env.periodHours), upkeepOf = new Map<number, number>();
    for (let k = 0; k + 1 < lu.length; k += 2) upkeepOf.set(lu[k], lu[k + 1]);
    const kept = this.lineKept;
    const seen = new Set<number>();
    const read: LineRead[] = [];
    const deepIds: number[] = [];
    const refresh = new Set<number>();
    /** T-4291: the rows in `lines_info`'s order; a line no edit moved is its kept row with no more asked */
    const out: ClockLine[] = new Array(li.length / 22);
    for (let i = 0; i < li.length; i += 22) {
      const id = li[i];
      seen.add(id);
      const ok = li[i + 2] === 1, running = li[i + 3] === 1;
      const bus = busOf.get(id) ?? (a.is_bus(id) || a.is_ferry(id));
      const prev = kept.get(id);
      const raw = li.subarray(i, i + 22);
      let busRow: ClockLine["bus"];
      let fresh = freshSet.has(id);
      if (bus) {
        // T-4113: a bus or ferry line's row again where its route or stops are in the regions read again
        const bk = this.busKept.get(id);
        const again = all || !StateRows.bounded || !bk || fresh || dirty.has(id) || !sameNumbers(raw, bk.raw) || this.reaches(sc.taken, bk);
        if (again) {
          this.work.buses++;
          this.work.busWhy += all ? "a" : !bk ? "n" : fresh ? "f" : dirty.has(id) ? "d" : !sameNumbers(raw, bk.raw) ? "r" : "t";
          const own: ClockNode[] = [];
          busRow = env.busRow(a, id, own);
          const pts: number[] = [];
          for (const s of busRow.stops) pts.push(s.x, s.y);
          for (let k = 0; k + 1 < busRow.route.length; k += 2) pts.push(busRow.route[k], busRow.route[k + 1]);
          this.busKept.set(id, { raw, row: busRow, stopNodes: own, pts: Float64Array.from(pts) });
          if (!fresh) { fresh = true; heavies.set(id, this.heavy(a, id, ok)); }
        } else busRow = bk.row;
      }
      if (fresh) refresh.add(id);
      const heavy = fresh ? heavies.get(id) ?? this.heavy(a, id, ok) : prev!.heavy;
      const deep = all || !StateRows.bounded || fresh || !prev || deepLines.has(id) || !sameNumbers(raw, prev.raw);
      const upkeep = upkeepOf.get(id) ?? 0;
      // (its own calls and heavy parts as kept: its row is the kept one but for the upkeep, worked out for every line at once)
      if (!deep && prev!.extra[0] === upkeep && prev!.row.bus === busRow) { out[i / 22] = prev!.row; continue; }
      if (deep) { this.work.lines++; deepIds.push(id); }
      read.push({ i, id, ok, running, bus, prev, fresh, heavy, upkeep: upkeepOf.get(id) ?? 0, ...(deep ? NO_OWN : prev!.own), busRow });
    }
    // the deep lines' own calls, their weekends read in one call for all of them
    const weekends = weekendsOf(a, deepIds);
    for (const r of read) {
      const w = weekends.get(r.id);
      if (!w) continue;
      const id = r.id;
      Object.assign(r, {
        auto: a.line_auto(id), fast: a.line_fast(id), tram: a.line_tram(id), loopKind: a.line_loop(id), oneWay: a.line_one_way(id), oneWayByTrack: a.line_one_way_by_track(id), limit: a.line_limit(id), fareDist: a.line_fare_dist(id), weekend: weekendOf(w[0]), restTph: [...a.line_tph_rest(id)], totals: [...a.line_totals(id)], shift: a.line_shift(id),
        ...periodsOf(a, id, w[1]),
        pairs: r.bus ? 0 : a.line_pairs(id), twinOf: r.bus ? -1 : a.line_twin_of(id),
      } satisfies Omit<LineOwn, "busRow">);
    }
    if (this.busKept.size) for (const id of this.busKept.keys()) if (!seen.has(id) || !busOf.get(id)) this.busKept.delete(id);
    for (const r of read) {
      const { i, id, ok, running, prev, fresh, heavy, auto, fast, tram, loopKind, oneWay, oneWayByTrack, limit, fareDist, weekend, restTph, totals, shift, upkeep, pairs, twinOf, tphP, periods, periodsOwn, hours, hoursOwn, rows } = r;
      // the numbers behind the cheap fields: when all are as kept (and the heavy parts are), the row is the kept one
      const raw = li.slice(i, i + 22);
      const extra = [upkeep, fast ? 1 : 0, tram ? 1 : 0, loopKind, oneWay ? 1 : 0, oneWayByTrack ? 1 : 0, limit, fareDist ? 1 : 0, shift, pairs, twinOf, ...auto, weekend.length, ...weekend, ...restTph, ...totals,
        ...tphP, periods, periodsOwn, ...hours, hoursOwn ? 1 : 0, ...(rows ? [rows.figs.length, ...rows.figs, rows.set.length, ...rows.set, rows.auto?.length ?? -1, ...(rows.auto ?? []), rows.weekend.length, ...rows.weekend] : [])];
      const { i: _i, id: _id, ok: _ok, running: _running, bus: _bus, prev: _prev, fresh: _fresh, heavy: _heavy, upkeep: _upkeep, ...own } = r;
      if (!fresh && prev && prev.row.bus === r.busRow && sameNumbers(raw, prev.raw) && sameNumbers(extra, prev.extra)) {
        out[i / 22] = prev.row;
        continue;
      }
      const t3 = (k: number) => [li[i + k], li[i + k + 1], li[i + k + 2]] as [number, number, number];
      // (T-5001: the trains and trains an hour of a line on both pairs are its whole line's)
      const whole = (k: number, from: number) => (totals.length === 6 ? [totals[k], totals[k + 1], totals[k + 2]] as [number, number, number] : t3(from));
      const row: ClockLine = {
        upkeep,
        id, name: heavy.name, letter: heavy.letter, group: heavy.group, groupName: heavy.groupName, groupSymbol: heavy.groupSymbol, groupColour: heavy.groupColour, outer: heavy.outer, colour: hex(li[i + 1]), ok, running, broken: li[i + 4] === 1, tph: whole(3, 5), cars: li[i + 21] || li[i + 8], carsSet: li[i + 8],
        lengthM: li[i + 9], roundTrip: t3(10), trains: whole(0, 13), auto: autoOf(auto), delay: t3(16), dwell: li[i + 19], turnaround: li[i + 20],
        stops: heavy.stops, path: heavy.path,
        ...(heavy.planStops.length ? { planStops: heavy.planStops, planPath: heavy.planPath, stopStart: heavy.stopStart, pathStart: heavy.pathStart } : {}),
        ...(heavy.back.length ? { back: heavy.back } : {}), ...(heavy.backStops.length ? { backStops: heavy.backStops } : {}),
        ...(heavy.tracks.length ? { tracks: heavy.tracks } : {}), ...(heavy.backTracks.length ? { backTracks: heavy.backTracks } : {}), ...(heavy.windows.length ? { windows: heavy.windows } : {}), ...(heavy.runRows ? { runRows: heavy.runRows } : {}),
        fromStart: heavy.fromStart,
        stopS: heavy.stopS,
        fast,
        tram,
        stretchSpeeds: heavy.stretchSpeeds,
        shift,
        passed: heavy.passed,
        reversals: heavy.reversals,
        endTurns: heavy.endTurns,
        ways: heavy.ways,
        oneStops: heavy.oneStops,
        ...(heavy.vias.length ? { vias: heavy.vias } : {}),
        ...(heavy.stopOnly.length ? { stopOnly: heavy.stopOnly } : {}),
        ...(heavy.stopPicks.length ? { stopPicks: heavy.stopPicks } : {}),
        hand: heavy.hand,
        ...(heavy.visits ? { exact: { visits: heavy.visits } } : {}),
        loopKind,
        oneWay,
        oneWayByTrack,
        limit,
        ...(fareDist ? { fareDist: true as const } : {}),
        ...(weekend.length ? { weekend } : {}),
        restTph,
        tphP, periods, periodsOwn, hours, hoursOwn,
        ...(rows ? { rows } : {}),
        ...(pairs === 1 || pairs === 2 ? { pairs } : {}),
        ...(twinOf >= 0 ? { twinOf } : {}),
        ...(r.busRow ? { bus: r.busRow } : {}),
      };
      kept.set(id, { row, raw, heavy, extra, own });
      out[i / 22] = row;
    }
    // T-4291: the lines whose row is another object, and those gone
    const chg = this.chg[2];
    for (const r of read) if (out[r.i / 22] !== r.prev?.row) { chg.add(r.id); if (!r.prev) this.ord[2] = true; }
    if (kept.size > seen.size) for (const id of kept.keys()) if (!seen.has(id)) { kept.delete(id); chg.add(id); this.ord[2] = true; }
    for (const id of refresh) this.phasePending.add(id);
    this.phaseSeen = seen;
    if (nodes) this.putBusTail(li, nodes);
    this.commit();
    return out;
  }

  /** A bus line's stops that are no station join the nodes once each, after the model's (T-1464), in line order; T-4291:
   * those that came, went, moved in the list or are other objects than the last read's go in the read's changes. */
  private putBusTail(li: ArrayLike<number>, nodes: ClockNode[]) {
    const tail: ClockNode[] = [], ids = new Set<number>();
    for (let i = 0; i < li.length; i += 22) {
      const bk = this.busKept.get(li[i]);
      if (bk) for (const n of bk.stopNodes) if (!ids.has(n.id) && !this.nodeRows.has(n.id)) { ids.add(n.id); tail.push(n); }
    }
    const was = this.busTail, chg = this.chg[1];
    if (tail.length !== was.length || tail.some((n, k) => n !== was[k])) {
      const before = new Map(was.map((n, k) => [n.id, k] as const));
      tail.forEach((n, k) => {
        const at = before.get(n.id);
        if (at === undefined || at !== k) this.ord[1] = true;
        if (at === undefined || was[at] !== n) chg.add(n.id);
      });
      for (const n of was) if (!ids.has(n.id)) { chg.add(n.id); this.ord[1] = true; }
      this.busTailOf = new Map(tail.map((n) => [n.id, n]));
    }
    this.busTail = tail;
    for (const n of tail) nodes.push(n);
  }

  /** the touched nodes and edges (`take_touched`), for the regions to move */
  private touchedIds(t: ArrayLike<number>): { nodes: Set<number>; edges: Set<number> } {
    const edges = new Set<number>(), nodes = new Set<number>(), ne = t[0];
    for (let k = 1; k <= ne; k++) edges.add(t[k]);
    for (let k = 1 + ne; k < t.length; k++) nodes.add(t[k]);
    return { nodes, edges };
  }

  /** T-4113: a set or map from a bulk call against the last read's: the ids whose membership or value moved */
  private static moved(was: Map<number, unknown> | Set<number> | undefined, now: Map<number, unknown> | Set<number>, into: Set<number>) {
    if (!was) return;
    const get = (m: Map<number, unknown> | Set<number>, k: number) => (m instanceof Map ? m.get(k) : m.has(k));
    for (const k of now.keys()) if (get(was, k) !== get(now, k)) into.add(k);
    for (const k of was.keys()) if (!now.has(k)) into.add(k);
  }
  private lastSets = new Map<string, Map<number, unknown> | Set<number>>();
  /** the track records the last read read (`trackSets`) */
  private lastTracks: TrackSets | null = null;
  /** T-4299: the sets the last read read, patched in place by the records the model says moved */
  private eSets: EdgeSets | null = null;
  private nSets: NodeSets | null = null;
  /** T-4299: the records whose list flags the model said moved (`take_flag_changes`, taken by `begin`) and the sets have
   * not been patched by yet, or every one: `edges` and `nodes` take them, so a read that stops before them (it threw)
   * leaves them to the next one, as the model's log no longer has them */
  private flagsOwed = { edgesAll: true, nodesAll: true, edges: new Set<number>(), nodes: new Set<number>() };

  private oweFlags(fl: Uint32Array) {
    const o = this.flagsOwed;
    if (fl.length && fl[0] === ALL) { o.edgesAll = o.nodesAll = true; o.edges.clear(); o.nodes.clear(); return; }
    for (let k = 1; k <= fl[0]; k++) o.edges.add(fl[k]);
    for (let k = 1 + fl[0]; k < fl.length; k++) o.nodes.add(fl[k]);
  }

  /** T-4299: `edge_flags_of`'s rows (id, off, high speed, way, joins, limit, ramp) into the sets, for
   * `ids` (a gone edge has no row) */
  private static patchEdgeSets(s: EdgeSets, f: ArrayLike<number>, ids: readonly number[]) {
    for (const id of ids) { s.offEdges.delete(id); s.hsrEdges.delete(id); s.oneWays.delete(id); s.joins.delete(id); s.limits.delete(id); s.ramps.delete(id); }
    for (let k = 0; k + 6 < f.length; k += 7) {
      const id = f[k];
      if (f[k + 1]) s.offEdges.add(id);
      if (f[k + 2]) s.hsrEdges.add(id);
      if (f[k + 3]) s.oneWays.set(id, f[k + 3] as 1 | 2);
      if (f[k + 4]) s.joins.set(id, f[k + 4]);
      if (f[k + 5]) s.limits.set(id, f[k + 5]);
      if (f[k + 6]) s.ramps.set(id, f[k + 6]);
    }
  }

  /** T-4299: `node_flags_of`'s rows (id, off, named, unbound, one track, one platform, fare zone, upgrades, upgrade upkeep)
   * into the sets, for `ids` */
  private static patchNodeSets(s: NodeSets, f: ArrayLike<number>, ids: readonly number[]) {
    for (const id of ids) { s.offStations.delete(id); s.namedStations.delete(id); s.unbound.delete(id); s.ones.delete(id); s.onePlatforms.delete(id); s.fares.delete(id); s.ups.delete(id); s.upUpkeep.delete(id); }
    for (let k = 0; k + 8 < f.length; k += 9) {
      const id = f[k];
      if (f[k + 1]) s.offStations.add(id);
      if (f[k + 2]) s.namedStations.add(id);
      if (f[k + 3]) s.unbound.add(id);
      if (f[k + 4]) s.ones.set(id, f[k + 4] as 1 | 2);
      if (f[k + 5]) s.onePlatforms.add(id);
      if (f[k + 6]) s.fares.set(id, f[k + 6]);
      if (f[k + 7]) s.ups.set(id, f[k + 7]);
      if (f[k + 8] > 0) s.upUpkeep.set(id, f[k + 8] * 1e6);
    }
  }
  /** the last read's model nodes, folded */
  private lastNodes: ClockNode[] | null = null;
  /** T-4271: stations a patch since the last read sent for their shown name alone (`patchNames`) */
  private nameSent = new Set<number>();

  /** whether any of a bus line's points (`bk.pts`, x, y each) is in a region the read takes again; T-4291: by the regions they
   * are in, worked out again only once a region splits or merges */
  private reaches(t: Taken, bk: BusKept): boolean {
    if (t.all) return true;
    const R = this.regions;
    if (bk.keys?.cells !== R.cells) bk.keys = { cells: R.cells, keys: R.keysOf(bk.pts) };
    return R.takesAny(t, bk.keys.keys);
  }

  /** Every line's phase tables laid end to end, as `TrackApi.phases` answers, read after `lines`
   * (the trials that price a planned line or the construct-all quote, asked between states, note the
   * lines they recompute as changed: they are read here, and again by the next `lines`). The same
   * array as last time while no line's tables changed; never to be transferred or changed.
   * `meta` (`profile_meta`, read with them): T-3896, tables laid out to another length than it counts
   * are read whole, since every line's after the first wrong one would be read from the wrong place. */
  /** T-3966: each line's table as `phases` last laid them out (the kept arrays: never to be changed) */
  get phaseTablesLaid(): ReadonlyMap<number, Float32Array> { return this.phaseTables; }

  phases(a: TrackApi, meta?: Float32Array): Float32Array {
    const ids = new Set(this.phasePending);
    this.phasePending.clear();
    const moved = a.peek_changed_lines();
    if (moved.length && moved[0] === ALL) for (const id of this.phaseSeen) ids.add(id);
    else for (const id of moved) if (this.phaseSeen.has(id)) ids.add(id);
    this.phaseReads = ids.size;
    if (ids.size > (StateRows.alternate && this.phaseCalls++ % 2 ? -1 : StateRows.wholePhases)) this.splitPhases(a, true);
    else {
      for (const id of ids) this.readPhases(a, id);
      for (const id of this.phaseTables.keys()) if (!this.phaseSeen.has(id)) this.dropPhases(id);
    }
    const out = this.phaseStale || !this.phaseAll ? this.layOutPhases() : this.phaseAll;
    if (!meta) return out;
    let n = 0;
    for (let k = 1; k < meta.length; k += 4) n += meta[k];
    if (n * 4 === out.length) return out;
    console.error(`T-3896: the phase tables laid out by line are ${out.length / 4} phases against the ${n} counted: read whole`);
    this.splitPhases(a);
    return this.phaseAll!;
  }

  /** T-4149: each line's phase tables as `TrackApi.line_phases` gives them now, from the kept ones: the lines `phases`
   * would read again (pending from a rows read, or moved since the last take: an edit not yet read, a trial) are read
   * first, as it reads them, and laid out by the next `phases`. A line the rows have not seen is asked of the model. The
   * tables are the kept arrays: never to be changed. */
  phaseTablesNow(a: TrackApi): (id: number) => Float32Array {
    const moved = a.peek_changed_lines();
    const ids = new Set(this.phasePending);
    if (moved.length && moved[0] === ALL) for (const id of this.phaseSeen) ids.add(id);
    else for (const id of moved) if (this.phaseSeen.has(id)) ids.add(id);
    for (const id of ids) { this.readPhases(a, id); this.phasePending.delete(id); }
    const seen = this.phaseSeen, tables = this.phaseTables;
    return (id) => (seen.has(id) ? tables.get(id) ?? NO_TABLE : a.line_phases(id));
  }

  /** A line's phase tables, kept if they are the same: by the model's stamp of them (a long line's are about 1 MB), compared
   * only when the kept table has none */
  private readPhases(a: TrackApi, id: number) {
    const stamp = a.line_phase_stamp(id), had = this.phaseStamps.get(id), old = this.phaseTables.get(id);
    if (had === stamp) {
      if (StateRows.alternate && !sameNumbers(old ?? NO_TABLE, a.line_phases(id))) console.error(`T-4291 check: line ${id}'s phase tables moved with their stamp as kept`);
      return;
    }
    this.phaseStamps.set(id, stamp);
    const t = a.line_phases(id);
    if (had === undefined && (old ? sameNumbers(old, t) : t.length === 0)) return;
    this.phaseStale = true;
    this.phaseDirty.add(id);
    this.phasesMoved.add(id);
    if (old?.length !== t.length) this.phaseLayout = true;
    if (t.length) this.phaseTables.set(id, t); else this.phaseTables.delete(id);
  }

  private dropPhases(id: number) {
    this.phaseTables.delete(id);
    this.phaseStamps.delete(id);
    this.phaseStale = this.phaseLayout = true;
    this.phasesMoved.add(id);
  }

  /** All the lines' tables in one call, for an edit that changed many of them (a call each costs
   * more past `wholePhases`): the answer is that array, and each line's table a view of it. `named`: the lines whose
   * tables differ from the last are named as changed (T-4280), else every line is. */
  private splitPhases(a: TrackApi, named = false) {
    const whole = a.phases(), meta = a.profile_meta(), was = new Map(this.phaseTables);
    this.phaseTables.clear();
    this.phaseStamps.clear();
    for (const id of this.phaseSeen) {
      const m = id * META_PER_LINE;
      if (m + META_PER_LINE > meta.length) continue;
      let count = 0;
      for (let p = 0; p < PROFILES_PER_LINE; p++) count += meta[m + p * 4 + 1];
      if (count > 0) this.phaseTables.set(id, whole.subarray(meta[m] * 4, (meta[m] + count) * 4));
    }
    // (as `readPhases` names them; this read is a pass over every table anyway)
    if (!named) this.phasesAll = true;
    else for (const [id, t] of this.phaseTables) if (!sameNumbers(was.get(id) ?? NO_TABLE, t)) this.phasesMoved.add(id);
    for (const id of was.keys()) if (!this.phaseTables.has(id)) this.phasesMoved.add(id);
    this.phaseAll = whole;
    this.phaseStale = this.phaseLayout = false;
    this.phaseDirty.clear();
  }

  /** The tables end to end in line order: a copy of the last array with the changed tables written
   * over theirs when none changed in length, otherwise all of them laid out again. */
  private layOutPhases(): Float32Array {
    const ids = [...this.phaseTables.keys()].sort((x, y) => x - y);
    let out: Float32Array;
    if (this.phaseAll && !this.phaseLayout) {
      out = this.phaseAll.slice();
      let at = 0;
      for (const id of ids) {
        const t = this.phaseTables.get(id)!;
        if (this.phaseDirty.has(id)) out.set(t, at);
        at += t.length;
      }
    } else {
      let n = 0;
      for (const id of ids) n += this.phaseTables.get(id)!.length;
      out = new Float32Array(n);
      let at = 0;
      for (const id of ids) { const t = this.phaseTables.get(id)!; out.set(t, at); at += t.length; }
    }
    this.phaseAll = out;
    this.phaseStale = this.phaseLayout = false;
    this.phaseDirty.clear();
    return out;
  }

  private heavy(a: TrackApi, id: number, ok: boolean): Heavy {
    const part = a.line_part(id);
    return {
      ...(part.length === 4
        ? { stops: [...a.line_run_stops(id)], path: [...a.line_run_path(id)], planStops: [...a.line_stops(id)], planPath: [...a.line_path(id)], stopStart: part[0], pathStart: part[2] }
        : { stops: [...a.line_stops(id)], path: [...a.line_path(id)], planStops: [], planPath: [], stopStart: 0, pathStart: 0 }),
      name: a.line_name(id),
      letter: a.line_symbol(id),
      group: a.line_group(id),
      groupName: a.line_group_name(id),
      groupSymbol: a.line_group_symbol(id),
      groupColour: ((c) => (c < 0 ? "" : hex(c)))(a.line_group_colour(id)),
      outer: [...a.line_group_outer(id)].map((group, k) => ({ group, name: a.line_group_outer_name(id, k), symbol: a.line_group_outer_symbol(id, k), colour: ((c) => (c < 0 ? "" : hex(c)))(a.line_group_outer_colour(id, k)) })),
      back: [...a.line_back_path(id)],
      backStops: [...a.line_back_stops(id)],
      tracks: [...a.line_path_tracks(id)],
      backTracks: [...a.line_back_tracks(id)],
      windows: windowsOf(a.line_path_windows(id)),
      runRows: runRowsOf(a.line_run_rows(id)),
      fromStart: [0, 1, 2].map((lev) => [...a.stop_times(id, 0, lev)]),
      stopS: [[...a.line_stop_s(id, 0)], [...a.line_stop_s(id, 1)]],
      stretchSpeeds: ok ? [...a.line_stretch_speeds(id)] : [],
      passed: [...a.passed_stations(id)],
      reversals: [...a.line_reversals(id)],
      endTurns: [...a.line_end_turns(id)],
      ways: [...a.line_stop_ways(id)],
      oneStops: [...a.line_one_stops(id)],
      vias: [...a.line_vias(id)],
      stopOnly: [...a.line_stop_only(id)],
      stopPicks: [...a.line_stop_picks(id)],
      hand: a.line_hand(id),
      // (no stamp of its own: a run's visits follow from its stops, path and one-way stops, which `line_stamp` covers)
      visits: a.line_exact(id) ? [...a.line_visits(id)] : null,
    };
  }
}
