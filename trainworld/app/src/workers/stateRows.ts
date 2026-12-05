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
//    and laid end to end only when a line's differ (T-1540; workers/stateRowsPhases.ts).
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
import { backPathOf } from "../map/runRows";
import { EDGE_INFO_STRIDE, LINE_INFO_STRIDE, NODE_INFO_STRIDE } from "./infoRows";
import type { ClockEdge, ClockLine, ClockNode, ClockShare } from "./protocol";
import type { Complexes } from "../game/complexes";
import { ComplexBuilder, complexChanges, complexesDiffer, type ComplexInputs } from "../game/complexBuilder";
import { buildingMembers } from "../game/buildings";
import { nameSource } from "../game/complexLead";
import { Regions, type Focus, type Taken } from "./regions";
import { RowLog } from "./rowLog";
import {
  ALL,
  autoOf,
  edgeOwn,
  edgeRow,
  edgeSame,
  edgeSets,
  FOCUS_BUDGET,
  hex,
  isStation,
  NO_OWN,
  nodeOwnOf,
  nodeRow,
  nodeSame,
  nodeSets,
  PAIR,
  patchEdgeSets,
  patchList,
  patchNodeSets,
  periodsOf,
  readHeavy,
  REGION_CAP,
  rowGeo,
  sameNumbers,
  setsMoved,
  shows,
  touchedIds,
  trackSets,
  tracksMoved,
  upgradesOf,
  weekendOf,
  weekendsOf,
  type BusKept,
  type EdgeSets,
  type Heavy,
  type LineKept,
  type LineOwn,
  type LineRead,
  type NodeFields,
  type NodeOwn,
  type NodeSets,
  type ReadScope,
  type RowEnv,
  type StationGeo,
  type TrackSets,
} from "./stateRowsParts";
import { StatePhases } from "./stateRowsPhases";

export {
  REGION_CAP,
  FOCUS_BUDGET,
  alignList,
  patchList,
  weekendsOf,
  upgradesOf,
  rowGeo,
  type RowEnv,
  type StationGeo,
} from "./stateRowsParts";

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
  /** T-5002: player lines handed out by `lines()`, with any quad share rows folded into `shares` */
  private playerKept = new Map<number, { base: ClockLine; shares: ClockLine[]; out: ClockLine }>();
  private phaseCache = new StatePhases();
  /** T-4280: the lines whose phase tables may differ from those last posted (`ClockState.touched.phases`), and whether
   * every line's may (the rows read whole) */
  get phasesMoved(): Set<number> { return this.phaseCache.moved; }
  get phasesAll(): boolean { return this.phaseCache.all; }
  set phasesAll(v: boolean) { this.phaseCache.all = v; }
  /** a state carrying the phase tables was posted (a network's, or a train count's) */
  phasesPosted() { this.phaseCache.posted(); }
  /** how many lines' tables the last `lines` read */
  get phaseReads(): number { return this.phaseCache.reads; }
  /** past this many lines to read the tables of, one call for all of them is quicker (T-1540; the
   * rows check sets it to 0 to cover that way as well) */
  static wholePhases = 48;
  /** T-4113: false makes every read call every record's own calls (the walk before regions; `?bounded=0`) */
  static bounded = true;
  /** T-4280: `?patch=check`: every other read of the phase tables takes them whole, so both ways name what changed */
  static alternate = false;
  /** T-4113: the regions' station cap and the focus budget (the rows check sweeps them) */
  static regionCap = REGION_CAP;
  static focusBudget = FOCUS_BUDGET;
  static edgeSets = edgeSets;
  static trackSets = trackSets;
  static nodeSets = nodeSets;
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
  /** T-4113: stations named anew since the last nodes read, read again by it */
  private namesMoved: number[] = [];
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
  /** the last read's model nodes, folded */
  private lastNodes: ClockNode[] | null = null;
  /** T-4271: stations a patch since the last read sent for their shown name alone (`patchNames`) */
  private nameSent = new Set<number>();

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
  lineNow(id: number): ClockLine | undefined { return this.playerKept.get(id)?.out; }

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
    this.playerKept.clear();
    this.phaseCache.reset();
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
    const t = all ? undefined : touchedIds(touched);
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
    for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) {
      const id = li[i], ok = li[i + 2] === 1, running = li[i + 3] === 1;
      const active = ok && running && (li[i + 5] > 0 || li[i + 6] > 0 || li[i + 7] > 0);
      const isBus = a.is_bus(id) || a.is_ferry(id);
      bus.set(id, isBus);
      const prev = this.lineKept.get(id);
      const prevActive = !!prev && prev.row.ok && prev.row.running && prev.row.tph.some((v) => v > 0);
      if (!(linesAll || !prev || dirty.has(id) || prev.row.ok !== ok || prev.row.running !== running || prevActive !== active)) continue;
      fresh.add(id);
      const h = readHeavy(a, id, ok);
      heavies.set(id, h);
      // (a line that stops or starts counting, ok, running, or active tph, moves what its track derives from the lines, such as a
      // junction's crossing moves, with no entry of its path moving: its whole track is read again. T-4291: so does one
      // whose trains start or stop running back (one way, a loop), which takes or gives its own way back's moves)
      const flip = !!prev && (prev.row.ok !== ok || prev.row.running !== running || prevActive !== active || (!isBus && (prev.row.oneWay !== a.line_one_way(id) || prev.row.oneWayByTrack !== a.line_one_way_by_track(id) || prev.row.loopKind !== a.line_loop(id))));
      if (!isBus) {
        const prevBack = prev ? backPathOf(prev.heavy.runRows) : undefined, curBack = backPathOf(h.runRows);
        for (const [oldP, newP] of [[prev?.heavy.path, h.path], [prev?.heavy.planPath, h.planPath], [prevBack, curBack]] as const) {
          if (flip) { moved(oldP, []); moved([], newP); } else moved(oldP, newP);
        }
      }
    }
    // a line gone: its track too
    if (this.lineKept.size) {
      const now = new Set<number>(); for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) now.add(li[i]);
      for (const [id, k] of this.lineKept) if (!now.has(id) && !k.row.bus) { moved(k.heavy.path, []); moved(k.heavy.planPath, []); moved(backPathOf(k.heavy.runRows), []); }
    }
    if (mine.size) for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) if (mine.has(ei[i])) own.push(ei[i + 1], ei[i + 2]);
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

  edges(a: TrackApi): ClockEdge[] {
    const sc = this.scoped(a);
    const kept = this.edgeRows;
    // T-4113: a record no edit touched whose sets are as last read is kept without a look
    const patch = !sc.walk, setMoved = new Set<number>();
    let sets: EdgeSets;
    const owed = this.flagsOwed;
    if (sc.walk || owed.edgesAll || !this.eSets) {
      sets = edgeSets(a);
      for (const [k, v] of Object.entries(sets)) { if (patch) setsMoved(this.lastSets.get("e" + k), v, setMoved); this.lastSets.set("e" + k, v); }
    } else {
      // T-4299: the sets as last read, patched by the edges the model says moved
      sets = this.eSets;
      const ids = [...owed.edges];
      patchEdgeSets(sets, a.edge_flags_of(Uint32Array.from(ids)), ids);
      for (const id of ids) setMoved.add(id);
    }
    this.eSets = sets;
    owed.edgesAll = false;
    owed.edges.clear();
    // T-3444 (a stage of the track rework): the track records are read whole each read, and the pieces whose records moved
    // join the scope, as the sets' do; the model does not yet name them
    const tk = trackSets(a);
    this.leads = tk.leads;
    // (a piece of 3 or more has its offsets, 3 numbers a track; T-4827: or pieces side by side, the slots of a bundle)
    const slotsIn = new Map<number, Set<number>>();
    for (const [b, s] of tk.bundles.values()) if (b) slotsIn.set(b, (slotsIn.get(b) ?? new Set()).add(s));
    this.wide = [...tk.offsets.values()].some((v) => v.length >= 9) || [...slotsIn.values()].some((s) => s.size > 1);
    if (patch && this.lastTracks) tracksMoved(this.lastTracks, tk, setMoved);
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
    for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) {
      const id = ei[i];
      live.add(id);
      this.work.edges++;
      const { kind, setWay, autoWay } = edgeOwn(a, id, ei[i + 3]);
      const r = kept.get(id);
      if (r && edgeSame(r, ei, i, sets, tk, kind, setWay, autoWay)) continue;
      if (!r) order = true;
      kept.set(id, edgeRow(id, ei, i, sets, tk, kind, setWay, autoWay));
      chg.add(id);
    }
    for (const id of ids) if (!live.has(id) && kept.delete(id)) { chg.add(id); order = true; }
    if (order) this.ord[0] = true;
    return (this.edgeList = patchList(this.edgeList, kept, chg, order));
  }

  /** every edge visited (its bulk numbers compared), as before T-4291: a load, `?patch=walk`, repricing */
  private walkEdges(a: TrackApi, sc: ReadScope, sets: EdgeSets, tk: TrackSets): ClockEdge[] {
    const ei = sc.ei;
    const { offEdges, hsrEdges, oneWays, joins, limits, ramps } = sets;
    const out: ClockEdge[] = [];
    const kept = this.edgeRows;
    const seen = new Set<number>();
    for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) {
      const id = ei[i];
      const off = offEdges.has(id), hsr = hsrEdges.has(id);
      const tracks = ei[i + 3], built = ei[i + 4] === 1, oneWay = oneWays.get(id) ?? 0, join = joins.get(id) ?? 0, limit = limits.get(id) ?? 0, ramp = ramps.get(id) ?? 0;
      let r = kept.get(id);
      // T-4113: the edge's own calls where the read takes it again, or anything bulk about it moved
      const deep = !r || sc.all || sc.edges.has(id) || (r.a !== ei[i + 1] || r.b !== ei[i + 2] || r.tracks !== tracks || r.built !== built || r.off !== off || r.hsr !== hsr || r.oneWay !== oneWay || r.join !== join || r.limit !== limit || r.ramp !== ramp);
      if (deep) this.work.edges++;
      const { kind, setWay, autoWay } = !deep ? r! : edgeOwn(a, id, tracks);
      if (!r || !edgeSame(r, ei, i, sets, tk, kind, setWay, autoWay)) {
        r = edgeRow(id, ei, i, sets, tk, kind, setWay, autoWay);
        kept.set(id, r);
      }
      seen.add(id);
      out.push(r);
    }
    if (kept.size !== seen.size) for (const id of kept.keys()) if (!seen.has(id)) kept.delete(id);
    return out;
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
      sets = nodeSets(a, given ?? upgradesOf(a));
      for (const [k, v] of Object.entries(sets)) { if (patch) setsMoved(this.lastSets.get("n" + k), v, sc.nodes); this.lastSets.set("n" + k, v); }
    } else {
      // T-4299: the sets as last read, patched by the nodes the model says moved
      sets = this.nSets;
      const ids = [...owed.nodes];
      patchNodeSets(sets, a.node_flags_of(Uint32Array.from(ids)), ids);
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
      for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) {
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
  private nodeRead(a: TrackApi, env: RowEnv, id: number, ni: ArrayLike<number>, i: number, sets: NodeSets, ups: Map<number, number>, r: ClockNode | undefined): ClockNode {
    const { offStations, namedStations, unbound, ones, onePlatforms, fares, upUpkeep } = sets;
    const platform = ni[i + 7];
    const stationOff = offStations.has(id), upgrades = ups.get(id) ?? 0;
    const name = platform > 0 ? this.name(a, id) : "";
    const named = platform > 0 && namedStations.has(id);
    const own = platform > 0 && unbound.has(id) ? this.own(a, id) : "";
    const onePlatform = onePlatforms.has(id), one = ones.get(id) ?? 0;
    const fare = fares.get(id) ?? 0, upgradeUpkeep = upUpkeep.get(id) ?? 0;
    const o = nodeOwnOf(a, env, id, ni, i, one);
    this.nodeOwn.set(id, o);
    const f: NodeFields = { stationOff, upgrades, name, named, own, one, onePlatform, fare, upgradeUpkeep };
    return r && nodeSame(r, ni, i, f, o) ? r : nodeRow(a, env, id, ni, i, f, o);
  }

  /** every node visited (its bulk numbers compared), as before T-4291: a load, `?patch=walk`, repricing */
  private walkNodes(a: TrackApi, env: RowEnv, sc: ReadScope, sets: NodeSets, ups: Map<number, number>): ClockNode[] {
    const ni = sc.ni;
    const { offStations, namedStations, unbound, ones, onePlatforms, fares, upUpkeep } = sets;
    const out: ClockNode[] = [];
    const kept = this.nodeRows;
    const seen = new Set<number>();
    for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) {
      const id = ni[i];
      const platform = ni[i + 7];
      const stationBuilt = ni[i + 8] === 1, stationOff = offStations.has(id), upgrades = ups.get(id) ?? 0, flying = (ni[i + 6] & 1) === 1, crosses = (ni[i + 6] & 2) === 2, geomCrosses = (ni[i + 6] & 16) === 16;
      const unusable = ((ni[i + 6] >> 2) & 3) as 0 | 1 | 2 | 3;
      const name = platform > 0 ? this.name(a, id) : "";
      const named = platform > 0 && namedStations.has(id);
      const own = platform > 0 && unbound.has(id) ? this.own(a, id) : "";
      const onePlatform = onePlatforms.has(id), one = ones.get(id) ?? 0;
      const fare = fares.get(id) ?? 0, upgradeUpkeep = upUpkeep.get(id) ?? 0;
      let r = kept.get(id);
      // T-4113: the node's own calls where the read takes it again, or anything bulk about it moved
      const was = this.nodeOwn.get(id);
      const deep = !r || !was || sc.all || sc.nodes.has(id) || (r.x !== ni[i + 1] || r.y !== ni[i + 2] || r.level !== ni[i + 3] || r.ports !== ni[i + 4] || r.builtPorts !== ni[i + 5] || r.flying !== flying || !!r.crosses !== crosses || !!r.geomCrosses !== geomCrosses || (r.unusable ?? 0) !== unusable || r.platform !== platform
        || r.stationBuilt !== stationBuilt || r.stationOff !== stationOff || r.upgrades !== upgrades || r.name !== name || !!r.named !== named || (r.own ?? "") !== own || !Object.is(r.heading, ni[i + 9]) || (r.one ?? 0) !== one || !!r.onePlatform !== onePlatform || (r.fare ?? 0) !== fare || (r.upgradeUpkeep ?? 0) !== upgradeUpkeep);
      let o: NodeOwn;
      if (deep) {
        this.work.nodes++;
        o = nodeOwnOf(a, env, id, ni, i, one);
        this.nodeOwn.set(id, o);
      } else o = was!;
      const f: NodeFields = { stationOff, upgrades, name, named, own, one, onePlatform, fare, upgradeUpkeep };
      if (!r || !nodeSame(r, ni, i, f, o)) {
        r = nodeRow(a, env, id, ni, i, f, o);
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
      const ei = a.edges_info_of(edgeIds), sets = edgeSets(a), tk = trackSets(a);
      for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) {
        const id = ei[i];
        const { kind, setWay, autoWay } = edgeOwn(a, id, ei[i + 3]);
        edges.push(edgeRow(id, ei, i, sets, tk, kind, setWay, autoWay));
        changed.set(id, [ei[i + 1], ei[i + 2]]);
      }
    }
    if (nodeIds.length) {
      const ni = a.nodes_info_of(nodeIds), s = nodeSets(a, ups);
      for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) {
        const id = ni[i], platform = ni[i + 7];
        const name = platform > 0 ? a.node_name(id) : "", own = platform > 0 && s.unbound.has(id) ? a.station_own(id) : "";
        const one: 0 | 1 | 2 = s.ones.get(id) ?? 0;
        const f = { stationOff: s.offStations.has(id), upgrades: ups.get(id) ?? 0, name, named: platform > 0 && s.namedStations.has(id), own, one, onePlatform: s.onePlatforms.has(id), fare: s.fares.get(id) ?? 0, upgradeUpkeep: s.upUpkeep.get(id) ?? 0 };
        live.push(nodeRow(a, env, id, ni, i, f, nodeOwnOf(a, env, id, ni, i, one, changed)));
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
    const out: ClockLine[] = new Array(li.length / LINE_INFO_STRIDE);
    for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) {
      const id = li[i];
      seen.add(id);
      const ok = li[i + 2] === 1, running = li[i + 3] === 1;
      const bus = busOf.get(id) ?? (a.is_bus(id) || a.is_ferry(id));
      const prev = kept.get(id);
      const raw = li.subarray(i, i + LINE_INFO_STRIDE);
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
          if (!fresh) { fresh = true; heavies.set(id, readHeavy(a, id, ok)); }
        } else busRow = bk.row;
      }
      if (fresh) refresh.add(id);
      const heavy = fresh ? heavies.get(id) ?? readHeavy(a, id, ok) : prev!.heavy;
      const deep = all || !StateRows.bounded || fresh || !prev || deepLines.has(id) || !sameNumbers(raw, prev.raw);
      const upkeep = upkeepOf.get(id) ?? 0;
      // (its own calls and heavy parts as kept: its row is the kept one but for the upkeep, worked out for every line at once)
      if (!deep && prev!.extra[0] === upkeep && prev!.row.bus === busRow) { out[i / LINE_INFO_STRIDE] = prev!.row; continue; }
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
        pairs: r.bus ? 0 : a.line_pairs(id), shareOf: r.bus ? -1 : a.line_share_of(id),
      } satisfies Omit<LineOwn, "busRow">);
    }
    if (this.busKept.size) for (const id of this.busKept.keys()) if (!seen.has(id) || !busOf.get(id)) this.busKept.delete(id);
    for (const r of read) {
      const { i, id, ok, running, prev, fresh, heavy, auto, fast, tram, loopKind, oneWay, oneWayByTrack, limit, fareDist, weekend, restTph, totals, shift, upkeep, pairs, shareOf, tphP, periods, periodsOwn, hours, hoursOwn, rows } = r;
      // the numbers behind the cheap fields: when all are as kept (and the heavy parts are), the row is the kept one
      const raw = li.slice(i, i + LINE_INFO_STRIDE);
      const extra = [upkeep, fast ? 1 : 0, tram ? 1 : 0, loopKind, oneWay ? 1 : 0, oneWayByTrack ? 1 : 0, limit, fareDist ? 1 : 0, shift, pairs, shareOf, ...auto, weekend.length, ...weekend, ...restTph, ...totals,
        ...tphP, periods, periodsOwn, ...hours, hoursOwn ? 1 : 0, ...(rows ? [rows.figs.length, ...rows.figs, rows.set.length, ...rows.set, rows.auto?.length ?? -1, ...(rows.auto ?? []), rows.weekend.length, ...rows.weekend] : [])];
      const { i: _i, id: _id, ok: _ok, running: _running, bus: _bus, prev: _prev, fresh: _fresh, heavy: _heavy, upkeep: _upkeep, ...own } = r;
      if (!fresh && prev && prev.row.bus === r.busRow && sameNumbers(raw, prev.raw) && sameNumbers(extra, prev.extra)) {
        out[i / LINE_INFO_STRIDE] = prev.row;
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
        ...(heavy.backStops.length ? { backStops: heavy.backStops } : {}),
        ...(heavy.runRows ? { runRows: heavy.runRows } : {}),
        fromStart: heavy.fromStart,
        stopS: heavy.stopS,
        fast,
        tram,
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
        ...(heavy.stopPicks.length ? { stopPicks: heavy.stopPicks } : {}),
        hand: heavy.hand,
        ...(heavy.exact ? { exact: true as const } : {}),
        ...(heavy.visits.length ? { visits: heavy.visits } : {}),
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
        ...(r.busRow ? { bus: r.busRow } : {}),
      };
      kept.set(id, { row, raw, heavy, extra, own });
      out[i / LINE_INFO_STRIDE] = row;
    }
    // T-5002: fold share rows (shareOf >= 0) onto their parent player line's `shares`, so ClockState.lines
    // carries player lines only while `lineKept` still caches every sim line row by id.
    const sharesByParent = new Map<number, ClockLine[]>();
    for (let k = 0; k < out.length; k++) {
      const r = out[k], tw = kept.get(r.id)?.own.shareOf ?? -1;
      if (tw >= 0) {
        let list = sharesByParent.get(tw);
        if (!list) sharesByParent.set(tw, (list = []));
        list.push(r);
      }
    }
    const chg = this.chg[2];
    const playerOut: ClockLine[] = [];
    const playerSeen = new Set<number>();
    const shareOf = (s: ClockLine): ClockShare => ({
      id: s.id, ok: s.ok, running: s.running, lengthM: s.lengthM,
      stops: s.stops,
      ...(s.planStops ? { planStops: s.planStops, stopStart: s.stopStart } : {}),
      ...(s.backStops ? { backStops: s.backStops } : {}),
      oneStops: s.oneStops,
      path: s.path,
      ...(s.planPath ? { planPath: s.planPath, pathStart: s.pathStart } : {}),
      ...(s.runRows ? { runRows: s.runRows } : {}),
      stopS: s.stopS, passed: s.passed, ways: s.ways, reversals: s.reversals, endTurns: s.endTurns, loopKind: s.loopKind, oneWay: s.oneWay,
    });
    for (let k = 0; k < out.length; k++) {
      const r = out[k];
      if ((kept.get(r.id)?.own.shareOf ?? -1) >= 0) continue;
      playerSeen.add(r.id);
      const sh = sharesByParent.get(r.id) ?? [];
      const prev = this.playerKept.get(r.id);
      let row: ClockLine;
      if (prev && prev.base === r && prev.shares.length === sh.length && prev.shares.every((x, j) => x === sh[j])) {
        row = prev.out;
      } else {
        row = sh.length ? { ...r, shares: sh.map(shareOf) } : r;
        this.playerKept.set(r.id, { base: r, shares: sh, out: row });
        chg.add(r.id);
        if (!prev) this.ord[2] = true;
      }
      playerOut.push(row);
    }
    if (this.playerKept.size > playerSeen.size) {
      for (const id of this.playerKept.keys()) if (!playerSeen.has(id)) { this.playerKept.delete(id); chg.add(id); this.ord[2] = true; }
    }
    if (kept.size > seen.size) for (const id of kept.keys()) if (!seen.has(id)) kept.delete(id);
    this.phaseCache.noteLines(refresh, seen);
    if (nodes) this.putBusTail(li, nodes);
    this.commit();
    return playerOut;
  }

  /** A bus line's stops that are no station join the nodes once each, after the model's (T-1464), in line order; T-4291:
   * those that came, went, moved in the list or are other objects than the last read's go in the read's changes. */
  private putBusTail(li: ArrayLike<number>, nodes: ClockNode[]) {
    const tail: ClockNode[] = [], ids = new Set<number>();
    for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) {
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

  private oweFlags(fl: Uint32Array) {
    const o = this.flagsOwed;
    if (fl.length && fl[0] === ALL) { o.edgesAll = o.nodesAll = true; o.edges.clear(); o.nodes.clear(); return; }
    for (let k = 1; k <= fl[0]; k++) o.edges.add(fl[k]);
    for (let k = 1 + fl[0]; k < fl.length; k++) o.nodes.add(fl[k]);
  }

  /** whether any of a bus line's points (`bk.pts`, x, y each) is in a region the read takes again; T-4291: by the regions they
   * are in, worked out again only once a region splits or merges */
  private reaches(t: Taken, bk: BusKept): boolean {
    if (t.all) return true;
    const R = this.regions;
    if (bk.keys?.cells !== R.cells) bk.keys = { cells: R.cells, keys: R.keysOf(bk.pts) };
    return R.takesAny(t, bk.keys.keys);
  }

  /** T-3966: each line's table as `phases` last laid them out (the kept arrays: never to be changed) */
  get phaseTablesLaid(): ReadonlyMap<number, Float32Array> { return this.phaseCache.tablesLaid; }

  phases(a: TrackApi, meta?: Float32Array): Float32Array {
    return this.phaseCache.phases(a, meta, StateRows.wholePhases, StateRows.alternate);
  }

  phaseTablesNow(a: TrackApi): (id: number) => Float32Array {
    return this.phaseCache.tablesNow(a, StateRows.alternate);
  }
}
