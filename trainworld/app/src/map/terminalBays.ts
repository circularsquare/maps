// T-2980 (notes/T-2974.md 5): where a train stands at the end of its run. A double-track dead end
// or a through station with a terminal (T-1281) turns on both platforms, and the capacity sums count
// both, so the drawing does too: each train arriving takes the platform there that frees first, and
// stands on it whole (T-3053: nothing is drawn past a line's last station). A dead end without a terminal turns on one platform (T-2986): the train ahead
// holds it, and the next waits short of the crossover until it leaves. The pick is worked
// out in the clock worker from the timetable (an hour of trips before the window as well), so every
// window draws the same; the renderer moves the train across to it (`TRAIN_VS`), and the train guard
// holds one whose place is still taken.
import type { ClockEdge, ClockLine, ClockNode } from "../workers/protocol";
import { WAY_HDR, wayAt, wayHeader, waysGlsl } from "./lineTails";
import { META_PER_LINE, PROFILES_PER_LINE, phaseArriveS, profileLine, profileRun } from "./profiles";
import { ROW, type RunRows } from "./runRows";

/** T-3202, T-3212: a station on single track is drawn as two tracks along its platform, parting
 * from the single track over this far either side, m (`singleSplitEnds`). */
export const SINGLE_SPLIT_LEAD_M = 60;

/** T-3212: whether single track `e` is drawn splitting into two tracks at its end `end` (0 a, 1 b),
 * at station `node`: two-way, no crossover, not joining one track of a double there, and no one-track
 * station, where trains cannot pass (T-3332). A tram stop splits too, its trams meeting there (T-3540, T-3563). */
export function splitsAt(e: ClockEdge, end: 0 | 1, node: ClockNode | undefined): boolean {
  return !!node && node.platform > 0 && !node.one && e.tracks === 1 && !e.oneWay && ((end ? e.join >> 2 : e.join) & 3) === 0;
}

/** One end's split along a single-track edge: two tracks for `p` m from that end (`a` true: the a
 * end), easing to one over the `lead` m after (`p` may be below 0: a split carried on from the edge
 * before, through a plain node; Infinity: two tracks all along). */
export interface SplitEnd { a: boolean; p: number; lead: number }

/** How far apart the tracks are, 0-1, `m` metres from the a end of an edge `len` m long. */
export function splitValue(ends: readonly SplitEnd[], m: number, len: number): number {
  let v = 0;
  for (const s of ends) {
    const x = s.a ? m : len - m;
    const u = x <= s.p ? 1 : s.lead > 0 ? 1 - Math.min(1, (x - s.p) / s.lead) : 0;
    v = Math.max(v, u * u * (3 - 2 * u));
  }
  return v;
}

/**
 * T-3212: where single track is drawn splitting into two through a station (trains of opposite
 * directions meet there and stand side by side): per edge id its `SplitEnd`s, the stations that
 * split, and the plain nodes where a split runs on into double track (no taper drawn there). A
 * station's split is its platform (a dead end's whole platform, else half each side) and
 * SINGLE_SPLIT_LEAD_M of ease, carried on through plain nodes along two-way single track; one that
 * reaches double track first stays two tracks all the way to it, one that reaches a junction first
 * eases over what room there is.
 */
/** `endsAt`: each node's edges in `edges` order, when the caller has them */
export function singleSplitEnds(edges: readonly ClockEdge[], nodes: readonly ClockNode[], endsAt?: { get(node: number): readonly ClockEdge[] | undefined }): SplitEnds {
  return splitsWhole(edges, nodes, endsAt).res;
}

/** `singleSplitEnds`' answer */
export interface SplitEnds { ends: Map<number, SplitEnd[]>; stations: Set<number>; full: Set<number> }
/** T-4153: one station's part of `singleSplitEnds`: its split edges' ends (edge id and end, in walk order), whether it
 * splits, the nodes double track carries on past (`full`), and the nodes and edges its walks read */
interface StationSplit { items: [number, SplitEnd][]; split: boolean; full: number[]; nodes: number[]; edges: number[] }
/** T-4153: `singleSplitEnds`' answer with each station's part (by node id), the stations naming each edge and how many
 * name each node in `full`, so an edit works out again only the stations whose walks read what it changed */
export interface SplitState { res: SplitEnds; by: Map<number, StationSplit>; edgeSt: Map<number, Set<number>>; fullN: Map<number, number> }

function stationSplit(s: ClockNode, at: (node: number) => readonly ClockEdge[], stationOf: (id: number) => ClockNode | undefined): StationSplit {
  const out: StationSplit = { items: [], split: false, full: [], nodes: [s.id], edges: [] };
  const plainSingle = (e: ClockEdge) => e.tracks === 1 && !e.oneWay;
  const joinedAt = (e: ClockEdge, node: number) => ((e.a === node ? e.join : e.join >> 2) & 3) !== 0;
  const here = at(s.id);
  for (const e of here) out.edges.push(e.id);
  const P = here.length === 1 ? s.platform : s.platform / 2, want = P + SINGLE_SPLIT_LEAD_M;
  for (const e0 of here) {
    if (!splitsAt(e0, e0.a === s.id ? 0 : 1, s)) continue;
    out.split = true;
    const chain: { id: number; a: boolean; x0: number }[] = [];
    const seen = new Set<number>();
    let cur = e0, from = s.id, x0 = 0, lead = SINGLE_SPLIT_LEAD_M, all = false;
    for (;;) {
      seen.add(cur.id);
      chain.push({ id: cur.id, a: cur.a === from, x0 });
      const far = cur.a === from ? cur.b : cur.a, len = cur.lengthM, farNode = stationOf(far);
      out.nodes.push(far);
      if (x0 + len >= want) break;
      // (a station there that splits too is two tracks at its node already)
      if (farNode && farNode.platform > 0 && splitsAt(cur, cur.a === far ? 0 : 1, farNode)) break;
      const there = at(far);
      for (const o of there) out.edges.push(o.id);
      const next = there.filter((o) => o.id !== cur.id), ne = next.length === 1 && !(farNode && farNode.platform > 0) ? next[0] : null;
      if (ne && !seen.has(ne.id) && plainSingle(ne) && !joinedAt(cur, far) && !joinedAt(ne, far)) {
        x0 += len;
        from = far;
        cur = ne;
        continue;
      }
      if (ne && ne.tracks >= 2 && !joinedAt(cur, far)) {
        all = true;
        out.full.push(far);
        break;
      }
      lead = Math.max(0, Math.min(lead, x0 + len - P));
      break;
    }
    for (const c of chain) out.items.push([c.id, { a: c.a, p: all ? Infinity : P - c.x0, lead }]);
  }
  return out;
}

/** `singleSplitEnds` whole, with each station's part */
export function splitsWhole(edges: readonly ClockEdge[], nodes: readonly ClockNode[], endsAt?: { get(node: number): readonly ClockEdge[] | undefined }): SplitState {
  let at: { get(node: number): readonly ClockEdge[] | undefined } | undefined = endsAt;
  if (!at) {
    const m = new Map<number, ClockEdge[]>();
    for (const e of edges) for (const n of [e.a, e.b]) {
      const v = m.get(n);
      if (v) v.push(e);
      else m.set(n, [e]);
    }
    at = m;
  }
  // (only stations are looked up)
  const nodeOf = new Map<number, ClockNode>();
  for (const n of nodes) if (n.platform > 0) nodeOf.set(n.id, n);
  const st: SplitState = { res: { ends: new Map(), stations: new Set(), full: new Set() }, by: new Map(), edgeSt: new Map(), fullN: new Map() };
  const endsOf = (n: number) => at!.get(n) ?? [];
  for (const s of nodes) {
    if (!(s.platform > 0) || s.one) continue;
    const sp = stationSplit(s, endsOf, (id) => nodeOf.get(id));
    st.by.set(s.id, sp);
    putSplit(st, s.id, sp, null);
    for (const [e, end] of sp.items) {
      const v = st.res.ends.get(e);
      if (v) v.push(end);
      else st.res.ends.set(e, [end]);
    }
  }
  for (const [n, c] of st.fullN) if (c > 0) st.res.full.add(n);
  return st;
}
/** a station's part counted in (`changed`: the edges whose ends to lay out again, null when they are laid out as it goes) */
function putSplit(st: SplitState, id: number, sp: StationSplit, changed: Set<number> | null) {
  if (sp.split) st.res.stations.add(id);
  for (const n of sp.full) st.fullN.set(n, (st.fullN.get(n) ?? 0) + 1);
  for (const [e] of sp.items) {
    changed?.add(e);
    let v = st.edgeSt.get(e);
    if (!v) st.edgeSt.set(e, (v = new Set()));
    else if (changed && !v.has(id)) st.edgeSt.set(e, (v = new Set(v)));
    v.add(id);
  }
}
/**
 * T-4153: `prev` with the stations `redo` (node ids; those no longer stations taken out) worked out again, and the ends of
 * every edge they name laid out again from the stations naming it, in node order (`orderOf`), as a whole pass lays them
 * out. `prev` is left as it is.
 */
export function patchSplits(prev: SplitState, redo: Iterable<number>, rowOf: (id: number) => ClockNode | undefined, at: (node: number) => readonly ClockEdge[], orderOf: (id: number) => number): SplitState {
  const st: SplitState = { res: { ends: new Map(prev.res.ends), stations: new Set(prev.res.stations), full: prev.res.full }, by: new Map(prev.by), edgeSt: new Map(prev.edgeSt), fullN: new Map(prev.fullN) };
  const changed = new Set<number>();
  let fullMoved = false;
  const stationOf = (id: number) => { const n = rowOf(id); return n && n.platform > 0 ? n : undefined; };
  for (const id of redo) {
    const old = st.by.get(id);
    if (old) {
      st.by.delete(id);
      if (old.split) st.res.stations.delete(id);
      for (const n of old.full) { st.fullN.set(n, st.fullN.get(n)! - 1); fullMoved = true; }
      for (const [e] of old.items) {
        changed.add(e);
        const v = st.edgeSt.get(e);
        if (!v?.has(id)) continue;
        const w = new Set(v);
        w.delete(id);
        if (w.size) st.edgeSt.set(e, w);
        else st.edgeSt.delete(e);
      }
    }
    const s = rowOf(id);
    if (!s || !(s.platform > 0) || s.one) continue;
    const sp = stationSplit(s, at, stationOf);
    st.by.set(id, sp);
    if (sp.full.length) fullMoved = true;
    putSplit(st, id, sp, changed);
  }
  for (const e of changed) {
    const ids = [...(st.edgeSt.get(e) ?? [])].sort((a, b) => orderOf(a) - orderOf(b)), list: SplitEnd[] = [];
    for (const sid of ids) for (const [x, end] of st.by.get(sid)!.items) if (x === e) list.push(end);
    if (list.length) st.res.ends.set(e, list);
    else st.res.ends.delete(e);
  }
  if (fullMoved) {
    st.res.full = new Set();
    for (const [n, c] of st.fullN) if (c > 0) st.res.full.add(n);
  }
  return st;
}
/** Places at a line's end, in one frame for arrival and the next trip's departure alike: the arriving
 * train's own platform track (`BAY_OWN`) or its partner (`BAY_OTHER`). */
export const BAY_OWN = 0, BAY_OTHER = 1;
/** T-4816: negative bay code marking an end where trains carry on forward into the other run (not a bay, ignored by `trainRowAt` and the guard). */
export const BAY_RUNS_ON = -2;
/** A trip's place distance (the 2nd and 4th number of its `BAY_STRIDE`) at a through station is
 * written as `-p - 1`, so below 0 marks an end the track runs on past, where the train stands with
 * its middle at the stop and may be drawn that far over the line's end (T-3053). */
export const bayThru = (v: number) => v < 0;
/** The metres a place distance stands for. */
export const bayP = (v: number) => (v < 0 ? -v - 1 : v);
/** The nearest a train's middle may be to a run's end (T-3053): half its length, less the half
 * platform of a through end it may overhang. */
export const endClear = (v: number, trainM: number) => (v < 0 ? Math.max(0, trainM / 2 + v + 1) : trainM / 2);
/** Nearest a train's middle may come to either end of its row (T-3053). */
export const trainBounds = (rowLen: number, gr: number, pa: number, pb: number, trainM: number): [number, number] => [
  endClear(gr === 0 ? pa : pb, trainM),
  rowLen - endClear(gr === 0 ? pb : pa, trainM),
];
/** Train centre along its row, clamped inside `[lo, hi]` (`trainBounds`). */
export const trainCentre = (d: number, lo: number, hi: number) => Math.max(lo, Math.min(Math.max(lo, hi), d));
/** Floats per trip in `assignBays`'s result: where it starts (code + 4 x (group + 1), -1 for no
 * place), the metres from its first stop to the platform end, where it ends (the same), and
 * the metres from its last stop to the platform end (each of the two distances `bayThru` at a through end). */
export const BAY_STRIDE = 4;
/** A place is free once the train leaving it is this far past `max(platform, throat)`, m (a long
 * train's length), or, where its next trip is not known, this long after it leaves, s. */
const CLEAR_OUT_M = 200, CLEAR_S = 60;
/** How far before the window the pick starts, s: past the longest a train stands at an end (an hour,
 * `HANDOVER_MAX_S`), so a train standing as the window opens has the place it was given before. */
export const BAY_LOOKBACK_S = 3600;

/** A line end's places, as decided by the sim (`runRows.spreads` / `runsOn` / `walks`): `group` is shared by the lines arriving there along the same track. */
export interface TerminalEnd {
  group: number;
  /** 0 one place at a through station (no pick), 1 two platforms, 3 a dead end's one platform (no
   * terminal, T-2986: the arrival track's, held as a place) */
  kind: 0 | 1 | 3;
  /** m from the stop to the platform end (a dead end's platform, half a through station's) */
  p: number;
  /** the track runs on past the stop (the sim sent a walk or `runsOn`) */
  thru: boolean;
  /** m from the stop back to the outermost divergence/join node (`runRows.throat`), 0 where not turning */
  throat: number;
  /** m of sim-sent walk past this stop for `[own, other]` arriving on this run (`end = 1`) */
  walkIn?: [number, number];
  /** m of sim-sent walk past this stop for `[own, other]` departing on the next run (`end = 0`) */
  walkOut?: [number, number];
  /** T-4816: trains carry on forward into the other run here (no bay; the train shader continues past the end along the other run's row) */
  runsOn?: boolean;
  loop?: boolean;
}

export function adjacentRun(run: number, loop = false) {
  return loop ? run : 1 - run;
}

/** T-4291: the rows `terminalEnds` reads, by id (the clock worker's kept ones), in place of going over every edge and node:
 * an edge's and a node's row */
export interface EndLook {
  edgeOf: { get(id: number): ClockEdge | undefined };
  nodeOf: { get(id: number): ClockNode | undefined };
}

function walkLen(rr: RunRows | undefined, run: 0 | 1, end: 0 | 1, place: 0 | 1): number {
  const w = rr?.walks.find((x) => x.run === run && x.end === end && (x.place ?? 0) === place);
  return w ? Math.max(0, w.s1 - w.s0) : 0;
}

/**
 * Per line, the end of each run (run 0 ends at its last stop, run 1 at its first), null where
 * nothing is drawn differently (a bus, no platform, a circle).
 */
export function terminalEnds(edges: readonly ClockEdge[], nodes: readonly ClockNode[], lines: readonly ClockLine[], look?: EndLook): Map<number, [TerminalEnd | null, TerminalEnd | null]> {
  let edgeOf: { get(id: number): ClockEdge | undefined }, nodeOf: { get(id: number): ClockNode | undefined };
  if (look) ({ edgeOf, nodeOf } = look);
  else {
    const byId = new Map<number, ClockEdge>();
    for (const e of edges) byId.set(e.id, e);
    const nodeRows = new Map<number, ClockNode>();
    for (const n of nodes) nodeRows.set(n.id, n);
    [edgeOf, nodeOf] = [byId, nodeRows];
  }
  const groups = new Map<string, number>();
  const out = new Map<number, [TerminalEnd | null, TerminalEnd | null]>();
  const addLine = (l: ClockLine) => {
    const loop = l.loopKind === 2;
    const last = l.stops.length - 1;
    if (!l.ok || last < 1 || !l.path.length || (!loop && l.stops[0] === l.stops[last])) return;
    const at = (run: 0 | 1): TerminalEnd | null => {
      // (T-4811: where the trains carry on round into the other run, none stands in a bay;
      // T-4816: still mark the end so the train shader continues the consist along the other run's row)
      if (l.runRows?.runsOn[run]) return { group: -1, kind: 0, p: 1e6, thru: true, throat: 0, runsOn: true };
      const node = nodeOf.get(run === 0 ? l.stops[last] : l.stops[0]);
      const rows = run ? l.runRows?.back : l.runRows?.own;
      const edge = edgeOf.get(loop && rows?.length ? rows[rows.length - ROW] : l.path[run === 0 ? l.path.length - 1 : 0] >> 1);
      if (!node || !node.platform || !edge) return null;
      const nextRun = adjacentRun(run, loop) as 0 | 1;
      const walkIn: [number, number] = [walkLen(l.runRows, run, 1, 0), walkLen(l.runRows, run, 1, 1)];
      const walkOut: [number, number] = [walkLen(l.runRows, nextRun, 0, 0), walkLen(l.runRows, nextRun, 0, 1)];
      const thru = walkIn[0] > 0 || walkIn[1] > 0 || walkOut[0] > 0 || walkOut[1] > 0;
      // The sim decides whether an end spreads (`runRows.spreads`); a single-track end never spreads.
      if (edge.tracks < 2) return thru ? { group: -1, kind: 0, p: node.platform / 2, thru: true, throat: 0, walkIn, walkOut } : null;
      const key = `${node.id}|${edge.id}`;
      let group = groups.get(key);
      if (group === undefined) groups.set(key, (group = groups.size));
      const terminal = !!l.runRows?.spreads[run], throat = l.runRows?.throat[run] ?? 0;
      // (both platforms of a dead end only where the turn spreads, as the sim's `LineSvc::ends`)
      if (!thru) return { group, kind: terminal ? 1 : 3, p: node.platform, thru: false, throat, walkIn, walkOut };
      return { group, kind: terminal ? 1 : 0, p: node.platform / 2, thru: true, throat, walkIn, walkOut };
    };
    const ends: [TerminalEnd | null, TerminalEnd | null] = [at(0), loop && l.oneWay ? null : at(1)];
    if (loop) for (const end of ends) if (end) end.loop = true;
    if (ends[0] || ends[1]) out.set(l.id, ends);
  };
  for (const l of lines) addLine(l);
  return out;
}

/**
 * Per profile of `lines`: seconds into its trip when it reaches its last stop (its turnaround and
 * any wait are stood after that, inside the trip), and a function of the seconds into it when it is
 * `m` metres along its run (holds on the way included). `meta` is `TrackApi.profile_meta`,
 * `phases(line)` `TrackApi.line_phases`.
 */
export function profileTimes(meta: Float32Array, lines: Iterable<number>, phases: (line: number) => Float32Array): { get(profile: number): ProfileTimes | undefined } {
  // (T-4456: worked out for a profile when asked for: a send's places read the profiles of the lines whose trips it
  // redoes, a handful, not the 242 lines' with their closures)
  const wanted = new Set(lines), made = new Map<number, ProfileTimes | null>(), tables = new Map<number, Float32Array>();
  const make = (p: number): ProfileTimes | null => {
    const l = Math.floor(p / PROFILES_PER_LINE);
    if (!wanted.has(l)) return null;
    let ph = tables.get(l);
    if (!ph) tables.set(l, (ph = phases(l)));
    const base = meta[l * META_PER_LINE];
    const first = meta[p * 4] - base, count = meta[p * 4 + 1];
    if (!count || (first + count) * 4 > ph.length) return null;
    const arrive = phaseArriveS(ph, first, count);
    const at = (m: number) => {
      // the phase (t, s, v, a) in which it passes m
      for (let j = first; j < first + count; j++) {
        const t = ph[j * 4], s = ph[j * 4 + 1], v = ph[j * 4 + 2], acc = ph[j * 4 + 3];
        const end = j + 1 < first + count ? ph[(j + 1) * 4 + 1] : Infinity;
        if (end < m || (v === 0 && acc === 0)) continue;
        const d = m - s;
        if (d <= 0) return t;
        if (Math.abs(acc) < 1e-9) return t + d / v;
        const disc = v * v + 2 * acc * d;
        return disc < 0 ? t : t + (-v + Math.sqrt(disc)) / acc;
      }
      return arrive;
    };
    return { arrive, at };
  };
  return {
    get(p) {
      let x = made.get(p);
      if (x === undefined) made.set(p, (x = make(p)));
      return x ?? undefined;
    },
  };
}

/** `profileTimes` of one profile. */
export interface ProfileTimes { arrive: number; at: (m: number) => number }

/** One trip as the worker's `TrackApi.trips` gives it, in absolute game seconds. */
interface Trip { profile: number; draw: number; end: number; next: number; i: number }

/**
 * Each trip's place at its start and its end (`BAY_STRIDE` per trip of `cur`, the trips of the hour
 * from `epoch`: profile, departure, end and next departure relative to the epoch, as `TrackApi.trips`).
 * `prev` is the hour before's, from `epoch - BAY_LOOKBACK_S`, so the pick is the same from any window.
 * `times(profile)`: when it reaches its last stop and where it is when (`profileTimes`).
 */
export function assignBays(cur: Float32Array, epoch: number, prev: Float32Array | null, ends: Map<number, [TerminalEnd | null, TerminalEnd | null]>, times: (profile: number) => ProfileTimes | undefined): Float32Array {
  const n = cur.length / 4;
  const out = new Float32Array(n * BAY_STRIDE).fill(-1);
  for (let i = 0; i < n; i++) out[i * BAY_STRIDE + 1] = out[i * BAY_STRIDE + 3] = 0;
  if (!ends.size) return out;
  // (keyed by number, a map per profile and per line and run: a string per trip took 50-250 ms an hour's turn on a
  // 2,647-station game, T-3804)
  const at2 = <K>(m: Map<K, Map<number, Trip>>, k: K) => { let v = m.get(k); if (!v) m.set(k, (v = new Map())); return v; };
  const trips: Trip[] = [];
  const byKey = new Map<number, Map<number, Trip>>();
  const add = (raw: Float32Array, e: number, own: boolean) => {
    for (let k = 0; k < raw.length / 4; k++) {
      const profile = raw[k * 4], line = profileLine(profile);
      if (!ends.has(line)) continue;
      const t: Trip = { profile, draw: raw[k * 4 + 1] + e, end: raw[k * 4 + 2] + e, next: raw[k * 4 + 3] + e, i: own ? k : -1 };
      const m = at2(byKey, profile), d = Math.round(t.draw * 100);
      const was = m.get(d);
      if (was) {
        if (own) was.i = k;
        continue;
      }
      m.set(d, t);
      trips.push(t);
    }
  };
  if (prev) add(prev, epoch - BAY_LOOKBACK_S, false);
  add(cur, epoch, true);
  // per group, by arrival: each train takes the place that frees first, its own track on a tie
  const endOf = (t: Trip) => ends.get(profileLine(t.profile))![profileRun(t.profile)];
  // a trip by line, run and departure (its next trip can be of another level)
  const byRun = new Map<number, Map<number, Trip>>();
  for (const t of trips) at2(byRun, profileLine(t.profile) * 2 + profileRun(t.profile)).set(Math.round(t.draw * 100), t);
  const nextOf = (t: Trip) => (Number.isFinite(t.next) ? byRun.get(profileLine(t.profile) * 2 + adjacentRun(profileRun(t.profile), endOf(t)?.loop))?.get(Math.round(t.next * 100)) : undefined);
  const arrivals = trips.map((t) => ({ t, at: t.draw + (times(t.profile)?.arrive ?? 0) })).sort((a, b) => a.at - b.at || a.t.profile - b.t.profile);
  const free = new Map<number, [number, number]>();
  const endCode = new Map<Trip, number>();
  for (const { t, at } of arrivals) {
    const end = endOf(t);
    if (!end || end.kind === 0) continue;
    let f = free.get(end.group);
    if (!f) free.set(end.group, (f = [-Infinity, -Infinity]));
    // (wanted from when it comes up to the crossover, some 30 s before it stops)
    const k = end.kind === 3 || f[0] <= at - 30 ? 0 : f[1] <= at - 30 ? 1 : f[0] <= f[1] ? 0 : 1;
    // taken until its train on its next trip is clear of the platform and throat (a hold there first included)
    const nt = nextOf(t), nx = nt && times(nt.profile);
    f[k] = Math.max(at, nt && nx ? nt.draw + nx.at(Math.max(end.p, end.throat) + CLEAR_OUT_M) : t.end + CLEAR_S);
    endCode.set(t, BAY_OWN + k);
  }
  for (const t of trips) {
    const line = profileLine(t.profile), run = profileRun(t.profile);
    const pair = ends.get(line)!;
    const prevEnd = pair[adjacentRun(run, pair[run]?.loop)];
    if (t.i >= 0 && prevEnd?.runsOn) {
      out[t.i * BAY_STRIDE] = BAY_RUNS_ON;
      out[t.i * BAY_STRIDE + 1] = -prevEnd.p - 1;
    }
    const end = pair[run];
    if (!end) continue;
    const code = endCode.get(t);
    const place: 0 | 1 = code === BAY_OTHER ? 1 : 0;
    const wIn = end.walkIn ? end.walkIn[place] : (end.thru ? end.p : 0);
    const pIn = end.runsOn ? -end.p - 1 : wIn > 0 ? -wIn - 1 : end.p;
    if (t.i >= 0) {
      if (end.runsOn) out[t.i * BAY_STRIDE + 2] = BAY_RUNS_ON;
      else if (code !== undefined) out[t.i * BAY_STRIDE + 2] = code + 4 * (end.group + 1);
      out[t.i * BAY_STRIDE + 3] = pIn;
    }
    // One frame for place codes: arrival and the next trip's departure share `BAY_OWN` / `BAY_OTHER`.
    if (end.runsOn) continue;
    const nt = nextOf(t);
    if (!nt || nt.i < 0) continue;
    const wOut = end.walkOut ? end.walkOut[place] : (end.thru ? end.p : 0);
    out[nt.i * BAY_STRIDE + 1] = wOut > 0 ? -wOut - 1 : end.p;
    if (code === undefined) continue;
    // (the group goes with it: the guard keeps the platform it leaves from taken until it is clear)
    out[nt.i * BAY_STRIDE] = code + 4 * (end.group + 1);
  }
  return out;
}

/** A place code's own part (0-3), -1 for none. */
export const bayCode = (v: number) => (v < 0 ? -1 : v % 4);
/** A place code's group, -1 for none. */
export const bayGroup = (v: number) => (v < 4 ? -1 : Math.floor(v / 4) - 1);

export interface TrainRowPoint {
  pos: [number, number, number];
  row: number;
  d: number;
  way: boolean;
}

/** Runs-on continuation row for a trip on `geo`, or -1 when neither end runs on or the other row has < 2 samples.
 * TS twin of `TRAIN_ROW_GLSL`'s `otherRow`. */
export function otherRow(
  lineTable: ArrayLike<number>,
  backBase: number,
  line: number,
  geo: number,
  gr: number,
  bay: ArrayLike<number> | undefined,
  bayAt: number,
): number {
  if (!bay || gr !== 0) return -1;
  const cs = bay[bayAt] < BAY_RUNS_ON + 0.5;
  const ce = bay[bayAt + 2] < BAY_RUNS_ON + 0.5;
  if (!cs && !ce) return -1;
  const own = geo !== line;
  const rowO = own ? line : backBase > 0 && line < backBase ? backBase + line : -1;
  return rowO >= 0 && lineTable[rowO * 4 + 1] > 1.5 ? rowO : -1;
}

/** Where a point `d` m along a trip's row `rowL` sits: on `other`'s row past a runs-on end, on a partner way slot
 * inside its window when the trip's place at that end is `BAY_OTHER` (side 0, lane/level read from `rowL` at `d`),
 * else on `rowL`. TS twin of `TRAIN_ROW_GLSL`'s `trainRowAt`. */
export function trainRowAt(
  lineTable: ArrayLike<number>,
  lineTail: ArrayLike<number> | undefined,
  line: number,
  run: number,
  rowL: number,
  gr: number,
  runLen: number,
  other: number,
  bay: ArrayLike<number> | undefined,
  bayAt: number,
  d: number,
  evalRow: (row: number, d: number) => [number, number, number],
): TrainRowPoint {
  const rowLen = lineTable[rowL * 4 + 2];
  if (other >= 0 && bay && gr === 0) {
    if (d > rowLen && bay[bayAt + 2] === BAY_RUNS_ON) {
      const rd = d - rowLen;
      return { pos: evalRow(other, rd), row: other, d: rd, way: false };
    }
    if (d < 0 && bay[bayAt] === BAY_RUNS_ON) {
      const rd = lineTable[other * 4 + 2] + d;
      return { pos: evalRow(other, rd), row: other, d: rd, way: false };
    }
  }
  const h = wayHeader(line);
  if (lineTail && (h + WAY_HDR) * 2 <= lineTail.length) {
    const s = gr === 0 ? d : runLen - d;
    const sc = bay ? bayCode(bay[bayAt]) : -1, ec = bay ? bayCode(bay[bayAt + 2]) : -1;
    if (s < 0 || s > runLen) {
      const end = s > runLen ? 1 : 0;
      const kind = (end ? ec : sc) === BAY_OTHER ? 2 : 1;
      const slot = h + 1 + (kind * 4 + run * 2 + end) * 2;
      const s0 = lineTail[slot * 2], s1 = lineTail[slot * 2 + 1];
      const first = Math.round(lineTail[(slot + 1) * 2]), count = Math.round(lineTail[(slot + 1) * 2 + 1]);
      if (count >= 2) {
        const refD = ((end === 1) === (gr === 0)) ? rowLen : 0;
        const [rx, ry] = evalRow(rowL, refD);
        const [ox, oy] = wayAt(lineTail, first, count, s0, s1, s);
        return { pos: [rx + ox, ry + oy, 0], row: rowL, d, way: true };
      }
    }
    if (sc === BAY_OTHER || ec === BAY_OTHER) {
      const wh = h + 1 + run * 4;
      let h0 = false, s0_0 = 0, s1_0 = 0, f0 = 0, n0 = 0;
      if (sc === BAY_OTHER) {
        s0_0 = lineTail[wh * 2]; s1_0 = lineTail[wh * 2 + 1];
        f0 = Math.round(lineTail[(wh + 1) * 2]); n0 = Math.round(lineTail[(wh + 1) * 2 + 1]);
        h0 = n0 >= 2 && s >= s0_0 && s <= s1_0;
      }
      let h1 = false, s0_1 = 0, s1_1 = 0, f1 = 0, n1 = 0;
      if (ec === BAY_OTHER) {
        s0_1 = lineTail[(wh + 2) * 2]; s1_1 = lineTail[(wh + 2) * 2 + 1];
        f1 = Math.round(lineTail[(wh + 3) * 2]); n1 = Math.round(lineTail[(wh + 3) * 2 + 1]);
        h1 = n1 >= 2 && s >= s0_1 && s <= s1_1;
      }
      if (h0 || h1) {
        const pick1 = h1 && (!h0 || s >= runLen - s);
        const first = pick1 ? f1 : f0, count = pick1 ? n1 : n0;
        const s0 = pick1 ? s0_1 : s0_0, s1 = pick1 ? s1_1 : s1_0;
        const refD = (pick1 === (gr === 0)) ? rowLen : 0;
        const [rx, ry] = evalRow(rowL, refD);
        const [ox, oy] = wayAt(lineTail, first, count, s0, s1, s);
        return { pos: [rx + ox, ry + oy, 0], row: rowL, d, way: true };
      }
    }
  }
  return { pos: evalRow(rowL, d), row: rowL, d, way: false };
}

/** GLSL twin of `bayP`, `endClear`, `trainCentre`, `otherRow` and `trainRowAt` (`TRAIN_VS` and `PROBE_VS`). */
export const TRAIN_ROW_GLSL = (texW: number, linesW: number) => `
float bayP(float v) { return v < 0.0 ? -v - 1.0 : v; }
float endClear(float v, float trainM) { return v < 0.0 ? max(0.0, trainM * 0.5 + v + 1.0) : trainM * 0.5; }
float trainCentre(float d, float rowLen, int gr, vec4 bay, float trainM) {
  float cLo = endClear(gr == 0 ? bay.y : bay.w, trainM);
  return clamp(d, cLo, max(cLo, rowLen - endClear(gr == 0 ? bay.w : bay.y, trainM)));
}
void otherRow(int line, int gr, vec4 bay, out vec4 O, out int rowL, out int rowO, out bool cs, out bool ce) {
  cs = gr == 0 && bay.x < ${(BAY_RUNS_ON + 0.5).toFixed(1)};
  ce = gr == 0 && bay.z < ${(BAY_RUNS_ON + 0.5).toFixed(1)};
  O = vec4(0.0);
  rowL = g_own ? u_back_base + line : line;
  rowO = g_own ? line : u_back_base + line;
  if (cs || ce) {
    if (g_own) O = texelFetch(u_lines, tc(line, ${linesW}), 0);
    else if (u_back_base > 0 && line < u_back_base) O = texelFetch(u_lines, tc(u_back_base + line, ${linesW}), 0);
    if (O.y <= 1.5) { cs = false; ce = false; }
  }
}
${waysGlsl(texW)}
vec3 trainRowAt(vec4 L, int rowL, vec4 O, int rowO, bool cs, bool ce, int line, int run, int gr, float runLen, vec4 bay, float d, out vec4 R, out int rr, out float rd) {
  if (d > L.z && ce) { R = O; rr = rowO; rd = d - L.z; return lineAt(R, rd); }
  if (d < 0.0 && cs) { R = O; rr = rowO; rd = O.z + d; return lineAt(R, rd); }
  R = L; rr = rowL; rd = d;
  if (line < u_tail_rows) {
    float s = gr == 0 ? d : runLen - d;
    float sc = bay.x < 0.0 ? -1.0 : mod(bay.x, 4.0);
    float ec = bay.z < 0.0 ? -1.0 : mod(bay.z, 4.0);
    int h = line * ${WAY_HDR};
    if (s < 0.0 || s > runLen) {
      int end = s > runLen ? 1 : 0;
      float code = end == 1 ? ec : sc;
      int kind = (code > 0.5 && code < 1.5) ? 2 : 1;
      int slot = h + 1 + (kind * 4 + run * 2 + end) * 2;
      vec2 win = texelFetch(u_tail, tc(slot, ${texW}), 0).xy;
      vec2 cnt = texelFetch(u_tail, tc(slot + 1, ${texW}), 0).xy;
      if (cnt.y >= 1.5) {
        float refD = ((end == 1) == (gr == 0)) ? L.z : 0.0;
        vec2 off = wayAt(int(cnt.x + 0.5), int(cnt.y + 0.5), win.x, win.y, s);
        return vec3(lineAt(L, refD).xy + off, 0.0);
      }
    }
    if ((sc > 0.5 && sc < 1.5) || (ec > 0.5 && ec < 1.5)) {
      int wh = h + 1 + run * 4;
      vec2 w0 = vec2(0.0), c0 = vec2(0.0), w1 = vec2(0.0), c1 = vec2(0.0);
      bool h0 = false, h1 = false;
      if (sc > 0.5 && sc < 1.5) {
        w0 = texelFetch(u_tail, tc(wh, ${texW}), 0).xy;
        c0 = texelFetch(u_tail, tc(wh + 1, ${texW}), 0).xy;
        h0 = c0.y >= 1.5 && s >= w0.x && s <= w0.y;
      }
      if (ec > 0.5 && ec < 1.5) {
        w1 = texelFetch(u_tail, tc(wh + 2, ${texW}), 0).xy;
        c1 = texelFetch(u_tail, tc(wh + 3, ${texW}), 0).xy;
        h1 = c1.y >= 1.5 && s >= w1.x && s <= w1.y;
      }
      if (h0 || h1) {
        bool pick1 = h1 && (!h0 || s >= runLen - s);
        vec2 win = pick1 ? w1 : w0;
        vec2 cnt = pick1 ? c1 : c0;
        float refD = (pick1 == (gr == 0)) ? L.z : 0.0;
        vec2 off = wayAt(int(cnt.x + 0.5), int(cnt.y + 0.5), win.x, win.y, s);
        return vec3(lineAt(L, refD).xy + off, 0.0);
      }
    }
  }
  return lineAt(R, rd);
}`;
