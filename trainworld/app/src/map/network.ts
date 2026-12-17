// Worker-only orchestrator building `NetworkBuffers` from `ClockState` (T-025).
// Split from the monolithic 4.6kL `network.ts` so main-thread code imports only `networkTypes.ts`,
// `trackStrokes.ts`, and `networkEval.ts`, never pulling worker-only modules (`lineBands`,
// `corridors`, `facilityPlace`, `buildingNet`, `terminalBays`) into the UI bundle.

import type { ClockState, EdgeRails, LineRails } from "../workers/protocol";
import { newEdgeBoxes, type EdgeBoxes } from "./buildingNet";
import { newFacilityCache, type FacilityCache } from "./facilityPlace";
import { anchor } from "./geo";
import { bandWork, newBandState, shiftKept, type BandLine, type BandState } from "./lineBands";
import { newSlotState, type SlotState, type SlotStroke } from "./ribbonSlots";
import { MARK_STRIDE } from "./markData";
import {
  NO_RAMPS,
  buildEdges,
  drawFrom,
  drawSetSince,
  edgeDiff,
  edgeIndex,
  edgeSide,
  netLaps,
  netSelfTest,
  netWork,
  patchSide,
  pointsSetSince,
  ptsFrom,
  stationSelfTest,
  type EdgesBuildResult,
  type EdgeEntry,
  type EdgeSide,
  type LoopKept,
  type StrokeAdd,
} from "./networkEdges";
import { strokeRuns } from "./networkEval";
import {
  buildLines,
  buildSpeeds,
  countsOf,
  drawnRailsOf,
  writesOf,
  type LineCounts,
  type LineEntry,
  type LineSamples,
  type LineSpeeds,
  type SampleTables,
} from "./networkLines";
import { buildMarks, type OneWayCache, type RepeatCacheEntry } from "./networkMarks";
import {
  buildStations,
  buildStationsRest,
  nodeChanges,
  type PassageEntry,
  type StationsBuildResult,
  type StationArrCache,
  type StationCacheEntry,
  type StationOutsideCache,
} from "./networkStations";
import type { LineStrokes, NetPatch, NetworkBuffers, Strokes, TrackStrokes } from "./networkTypes";
import { backPathOf } from "./runRows";
import { fault } from "./selfTest";
import { strokesOfPieces } from "./strokePost";
import { patchSplits, splitsWhole, type SplitState } from "./terminalBays";
import { repacked } from "./trackStrokes";

export {
  bandWork,
  drawFrom,
  drawSetSince,
  netLaps,
  netSelfTest,
  netWork,
  pointsSetSince,
  ptsFrom,
  stationSelfTest,
  writesOf,
};

/**
 * What the last build made, per edge, line and station, so an edit rebuilds only the pieces whose
 * inputs changed (T-496), and the per-line work on them (T-1029). Every entry is checked against its
 * inputs, never trusted, so a reused piece is exactly what a full build would make; entries not seen
 * in a build are dropped. `last`: the build before, its pieces in stroke order, for `NetPatch`.
 */
export interface NetCache {
  edges: Map<number, EdgeEntry>;
  lines: Map<number, LineEntry>;
  stations: Map<number, StationCacheEntry>;
  speeds: Map<number, LineSpeeds>;
  /** T-4153: per piece of track, the fastest train over each of its segments (`EdgeEntry.train`) where any runs */
  trains: Map<number, Float32Array>;
  /** per sampled run by its row key (line id times 2, plus 1 for a return run's own way back, trainSlots.ts `rowKey`) */
  samples: Map<number, LineSamples>;
  /** each complex's drawn passages, by its first member's id (`complexPassages`) */
  passages: Map<number, PassageEntry>;
  /** T-3803: the waiting rooms' and car parks' placement, per complex */
  facilities: FacilityCache;
  /** T-4153: the bands' own kept work (map/lineBands.ts), this cache's alone */
  bands: BandState;
  /** T-6077: the lines' slots' own kept work (map/ribbonSlots.ts), this cache's alone */
  slots: SlotState;
  /** T-4153: what the last build read of the edges alone, and of its nodes (`EdgeSide`) */
  side: EdgeSide | null;
  /** the line rows the pieces in `lines` stand for */
  lineRows: Map<number, ClockState["lines"][number]>;
  bandIn: Map<number, BandLine>;
  plans: Map<number, SlotStroke[]>;
  counts: LineCounts | null;
  /** each node's edges in the order stations take them (`waysAt`), and the edges and counts of lines that order is from */
  ways: { side: EdgeSide; counts: Map<number, number>; ways: Map<number, number[]> } | null;
  /** T-4153: each node id's slot in `nodes.idx` (node ids can be far apart) */
  nodeSlots: Map<number, number>;
  /** T-4153: the station buildings' index of the edges' boxes (map/buildingNet.ts) */
  bldBoxes: EdgeBoxes;
  /** T-4153: the last build's single-lead crossovers' strokes and the calls they were made from */
  turnStrokes: { calls: StrokeAdd[]; strokes: Strokes } | null;
  /** per single-track station, the side its one platform is on (`stationOutside`) and what it was worked out from */
  outside: Map<number, StationOutsideCache>;
  /** T-4153: the stations' arrays as the last finished build's loop left them (before the buildings and facilities mark
   * them), its stations, each id's index in them, and the running side they are of */
  stArr: StationArrCache | null;
  /** T-4153 stage 10: the train samples' tables as the last finished build left them */
  tables: SampleTables | null;
  /** T-4153: per edge the lines whose rows (`edgeRows`, those of the last build, and T-5854 the drawn rows they were
   * indexed with) use it, plan, run, way back or a drawn row's piece */
  edgeLines: Map<number, Set<number>>;
  edgeRows: Map<number, { row: ClockState["lines"][number]; rails: LineRails | undefined }>;
  /** the nodes a line's edge ends at, and the edges and counts they are from */
  lined: { side: EdgeSide; counts: Map<number, number>; lined: Set<number> } | null;
  nodes: { rows: readonly ClockState["nodes"][number][]; idx?: Int32Array; st?: ClockState["nodes"][number][]; jn?: ClockState["nodes"][number][]; stationIds?: string[] } | null;
  /** T-4153: the last build's pieces of track as a whole, and what they were made from */
  loop: LoopKept | null;
  /** T-3966: the one-way track's chevrons (`OneWayCache`) and the edges and clear points they were made from */
  oneWay: OneWayCache | null;
  /** T-3966: per line, the piece its run goes over twice (`repeatedEdge`) and the row it is of */
  repeats: Map<number, RepeatCacheEntry>;
  serial: number;
  last: { serial: number; track: EdgeEntry[]; lines: { strokes: Strokes | LineStrokes }[]; trackCount: number; lineCount: number; pts: Map<number, Float32Array> } | null;
}

export const newNetCache = (): NetCache => ({ edges: new Map(), lines: new Map(), stations: new Map(), speeds: new Map(), trains: new Map(), samples: new Map(), passages: new Map(), facilities: newFacilityCache(), bands: newBandState(), slots: newSlotState(), side: null, lineRows: new Map(), bandIn: new Map(), plans: new Map(), counts: null, ways: null, lined: null, nodeSlots: new Map(), bldBoxes: newEdgeBoxes(), turnStrokes: null, outside: new Map(), stArr: null, tables: null, edgeLines: new Map(), edgeRows: new Map(), nodes: null, loop: null, oneWay: null, repeats: new Map(), serial: 0, last: null });

/** Below this distance in local units on each axis, Float32 steps are at most 0.25.
 * Farther anchor moves need an exact rebuild and distant stroke ends lose sub-metre precision. */
export const SHIFT_REACH = 2 ** 22;

/**
 * T-1170: the cache's pieces moved to a new draw anchor, so the next build reuses them rather than
 * laying every stroke again. `given` is each edge's points at the new anchor (the clock worker's,
 * exact); the strokes' and ramps' positions are the old ones plus (dx, dy) local units, rounded to
 * float32 again, which can put a point off its exact place by half a float32 step at its distance
 * from the old anchor (about 3 cm at 1,000 km, 15 cm at 4,000 km). Stations keep their pieces: their
 * shapes are measured from their node. An edge whose piece was not made from `was`'s points (the
 * clock worker's at the old anchor) is left out and built anew.
 */
export function shiftNetCache(cache: NetCache, was: ReadonlyMap<number, Float32Array>, given: ReadonlyMap<number, Float32Array>, rails: ReadonlyMap<number, EdgeRails>, dx: number, dy: number) {
  cache.oneWay = null;
  cache.bandIn.clear();
  cache.plans.clear();
  const moved = new Map<TrackStrokes, TrackStrokes>();
  // (T-4187: packed again, so the moved segments do not leave the old ones held in the piece's buffer)
  const strokes = <S extends TrackStrokes>(s: S): S => {
    let t = moved.get(s) as S | undefined;
    if (!t) {
      moved.set(s, (t = repacked(s)));
      const seg = t.seg;
      for (let k = 0; k + 1 < seg.length; k += 2) { seg[k] = s.seg[k] + dx; seg[k + 1] = s.seg[k + 1] + dy; }
    }
    return t;
  };
  const movedPts = new Map<Float32Array, Float32Array>();
  const shift = (p: Float32Array) => {
    const q = new Float32Array(p.length);
    for (let k = 0; k + 2 < q.length; k += 3) { q[k] = p[k] + dx; q[k + 1] = p[k + 1] + dy; q[k + 2] = p[k + 2]; }
    return q;
  };
  for (const [id, c] of cache.edges) {
    const g = given.get(id), rg = rails.get(id);
    if (!g || g.length !== c.pts.length || c.given !== was.get(id) || !c.railsGiven !== !rg) { cache.edges.delete(id); continue; }
    const pts = g;
    movedPts.set(c.pts, pts);
    const lpts = c.lpts !== c.pts ? shift(c.lpts) : pts;
    // T-5473: the sim's rails as read at the new anchor where they are the ones the piece was made from
    const railsNow = rg && rg.tracks.length === c.rails.length ? rg.tracks : c.rails.map((p) => (p === c.pts ? pts : shift(p)));
    const order = rg && rg.order.length === c.order.length ? rg.order : c.order;
    const ramps = c.ramps.length ? c.ramps.slice() : NO_RAMPS;
    for (let k = 0; k + 1 < ramps.length; k += MARK_STRIDE) { ramps[k] = Math.fround(ramps[k] + dx); ramps[k + 1] = Math.fround(ramps[k + 1] + dy); }
    // (its speeds out of the old strokes' buffer, `keepTrack`, so that is let go)
    const speed = c.speed.buffer === c.strokes.seg.buffer ? c.speed.slice() : c.speed;
    // T-4034: a piece drawn track by track has its other tracks' points moved too (a line's ribbon is laid along them)
    const more = c.more?.map((m) => ({ ...m, pts: shift(m.pts) }));
    cache.edges.set(id, { ...c, given: g, pts, lpts, ...(more ? { more } : {}), railsGiven: rg, rails: railsNow, order, sides: undefined, strokes: strokes(c.strokes), ramps, speed });
  }
  const lines = new Map<LineEntry, LineEntry>();
  for (const [id, c] of cache.lines) {
    const n = { ...c, strokes: strokes(c.strokes) };
    lines.set(c, n);
    cache.lines.set(id, n);
  }
  for (const [id, sm] of cache.samples) {
    const c = lines.get(sm.c);
    if (c) cache.samples.set(id, { ...sm, c });
    else cache.samples.delete(id);
  }
  for (const [id, sp] of cache.speeds) cache.speeds.set(id, { ...sp, strokes: sp.strokes.map((s) => (s ? moved.get(s) ?? s : s)) });
  cache.last = null;
  cache.side = null;
  cache.loop = null;
  cache.stArr = null;
  cache.turnStrokes = null;
  cache.bldBoxes = newEdgeBoxes();
  shiftKept(movedPts, cache.bands);
}

/** The renderer's buffers from a state. With `cache` (the clock worker's), pieces whose inputs are
 * as in the last build are reused, and `patch` says how the strokes differ from it; the buffers are
 * the same either way. `deferStrokes` (the clock worker's): `track` and `lines` hold only their
 * counts, and `strokePieces` the pieces to make them from (map/strokePost.ts). */
export function networkFromState(s: ClockState, cache: NetCache = newNetCache(), deferStrokes = false): NetworkBuffers {
  const g = networkSteps(s, cache, deferStrokes);
  for (;;) {
    const r = g.next();
    if (r.done) return r.value;
  }
}

let lapT = 0;
const lap = (k: string) => { const t = performance.now(); netLaps[k] = (netLaps[k] ?? 0) + t - lapT; lapT = t; };

/** `networkFromState` in pieces (T-3803): the clock worker runs one a task, so an edit can come between them. The
 * cache is written only in the last piece, so one dropped at a yield leaves it as the last finished build left it
 * (the waiting rooms' placement and the passages, kept against their own last inputs, are in the last piece too). */
export function* networkSteps(s: ClockState, cache: NetCache = newNetCache(), deferStrokes = false, ahead?: TrackAhead): Generator<void, NetworkBuffers, void> {
  try {
    return yield* networkStepsFrom(s, cache, deferStrokes, ahead);
  } catch (e) {
    // (T-4153: a kept structure a patch left half made, as a broken invariant does, would throw again at every build)
    console.warn("network build threw; the kept state is dropped and the next build is whole", e);
    Object.assign(cache, newNetCache());
    throw e;
  }
}

function* networkStepsFrom(s: ClockState, cache: NetCache, deferStrokes: boolean, ahead?: TrackAhead): Generator<void, NetworkBuffers, void> {
  for (const k in netLaps) delete netLaps[k];
  netWork.edges = netWork.lines = netWork.entries = netWork.samples = netWork.kept = netWork.stations = netWork.speeds = netWork.passMade = netWork.passKept = netWork.tables = 0;
  lapT = performance.now();
  const r = s.render;
  const parts = r.edgeParts!, speedParts = r.edgeSpeedParts;
  // T-4153: the edges compared with the last build's by identity (rows are kept while unchanged, workers/stateRows.ts;
  // an edit's own edges' points are read again, into new arrays), and what they alone give patched where they changed
  const prevSide = cache.side, kept0 = cache.loop;
  const diff = prevSide && kept0?.side === prevSide ? edgeDiff(prevSide, s.edges, parts, speedParts, r.edgeRails) : null;
  const side = !diff ? edgeSide(s.edges) : diff.rows.length || diff.removed.length ? patchSide(prevSide!, s.edges, diff) : prevSide!;
  /** no edge's row or points changed */
  const edgesSame = side === prevSide;
  netWork.side = !diff ? "whole" : edgesSame ? "kept" : "patched";
  const { at: nodeEnds, edgeEnds } = side;
  // (T-4153: the nodes whose rows changed, came or went since the last finished build; null with none)
  const nodesNow = nodeChanges(cache.nodes?.rows, cache.nodes?.idx, s.nodes, cache.nodeSlots), nodeDiff = nodesNow.changed;
  const nodesSame = !!nodeDiff && !nodeDiff.size;
  // T-3212: single track splits into two through a station; where it does, double track meets two
  // (T-4153: worked out again only for the stations whose walks read a node or edge that changed)
  const endsAtRows = (node: number) => nodeEnds.get(node)?.ids.map((id) => edgeEnds.get(id)!) ?? [];
  const nodeAt = (id: number) => { const k = nodesNow.slots.get(id); return k === undefined || k >= nodesNow.idx.length ? -1 : nodesNow.idx[k]; };
  let splitState: SplitState;
  if (edgesSame && nodesSame && kept0?.split) splitState = kept0.split;
  else if (kept0?.split && diff && nodeDiff) {
    const redo = new Set<number>(nodeDiff), tch = side !== prevSide ? side.touched : undefined;
    const rowMoved = new Set<number>(diff.rows);
    for (const e of diff.removed) rowMoved.add(e.id);
    const nodeMoved = (n: number) => nodeDiff.has(n) || !!tch?.has(n), edgeMoved = (e: number) => rowMoved.has(e);
    if (fault !== "splits") for (const [id, sp] of kept0.split.by) if (!redo.has(id) && (sp.nodes.some(nodeMoved) || sp.edges.some(edgeMoved))) redo.add(id);
    splitState = patchSplits(kept0.split, redo, (id) => { const i = nodeAt(id); return i >= 0 ? s.nodes[i] : undefined; }, endsAtRows, nodeAt);
  } else splitState = splitsWhole(s.edges, s.nodes, { get: endsAtRows });
  const splits = splitState.res;
  lap("pre.counts+splits"); // i18n-ignore: diagnostics, not shown to players
  yield;
  lapT = performance.now();

  const eb = buildEdges(s, parts, speedParts, cache.edges, kept0, diff, side, splits);
  lap("edges.loop");
  yield;
  lapT = performance.now();

  const counts = { countsWas: cache.counts?.counts, counted: countsOf(cache.counts, s.lines) };
  const sb = buildStations(s, cache, side, prevSide, kept0, diff, nodeDiff, nodesSame, splits, eb, counts, lap);
  lap("stations.loop");
  if (ahead?.wants()) ahead.post(trackAheadOf(s, cache, eb, sb));
  yield;
  lapT = performance.now();

  const lb = buildLines(s, cache, side, prevSide, kept0, diff, edgesSame, eb, counts, lap);
  lap("lines.loop");
  yield;
  lapT = performance.now();

  const spb = buildSpeeds(s, cache, side, diff, eb, lb);
  lap("speeds");
  yield;
  lapT = performance.now();

  const srb = buildStationsRest(s, cache, side, eb, lb, sb, lap);
  const mb = buildMarks(s, cache, side, nodesSame, eb, lb, sb, lap);

  // (the cache's own map changed in place when no piece but a fastest train did: the build is finished)
  for (const [id, c] of spb.trainPut) eb.edgesSeen.set(id, c);
  cache.edges = eb.edgesSeen;
  cache.lines = lb.linesSeen;
  cache.samples = lb.samplesSeen;
  cache.speeds = spb.speedsSeen;
  for (const [e, t] of spb.trainNew) if (t) cache.trains.set(e, t); else cache.trains.delete(e);
  cache.stations = sb.stationsSeen;
  cache.lineRows = lb.lineRows;
  cache.bandIn = lb.bandInSeen;
  cache.plans = lb.plansSeen;
  cache.side = side;
  side.input = { rows: s.edges, parts, speedParts, rails: r.edgeRails, idx: diff?.idx ?? edgeIndex(s.edges) };
  cache.nodes = { rows: s.nodes, idx: nodesNow.idx, st: sb.st, jn: mb.jn, stationIds: sb.stationIds };
  cache.nodeSlots = nodesNow.slots;
  // (a patched split state is kept even when no piece changed: its read lists are of the walks as just made)
  cache.loop = eb.loopSame
    ? (splitState === kept0!.split ? kept0 : { ...kept0!, splits, split: splitState })
    : { side, splits, split: splitState, rightHand: s.rightHand !== false, edgePts: eb.edgePts, edgeDraw: eb.edgeDraw, splitEdge: eb.splitEdge, trackOrder: eb.trackOrder, ramps: eb.ramps };
  cache.counts = { rows: lb.allLines, counts: lb.counted.counts, served: lb.counted.served };
  cache.stArr = sb.stArr;
  cache.ways = { side, counts: lb.counted.counts, ways: sb.waysAt };
  cache.lined = { side, counts: lb.counted.counts, lined: sb.lined };
  cache.turnStrokes = sb.turnStrokes;
  cache.oneWay = mb.oneWaySeen;
  cache.repeats = mb.repeatsSeen;
  cache.outside = sb.outsideSeen;
  cache.tables = { table: r.lineTable, stroke: lb.sampleStroke.t, lane: lb.sampleLane.t, band: lb.sampleBand.t, curve: lb.sampleCurve.t, stretch: lb.sampleStretch.t, base: lb.sampleStrokeBase, slots: lb.slotsSeen };
  // (over the builds from a kept cache alone, not `?patch=check`'s from scratch)
  if (diff) {
    netWork.passMadeAll += netWork.passMade;
    netWork.passKeptAll += netWork.passKept;
    netWork.tablesAll += netWork.tables;
    if (lb.laid) netWork.laidAll++;
  }
  // T-4153: each edge's lines, patched where a line's row changed
  const el = diff ? cache.edgeLines : new Map<number, Set<number>>(), er = diff ? cache.edgeRows : new Map<number, { row: ClockState["lines"][number]; rails: LineRails | undefined }>();
  const rowEdges = ({ row: l, rails }: { row: ClockState["lines"][number]; rails: LineRails | undefined }) => {
    const out = new Set<number>();
    for (const p of l.path) out.add(p >> 1);
    for (const p of backPathOf(l.runRows)) out.add(p >> 1);
    // (T-5854: branch rows, turn legs and terminal platforms, lie on pieces off the paths)
    if (rails) for (const q of rails.rows) out.add(q.piece);
    return out;
  };
  type Indexed = { row: ClockState["lines"][number]; rails: LineRails | undefined };
  const unput = (id: number, was: Indexed) => { for (const e of rowEdges(was)) { const v = el.get(e); if (v) { v.delete(id); if (!v.size) el.delete(e); } } };
  const put = (id: number, now: Indexed) => { for (const e of rowEdges(now)) { let v = el.get(e); if (!v) el.set(e, (v = new Set())); v.add(id); } };
  for (const l of lb.allLines) {
    const was = er.get(l.id), rails = drawnRailsOf(s.render, l);
    if (was && was.row === l && was.rails === rails) continue;
    if (was) unput(l.id, was);
    const now = { row: l, rails };
    put(l.id, now);
    er.set(l.id, now);
  }
  if (er.size > lb.allLines.length) {
    const now = new Set(lb.allLines.map((l) => l.id));
    for (const [id, was] of [...er]) if (!now.has(id)) { unput(id, was); er.delete(id); }
  }
  cache.edgeLines = el;
  cache.edgeRows = er;
  const lineParts = lb.lineParts, lineCount = lb.lineCount;
  const serial = ++cache.serial, last = cache.last;
  const patch: NetPatch | undefined = last ? {
    base: last.serial,
    track: strokeRuns(spb.trackParts, (p) => p.strokes.count, last.track),
    lines: strokeRuns(lineParts, (p) => p.strokes.count, last.lines),
    oldTrack: last.trackCount, oldLines: last.lineCount, same: [], edgeIds: Uint32Array.from(eb.trackOrder), modes: { track: "whole", lines: "whole" }, ranges: { track: new Int32Array(0), lines: new Int32Array(0) },
    stretches: [...lb.stretchesNew],
    lanes: [...lb.lanesNew],
    ...(sb.stPatch ? { stations: sb.stPatch } : {}),
  } : undefined;
  cache.last = { serial, track: spb.trackParts, lines: lineParts, trackCount: spb.trackCount, lineCount, pts: eb.edgePts };
  return {
    track: deferStrokes ? { count: spb.trackCount } as Strokes : strokesOfPieces("track", spb.trackParts),
    lines: deferStrokes ? { count: lineCount } as Strokes : strokesOfPieces("lines", lineParts),
    ...(deferStrokes ? { strokePieces: { track: spb.trackParts, lines: lineParts } } : {}),
    lineIds: lb.lineIds,
    lineColours: lb.lineColours,
    ...stationBoxes(sb),
    stationLinkIdx: new Int32Array(srb.linkIdx),
    stationLinks: new Float32Array(srb.linkEnds),
    lots: srb.lots,
    ...(srb.buildings.length ? { buildings: srb.buildings } : {}),
    junctions: mb.junctions,
    junctionIds: mb.jn.map((n) => n.id),
    marks: new Float32Array(mb.marks),
    phases: r.phases,
    meta: r.meta,
    samples: r.samples,
    lineTable: r.lineTable,
    ...(r.sampleBend ? { sampleBend: r.sampleBend, bends: r.bends } : {}),
    lineCars: lb.lineCars,
    lineTail: lb.lineTail,
    ...stationShapes(sb),
    sampleStroke: lb.sampleStroke.t,
    sampleStrokeBase: lb.sampleStrokeBase,
    sampleLane: lb.sampleLane.t,
    sampleBand: lb.sampleBand.t,
    sampleCurve: lb.sampleCurve.t,
    sampleSide: lb.sampleSide,
    corridor: lb.corridor,
    sampleStretch: lb.sampleStretch.t,
    pathTable: mb.pathTable,
    pathEntry: mb.pathEntry,
    pathTrack: mb.pathTrack,
    pathFrom: mb.pathFrom,
    pathLen: mb.pathLen,
    ...trackDetails(s, sb),
    ...(mb.oneWay.length ? { oneWay: new Float32Array(mb.oneWay) } : {}),
    ...(mb.oneWayTrack?.length ? { oneWayTrack: mb.oneWayTrack } : {}),
    edgePts: eb.edgePts,
    ...(eb.edgeDraw.size ? { edgeDraw: eb.edgeDraw } : {}),
    anchor: anchor(),
    serial,
    ...(patch ? { patch } : {}),
  };
}

interface TrackAhead {
  wants(): boolean;
  post(net: NetworkBuffers): void;
}

function stationBoxes(sb: StationsBuildResult) {
  return {
    stations: sb.stations,
    stationAxis: sb.stationAxis,
    stationIds: sb.stationIds,
    stationCount: sb.st.length,
    ...(sb.plannedStations ? { plannedStations: sb.plannedStations } : {}),
    ...(sb.extraBoxes ? { extraBoxes: sb.extraBoxes } : {}),
    stationLength: new Float32Array(sb.st.map((n) => n.platform)),
  };
}

function stationShapes(sb: StationsBuildResult) {
  return {
    stationShape: sb.stationShape,
    stationLine: sb.stationLine,
    stationPlatforms: sb.stationPlatforms,
    platformOffsets: sb.platformOffsets,
    ...(sb.stationWedges.length ? { stationWedges: sb.stationWedges } : {}),
  };
}

function trackDetails(s: ClockState, sb: StationsBuildResult) {
  return {
    conflicts: s.conflicts,
    singles: s.singles,
    platforms: s.platforms,
    keep: s.rightHand === false ? -1 : 1,
    turnbacks: sb.turnbacks,
  };
}

function trackAheadOf(s: ClockState, cache: NetCache, eb: EdgesBuildResult, sb: StationsBuildResult): NetworkBuffers {
  return {
    track: strokesOfPieces("track", eb.trackOrder.map(id => eb.edgesSeen.get(id)!)),
    lines: strokesOfPieces("lines", []),
    lineIds: [],
    lineColours: new Uint8Array(4),
    ...stationBoxes(sb),
    ...stationShapes(sb),
    ...trackDetails(s, sb),
    junctions: new Float32Array(0),
    junctionIds: [],
    phases: new Float32Array(0),
    meta: new Float32Array(0),
    samples: new Float32Array(0),
    lineTable: new Float32Array(0),
    edgePts: new Map(),
    anchor: anchor(),
    serial: ++cache.serial,
  };
}
