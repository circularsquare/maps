// Worker-only orchestrator building `NetworkBuffers` from `ClockState` (T-025).
// Split from the monolithic 4.6kL `network.ts` so main-thread code imports only `networkTypes.ts`,
// `trackStrokes.ts`, and `networkEval.ts`, never pulling worker-only modules (`lineBands`,
// `corridors`, `facilityPlace`, `buildingNet`, `terminalBays`) into the UI bundle.

import type { ClockState, LineRails } from "../workers/protocol";
import { MARK_STRIDE } from "./markData";
import { CHEVRON_STRIDE } from "./oneWayMarks";
import { CELL_STRIDE, SHOP_STRIDE, newEdgeBoxes, type EdgeBoxes } from "./buildingNet";
import { LOT_STRIDE, newFacilityCache, type FacilityCache } from "./facilityPlace";
import { anchor, anchorShift, WORLD_ANCHOR, writeLocal, worldToLocal } from "./geo";
import { bandWork, newBandState, type BandLine, type BandState } from "./lineBands";
import { newSlotState, type SlotState, type SlotStroke } from "./ribbonSlots";
import {
  buildEdges,
  cutEdgeLinks,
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
import { packMeta } from "./profiles";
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
import type { DrawnEdge, LineStrokes, NetPatch, NetworkBuffers, Strokes } from "./networkTypes";
import { backPathOf } from "./runRows";
import { fault } from "./selfTest";
import { strokesOfPieces } from "./strokePost";
import { patchSplits, splitsWhole, type SplitState } from "./terminalBays";

export {
  bandWork,
  cutEdgeLinks,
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

interface IndexedLine {
  row: ClockState["lines"][number];
  rails: LineRails | undefined;
  pieces: Set<number>;
}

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
  turnStrokes: { calls: StrokeAdd[]; strokes: Strokes<Float64Array> } | null;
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
  edgeRows: Map<number, IndexedLine>;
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
  last: { serial: number; track: EdgeEntry[]; lines: { strokes: Strokes | LineStrokes }[]; trackCount: number; lineCount: number } | null;
}

export const newNetCache = (): NetCache => ({
  lines: new Map(), samples: new Map(), tables: null,
  edges: new Map(), speeds: new Map(), trains: new Map(),
  stations: new Map(), passages: new Map(), facilities: newFacilityCache(), bldBoxes: newEdgeBoxes(),
  turnStrokes: null, outside: new Map(), stArr: null, oneWay: null, last: null,
  bands: newBandState(), slots: newSlotState(), side: null, bandIn: new Map(), plans: new Map(),
  counts: null, ways: null, lined: null, nodeSlots: new Map(), edgeLines: new Map(), edgeRows: new Map(),
  nodes: null, loop: null, repeats: new Map(), serial: 0,
});

export function localEdges(n: NetworkBuffers<Float64Array>): Pick<NetworkBuffers, "edgePts" | "edgeDraw"> {
  const pts = n.edgePts;
  let total = 0;
  for (const p of pts.values()) total += p.length;
  const all = new Float32Array(total), mine = new Map<number, Float32Array>();
  let at = 0;
  for (const [id, p] of pts) {
    writeLocal(all, at, p, 3);
    mine.set(id, all.subarray(at, at + p.length));
    at += p.length;
  }
  if (n.edgeDraw?.size) {
    let ptsLen = 0, laneLen = 0;
    for (const d of n.edgeDraw.values()) {
      for (const p of d.rails) ptsLen += p.length;
      if (typeof d.lane !== "number") laneLen += d.lane.length;
    }
    const allPts = new Float32Array(ptsLen), allLane = laneLen ? new Uint8Array(laneLen) : null;
    const mineDraw = new Map<number, DrawnEdge>();
    let pa = 0, la = 0;
    for (const [id, d] of n.edgeDraw) {
      const dp = d.rails.map((p) => { writeLocal(allPts, pa, p, 3); const s = allPts.subarray(pa, pa + p.length); pa += p.length; return s; });
      let dl: number | Uint8Array = d.lane;
      if (typeof d.lane !== "number") { allLane!.set(d.lane, la); dl = allLane!.subarray(la, la + d.lane.length); la += d.lane.length; }
      mineDraw.set(id, { rails: dp, order: d.order.slice(), lane: dl });
    }
    return { edgePts: mine, edgeDraw: mineDraw };
  }
  return { edgePts: mine };
}

/** The renderer's buffers from a state. With `cache` (the clock worker's), pieces whose inputs are
 * as in the last build are reused, and `patch` says how the strokes differ from it; the buffers are
 * the same either way. `deferStrokes` (the clock worker's): `track` and `lines` hold only their
 * counts, and `strokePieces` the pieces to make them from (map/strokePost.ts). */
export function networkFromState(s: ClockState, cache: NetCache = newNetCache(), deferStrokes = false): NetworkBuffers {
  const g = networkSteps(s, cache, deferStrokes);
  for (;;) {
    const r = g.next();
    if (r.done) {
      return localNetwork(r.value, localEdges(r.value));
    }
  }
}

let lapT = 0;
const lap = (k: string) => { const t = performance.now(); netLaps[k] = (netLaps[k] ?? 0) + t - lapT; lapT = t; };

/** `networkFromState` in pieces (T-3803): the clock worker runs one a task, so an edit can come between them. The
 * cache is written only in the last piece, so one dropped at a yield leaves it as the last finished build left it
 * (the waiting rooms' placement and the passages, kept against their own last inputs, are in the last piece too). */
export function* networkSteps(s: ClockState, cache: NetCache = newNetCache(), deferStrokes = false, ahead?: TrackAhead): Generator<void, NetworkBuffers<Float64Array>, void> {
  try {
    return yield* networkStepsFrom(s, cache, deferStrokes, ahead);
  } catch (e) {
    // (T-4153: a kept structure a patch left half made, as a broken invariant does, would throw again at every build)
    console.warn("network build threw; the kept state is dropped and the next build is whole", e);
    Object.assign(cache, newNetCache());
    throw e;
  }
}

function* networkStepsFrom(s: ClockState, cache: NetCache, deferStrokes: boolean, ahead?: TrackAhead): Generator<void, NetworkBuffers<Float64Array>, void> {
  for (const k in netLaps) delete netLaps[k];
  netWork.edges = netWork.lines = netWork.entries = netWork.samples = netWork.stations = netWork.speeds = netWork.passMade = netWork.passKept = netWork.tables = 0;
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
  ahead?.late();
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
  cache.bandIn = lb.bandInSeen;
  cache.plans = lb.plansSeen;
  cache.side = side;
  side.input = { rows: s.edges, parts, speedParts, rails: r.edgeRails, idx: diff?.idx ?? edgeIndex(s.edges) };
  cache.nodes = { rows: s.nodes, idx: nodesNow.idx, st: sb.st, jn: mb.jn, stationIds: sb.stationIds };
  cache.nodeSlots = nodesNow.slots;
  // (a patched split state is kept even when no piece changed: its read lists are of the walks as just made)
  cache.loop = {
    side, splits, split: splitState, rightHand: s.rightHand !== false,
    splitEdge: eb.splitEdge, trackOrder: eb.trackOrder,
    edgePts: eb.edgePts, edgeDraw: eb.edgeDraw, ramps: eb.ramps,
  };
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
  const el = diff ? cache.edgeLines : new Map<number, Set<number>>(), er: NetCache["edgeRows"] = diff ? cache.edgeRows : new Map();
  const rowEdges = ({ row: l, rails }: { row: ClockState["lines"][number]; rails: LineRails | undefined }) => {
    const out = new Set<number>();
    for (const p of l.path) out.add(p >> 1);
    for (const p of backPathOf(l.runRows)) out.add(p >> 1);
    // (T-5854: branch rows, turn legs and terminal platforms, lie on pieces off the paths)
    if (rails) for (const q of rails.rows) out.add(q.piece);
    return out;
  };
  const unput = (id: number, was: IndexedLine) => { for (const e of was.pieces) { const v = el.get(e); if (v) { v.delete(id); if (!v.size) el.delete(e); } } };
  const put = (id: number, now: IndexedLine) => { for (const e of now.pieces) { let v = el.get(e); if (!v) el.set(e, (v = new Set())); v.add(id); } };
  for (const l of lb.allLines) {
    const was = er.get(l.id), rails = drawnRailsOf(s.render, l);
    if (was && was.row === l && was.rails === rails) continue;
    if (was) unput(l.id, was);
    const now = { row: l, rails, pieces: rowEdges({ row: l, rails }) };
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
    oldTrack: last.trackCount, oldLines: last.lineCount, same: [], edgeIds: Uint32Array.from(eb.edgePts.keys()), modes: { track: "whole", lines: "whole" }, ranges: { track: new Int32Array(0), lines: new Int32Array(0) },
    stretches: [...lb.stretchesNew],
    lanes: [...lb.lanesNew],
    ...(sb.stPatch ? { stations: sb.stPatch } : {}),
  } : undefined;
  cache.last = { serial, track: spb.trackParts, lines: lineParts, trackCount: spb.trackCount, lineCount };
  return {
    track: deferStrokes ? { count: spb.trackCount } as Strokes : strokesOfPieces("track", spb.trackParts),
    lines: deferStrokes ? { count: lineCount } as Strokes : strokesOfPieces("lines", lineParts),
    ...(deferStrokes ? { strokePieces: { track: spb.trackParts, lines: lineParts } } : {}),
    lineIds: lb.lineIds,
    lineColours: lb.lineColours,
    ...stationBoxes(sb),
    stationLinkIdx: new Int32Array(srb.linkIdx),
    stationLinks: new Float64Array(srb.linkEnds),
    lots: srb.lots,
    ...(srb.buildings.length ? { buildings: srb.buildings } : {}),
    junctions: mb.junctions,
    junctionIds: mb.jn.map((n) => n.id),
    marks: new Float64Array(mb.marks),
    phases: r.phases,
    meta: r.meta,
    samples: r.samples,
    lineTable: r.lineTable,
    ...(r.sampleBend ? { sampleBend: r.sampleBend, bends: r.bends } : {}),
    lineCars: lb.lineCars,
    lineCapacity: lb.lineCapacity,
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
    ...(mb.oneWay.length ? { oneWay: new Float64Array(mb.oneWay) } : {}),
    ...(mb.oneWayTrack?.length ? { oneWayTrack: mb.oneWayTrack } : {}),
    edgePts: eb.edgePts,
    ...(eb.edgeDraw.size ? { edgeDraw: eb.edgeDraw } : {}),
    ...(r.placeFigures !== undefined ? { placeFigures: r.placeFigures } : {}),
    serial,
    ...(patch ? { patch } : {}),
  };
}

interface TrackAhead {
  wants(): boolean;
  post(net: NetworkBuffers): void;
  late(): void;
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
    stationTracks: sb.stationTracks,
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

/** The worker, direct builds and early track all project the same fields. Omitted patch fields
 * must skip projection too, especially the full table of train samples. */
export function localNetwork(n: NetworkBuffers<Float64Array>, edges: Pick<NetworkBuffers, "edgePts" | "edgeDraw">, same: readonly (keyof NetworkBuffers)[] = []): NetworkBuffers {
  const { edgePts, edgeDraw, strokePieces, plannedStations, extraBoxes, stationWedges, buildings, turnbacks, ...rest } = n;
  const at = anchor(), [dx, dy] = anchorShift(WORLD_ANCHOR, at);
  const local = (p: Float64Array, stride = 2) => worldToLocal(p, at, stride);
  for (const k of same) Reflect.deleteProperty(rest, k);
  return {
    ...rest, ...edges, anchor: at,
    stations: rest.stations && local(rest.stations, 3),
    junctions: rest.junctions && local(rest.junctions),
    samples: rest.samples && local(rest.samples),
    stationLinks: rest.stationLinks && local(rest.stationLinks),
    lots: rest.lots && local(rest.lots, LOT_STRIDE),
    marks: rest.marks && local(rest.marks, MARK_STRIDE),
    oneWay: rest.oneWay && local(rest.oneWay, CHEVRON_STRIDE),
    oneWayTrack: rest.oneWayTrack && local(rest.oneWayTrack, CHEVRON_STRIDE),
    plannedStations: plannedStations && { ...plannedStations, st: local(plannedStations.st, 3) },
    extraBoxes: extraBoxes && { ...extraBoxes, st: local(extraBoxes.st, 3) },
    stationWedges: stationWedges?.map(w => ({ ...w, outer: local(w.outer), inner: local(w.inner) })),
    turnbacks: turnbacks && { ...turnbacks, seg: local(turnbacks.seg) },
    buildings: buildings?.map(b => ({
      ...b, corners: local(b.corners), shops: local(b.shops, SHOP_STRIDE), cells: local(b.cells, CELL_STRIDE),
      hall: [b.hall[0] + dx, b.hall[1] + dy],
    })),
  };
}

function trackAheadOf(s: ClockState, cache: NetCache, eb: EdgesBuildResult, sb: StationsBuildResult): NetworkBuffers {
  return localNetwork({
    track: strokesOfPieces("track", eb.trackOrder.map(id => eb.edgesSeen.get(id)!)),
    lines: strokesOfPieces("lines", []),
    lineIds: [],
    lineColours: new Uint8Array(4),
    ...stationBoxes(sb),
    ...stationShapes(sb),
    ...trackDetails(s, sb),
    junctions: new Float64Array(0),
    junctionIds: [],
    phases: new Float32Array(0),
    meta: packMeta(0, []),
    samples: new Float64Array(0),
    lineTable: new Float32Array(0),
    edgePts: new Map(),
    serial: ++cache.serial,
  }, { edgePts: new Map() });
}
