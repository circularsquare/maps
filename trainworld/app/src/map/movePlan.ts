// T-4864 M2: Pending built-track and station moves (`MovePlan`) — parsing, blueprint overlay
// geometry (the sim's rails of the pieces it changes, station boxes), hit-testing, and planned handle positions.

import { groundScale, packToLngLat } from "../game/coords";
import { foldRows, foldX } from "../game/frame";
import type { MovePlanAnchor, MovePlanEdge, MovePlanNode, MovePlanView, TrackEdge, TrackNode, WorldView } from "../game/types";
import { foldRailRows, railsByPiece, type PlaneRails } from "../workers/railPolylines";
import { kAtY, toLocal } from "./geo";
import type { RawStations } from "./lineAhead";
import { drawnEdge } from "./networkEdges";
import { platformShapeAt } from "./networkEval";
import type { NetworkBuffers, Strokes } from "./networkTypes";
import { oneBox, slotLines, stationSpans, strokesFromRows } from "./trackStrokes";
import { boxKind, insideStation, PLATFORM_POINTS, PLATFORM_WAY_STRIDE, platformPoints, platformShape, platformWayLine, shapeFromPoints, spanBox, spanFlags, stationShape, worldLineToLocal, ST_ONE, ST_ONE_NEG, ST_SPAN, ST_TRAM, type PlatformShape, type Project, type StationShape, type StationStyle } from "./stationGeometry";

/** Blueprint switched-off flag in `stations[i * 3 + 2]` (same bit as `pieceAhead.ts`). */
const ST_OFF = 8;

/** Parse `TrackApi.move_plan_rows()` into a `MovePlanView`, or undefined when empty. */
export function parseMovePlan(rows?: Float64Array): MovePlanView | undefined {
  if (!rows || rows.length < 4) return undefined;
  const groupCount = rows[0], edgeCount = rows[1], nodeCount = rows[2], anchorCount = rows[3];
  if (groupCount <= 0) return undefined;
  const edges = new Map<number, MovePlanEdge>();
  const nodes = new Map<number, MovePlanNode>();
  const anchors = new Map<number, MovePlanAnchor>();
  let k = 4;
  for (let i = 0; i < edgeCount && k + 5 < rows.length; i++) {
    const id = rows[k], root = rows[k + 1], off = rows[k + 2] !== 0, tracks = rows[k + 3], kind = rows[k + 4], n = rows[k + 5];
    k += 6;
    const pts = rows.subarray(k, k + n * 3);
    k += n * 3;
    const speeds = Float32Array.from(rows.subarray(k, k + Math.max(0, n - 1)));
    k += speeds.length;
    edges.set(id, { id, root, off, tracks, kind, pts, speeds });
  }
  for (let i = 0; i < nodeCount && k + 8 < rows.length; i++) {
    const id = rows[k], root = rows[k + 1], off = rows[k + 2] !== 0, x = rows[k + 3], y = rows[k + 4], level = rows[k + 5], heading = rows[k + 6], platformLen = rows[k + 7], nOff = rows[k + 8];
    k += 9;
    const slotOffs = Array.from(rows.subarray(k, k + nOff));
    k += nOff;
    nodes.set(id, { id, root, off, x, y, level, heading, platformLen, slotOffs });
  }
  for (let i = 0; i < anchorCount && k + 10 < rows.length; i++) {
    const id = rows[k], root = rows[k + 1], off = rows[k + 2] !== 0, piece = rows[k + 3], mid = rows[k + 4], x = rows[k + 5], y = rows[k + 6], level = rows[k + 7], heading = rows[k + 8], platformLen = rows[k + 9], nOff = rows[k + 10];
    k += 11;
    const slotOffs = Array.from(rows.subarray(k, k + nOff));
    k += nOff;
    const nWay = rows[k] ?? 0;
    const way = rows.slice(k + 1, k + 1 + nWay);
    k += 1 + nWay;
    anchors.set(id, { id, root, off, piece, mid, x, y, level, heading, platformLen, slotOffs, way });
  }
  const nRails = rows[k] ?? 0;
  const rails = railsByPiece(rows.subarray(k + 1, k + 1 + nRails));
  return { groupCount, edges, nodes, anchors, rails };
}

/** `move_plan_rows` with everything in -180 to 180, each thing moved whole (`foldRows`). */
export function foldMovePlan(rows: Float64Array): Float64Array {
  if (rows.length < 4) return rows;
  let k = 4;
  for (let i = 0; i < rows[1] && k + 5 < rows.length; i++) {
    const n = rows[k + 5];
    foldRows(rows, 3, k + 6, k + 6 + n * 3);
    k += 6 + n * 3 + Math.max(0, n - 1);
  }
  for (let i = 0; i < rows[2] && k + 8 < rows.length; i++) {
    rows[k + 3] = foldX(rows[k + 3]);
    k += 9 + rows[k + 8];
  }
  for (let i = 0; i < rows[3] && k + 10 < rows.length; i++) {
    foldRows(rows, 2, k + 5, k + 7);
    k += 11 + rows[k + 10];
    const n = rows[k] ?? 0, points = k + 2 + Math.round(rows[k + 1] ?? 0) * PLATFORM_WAY_STRIDE;
    if (n) foldRows(rows, 3, points, k + 1 + n);
    k += 1 + n;
  }
  if (rows[k]) foldRailRows(rows.subarray(k + 1, k + 1 + rows[k]));
  return rows;
}
/** `held_rails_rows` the same. */
export function foldHeldRails(rows?: Float64Array): Float64Array | undefined {
  for (let k = 1; rows && k + 1 < rows.length; k += 2 + rows[k + 1]) if (rows[k + 1]) foldRailRows(rows.subarray(k + 2, k + 2 + rows[k + 1]));
  return rows;
}

/** Parse `TrackApi.held_rails_rows(edges, nodes)` into `{ full, entries }`: `full` clears the per-station cache first;
 * each entry maps a station's spread node to its pushed pieces' rails (pack metres) or `null` to drop it. */
export function parseHeldRails(rows?: Float64Array): { full: boolean; entries: Map<number, Map<number, PlaneRails> | null> } {
  const entries = new Map<number, Map<number, PlaneRails> | null>();
  if (!rows || rows.length < 1) return { full: false, entries };
  const full = rows[0] !== 0;
  for (let k = 1; k + 1 < rows.length; ) {
    const id = rows[k], n = rows[k + 1];
    k += 2;
    if (n > 0) {
      entries.set(id, railsByPiece(rows.subarray(k, k + n)));
      k += n;
    } else {
      entries.set(id, null);
    }
  }
  return { full, entries };
}

/** Whether node `id` (or its anchor station) has a pending move in `plan`. */
export function isNodeInMovePlan(plan: MovePlanView | undefined, id: number): boolean {
  return !!plan && (plan.nodes.has(id) || plan.anchors.has(id));
}

/** Pending MovePlan group root touching edge `e`, or null if none. */
export function movePlanRootForEdge(plan: MovePlanView | undefined, e: Pick<TrackEdge, "id" | "a" | "b">): { root: number; off: boolean } | null {
  if (!plan) return null;
  const pe = plan.edges.get(e.id);
  if (pe) return { root: pe.root, off: pe.off };
  const na = plan.nodes.get(e.a);
  if (na) return { root: na.root, off: na.off };
  const nb = plan.nodes.get(e.b);
  if (nb) return { root: nb.root, off: nb.off };
  for (const a of plan.anchors.values()) {
    if (a.piece === e.id) return { root: a.root, off: a.off };
  }
  return null;
}

/** Pending MovePlan group root touching any of `nodeIds` (station stop nodes or junction), or null if none. */
export function movePlanRootForNodes(plan: MovePlanView | undefined, nodeIds: readonly number[]): { root: number; off: boolean } | null {
  if (!plan) return null;
  for (const id of nodeIds) {
    const a = plan.anchors.get(id);
    if (a) return { root: a.root, off: a.off };
    const n = plan.nodes.get(id);
    if (n) return { root: n.root, off: n.off };
  }
  return null;
}

/** Pack metres `(x, y)` of node `id`: its planned position when in `plan`, else its laid position. */
export function plannedNodePack(plan: MovePlanView | undefined, id: number, laid: Pick<TrackNode, "x" | "y">): { x: number; y: number } {
  const a = plan?.anchors.get(id);
  if (a) return { x: a.x, y: a.y };
  const n = plan?.nodes.get(id);
  if (n) return { x: n.x, y: n.y };
  return { x: laid.x, y: laid.y };
}

/** Local units `[lx, ly]` of node `id`: its planned position when in `plan`, else its laid position. */
export function plannedNodeLocal(plan: MovePlanView | undefined, id: number, laid: Pick<TrackNode, "lng" | "lat">): [number, number] {
  const a = plan?.anchors.get(id);
  if (a) return toLocal(...packToLngLat(a.x, a.y));
  const n = plan?.nodes.get(id);
  if (n) return toLocal(...packToLngLat(n.x, n.y));
  return toLocal(laid.lng, laid.lat);
}

const edgesByNode = new WeakMap<readonly TrackEdge[], Map<number, TrackEdge[]>>();

function handleEdges(edges: readonly TrackEdge[]): Map<number, TrackEdge[]> {
  let byNode = edgesByNode.get(edges);
  if (!byNode) {
    byNode = new Map();
    for (const e of edges) {
      for (const node of e.a === e.b ? [e.a] : [e.a, e.b]) {
        const list = byNode.get(node);
        if (list) list.push(e);
        else byNode.set(node, [e]);
      }
    }
    edgesByNode.set(edges, byNode);
  }
  return byNode;
}

/** Visual local position `[lx, ly]` of a track node's handle (square or loose-end ring): centred on
 * the drawn track endpoint(s) (`slotLines` outermost midpoint) of the widest incident edge(s) (or
 * `prefer` when given) plus any MovePlan delta; else `plannedNodeLocal`. */
export function nodeHandleLocal(
  w: Pick<WorldView, "movePlan" | "edges"> | undefined,
  net: Pick<NetworkBuffers, "edgePts"> | null | undefined,
  id: number,
  laid: TrackNode,
  prefer?: readonly TrackEdge[],
): [number, number] {
  const base = plannedNodeLocal(w?.movePlan, id, laid);
  if (!w || !net || laid.platform > 0 || laid.bus || laid.port || laid.brtStation) return base;
  const cand: TrackEdge[] = [];
  if (prefer?.length) {
    for (const e of prefer) {
      if ((e.a === id || e.b === id) && net.edgePts.has(e.id)) cand.push(e);
    }
  }
  if (!cand.length) {
    for (const e of handleEdges(w.edges).get(id) ?? []) {
      if (net.edgePts.has(e.id)) cand.push(e);
    }
  }
  if (!cand.length) return base;
  let maxTracks = 0;
  for (const e of cand) if (e.tracks > maxTracks) maxTracks = e.tracks;
  const [lx0, ly0] = toLocal(laid.lng, laid.lat), dx = base[0] - lx0, dy = base[1] - ly0;
  let sx = 0, sy = 0, count = 0;
  for (const e of cand) {
    if (e.tracks !== maxTracks) continue;
    const pts = net.edgePts.get(e.id);
    if (!pts || pts.length < 6) continue;
    const lines = slotLines(pts, e);
    if (!lines.length || lines[0].length < 6) continue;
    const a = lines[0], b = lines[lines.length - 1];
    const ka = e.a === id ? 0 : a.length - 3;
    const kb = e.a === id ? 0 : b.length - 3;
    // (unbuilt track is drawn at the planned place already)
    sx += (a[ka] + b[kb]) * 0.5 + (e.built ? dx : 0);
    sy += (a[ka + 1] + b[kb + 1]) * 0.5 + (e.built ? dy : 0);
    count++;
  }
  if (!count) return base;
  return [sx / count, sy / count];
}

/** Convert a pack-metres `(x, y, z)` polyline into local units `(lx, ly, z)`. */
export function packPtsToLocal(pts: Float64Array): Float32Array {
  const out = new Float32Array(pts.length);
  for (let i = 0; i + 2 < pts.length; i += 3) {
    const [lx, ly] = toLocal(...packToLngLat(pts[i], pts[i + 1]));
    out[i] = lx;
    out[i + 1] = ly;
    out[i + 2] = pts[i + 2];
  }
  return out;
}

/** Reverse a local `(lx, ly, z)` polyline into flat `[x, y, ...]` starting from the far end. */
function wayFromEnd(pts: Float32Array, fromB: boolean): number[] {
  const n = pts.length / 3;
  const out = new Array<number>(n * 2);
  for (let i = 0; i < n; i++) {
    const k = (fromB ? n - 1 - i : i) * 3;
    out[i * 2] = pts[k];
    out[i * 2 + 1] = pts[k + 1];
  }
  return out;
}

export interface MovePlanDraw {
  strokes: Strokes | null;
  stations: RawStations | null;
  stationIds: number[];
}

/** Build blueprint-blue overlay strokes (every built piece the plan changes and every piece a held station does, from its rails) and station boxes for `w.movePlan`. */
export function buildMovePlanDraw(w: WorldView | null, net: NetworkBuffers | null): MovePlanDraw | null {
  const plan = w?.movePlan;
  const held = w?.heldRails;
  if (!w || (!plan && !held?.size)) return null;
  const edgeById = new Map<number, TrackEdge>();
  for (const e of w.edges) edgeById.set(e.id, e);

  // Local polylines for every planned edge
  const localEdgePts = new Map<number, Float32Array>();
  if (plan) for (const pe of plan.edges.values()) if (pe.pts.length >= 6) localEdgePts.set(pe.id, packPtsToLocal(pe.pts));

  // each piece as its rails lie in the plan: a planned edge, or an unmoved one a planned or held station pushes (or no longer does)
  const pieces: Parameters<typeof strokesFromRows>[0][number][] = [];
  const seenPieces = new Set<number>();
  if (plan) {
    for (const [id, r] of plan.rails) {
      const pe = plan.edges.get(id), laid = edgeById.get(id);
      if (!r.tracks.length || (!pe && !laid)) continue;
      seenPieces.add(id);
      if (laid && !laid.built) continue;
      const rails = r.tracks.map(packPtsToLocal);
      const kind = pe ? (pe.kind >= 2 ? pe.kind : 0) : laid!.kind;
      const pts = localEdgePts.get(id) ?? net?.edgePts.get(id) ?? rails[0];
      pieces.push({
        pts,
        row: { id, built: false, off: pe?.off ?? false, hsr: pe ? pe.kind === 1 : laid!.hsr, kind, tracks: pe?.tracks ?? laid!.tracks },
        drawn: drawnEdge(false, pts, rails, r.order),
      });
    }
  }
  if (held) {
    const offStations = new Set<number>();
    for (const s of w.save.stations) if (s.off) offStations.add(s.num);
    for (const [stId, byPiece] of held) {
      const off = offStations.has(stId);
      for (const [id, r] of byPiece) {
        if (seenPieces.has(id) || !r.tracks.length) continue;
        const laid = edgeById.get(id);
        if (!laid) continue;
        seenPieces.add(id);
        const rails = r.tracks.map(packPtsToLocal);
        const pts = net?.edgePts.get(id) ?? rails[0];
        pieces.push({
          pts,
          row: { id, built: false, off, hsr: laid.hsr, kind: laid.kind, tracks: laid.tracks },
          drawn: drawnEdge(false, pts, rails, r.order),
        });
      }
    }
  }
  const strokes = pieces.length ? strokesFromRows(pieces) : null;

  // Planned station boxes (anchors + legacy port-node stations)
  const existingIdx = new Map<number, number>();
  if (net) {
    for (let i = 0; i < net.stationCount; i++) existingIdx.set(Number(net.stationIds[i]), i);
  }
  const stEntries: { id: number; lx: number; ly: number; flag: number; sh: PlatformShape; half: number }[] = [];

  const toLocalPt = (px: number, py: number) => toLocal(...packToLngLat(px, py));
  const addStation = (id: number, x: number, y: number, heading: number, platformLen: number, off: boolean, slotOffs: number[], anchor?: MovePlanAnchor) => {
    if (!(platformLen > 0)) return;
    const [lng, lat] = packToLngLat(x, y);
    const [lx, ly] = toLocal(lng, lat);
    const perM = 1 / Math.cos((lat * Math.PI) / 180);
    const halfM = (platformLen / 2) * perM;
    const laidNode = w.nodes.get(id);
    // (T-5429: a node station's slots count on `slotsOn`, as the map spans its box)
    const slotPiece = anchor?.piece ?? laidNode?.slotsOn;
    const laidEdge = slotPiece !== undefined ? edgeById.get(slotPiece) : undefined;
    const edgePts = slotPiece !== undefined ? (localEdgePts.get(slotPiece) ?? net?.edgePts.get(slotPiece)) : undefined;

    const way = anchor && platformWayLine(anchor.way, x, y, groundScale(y));
    const lineOffs = way?.lineOffs;
    let sh0: PlatformShape;
    const ways: number[][] = [];
    if (anchor) {
      // (the sim's platform way, as an anchor of the drawn network takes its box line, platformLines.ts)
      const line = way?.line;
      sh0 = line
        ? shapeFromPoints(worldLineToLocal(line, x, y, lx, ly, toLocalPt), halfM)
        : { mx: 0, my: 0, ax: Math.cos(heading) * halfM, ay: -Math.sin(heading) * halfM, phi: 0 };
    } else {
      // Legacy port-node station: gather incident planned/laid edges
      for (const e of w.edges) {
        if (e.a !== id && e.b !== id) continue;
        const ep = localEdgePts.get(e.id) ?? net?.edgePts.get(e.id);
        if (ep && ep.length >= 6) ways.push(wayFromEnd(ep, e.b === id));
      }
      sh0 = ways.length
        ? platformShape(ways, 0, halfM)
        : { mx: 0, my: 0, ax: Math.cos(heading) * halfM, ay: -Math.sin(heading) * halfM, phi: 0 };
    }

    // Carry tram / one-platform style bits from the laid station if present
    const idx = existingIdx.get(id);
    const oldFlag = idx !== undefined && net ? Math.round(net.stations[idx * 3 + 2]) : 0;
    const end = !anchor && ways.length && laidEdge && edgePts ? { first: ways[0], pts: edgePts, atA: laidEdge.a === id } : undefined;
    // (T-5891: one box where the laid station is drawn as one, on its laid face, else the side it is drawn on)
    const drawnSide = (oldFlag & ST_ONE) === 0 ? 0 : (oldFlag & ST_ONE_NEG) !== 0 ? -1 : 1;
    const one = drawnSide ? oneBox({ slotOffs, lineOffs, slots: laidNode?.slots, faces: laidNode?.faces }, () => drawnSide, (oldFlag & ST_TRAM) !== 0, end) : null;
    const spans = one ? [one.span] : stationSpans(slotOffs, laidNode?.slots, (oldFlag & ST_SPAN) !== 0, end, lineOffs, laidNode?.faces);
    const sideFlag = one ? ST_ONE | (one.side < 0 ? ST_ONE_NEG : 0) : 0;
    for (const span of spans.length ? spans : [null]) {
      const { sh, half } = spanBox(sh0, perM, span);
      stEntries.push({ id, lx, ly, flag: 2 | 4 | (off ? ST_OFF : 0) | (oldFlag & ST_TRAM) | sideFlag | spanFlags(span), sh, half });
    }
  };

  const seenStations = new Set<number>();
  if (plan) {
    for (const a of plan.anchors.values()) {
      seenStations.add(a.id);
      addStation(a.id, a.x, a.y, a.heading, a.platformLen, a.off, a.slotOffs, a);
    }
    for (const n of plan.nodes.values()) {
      if (n.platformLen > 0 && !seenStations.has(n.id)) {
        seenStations.add(n.id);
        addStation(n.id, n.x, n.y, n.heading, n.platformLen, n.off, n.slotOffs);
      }
    }
  }

  let stations: RawStations | null = null;
  const stationIds: number[] = [];
  if (stEntries.length) {
    const m = stEntries.length, P2 = 2 * PLATFORM_POINTS;
    const st = new Float32Array(m * 3), axis = new Float32Array(m * 2), shape = new Float32Array(m * 4), line = new Float32Array(m * P2);
    stEntries.forEach((e, i) => {
      stationIds.push(e.id);
      st.set([e.lx, e.ly, e.flag], i * 3);
      axis.set([e.sh.ax, e.sh.ay], i * 2);
      shape.set([e.sh.mx, e.sh.my, e.sh.phi, e.half], i * 4);
      line.set(platformPoints(e.sh), i * P2);
    });
    stations = { st, axis, shape, line, count: m };
  }

  return strokes || stations ? { strokes, stations, stationIds } : null;
}

/** Screen-space `StationShape` of planned station index `i` in `raw`. */
export function movePlanStationShapeOf(raw: RawStations, i: number, project: Project, style: StationStyle): StationShape {
  const flag = Math.round(raw.st[i * 3 + 2]);
  const one = (flag & ST_ONE) === 0 ? 0 : (flag & ST_ONE_NEG) !== 0 ? -1 : 1;
  const buf = { stationShape: raw.shape, stationAxis: raw.axis, stationLine: raw.line };
  const sh = platformShapeAt(buf, i), y = raw.st[i * 3 + 1];
  return stationShape(raw.st[i * 3], y, sh, raw.shape[i * 4 + 3] ?? 0, project, style, (flag & 1) !== 0, one, boxKind(flag, kAtY(y + sh.my)));
}

/** Hit-test planned station boxes in `raw`, returning the station node id or -1. */
export function movePlanStationAt(raw: RawStations | null, ids: readonly number[], px: number, py: number, project: Project, style: StationStyle, padding = 7): number {
  if (!raw || !raw.count) return -1;
  for (let i = raw.count - 1; i >= 0; i--) {
    const s = movePlanStationShapeOf(raw, i, project, style);
    if (insideStation(s, px, py, padding)) return ids[i];
  }
  return -1;
}
