// T-4864 M2: Pending built-track and station moves (`MovePlan`) — parsing, blueprint overlay
// geometry (the sim's rails of the pieces it changes, station boxes), hit-testing, and planned handle positions.

import { groundScale, packToLngLat } from "../game/coords";
import type { HeldBox, HeldOverlay, MovePlanAnchor, MovePlanEdge, MovePlanNode, MovePlanView, TrackEdge, TrackNode, WorldView } from "../game/types";
import { heldBox, railsByPiece, stationRow, type PlaneRails } from "../workers/railPolylines";
import { kAtY, toLocal } from "./geo";
import type { RawStations } from "./lineAhead";
import { drawnEdge } from "./networkEdges";
import { platformShapeAt } from "./networkEval";
import type { NetworkBuffers, Strokes } from "./networkTypes";
import { oneBox, slotLines, stationSpans, strokesFromRows } from "./trackStrokes";
import { boxKind, insideStation, PLATFORM_POINTS, platformPoints, platformShape, platformWayLine, shapeFromPoints, spanBox, spanFlags, stationShape, worldLineToLocal, ST_ONE, ST_ONE_NEG, ST_SPAN, ST_TRAM, type PlatformShape, type Project, type StationShape, type StationStyle } from "./stationGeometry";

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
    const { station, next } = stationRow(rows, k, false);
    nodes.set(station.id, station);
    k = next;
  }
  for (let i = 0; i < anchorCount && k + 10 < rows.length; i++) {
    const { station, next } = stationRow(rows, k, true);
    anchors.set(station.id, station);
    k = next;
  }
  const nRails = rows[k] ?? 0;
  const rails = railsByPiece(rows.subarray(k + 1, k + 1 + nRails));
  return { groupCount, edges, nodes, anchors, rails };
}

/** Stations sharing a piece share its rails until the next edit reaches them. */
export function parseHeldRails(rows?: Float64Array) {
  const entries = new Map<number, HeldOverlay | null>();
  if (!rows?.length) return { full: false, entries };
  const pieces = new Map<number, PlaneRails>();
  let k = 2;
  for (let i = 0; i < rows[1]; i++) {
    const id = rows[k++], len = rows[k++];
    const r = railsByPiece(rows.subarray(k, k + len)).get(id)!;
    pieces.set(id, r);
    k += len;
  }
  while (k < rows.length) {
    const id = rows[k++], count = rows[k++];
    const rails = new Map<number, PlaneRails>(), boxes: HeldBox[] = [];
    for (let i = 0; i < count; i++) {
      const piece = rows[k++];
      rails.set(piece, pieces.get(piece)!);
    }
    const length = rows[k++], end = k + length;
    while (k < end) {
      const { station, next } = heldBox(rows, k);
      boxes.push(station);
      k = next;
    }
    entries.set(id, count || length ? { rails, boxes } : null);
  }
  return { full: rows[0] !== 0, entries };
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

// The displayed strokes can outlive their world while a new network is staged.
type PlannedRails = { tracks: Float32Array[]; order: number[] };
const planRails = new WeakMap<Strokes, Map<number, PlannedRails>>();

export function plannedSlotLines(strokes: Strokes, edge: number) {
  return planRails.get(strokes)?.get(edge);
}

/** Pending moves take precedence where a held station also moves the same rails or box. */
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
  const byPiece = new Map<number, PlannedRails>();
  const addPiece = (id: number, r: PlaneRails, pe?: MovePlanEdge) => {
    const laid = edgeById.get(id);
    if (byPiece.has(id) || !r.tracks.length || (!pe && !laid)) return;
    if (laid && !laid.built) return;
    // Picking needs the original slots. Drawing needs only the tracks present in the overlay.
    const rails = r.tracks.map(packPtsToLocal);
    byPiece.set(id, { tracks: rails, order: r.order });
    const kind = pe ? (pe.kind >= 2 ? pe.kind : 0) : laid!.kind;
    const pts = localEdgePts.get(id) ?? net?.edgePts.get(id) ?? rails[0];
    pieces.push({
      pts,
      row: { id, built: false, off: pe?.off ?? false, hsr: pe ? pe.kind === 1 : laid!.hsr, kind, tracks: rails.length },
      drawn: drawnEdge(false, pts, rails, r.order.filter(t => t !== undefined)),
    });
  };
  if (plan) for (const [id, r] of plan.rails) addPiece(id, r, plan.edges.get(id));
  if (held) for (const { rails } of held.values()) for (const [id, r] of rails) addPiece(id, r);
  const strokes = pieces.length ? strokesFromRows(pieces) : null;
  if (strokes) planRails.set(strokes, byPiece);

  // Planned station boxes (anchors + legacy port-node stations)
  const existingIdx = new Map<number, number>();
  if (net) {
    for (let i = 0; i < net.stationCount; i++) existingIdx.set(Number(net.stationIds[i]), i);
  }
  const stEntries: { id: number; lx: number; ly: number; flag: number; sh: PlatformShape; half: number }[] = [];

  const toLocalPt = (px: number, py: number) => toLocal(...packToLngLat(px, py));
  const seenStations = new Set<number>();
  const addStation = (station: MovePlanNode | MovePlanAnchor | HeldBox) => {
    const { id, x, y, heading, platformLen, off, slotOffs } = station;
    if (!(platformLen > 0) || seenStations.has(id)) return;
    seenStations.add(id);
    const anchor = "piece" in station ? station : undefined;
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
      for (const e of handleEdges(w.edges).get(id) ?? []) {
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
    const tram = (oldFlag & ST_TRAM) !== 0;
    const room = "beside" in station ? { lat, beside: station.beside, tram } : undefined;
    const faces = "faces" in station ? station.faces : laidNode?.faces;
    const one = drawnSide ? oneBox({ slotOffs, lineOffs, slots: laidNode?.slots, faces, ...room }, () => drawnSide, tram, end) : null;
    const spans = one ? [one.span] : stationSpans(slotOffs, laidNode?.slots, (oldFlag & ST_SPAN) !== 0, end, lineOffs, faces, room);
    const sideFlag = one ? ST_ONE | (one.side < 0 ? ST_ONE_NEG : 0) : 0;
    for (const span of spans.length ? spans : [null]) {
      const { sh, half } = spanBox(sh0, perM, span);
      stEntries.push({ id, lx, ly, flag: 2 | 4 | (off ? ST_OFF : 0) | (oldFlag & ST_TRAM) | sideFlag | spanFlags(span), sh, half });
    }
  };

  if (plan) {
    for (const a of plan.anchors.values()) addStation(a);
    for (const n of plan.nodes.values()) addStation(n);
  }
  if (held) for (const { boxes } of held.values()) for (const box of boxes) addStation(box);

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
