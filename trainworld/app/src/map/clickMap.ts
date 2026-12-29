// T-4214 stage C2: the map the build tools pick on, network and world. The network is the drawn one with the edges of
// the edits patched in since it was set (workers/clockPatch.ts sends them with each edit's word; workers/clockClient.ts
// takes them), so a click right after an edit acts on the map that edit left, before its network is built and drawn. A
// network set drops patches through its change number; later ones are laid on it again. Only the edges' points
// (and their snap grid) differ from the drawn network: its strokes, stations and marks are the drawn ones.
// The world is the last state's with the patched rows (`clickWorld`). `world` itself waits for the state: the panels,
// layers and memos on it would otherwise all run twice per edit (79 ms for a station on New York's save).

import { DrawMap, patchEdgeMap, type DrawnEdge, type NetworkBuffers } from "./networkTypes";
import { putPlannedRails, setPatchedNetReader } from "./trackStrokes";
import { packPtsToLocal, plannedRails } from "./movePlan";
import { drawnEdge } from "./networkEdges";
import { groundScale, packToLngLat } from "../game/coords";
import type { WorldView } from "../game/types";
import { world } from "../game/world";
import { carryEdgeGrid, edgesNear } from "./snapIndex";
import { patchEdges, pendingPatches, pendingRows } from "../game/pending";
import { noteSide } from "../game/worldDiff";
import { timed } from "../game/stepTimes";
import { notePlanned, patchRows, toWorld } from "../workers/clockSnapshot";
import { applyLinePatch } from "../workers/clockPatchLines";
import type { ClockState, MapPatch } from "../workers/protocol";
import { live } from "./live";
import { hidden } from "./visibility";

let base: ClockState | null = null;
let cached: { rows: ReturnType<typeof pendingRows>; state: ClockState; view: WorldView } | null = null;

// The published WorldView lacks the raw rows needed by patchRows and applyLinePatch.
export function setClickBase(state: ClockState | null) {
  base = state;
  cached = null;
}
export function redrawClickBase({ anchor, net, markers, flatLoads }: Pick<ClockState, "anchor" | "net" | "markers" | "flatLoads">) {
  if (base) setClickBase({ ...base, anchor, net, markers, flatLoads });
}
export const clickUpTo = () => base?.upTo;

function prefix<T>(was: readonly T[] | null, now: readonly T[]) {
  return was && was.every((p, i) => now[i] === p) ? was.length : 0;
}

/** The world the tools pick on: the last state's with the edits patched in since, else `world`. */
export function clickWorld(): WorldView | null {
  const from = world.peek(), rows = pendingRows();
  if (!from || !base || !rows.length) return from;
  if (cached?.rows === rows) return cached.view;
  return timed("patch.layPatch", () => buildWorld(from, base!, rows));
}

function buildWorld(from: WorldView, base: ClockState, rows: ReturnType<typeof pendingRows>) {
  const start = prefix(cached?.rows ?? null, rows);
  let { edges, nodes, lines, movePlanRows, heldPatch } = start ? cached!.state : base;
  const ids = { edges: new Set<number>(), nodes: new Set<number>() };
  // Diffs are relative to the published world, including the prefix already in the cache.
  for (const [i, { patch: p }] of rows.entries()) {
    for (const e of p.edges) ids.edges.add(e.id);
    for (const id of p.goneEdges) ids.edges.add(id);
    for (const n of p.nodes) ids.nodes.add(n.id);
    for (const id of p.goneNodes) ids.nodes.add(id);
    if (i < start) continue;
    lines = applyLinePatch(lines, p.lines, p.goneLines, p.newLines);
    if ("movePlanRows" in p) movePlanRows = p.movePlanRows;
    if (p.heldPatch) heldPatch = { full: !!heldPatch?.full, entries: new Map([...heldPatch?.entries ?? [], ...p.heldPatch.entries]) };
    timed("patch.rows", () => {
      edges = patchRows(edges, p.edges, p.goneEdges);
      nodes = patchRows(nodes, p.nodes, p.goneNodes);
    });
  }
  // Tool caches distinguish successive edits between the worker's whole-number versions.
  const state = { ...base, edges, nodes, lines, movePlanRows, heldPatch, version: base.version + rows.length / 1000 };
  const view = toWorld(state, false, ids);
  notePlanned(ids.nodes, from, view);
  noteSide(from, view, ids);
  cached = { rows, state, view };
  return view;
}

let version: readonly MapPatch[] | null = null;
/** the drawn network the view was made on, and the view */
let on: NetworkBuffers | null = null;
let view: NetworkBuffers | null = null;
/** T-5837: O(|touched|) overlay of patched `DrawnEdge`s over `drawn.edgeDraw` (undefined = removed/plain) */
let drawOverlay = new Map<number, DrawnEdge | undefined>();
const current = () => clickNet(live.overlay?.renderer.net ?? null);
setPatchedNetReader(current);

/** The network the tools pick on: drawn points and rails with the pending edits laid over them. */
export function clickNet(drawn: NetworkBuffers | null): NetworkBuffers | null {
  const patches = pendingPatches();
  if (on === drawn && version === patches) return view ?? drawn;
  const start = on === drawn ? prefix(version, patches) : 0;
  if (!start) {
    view = null;
    drawOverlay = new Map();
  }
  on = drawn;
  version = patches;
  if (drawn && patches.length) rebuild(drawn, patches, start);
  return view ?? drawn;
}

export interface ToolMap { w: WorldView | null; n: NetworkBuffers | null }
let planned: { from: ToolMap; map: ToolMap; pushes: boolean } | null = null;

/** The click map `from` with track and stations where Construct will put them (`plannedRails`, `WorldView.movePlan`). With
 * blueprints hidden the pushed rails stay as drawn, but not a pending move's track: the sim fits new track to where it goes. */
export function plannedMap(from: ToolMap): ToolMap {
  const { w, n } = from;
  const pushes = !hidden.blueprints;
  if (!w || !n || (!w.movePlan && !(pushes && plannedRails(w).size))) return from;
  if (planned?.from.w !== w || planned.from.n !== n || planned.pushes !== pushes) planned = { from, map: layPlan(w, n, pushes), pushes };
  return planned.map;
}

function layPlan(w: WorldView, n: NetworkBuffers, pushes: boolean): ToolMap {
  const plan = w.movePlan, rails = new Map([...plannedRails(w)].filter(([, r]) => pushes || !r.pushed));
  const set = new Map<number, Float32Array>(), draw = new Map<number, DrawnEdge | undefined>();
  for (const id of new Set([...plan?.edges.keys() ?? [], ...rails.keys()])) {
    const laid = n.edgePts.get(id), moved = plan?.edges.get(id)?.pts, r = rails.get(id);
    if (!laid) continue;
    const pts = moved && moved.length >= 6 ? packPtsToLocal(moved) : laid.slice();
    const d = r ? drawnEdge(false, pts, r.tracks, r.order) : null;
    if (d) putPlannedRails(pts, d);
    set.set(id, pts);
    draw.set(id, d ?? undefined);
  }
  const net: NetworkBuffers = { ...n, edgePts: patchEdgeMap(n.edgePts, set, new Set()), edgeDraw: new DrawMap(n.edgeDraw, draw) };
  edgesNear(n, 0, 0, 1);
  carryEdgeGrid(n, net, false, set.keys());
  // (a push moves rails only, no line or node)
  if (!plan) return { w, n: net };

  const nodes = new Map(w.nodes), ids = { edges: new Set(plan.edges.keys()), nodes: new Set<number>() };
  for (const { id, x, y, level } of [...plan.nodes.values(), ...plan.anchors.values()]) {
    const laid = nodes.get(id);
    if (!laid) continue;
    const [lng, lat] = packToLngLat(x, y);
    nodes.set(id, { ...laid, x, y, lng, lat, level });
    ids.nodes.add(id);
  }
  // (a pick's distance along a piece is on its planned shape)
  const edges = w.edges.map((e) => {
    const pts = plan.edges.get(e.id)?.pts;
    return pts && pts.length >= 6 ? { ...e, lengthM: lengthOf(pts) } : e;
  });
  const world: WorldView = { ...w, nodes, edges };
  noteSide(w, world, ids);
  return { w: world, n: net };
}

/** the length of a line of pack metres (x, y, z), m on the ground */
function lengthOf(pts: Float64Array) {
  let m = 0;
  for (let k = 0; k + 5 < pts.length; k += 3) m += Math.hypot(pts[k + 3] - pts[k], pts[k + 4] - pts[k + 1]) / groundScale((pts[k + 1] + pts[k + 4]) / 2);
  return m;
}

export function clickPatched(edge: number) {
  return !!current() && drawOverlay.has(edge);
}

export function clickNetClear() {
  setClickBase(null);
  on = view = version = planned = null;
  drawOverlay = new Map();
}

function rebuild(drawn: NetworkBuffers, patches: readonly MapPatch[], start: number) {
  const from = view ?? drawn;
  const set = new Map<number, Float32Array>(), gone = new Set<number>();
  for (const [id, piece] of patchEdges(patches, start)) {
    if (piece) set.set(id, piece.pts);
    else gone.add(id);
    drawOverlay.set(id, piece?.drawn ?? undefined);
  }
  const pts = patchEdgeMap(from.edgePts, set, gone);
  const edgeDraw = drawOverlay.size ? new DrawMap(drawn.edgeDraw, drawOverlay) : drawn.edgeDraw;
  const v: NetworkBuffers = { ...from, edgePts: pts, edgeDraw };
  // (the snap grid laid over by the edges the patches set or took out: worked out on first use)
  edgesNear(from, 0, 0, 1);
  carryEdgeGrid(from, v, false, [...set.keys(), ...gone]);
  view = v;
}
