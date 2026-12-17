// T-4214 stage C2: the map the build tools pick on, network and world. The network is the drawn one with the edges of
// the edits patched in since it was set (workers/clockPatch.ts sends them with each edit's word; workers/clockClient.ts
// takes them), so a click right after an edit acts on the map that edit left, before its network is built and drawn. A
// network set drops patches through its change number; later ones are laid on it again. Only the edges' points
// (and their snap grid) differ from the drawn network: its strokes, stations and marks are the drawn ones.
// The world is the last state's with the patched rows (`clickWorld`). `world` itself waits for the state: the panels,
// layers and memos on it would otherwise all run twice per edit (79 ms for a station on New York's save).

import { DrawMap, type DrawnEdge, type NetworkBuffers } from "./networkTypes";
import { setPatchedNetReader } from "./trackStrokes";
import type { WorldView } from "../game/types";
import { world } from "../game/world";
import { carryEdgeGrid, edgesNear } from "./snapIndex";
import { patchEdges, pendingPatches, pendingRows } from "../game/pending";
import { noteSide } from "../game/worldDiff";
import { timed } from "../game/stepTimes";
import { patchRows, toWorld } from "../workers/clockSnapshot";
import { applyLinePatch } from "../workers/clockPatchLines";
import type { ClockState, MapPatch } from "../workers/protocol";
import { live } from "./live";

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
  let { edges, nodes, lines } = start ? cached!.state : base;
  const ids = { edges: new Set<number>(), nodes: new Set<number>() };
  // Diffs are relative to the published world, including the prefix already in the cache.
  for (const [i, { patch: p }] of rows.entries()) {
    for (const e of p.edges) ids.edges.add(e.id);
    for (const id of p.goneEdges) ids.edges.add(id);
    for (const n of p.nodes) ids.nodes.add(n.id);
    for (const id of p.goneNodes) ids.nodes.add(id);
    if (i < start) continue;
    lines = applyLinePatch(lines, p.lines, p.goneLines, p.newLines);
    timed("patch.rows", () => {
      edges = patchRows(edges, p.edges, p.goneEdges);
      nodes = patchRows(nodes, p.nodes, p.goneNodes);
    });
  }
  // Tool caches distinguish successive edits between the worker's whole-number versions.
  const state = { ...base, edges, nodes, lines, version: base.version + rows.length / 1000 };
  const view = toWorld(state, false, ids);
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

export function clickPatched(edge: number) {
  return !!current() && drawOverlay.has(edge);
}

export function clickNetClear() {
  setClickBase(null);
  on = view = version = null;
  drawOverlay = new Map();
}

/** each edge map's highest id, once found */
const lastIds = new WeakMap<Map<number, Float32Array>, number>();
function lastId(m: Map<number, Float32Array>): number {
  let id = lastIds.get(m);
  if (id === undefined) {
    id = -Infinity;
    for (const k of m.keys()) if (k > id) id = k;
    lastIds.set(m, id);
  }
  return id;
}

/** Edge maps iterate in id order, including when an undo brings back an old id. */
function rebuild(drawn: NetworkBuffers, patches: readonly MapPatch[], start: number) {
  const from = view ?? drawn;
  const set = new Map<number, Float32Array>(), gone = new Set<number>();
  for (const [id, piece] of patchEdges(patches, start)) {
    if (piece) set.set(id, piece.pts);
    else gone.add(id);
    drawOverlay.set(id, piece?.drawn ?? undefined);
  }
  const fresh = [...set.keys()].filter((id) => !from.edgePts.has(id)).sort((a, b) => a - b);
  // T-4284: a copy with the patch's edges set and taken out, when its new edges come after the rest in id order (the
  // model gives an edge a new id above every other), else made in id order
  let pts: Map<number, Float32Array>;
  if (!fresh.length || fresh[0] > lastId(from.edgePts)) {
    pts = new Map(from.edgePts);
    for (const id of gone) pts.delete(id);
    for (const [id, p] of set) if (from.edgePts.has(id)) pts.set(id, p);
    for (const id of fresh) pts.set(id, set.get(id)!);
  } else {
    pts = new Map<number, Float32Array>();
    let f = 0;
    for (const [id, p] of from.edgePts) {
      while (f < fresh.length && fresh[f] < id) { pts.set(fresh[f], set.get(fresh[f])!); f++; }
      if (gone.has(id)) continue;
      pts.set(id, set.get(id) ?? p);
    }
    for (; f < fresh.length; f++) pts.set(fresh[f], set.get(fresh[f])!);
  }
  if (fresh.length) lastIds.set(pts, Math.max(lastId(from.edgePts), fresh[fresh.length - 1]));
  else if (lastIds.has(from.edgePts)) lastIds.set(pts, lastIds.get(from.edgePts)!);
  const edgeDraw = drawOverlay.size ? new DrawMap(drawn.edgeDraw, drawOverlay) : drawn.edgeDraw;
  const v: NetworkBuffers = { ...from, edgePts: pts, edgeDraw };
  // (the snap grid laid over by the edges the patches set or took out: worked out on first use)
  edgesNear(from, 0, 0, 1);
  carryEdgeGrid(from, v, false, [...set.keys(), ...gone]);
  view = v;
}
