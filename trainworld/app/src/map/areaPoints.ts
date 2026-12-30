import type { TrackEdge, WorldView } from "../game/types";
import { edgeOf, sameBuilt } from "../game/worldDiff";
import { insideBox, type Rect } from "./dragBox";
import { anchor } from "./geo";
import { nodeHandleLocal, plannedNodeLocal } from "./movePlan";
import type { NetworkBuffers } from "./networkTypes";
import type { Overlay } from "./overlay";
import { drawnNetworks } from "./trackStrokes";
import { edgeOff, hidden } from "./visibility";

// slotLines may read the edit shown at the click before the renderer gets its network.
function drawnKey(w: WorldView, net: NetworkBuffers | null) {
  return [w, net, ...drawnNetworks(), hidden.v, anchor().version] as const;
}

function currentDrawing(w: WorldView, net: NetworkBuffers | null) {
  const key = drawnKey(w, net);
  return (world: WorldView, drawn: NetworkBuffers | null) =>
    drawnKey(world, drawn).every((v, i) => key[i] === v);
}

export function areaPoints(w: WorldView, net: NetworkBuffers) {
  const index = new Map<number, number>();
  const ids = new Float64Array(w.nodes.size);
  const xy = new Float64Array(ids.length * 2);
  const pieces = new Float64Array(w.edges.length * 3);
  let end = 0;
  function point(id: number) {
    const known = index.get(id);
    if (known !== undefined) return known;
    const node = w.nodes.get(id);
    if (!node) return -1;
    const i = index.size;
    index.set(id, i);
    ids[i] = id;
    xy.set(nodeHandleLocal(w, net, id, node), i * 2);
    return i;
  }
  for (const e of w.edges) {
    if (edgeOff(e) || !net.edgePts.has(e.id)) continue;
    const a = point(e.a), b = point(e.b);
    if (a < 0 || b < 0) continue;
    pieces[end++] = e.id;
    pieces[end++] = a;
    pieces[end++] = b;
  }
  const inside = new Uint8Array(index.size);
  const p = new Float64Array(4);
  function within(r: Rect, overlay: Pick<Overlay, "toScreenInto">, stations: number[]) {
    for (let i = 0; i < inside.length; i++) {
      overlay.toScreenInto(xy[2 * i], xy[2 * i + 1], p, 0);
      inside[i] = +insideBox(r, p[0], p[1]);
    }
    const nodes = new Set(stations), edges: number[] = [];
    for (let i = 0; i < end; i += 3) {
      const a = pieces[i + 1], b = pieces[i + 2];
      if (!inside[a] || !inside[b]) continue;
      edges.push(pieces[i]);
      nodes.add(ids[a]);
      nodes.add(ids[b]);
    }
    return { edges, stations, nodes: [...nodes] };
  }
  return { current: currentDrawing(w, net), within };
}

// An independent walk for ?patch=check, including pieces that a stale visibility key could omit.
export function freshArea(w: WorldView, net: NetworkBuffers, r: Rect, overlay: Pick<Overlay, "toScreen">, stations: number[]) {
  const nodes = new Set(stations), edges: number[] = [];
  const inside = new Map<number, boolean>();
  function holds(id: number) {
    if (!inside.has(id)) {
      const node = w.nodes.get(id);
      inside.set(id, !!node && insideBox(r, ...overlay.toScreen(...nodeHandleLocal(w, net, id, node))));
    }
    return inside.get(id);
  }
  for (const e of w.edges) {
    if (edgeOff(e) || !holds(e.a) || !holds(e.b) || !net.edgePts.has(e.id)) continue;
    edges.push(e.id);
    nodes.add(e.a);
    nodes.add(e.b);
  }
  return { edges, stations, nodes: [...nodes] };
}

function pickedEdges(w: WorldView, nodes: number[], edges: number[]) {
  const byNode = new Map<number, TrackEdge[]>();
  for (const id of nodes) byNode.set(id, []);
  for (const id of edges) {
    const e = edgeOf(w, id);
    if (!e) continue;
    byNode.get(e.a)?.push(e);
    if (e.b !== e.a) byNode.get(e.b)?.push(e);
  }
  return byNode;
}

// Build once per check pass from the live pick, independently of the kept drawing.
export function freshPick(w: WorldView, net: NetworkBuffers | null, nodes: number[], edges: number[]) {
  const byNode = pickedEdges(w, nodes, edges);
  return {
    base(id: number, xy: Float64Array) {
      if (!sameBuilt([xy[0], xy[1]], plannedNodeLocal(w.movePlan, id, w.nodes.get(id)!)))
        console.error("T-8364 check: stale pick base", id);
    },
    handle(id: number, xy: Float64Array) {
      if (!sameBuilt([xy[2], xy[3]], nodeHandleLocal(w, net, id, w.nodes.get(id)!, byNode.get(id))))
        console.error("T-8364 check: stale pick handle", id);
    },
  };
}

export function pickPoints(w: WorldView, net: NetworkBuffers | null, nodes: number[], edges: number[]) {
  const byNode = pickedEdges(w, nodes, edges);
  // The base alone can rule out off-screen nodes. Most of a large pick may never need a handle.
  const points = new Map<number, Float64Array>();
  function base(id: number) {
    let xy = points.get(id);
    if (!xy) {
      xy = Float64Array.of(...plannedNodeLocal(w.movePlan, id, w.nodes.get(id)!), NaN, NaN);
      points.set(id, xy);
    }
    return xy;
  }
  function handle(id: number) {
    const xy = points.get(id)!;
    if (Number.isNaN(xy[2])) xy.set(nodeHandleLocal(w, net, id, w.nodes.get(id)!, byNode.get(id)), 2);
    return xy;
  }
  return { current: currentDrawing(w, net), base, handle };
}
