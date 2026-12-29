// Which track points have drag handles, and the handles besides the nodes (T-1869: both ends of a
// station's platform). map/endMarkers.ts draws them and map/nodeDrag.ts grabs them, both through
// here, so the mark drawn and the press that drags agree.

import { bpPicked, dragNodes, type BpPicked } from "../game/blueprintPick";
import type { WorldView } from "../game/types";
import { selection, tool } from "../game/ui";
import { world } from "../game/world";
import { edgeOf } from "../game/worldDiff";
import { isNodeInMovePlan, movePlanStationShapeOf } from "./movePlan";
import type { Overlay } from "./overlay";
import { shapePoints, PLATFORM_POINTS } from "./stationGeometry";
import { hidden } from "./visibility";

/** below this zoom no draggable point is marked (map/endMarkers.ts) or grabbed besides the nodes */
export const MARKS_ZOOM = 9;
/** a press this near a node, px, grabs it: the node drag, the pick's drag and the select tool's marks agree */
export const NODE_HIT_PX = 9;

/** The nodes of what is selected: a station, a junction, or the ends of the selected track. */
export function selectedNodes(): number[] {
  const s = selection.peek(), w = world.peek();
  if (s?.kind === "station") return [Number(s.station)];
  if (s?.kind === "junction") return [s.node];
  const e = s?.kind === "track" && w ? edgeOf(w, s.edge) : undefined;
  return !e ? [] : e.a === e.b ? [e.a] : [e.a, e.b];
}

let ofPick: { w: WorldView | null; pick: BpPicked | null; nodes: Set<number> } = { w: null, pick: null, nodes: new Set() };
/** The nodes a drag of a blueprint pick moves (several pieces picked have no one selection). */
function pickedNodes(): Set<number> {
  const w = world.peek(), p = bpPicked.peek();
  if (ofPick.w !== w || ofPick.pick !== p) ofPick = { w, pick: p, nodes: new Set(p.built ? [] : dragNodes(p)) };
  return ofPick.nodes;
}

/** Whether a node has drag handles. Only what is selected has them (T-5696: unselected blueprint was
 * dragged by accident); the track tool, where nothing is selected, has them on all blueprint (T-1811). */
export function handleRule(): (node: number, blueprint: boolean) => boolean {
  const sel = selectedNodes(), picked = pickedNodes(), placing = tool.peek() === "track";
  return (node, blueprint) => sel.includes(node) || (blueprint && (placing || picked.has(node)));
}

let movable = { version: -1, nodes: new Set<number>() };
/** The blueprint station nodes: no constructed track there and the station unbuilt. */
function movableStations(): Set<number> {
  const w = world.peek();
  if (!w) return movable.nodes;
  if (movable.version !== w.version) {
    const nodes = new Set<number>();
    for (const s of w.save.stations) if (!s.built && w.nodes.get(s.num)?.builtPorts === 0) nodes.add(s.num);
    movable = { version: w.version, nodes };
  }
  return movable.nodes;
}

/** Both ends of the platform of each station with handles (a built one only when it is selected, T-4864)
 * on screen (px), where stations are drawn as platforms (from STATION_BOX_ZOOM); at a dot both ends are the node. */
export function stationEnds(overlay: Overlay): { node: number; x: number; y: number }[] {
  const r = overlay.renderer, n = r.net, w = world.peek();
  if (!n || !w || !r.stationStyle.boxes || r.stationStyle.hidden) return [];
  const out: { node: number; x: number; y: number }[] = [];
  const ok = hidden.blueprints ? new Set<number>() : movableStations();
  // T-4864: a selected built rail/tram station can be slid along its track into MovePlan
  const sel = selection.peek();
  let selBuilt = -1;
  if (sel?.kind === "station") {
    const id = Number(sel.station);
    const nd = w.nodes.get(id);
    if (nd && nd.platform > 0 && !nd.bus && !nd.port && !nd.brtStation) selBuilt = id;
  }
  if (!ok.size && selBuilt < 0) return out;
  const handle = handleRule();
  const project = (x: number, y: number) => overlay.toScreen(x, y);
  const planIdx = new Map<number, number>();
  if (!hidden.blueprints && r.movePlanStSrc) {
    for (let j = 0; j < r.movePlanStIds.length; j++) planIdx.set(r.movePlanStIds[j], j);
  }
  for (let i = 0; i < n.stationCount; i++) {
    if (r.stationHidden(i)) continue;
    const node = Number(n.stationIds[i]);
    if (!(ok.has(node) && handle(node, true)) && node !== selBuilt) continue;
    const pj = isNodeInMovePlan(w.movePlan, node) ? planIdx.get(node) : undefined;
    const s = pj !== undefined && r.movePlanStSrc
      ? movePlanStationShapeOf(r.movePlanStSrc, pj, project, r.stationStyle)
      : r.stationShapeOf(i, project);
    if (s.dot > 0) continue;
    // the centre line's ends carried straight on to the box's flat ends (stationPath)
    const q = shapePoints(s), P = PLATFORM_POINTS;
    let total = 0;
    for (let k = 0; k + 1 < P; k++) total += Math.hypot(q[k * 2 + 2] - q[k * 2], q[k * 2 + 3] - q[k * 2 + 1]);
    const ext = s.halfLength - total / 2;
    for (const [k, j] of [[0, 1], [P - 1, P - 2]]) {
      const dx = q[k * 2] - q[j * 2], dy = q[k * 2 + 1] - q[j * 2 + 1], l = Math.hypot(dx, dy) || 1;
      const a = q[k * 2] + (dx / l) * ext, b = q[k * 2 + 1] + (dy / l) * ext;
      out.push({ node, x: s.x + a * s.ux + b * s.nx, y: s.y + a * s.uy + b * s.ny });
    }
  }
  return out;
}
