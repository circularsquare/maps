import { computed } from "@preact/signals";
import { bpPicked, onlyOneKind } from "../game/blueprintPick";
import { lngLatToPack } from "../game/coords";
import { SPLIT_ROOM } from "../game/trackSpecs";
import { edgeOf } from "../game/worldDiff";
import { tool } from "../game/ui";
import { edit } from "../game/world";
import { clickWorld } from "./clickMap";
import { kAtY, toLngLat } from "./geo";
import { packPtsToLocal, plannedNodeLocal } from "./movePlan";
import { preferredTrackAt } from "./pick";
import { fractionAlong } from "./stationSnap";
import type { Tools } from "./tools";
import { nearestPoint, slotLines } from "./trackStrokes";

const picked = computed(() => new Set(bpPicked.value.edges));

export function pointHover(tk: Tools, px: number, py: number) {
  const edge = preferredTrackAt(tk.overlay, px, py, picked.peek());
  if (edge < 0) return null;
  const here = tk.overlay.screenToLocal(px, py);
  if (!here) return null;
  const world = clickWorld();
  const plan = world?.movePlan?.edges.get(edge);
  const pts = plan ? packPtsToLocal(plan.pts) : tk.pickNet?.edgePts.get(edge);
  if (!pts || pts.length < 6) return null;
  // A planned corner belongs to the planned alignment. Else match the handle between the outer rails.
  const lines = plan ? [pts] : slotLines(pts, { id: edge });
  if (!lines.length) return null;
  const a = nearestPoint(lines[0], here[0], here[1]);
  const b = lines.length === 1 ? a : nearestPoint(lines[lines.length - 1], here[0], here[1]);
  let lx = (a[0] + b[0]) / 2, ly = (a[1] + b[1]) / 2;
  const piece = world && edgeOf(world, edge);
  if (world && piece) {
    const at = fractionAlong(pts, lx, ly);
    let length = piece.lengthM;
    if (plan) {
      length = 0;
      for (let k = 3; k < pts.length; k += 3) {
        length += Math.hypot(pts[k] - pts[k - 3], pts[k + 1] - pts[k - 2]) / kAtY(pts[k + 1]);
      }
    }
    let best = SPLIT_ROOM;
    const consider = (x: number, y: number, fraction: number) => {
      const distance = Math.abs(at - fraction) * length;
      if (distance < best) [best, lx, ly] = [distance, x, y];
    };
    consider(pts[0], pts[1], 0);
    for (const id of piece.plannedJoints ?? []) {
      const node = world.nodes.get(id);
      if (!node) continue;
      const [x, y] = plannedNodeLocal(world.movePlan, id, node);
      consider(x, y, fractionAlong(pts, x, y));
    }
    consider(pts[pts.length - 3], pts[pts.length - 2], 1);
  }
  return { edge, lx, ly };
}

export async function pointClick(tk: Tools, x: number, y: number) {
  const mode = tool.peek();
  const spot = pointHover(tk, x, y);
  if (!spot) return;
  const result = await edit({ op: "addPoint", edge: spot.edge, ...lngLatToPack(...toLngLat(spot.lx, spot.ly)) });
  if (result.ok && tool.peek() === mode) {
    bpPicked.value = onlyOneKind({ edges: [spot.edge], stations: [] });
    if (mode === "point") tk.exitNow();
  }
}
