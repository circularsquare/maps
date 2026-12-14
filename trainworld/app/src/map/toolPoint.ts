import { computed } from "@preact/signals";
import type { MapMouseEvent } from "maplibre-gl";
import { bpPicked, onlyOneKind } from "../game/blueprintPick";
import { lngLatToPack } from "../game/coords";
import { tool } from "../game/ui";
import { edit } from "../game/world";
import { clickWorld } from "./clickMap";
import { toLngLat } from "./geo";
import { packPtsToLocal } from "./movePlan";
import { preferredTrackAt } from "./pick";
import type { Tools } from "./tools";
import { nearestPoint, slotLines } from "./trackStrokes";

const picked = computed(() => new Set(bpPicked.value.edges));

export function pointHover(tk: Tools, px: number, py: number) {
  const edge = preferredTrackAt(tk.overlay, px, py, picked.peek());
  if (edge < 0) return null;
  const here = tk.overlay.screenToLocal(px, py);
  if (!here) return null;
  const plan = clickWorld()?.movePlan?.edges.get(edge);
  const pts = plan ? packPtsToLocal(plan.pts) : tk.pickNet?.edgePts.get(edge);
  if (!pts || pts.length < 6) return null;
  // A planned corner belongs to the planned alignment. Else match the handle between the outer rails.
  const lines = plan ? [pts] : slotLines(pts, { id: edge });
  if (!lines.length) return null;
  const a = nearestPoint(lines[0], here[0], here[1]);
  const b = lines.length === 1 ? a : nearestPoint(lines[lines.length - 1], here[0], here[1]);
  return { edge, lx: (a[0] + b[0]) / 2, ly: (a[1] + b[1]) / 2 };
}

export async function pointClick(tk: Tools, e: MapMouseEvent) {
  const spot = pointHover(tk, e.point.x, e.point.y);
  if (!spot) return;
  const result = await edit({ op: "addPoint", edge: spot.edge, ...lngLatToPack(...toLngLat(spot.lx, spot.ly)) });
  if (result.ok && tool.peek() === "point") {
    bpPicked.value = onlyOneKind({ edges: [spot.edge], stations: [] });
    tk.exitNow();
  }
}
