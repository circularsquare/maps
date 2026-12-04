// T-2200 (notes/T-2200.md; docs/ui-panels.md "Achievements"): named crossings — real straits, Alpine
// passes and the Darién Gap, hidden until a running rail line crosses one. Each crossing is a gate polyline in
// [lng, lat] along the strait's water channel or the pass's crest, so a coastal line on either side
// never touches it while any line crossing between the two sides intersects a gate segment.

import type { TrackEdge, TrackNode } from "./types";

export type CrossingId =
  | "dover" | "fehmarn" | "oresund" | "helsinkiTallinn" | "irishSea"
  | "gotthard" | "brenner" | "messina" | "gibraltar" | "bosporus"
  | "tsugaru" | "kanmon" | "seto" | "koreaStrait" | "bohai"
  | "qiongzhou" | "taiwanStrait" | "sunda" | "malacca" | "palk"
  | "hormuz" | "babElMandeb" | "cookStrait" | "bassStrait"
  | "floridaStrait" | "darienGap";

export interface Crossing {
  id: CrossingId;
  /** [lng, lat] points along the crossing's axis (in water for straits, on the crest for passes, on the border for the Darién Gap). */
  gate: readonly (readonly [number, number])[];
}

export const CROSSINGS: readonly Crossing[] = [
  // Europe
  { id: "dover", gate: [[0.9, 50.55], [2.1, 51.4]] },
  { id: "fehmarn", gate: [[10.75, 54.72], [11.75, 54.45]] },
  { id: "oresund", gate: [[12.64, 56.1], [12.78, 55.4]] },
  { id: "helsinkiTallinn", gate: [[23.5, 59.65], [26.2, 59.9]] },
  { id: "irishSea", gate: [[-5.55, 55.15], [-5.7, 51.8]] },
  { id: "gotthard", gate: [[8.3, 46.53], [9.15, 46.58]] },
  { id: "brenner", gate: [[10.85, 46.96], [12.15, 47.03]] },
  { id: "messina", gate: [[15.54, 37.95], [15.6, 38.235], [15.69, 38.285]] },
  { id: "gibraltar", gate: [[-6.05, 35.85], [-5.2, 36.0]] },
  // Eurasia and Middle East
  { id: "bosporus", gate: [[29.125, 41.22], [29.061, 41.091], [29.033, 41.045], [28.998, 41.0], [28.97, 40.95]] },
  { id: "hormuz", gate: [[55.5, 26.3], [56.35, 26.65], [57.0, 26.1]] },
  { id: "babElMandeb", gate: [[43.0, 13.0], [43.55, 12.25]] },
  // East, Southeast and South Asia
  { id: "tsugaru", gate: [[140.0, 41.3], [140.55, 41.5], [141.3, 41.72]] },
  { id: "kanmon", gate: [[130.85, 33.9], [130.935, 33.935], [130.962, 33.962], [131.04, 33.98]] },
  { id: "seto", gate: [[132.4, 33.95], [133.82, 34.38], [134.65, 34.24], [135.0, 34.05]] },
  { id: "koreaStrait", gate: [[128.2, 34.35], [130.2, 35.4]] },
  { id: "bohai", gate: [[120.1, 38.3], [122.0, 38.25]] },
  { id: "qiongzhou", gate: [[109.6, 20.12], [110.8, 20.15]] },
  { id: "taiwanStrait", gate: [[118.8, 22.8], [120.6, 25.8]] },
  { id: "sunda", gate: [[105.35, -6.45], [106.15, -5.65]] },
  { id: "malacca", gate: [[100.3, 3.3], [102.0, 1.85], [104.2, 1.22]] },
  { id: "palk", gate: [[79.45, 8.7], [79.95, 9.8]] },
  // Oceania and Americas
  { id: "cookStrait", gate: [[174.15, -40.8], [174.75, -41.75]] },
  { id: "bassStrait", gate: [[143.8, -39.9], [148.5, -40.0]] },
  { id: "floridaStrait", gate: [[-83.2, 23.6], [-79.8, 24.3]] },
  // The Panama–Colombia land border, Cabo Tiburón (between Puerto Obaldía and Sapzurro) to Punta Ardita (between
  // Jaqué and Juradó), each end run a few km out to sea so a coastal line crossing the border meets it too.
  { id: "darienGap", gate: [[-77.33, 8.8], [-77.367, 8.683], [-77.38, 8.6], [-77.4, 8.45], [-77.35, 8.2], [-77.3, 8.0], [-77.35, 7.85], [-77.6, 7.55], [-77.89, 7.21], [-77.98, 7.1]] },
  // The Bering Strait ([[-168.6, 66.5], [-169.3, 65.1]]) waits until a line's path can cross 180° longitude.
];

interface GateBox {
  id: CrossingId;
  gate: readonly (readonly [number, number])[];
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

const GATES: readonly GateBox[] = CROSSINGS.map((c) => {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of c.gate) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  return { id: c.id, gate: c.gate, minX, minY, maxX, maxY };
});

function orient(ax: number, ay: number, bx: number, by: number, px: number, py: number): number {
  return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

function onSegment(ax: number, ay: number, bx: number, by: number, px: number, py: number): boolean {
  return px >= Math.min(ax, bx) && px <= Math.max(ax, bx) && py >= Math.min(ay, by) && py <= Math.max(ay, by);
}

function segsIntersect(ax: number, ay: number, bx: number, by: number, cx: number, cy: number, dx: number, dy: number): boolean {
  const d1 = orient(cx, cy, dx, dy, ax, ay);
  const d2 = orient(cx, cy, dx, dy, bx, by);
  const d3 = orient(ax, ay, bx, by, cx, cy);
  const d4 = orient(ax, ay, bx, by, dx, dy);
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) return true;
  if (d1 === 0 && onSegment(cx, cy, dx, dy, ax, ay)) return true;
  if (d2 === 0 && onSegment(cx, cy, dx, dy, bx, by)) return true;
  if (d3 === 0 && onSegment(ax, ay, bx, by, cx, cy)) return true;
  if (d4 === 0 && onSegment(ax, ay, bx, by, dx, dy)) return true;
  return false;
}

function hitsGate(path: readonly number[], edgeById: ReadonlyMap<number, TrackEdge>, nodes: ReadonlyMap<number, TrackNode>, g: GateBox): boolean {
  const pts = g.gate;
  for (let i = 0; i < path.length; i++) {
    const e = edgeById.get(path[i] >> 1);
    if (!e) continue;
    const na = nodes.get(e.a), nb = nodes.get(e.b);
    if (!na || !nb) continue;
    const ax = na.lng, ay = na.lat, bx = nb.lng, by = nb.lat;
    if (Math.max(ax, bx) < g.minX || Math.min(ax, bx) > g.maxX || Math.max(ay, by) < g.minY || Math.min(ay, by) > g.maxY) continue;
    for (let k = 0; k < pts.length - 1; k++) {
      if (segsIntersect(ax, ay, bx, by, pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1])) return true;
    }
  }
  return false;
}

/** Named crossings whose gate a line's path intersects. */
export function crossingsOnPath(
  path: readonly number[],
  edgeById: ReadonlyMap<number, TrackEdge>,
  nodes: ReadonlyMap<number, TrackNode>,
): CrossingId[] {
  if (!path.length) return [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (let i = 0; i < path.length; i++) {
    const e = edgeById.get(path[i] >> 1);
    if (!e) continue;
    const na = nodes.get(e.a), nb = nodes.get(e.b);
    if (!na || !nb) continue;
    if (na.lng < minX) minX = na.lng;
    if (na.lng > maxX) maxX = na.lng;
    if (nb.lng < minX) minX = nb.lng;
    if (nb.lng > maxX) maxX = nb.lng;
    if (na.lat < minY) minY = na.lat;
    if (na.lat > maxY) maxY = na.lat;
    if (nb.lat < minY) minY = nb.lat;
    if (nb.lat > maxY) maxY = nb.lat;
  }
  if (minX === Infinity) return [];
  let hit: CrossingId[] | null = null;
  for (let i = 0; i < GATES.length; i++) {
    const g = GATES[i];
    if (maxX < g.minX || minX > g.maxX || maxY < g.minY || minY > g.maxY) continue;
    if (hitsGate(path, edgeById, nodes, g)) (hit ??= []).push(g.id);
  }
  return hit ?? [];
}
