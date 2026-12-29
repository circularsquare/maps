// Words for places on the network, for the inspectors (T-031): the station a stretch of track
// leads to, a compass direction, the station nearest a point. Pack metres, y north.

import { t } from "../i18n";
import { stationsByNum, world } from "./world";
import { groundDist } from "./coords";
import { spotName } from "./capacityKinds";
import type { Vehicle } from "./vehicle";

export function limitWhat(kind: number, node: number, x: number, y: number, vehicle: Vehicle): string {
  const w = world.value;
  const station = node >= 0 && w ? stationsByNum(w).get(node) : undefined;
  const name = (station ?? nearestStation(x, y))?.name ?? "";
  return spotName(kind, name, vehicle);
}

const COMPASS = ["east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast"];

export function compass(dx: number, dy: number): string {
  const a = Math.atan2(dy, dx);
  return COMPASS[(Math.round(a / (Math.PI / 4)) + 8) % 8];
}

/** `compass` as the player reads it; `compass` itself is for saved (English) names. */
export const compassWord = (dx: number, dy: number): string => t("places.compass", { way: compass(dx, dy) });

/** The station nearest a point, or null. */
export function nearestStation(x: number, y: number, stations = world.value?.save.stations ?? []) {
  let best: { id: string; name: string; d: number; lng: number; lat: number } | null = null;
  for (const s of stations) {
    const d = groundDist(s.x, s.y, x, y);
    if (!best || d < best.d) best = { id: s.id, name: s.name, d, lng: s.lng, lat: s.lat };
  }
  return best;
}

/** T-865: the name of the station nearest a point within `within` metres, else "". */
export const nameWithin = (s: ReturnType<typeof nearestStation>, within = 3000) => s && s.d <= within ? s.name : "";
export const stationNameNear = (x: number, y: number, within?: number) => nameWithin(nearestStation(x, y), within);

/** The first station along track leaving a node by edge `edge` (from its end `end`, 0 = a),
 * carrying on through plain nodes; null if the track ends or splits first. */
export function stationTowards(edge: number, end: number): string | null {
  const w = world.value;
  if (!w) return null;
  const byNode = new Map<number, number[]>();
  for (const e of w.edges) for (const n of [e.a, e.b]) byNode.set(n, [...(byNode.get(n) ?? []), e.id]);
  const byNum = stationsByNum(w);
  let e = w.edges.find((x) => x.id === edge);
  let from = e ? (end === 0 ? e.a : e.b) : -1;
  for (let k = 0; e && k < 200; k++) {
    const next = e.a === from ? e.b : e.a;
    const name = byNum.get(next)?.name;
    if (name) return name;
    const others = (byNode.get(next) ?? []).filter((x) => x !== e!.id);
    if (others.length !== 1) return null;
    from = next;
    e = w.edges.find((x) => x.id === others[0]);
  }
  return null;
}
