import type { AttractionPoints } from "./attractions";
import { complexTitle } from "./complexLead";
import { EARTH_R, metresBetween } from "./frame";
import type { TransitMode } from "./transitModes";
import type { StationInput } from "./types";

export const OCTUPLE = 8;

type Station = Pick<StationInput, "id" | "built" | "level" | "name" | "hub" | "lng" | "lat">;
type Group = { name: string; levels: Set<number>; lines: Set<string>; modes: Set<TransitMode> };

export function placeFeats<S extends Station, Z extends string>(
  stations: readonly S[], linesAt: ReadonlyMap<string, readonly { id: string }[]>,
  running: ReadonlyMap<string, TransitMode>, complexOf: ReadonlyMap<string, number>,
  zoneOf: (s: S) => Z | null,
  wanted = { stairs: true, grandCentral: true, everything: true, stationsWorld: true, tourist: true },
) {
  const groups = new Map<number | string, Group>(), counts = new Map<Z, number>(), served: S[] = [];
  let region: Z | undefined, count = 0;
  for (const s of stations) {
    if (!s.built) continue;
    let group: Group | undefined;
    if (wanted.stairs || wanted.grandCentral || wanted.everything) {
      const key = complexOf.get(s.id) ?? s.id;
      group = groups.get(key);
      if (!group) groups.set(key, group = { name: complexTitle(s), levels: new Set(), lines: new Set(), modes: new Set() });
      if (wanted.stairs) group.levels.add(Math.round(s.level));
    }
    let hasService = false;
    for (const { id } of linesAt.get(s.id) ?? []) {
      const mode = running.get(id);
      if (!mode) continue;
      if (wanted.grandCentral) group!.lines.add(id);
      if (wanted.everything) group!.modes.add(mode === "bus" || mode === "tram" || mode === "ferry" || mode === "cable" ? mode : "train");
      if (mode !== "bus") hasService = true;
      if (hasService && !wanted.grandCentral && !wanted.everything) break;
    }
    if (!hasService) continue;
    if (wanted.tourist) served.push(s);
    if (!wanted.stationsWorld) continue;
    const z = zoneOf(s);
    if (!z) continue;
    const n = (counts.get(z) ?? 0) + 1;
    counts.set(z, n);
    if (n > count) { count = n; region = z; }
  }
  let levels: Group | undefined, lines: Group | undefined, modes: Group | undefined;
  for (const g of groups.values()) {
    if (!levels || g.levels.size > levels.levels.size) levels = g;
    if (!lines || g.lines.size > lines.lines.size) lines = g;
    if (!modes || g.modes.size > modes.modes.size) modes = g;
  }
  return { served, region, count, levels, lines, modes };
}

const NEAR_M = 500;
const cell = NEAR_M / EARTH_R * 180 / Math.PI;
const rowOf = (lat: number) => Math.floor(lat / cell);
// Use the poleward edge so even the narrowest longitude cell spans the search radius.
const column = (row: number, lng: number) =>
  Math.floor(lng * Math.cos((Math.abs(row + 0.5) + 1) * NEAR_M / EARTH_R) / cell);
type Points = Pick<AttractionPoints, "n" | "lng" | "lat">;
const grids = new WeakMap<Points, Map<number, Map<number, number[]>>>();

export function attractionsNear(served: readonly Pick<Station, "lng" | "lat">[], points: Points, cap: number) {
  if (!served.length || !points.n) return 0;
  let grid = grids.get(points);
  if (!grid) {
    grids.set(points, grid = new Map());
    for (let i = 0; i < points.n; i++) {
      const y = rowOf(points.lat[i]), x = column(y, points.lng[i]);
      let row = grid.get(y);
      if (!row) grid.set(y, row = new Map());
      const ids = row.get(x);
      if (ids) ids.push(i);
      else row.set(x, [i]);
    }
  }
  const found = new Set<number>();
  for (const s of served) {
    const y = rowOf(s.lat);
    for (let j = y - 1; j <= y + 1; j++) {
      const row = grid.get(j);
      if (!row) continue;
      const x = column(j, s.lng);
      for (let k = x - 1; k <= x + 1; k++) {
        for (const i of row.get(k) ?? []) {
          if (metresBetween(s.lng, s.lat, points.lng[i], points.lat[i]) > NEAR_M) continue;
          found.add(i);
          if (found.size >= cap) return cap;
        }
      }
    }
  }
  return found.size;
}
