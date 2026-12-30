// T-332: what the Lines and Stations tabs list. A toggle between the viewed place (`viewedZone`,
// T-318) and the whole world, and a sort by distance from the centre of the screen. A station is in
// a place when `placeAt` puts it there; a line when any of its stops is. Over dead space (no viewed
// place) the lists show the whole world. The centre is kept on move end, not every frame.

import { effect, signal } from "@preact/signals";
import { viewedZone, type CityId } from "./cities";
import { zonesLoaded } from "./zones";
import { stationZone } from "./zonePlace";
export { stationZone };
import { busStopsById, stopsById, world } from "./world";
import type { LineInput, StationInput } from "./types";
import { sideOf, worldDiff } from "./worldDiff";
import { metresBetween } from "./frame";

export type ListScope = "here" | "world";

/** T-1021: the world as the Lines and Stations tabs list it, a task after `world`: a big save's
 * first state and the tab's rows were one 700 ms task; apart, neither passes 300 ms. */
export const listWorld = signal(world.peek());
export const listStats = { lines: 0, lineRows: 0, stations: 0, stationRows: 0, stationBuilds: 0, stationSorts: 0 };
if (import.meta.env?.DEV && typeof window !== "undefined") (window as unknown as { twListStats: typeof listStats }).twListStats = listStats;

let lastMain = listWorld.peek();
let listSoon = false;
effect(() => {
  const w = world.value;
  const side = w && sideOf(w);
  const diff = w && worldDiff(side ?? lastMain, w);
  // A click has no step serial. The next state can look up changed ids only from the previous state.
  if (!side) lastMain = w;
  if (diff && !diff.lines.size && !diff.stations.size) return;
  if (listSoon) return;
  listSoon = true;
  setTimeout(() => { listSoon = false; listWorld.value = world.peek(); }, 0);
});
/** Which stations and lines the tabs list; kept while the page is open, like the sorts. */
export const listScope = signal<ListScope>("here");
/** The map's centre [lng, lat] as of the last move end (map/zoneFocus.ts). */
export const viewCentre = signal<[number, number] | null>(null);

/** The place to filter the lists to, or null for the whole world (chosen, nothing is modelled here,
 * or the viewed place has no lines yet: T-827). */
export function scopeZone(): CityId | null {
  const z = listScope.value === "here" ? viewedZone.value : null;
  return z && placeHasLines(z) ? z : null;
}

/** The viewed place has no lines, so "here" lists the whole world (T-827). */
export function scopeEmpty(): boolean {
  const z = viewedZone.value;
  return listScope.value === "here" && !!z && !placeHasLines(z);
}

/** Does any line stop in the place? A line with no stops yet is in none. */
function placeHasLines(zone: CityId): boolean {
  void zonesLoaded.value;
  const w = listWorld.value;
  if (!w) return false;
  const at = stopsById(w);
  return w.save.lines.some((l) => l.stops.some((id) => { const s = at.get(id); return !!s && stationZone(s) === zone; }));
}

/** Ground metres from the centre to a point (flat approximation; the list only needs the order). */
export function distFromCentre(lng: number, lat: number, c: [number, number]): number {
  return metresBetween(lng, lat, c[0], c[1]);
}

export interface ScopedLists {
  zone: CityId | null;
  stations: StationInput[];
  lines: LineInput[];
  stationDist: Map<string, number>;
  lineDist: Map<string, number>;
  total: { stations: number; lines: number };
}

interface ScopeCache {
  lines: readonly LineInput[];
  bus: ReadonlyMap<string, StationInput> | null;
  zone: CityId | null;
  zones: number;
  centre: [number, number] | null;
  keepId: string | null;
  result: ScopedLists;
}
// Keyed by stations array so a replaced save/world is never held alive after load or new game.
const scopeCache = new WeakMap<readonly StationInput[], Partial<Record<"line" | "station", ScopeCache>>>();

/** What a tab shows: the stations in the scope, each line with any stop in it, and each station's and
 * line's distance from the centre (a line's is its nearest stop's; null for a line with no stops).
 * A line with no stops, and the selected row, stay listed so nothing just made or opened vanishes.
 * Without `near` no distances, and the caller does not re-render as the view moves (T-1207). */
export function scopedLists(
  stations: readonly StationInput[],
  lines: readonly LineInput[],
  keepKind: "line" | "station",
  keepId: string | null,
  near = true,
): ScopedLists {
  const zones = zonesLoaded.value; // boundaries arriving re-place everything
  const zone = scopeZone();
  const c = near ? viewCentre.value : null;
  // T-1464: a bus line's other stops count for its place and distance, though they are no row
  const w = world.peek();
  const bus = w ? busStopsById(w) : null;
  const slot = scopeCache.get(stations);
  const prev = slot?.[keepKind];
  if (
    prev &&
    prev.lines === lines &&
    prev.bus === bus &&
    prev.zone === zone &&
    prev.zones === zones &&
    prev.keepId === keepId &&
    (prev.centre === c || (prev.centre !== null && c !== null && prev.centre[0] === c[0] && prev.centre[1] === c[1]))
  ) return prev.result;
  const byId = new Map(stations.map((s) => [s.id, s]));
  const dist = new Map<string, number>();
  for (const s of stations) if (c) dist.set(s.id, distFromCentre(s.lng, s.lat, c));
  if (bus) for (const [id, s] of bus) { byId.set(id, s); if (c) dist.set(id, distFromCentre(s.lng, s.lat, c)); }
  const inZone = (s: StationInput | undefined) => !!s && stationZone(s) === zone;
  const outStations = zone ? stations.filter((s) => inZone(s) || (keepKind === "station" && s.id === keepId)) : [...stations];
  const lineDist = new Map<string, number>();
  const outLines = lines.filter((l) => {
    let best = Infinity;
    for (const id of l.stops) best = Math.min(best, dist.get(id) ?? Infinity);
    if (best < Infinity) lineDist.set(l.id, best);
    return !zone || l.stops.length === 0 || (keepKind === "line" && l.id === keepId) || l.stops.some((id) => inZone(byId.get(id)));
  });
  const result: ScopedLists = { zone, stations: outStations, lines: outLines, stationDist: dist, lineDist, total: { stations: stations.length, lines: lines.length } };
  const nextSlot = slot ?? {};
  nextSlot[keepKind] = { lines, bus, zone, zones, centre: c, keepId, result };
  if (!slot) scopeCache.set(stations, nextSlot);
  return result;
}
