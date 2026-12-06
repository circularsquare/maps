// The zone under the view and the zones beside it (T-276, docs/zones.md 6). Every registry entry
// is a zone, a city or not (`kind`); the focused zone is the one whose boundary holds the view's
// centre or lies within reach of it (`placeAt`, game/zonePlace.ts; none over dead space, T-318); up to NEARBY more
// zones whose boundaries are on screen show their own bubbles beside the focused zone's (map/commuterView.ts), and the
// demand pool opens them (workers/demandClient.ts).

import { signal } from "@preact/signals";
import { cityNear, hashView, zonesTouching, type CityId } from "./cities";
import { perfOff } from "../perfFlags";
import { distanceTo, footprintOf, touchesBox, type Footprint } from "../workers/cityReach";
import { around, footprintsOf, nearestZone, onZonesIn, zonesIn } from "./zonePlace";

export { placeAt } from "./zonePlace";

/** Zones beside the focused one that show their bubbles, at most this many. */
export const NEARBY = 3;

/** The zones beside the focused one with their bubbles drawn, nearest first (never the focused one). */
export const nearbyZones = signal<CityId[]>([]);

/** T-871: zones load for viewing (their packs, their exact outlines) only above this zoom, one level
 * out from where their own bubbles show (`OVERVIEW_ZOOM`, map/intercityView.ts); further out the
 * overview's per-zone bubbles need no pack. */
export const ZONE_LOAD_ZOOM = perfOff("zoneZoom") ? -1 : 7.5;

/** The view is zoomed in past `ZONE_LOAD_ZOOM` (map/zoneFocus.ts sets it after each move). */
export const zonesLoadForView = signal((() => { const v = hashView(); return !v || v.zoom > ZONE_LOAD_ZOOM; })());

/** The page's `zonesIn`: bumped when boundaries arrive, so the caller can place the view again. */
export const zonesLoaded = signal(zonesIn());
onZonesIn((n) => { zonesLoaded.value = n; });

/** The zone whose boundary holds (lon, lat); else the nearest boundary within reach; else the
 * nearest centre. Always some zone, however far: for lookups that need one. A name or a load for
 * the place uses `placeAt`. */
export function zoneAt(lon: number, lat: number): CityId {
  const fs = footprintsOf(around(lon, lat));
  return (fs && nearestZone(fs, lon, lat)?.id) || cityNear(lon, lat);
}

/** Zones other than `focus` whose boundaries touch the box, nearest to (lon, lat) first, at most
 * NEARBY; zones whose boundaries are not in yet are left out until they arrive. Only zones `keep`
 * passes are asked about (T-975: none of a realm not shown has its boundary fetched). */
export function zonesInBox(focus: CityId, lon: number, lat: number, w: number, s: number, e: number, n: number, keep: (id: CityId) => boolean = () => true): CityId[] {
  const ids = zonesTouching(w, s, e, n).map((c) => c.id).filter((id) => id !== focus && keep(id));
  footprintsOf(ids);
  return ids
    .map((id) => footprintOf(id))
    .filter((f): f is Footprint => !!f && touchesBox(f, w, s, e, n))
    .map((f) => ({ id: f.id, d: distanceTo(f, lon, lat) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, NEARBY)
    .map((z) => z.id);
}
