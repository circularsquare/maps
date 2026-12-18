// Each thread invalidates stand-ins on every boundary batch, but only wakes network readers if one used a stand-in.
// T-404: a zone's boundary is fetched only when a place asked about lies near its registry box;
// until every zone that could hold the place is in, the answer falls back to the nearest centre, so it never flips
// as boundaries arrive one by one.

import { cityWithin, zonesTouching, ZONE_REACH_M, type CityId } from "./cities";
import { M_PER_DEG } from "./frame";
import type { StationInput } from "./types";
import { atZero, distanceTo, footprintOf, loadFootprints, onFootprintForgotten, type Footprint } from "../workers/cityReach";

let landed = 0, arrivals = 0;
let networkStandIn = false;
const boundaries: (() => void)[] = [];
export function onBoundaries(f: () => void) { boundaries.push(f); }

const heard: ((n: number) => void)[] = [];
/** Network caches can keep their answers while this is the same. */
export const zonesIn = () => arrivals;
export function onZonesIn(f: (n: number) => void) { heard.push(f); }

const asked = new Set<CityId>();
/** T-884: coalesce arrivals across many small zones such as Japan's prefectures. */
let bumpTimer: ReturnType<typeof setTimeout> | 0 = 0;
const bumpLoaded = () => {
  if (bumpTimer) return;
  bumpTimer = setTimeout(() => {
    bumpTimer = 0;
    landed++;
    for (const f of boundaries) f();
    if (!networkStandIn) return;
    networkStandIn = false;
    arrivals++;
    for (const f of heard) f(arrivals);
  }, 250);
};
// T-2478: a failed boundary forgotten is asked for again by the next placing, which the bump starts
onFootprintForgotten((id) => { asked.delete(id); bumpLoaded(); });

/** The footprints of `ids`, or null (and they are fetched) while any is not in. Failed ones are left out. */
export function footprintsOf(ids: CityId[]): Footprint[] | null {
  const missing = ids.filter((id) => footprintOf(id) === undefined);
  if (missing.length) {
    const fresh = missing.filter((id) => !asked.has(id));
    for (const id of fresh) asked.add(id);
    if (fresh.length) {
      void loadFootprints(fresh).then(bumpLoaded);
    }
    return null;
  }
  return ids.map((id) => footprintOf(id)).filter((f): f is Footprint => !!f);
}

/** The zones whose boundary (lon, lat) can be within `ZONE_REACH_M` of: their boxes say. */
export function around(lon: number, lat: number): CityId[] {
  return zonesTouching(lon, lat, lon, lat, ZONE_REACH_M).map((c) => c.id);
}

/** T-6525: invalidate cached stand-in answers right away (after `loadFootprints` finishes) while keeping settled entries. */
export function flushZonesIn() {
  landed++;
  arrivals++;
}

/** T-6525: true when any boundary that could hold (lon, lat) is missing or failed (so `placeAt` used a stand-in). */
export function zoneUnsettled(lon: number, lat: number): boolean {
  return around(lon, lat).some((id) => !footprintOf(id));
}

export function nearestZone(fs: Footprint[], lon: number, lat: number): { id: CityId; d: number } | null {
  // T-1348: the first zone at distance 0 wins (none before it can, and the walk below stops there),
  // so look for it before measuring any distance
  for (const f of fs) if (atZero(f, lon, lat)) return { id: f.id, d: 0 };
  let best: CityId | null = null, bestD = Infinity;
  // T-348: a zone whose bounding box is no nearer than the best so far cannot win, so its outline
  // is not walked (with a millimetre to spare for rounding, so the answer is exactly the full walk's)
  const kx = M_PER_DEG * Math.cos((lat * Math.PI) / 180);
  for (const f of fs) {
    const [w, s, e, n] = f.bbox;
    if (Math.hypot(Math.max(0, w - lon, lon - e) * kx, Math.max(0, s - lat, lat - n) * M_PER_DEG) > bestD + 1e-3) continue;
    const d = distanceTo(f, lon, lat);
    if (d < bestD) (bestD = d), (best = f.id);
    if (d === 0) break;
  }
  return best ? { id: best, d: bestD } : null;
}

/** T-318: the zone (lon, lat) is in or within `ZONE_REACH_M` of its boundary; null over dead space.
 * Until the boundaries near it are in, the nearest centre within `CENTRE_REACH_M`. The one answer
 * to "which region is the view in" (the top bar's name, what loads, T-309's local time). */
export function placeAt(lon: number, lat: number, view = false): CityId | null {
  const key = lon * 1e3 + lat;
  let hit = placed.get(key);
  if (!hit || hit.lon !== lon || hit.lat !== lat || (hit.at >= 0 && hit.at !== landed)) {
    hit = resolvePlace(lon, lat);
    if (placed.size >= 50_000) placed.clear();
    placed.set(key, hit);
  }
  // The view may have cached this stand-in before a station asked for it.
  if (!view && hit.at >= 0) networkStandIn = true;
  return hit.id;
}

function resolvePlace(lon: number, lat: number) {
  const ids = around(lon, lat);
  const fs = ids.length ? footprintsOf(ids) : [];
  // T-2478: a boundary that failed may be the place's own: the centre's answer stands in until it is in
  const failed = !!fs && ids.some((id) => footprintOf(id) === null);
  const near = fs && (() => { const z = nearestZone(fs, lon, lat); return z && z.d <= ZONE_REACH_M ? z.id : null; })();
  const id = !ids.length ? null : !fs || (failed && !near) ? cityWithin(lon, lat) : near;
  return { lon, lat, id, at: fs && !failed ? -1 : landed };
}
/** T-884: places asked before, for good once every nearby boundary was in (footprints are fetched
 * once, so no later one changes the answer), else until the next boundaries arrive (`at`). Placing
 * every station and track edge on each money update, walking Japan's prefecture coastlines, froze the
 * page for over a minute while a game loaded. */
const placed = new Map<number, { lon: number; lat: number; id: CityId | null; at: number }>();

let cacheAt = -1;
const places = new Map<string, { lng: number; lat: number; zone: CityId | null }>();
/** The place a station is in, remembered while the zone boundaries are the same. */
export function stationZone(s: Pick<StationInput, "id" | "lng" | "lat">): CityId | null {
  if (cacheAt !== arrivals) { places.clear(); cacheAt = arrivals; }
  const c = places.get(s.id);
  if (c && c.lng === s.lng && c.lat === s.lat) return c.zone;
  const zone = placeAt(s.lng, s.lat);
  places.set(s.id, { lng: s.lng, lat: s.lat, zone });
  return zone;
}
