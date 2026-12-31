// The world as one place (T-1110): the sum of every city the player has a station in that has a
// demand view, read by the top bar when the map is zoomed far out.

import { signal } from "@preact/signals";
import { cityDemandViews } from "./demand";
import { hashView, zoneCountry, type CityId } from "./cities";
import { sumModes } from "./bareSplits";
import { isActive } from "./inactiveCities";
import { stationZone } from "./listScope";
import { busStopsById, world } from "./world";
import type { ModeSplit, WorldView } from "./types";
import type { SplitRides } from "./splitTip";

/** Below this map zoom (a country or a few regions on screen) the top bar names the world, not a city
 * (T-1865: Anita, 4x the scale further in than before). */
export const WORLD_ZOOM = 7;

/** The map is zoomed out past `WORLD_ZOOM`; set by map/zoneFocus.ts. */
export const worldView = signal((() => { const v = hashView(); return !!v && v.zoom < WORLD_ZOOM; })());

export { sumModes } from "./bareSplits";

/** T-1301: the world's rides a day by every mode the split counts (train, walking, driving, the
 * last holding buses and the rest), fixed, so the world's train share is of all of them: 8.2
 * billion people (UN World Population Prospects 2024, for 2025) at 3 rides a person a day
 * (household travel surveys mostly find 2.5 to 4 trips a person a day), rounded to 25 billion. */
export const WORLD_PEOPLE = 8.2e9;
export const RIDES_PER_PERSON = 3;
export const WORLD_RIDES = 25e9;

/** The world's split: train rides over `WORLD_RIDES`, the rest walking and driving in the
 * proportions of the cities' own. */
export function worldSplit(rides: SplitRides): ModeSplit {
  const train = Math.min(100, (100 * rides.train) / WORLD_RIDES);
  const none = rides.none ?? 0, rest = rides.walk + rides.drive + none;
  return rest > 0
    ? { train, walk: ((100 - train) * rides.walk) / rest, drive: ((100 - train) * rides.drive) / rest, none: ((100 - train) * none) / rest }
    : { train, walk: 0, drive: 100 - train };
}

/** A share in percent to two significant figures under 1% ("0.43%", "0.043%"), else one decimal. */
export function smallPct(v: number): string {
  if (v >= 1 || v <= 0) return v.toFixed(1) + "%";
  return v.toFixed(Math.min(6, 1 - Math.floor(Math.log10(v)))) + "%";
}

/** T-4607: every city with a built stop of any kind (a station, or a bus stop, tram stop, ferry landing: whatever the
 * world's stops hold), and how many built stations it has (0 where only bus stops stand). The one rule for "built":
 * the Cities tab, the city panel, the top bar, the achievements and the realms all read it. */
export function builtCitiesOf(w: WorldView | null | undefined): Map<CityId, number> {
  const built = new Map<CityId, number>();
  if (!w) return built;
  for (const s of w.save.stations) {
    if (!s.built) continue;
    const z = stationZone(s);
    if (z) built.set(z, (built.get(z) ?? 0) + 1);
  }
  for (const s of busStopsById(w).values()) {
    if (!s.built) continue;
    const z = stationZone(s);
    if (z && !built.has(z)) built.set(z, 0);
  }
  return built;
}

export const builtCities = () => builtCitiesOf(world.value);

/** T-7505: the built cities people travel in: the world's figures and the achievements count these. */
export const activeBuiltOf = (w: WorldView | null | undefined): Map<CityId, number> => new Map([...builtCitiesOf(w)].filter(([id]) => isActive(id)));

/** T-4631: the built cities by country (ISO code), in a place with no country left out. */
export function builtCountries(): Map<string, CityId[]> {
  const out = new Map<string, CityId[]>();
  for (const id of builtCities().keys()) {
    const cc = zoneCountry(id);
    if (!cc) continue;
    const list = out.get(cc);
    if (list) list.push(id); else out.set(cc, [id]);
  }
  return out;
}

/** The world's figures for the top bar: the sums over `activeBuiltOf` with the day's demand views
 * (`citySplit` their own split), the world's split from them, those cities (`ids`, for anything else the bar sums)
 * and the counts the name's hover gives. */
export function worldTotals() {
  const built = activeBuiltOf(world.value), views = cityDemandViews.value;
  let stations = 0;
  for (const n of built.values()) stations += n;
  const ids = [...built.keys()];
  const sum = sumModes(ids.map((id) => views.get(id)));
  return { ids, cities: ids.length, stations, split: sum ? worldSplit(sum.rides) : null, citySplit: sum?.split ?? null, rides: sum?.rides ?? null };
}
