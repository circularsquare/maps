// T-7505: the cities the player made inactive (`SaveHeader.inactive`), the one owner of the list in each thread. It
// changes only while a game opens (docs/track-and-service.md 6.5). A line runs only if it is built and has no stop
// or track in an inactive city; an inactive city's people and stations take no part in trips, and what is built there costs nothing
// to keep.

import { signal } from "@preact/signals";
import type { CityId } from "./cities";
import { around, placeAt } from "./zonePlace";

// a signal, since the page looks at the map before a game's list arrives
const inactive = signal<ReadonlySet<CityId>>(new Set());

export function setInactive(ids: readonly CityId[]) { if (ids.length || inactive.peek().size) inactive.value = new Set(ids); }
/** The ids, in the list's order. */
export const inactiveCities = (): CityId[] => [...inactive.value];
export const isInactive = (id: CityId): boolean => inactive.value.has(id);
export const isActive = (id: CityId): boolean => !inactive.value.has(id);

/** The inactive city a place is in, or null. */
export function inactiveAt(lng: number, lat: number): CityId | null {
  // a place near none of them is never one's, whatever stands in for its city while outlines are missing
  if (!inactive.value.size || !around(lng, lat).some(isInactive)) return null;
  const id = placeAt(lng, lat);
  return id !== null && isInactive(id) ? id : null;
}

// What the page reports of its trip workers' cities (`SaveHeader.demandFine`, `demandBuilt`, `demandCosts`) never has the
// inactive ones. The save keeps theirs, so that a city made active again loads as finely, and is shared out between the
// workers as well, as before.

/** The save's last builds (`demandBuilt`) without the inactive cities: what the page is given, and reports until something
 * is built. An empty one would take one of the two places (`lodReset`). */
export const activeBuilds = (builds: readonly (readonly CityId[])[]): CityId[][] => builds.map((b) => b.filter(isActive)).filter((b) => b.length);

export function keepDemandFine(saved: { demandFine?: readonly CityId[]; demandBuilt?: readonly (readonly CityId[])[] }, zones: readonly CityId[], built: readonly (readonly CityId[])[]) {
  const was = saved.demandBuilt ?? [], older = was.flat().filter(isInactive);
  const same = (a: readonly (readonly CityId[])[], b: readonly (readonly CityId[])[]) =>
    a.length === b.length && a.every((ids, i) => ids.length === b[i].length && ids.every((id) => b[i].includes(id)));
  return {
    demandFine: [...zones, ...(saved.demandFine ?? []).filter(isInactive)],
    // a build since is later than any in an inactive city, and only two builds count
    demandBuilt: (same(activeBuilds(was), built) ? was.map((b) => [...b]) : [[...(built[0] ?? [])], [...(built[1] ?? []), ...older]]).filter((b) => b.length),
  };
}
export const keepDemandCosts = (saved: Record<string, number[]> | undefined, costs: Record<string, number[]>): Record<string, number[]> =>
  Object.fromEntries([...Object.entries(saved ?? {}).filter(([id]) => isInactive(id)), ...Object.entries(costs)]);
