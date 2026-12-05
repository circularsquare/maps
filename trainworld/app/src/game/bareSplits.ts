// T-5451: the countries' sums with the regions that have no view at their trips with no rail: the
// average day's bare walk and no-trip permille of every region (local-splits.json, pipeline/zones.py)
// over its `localTrips`. Apart from worldTotals.ts so a test can load it without the game's UI.

import { signal } from "@preact/signals";
import { CITIES, cityById, type CityId } from "./cities";
import { patientFetch } from "../workers/patientFetch";
import type { DemandView } from "./demand";
import type { ModeSplit } from "./types";
import type { SplitRides } from "./splitTip";

/** A region's trips a day with no rail, by how they are made (the rest are by car). */
export interface BareLegs { all: number; walk: number; none: number }

/** The mode split of the cities' trips added up, in rides a day: null until one has a view. `train`
 * of `rides` is also the train rides a day. `bare` adds regions with no view at their trips with no rail. */
export function sumModes(views: Iterable<DemandView | undefined>, bare: Iterable<BareLegs> = []): { split: ModeSplit; rides: SplitRides } | null {
  let all = 0, train = 0, walk = 0, drive = 0, none = 0, seen = false;
  for (const b of bare) {
    seen = true;
    all += b.all; walk += b.walk; none += b.none; drive += b.all - b.walk - b.none;
  }
  for (const v of views) {
    if (!v) continue;
    const a = v.tripsPerDay;
    seen = true;
    all += a; train += v.railTripsPerDay; walk += a * v.split.walk / 100; drive += a * v.split.drive / 100; none += a * (v.split.none ?? 0) / 100;
  }
  if (!seen || all <= 0) return null;
  return { split: { train: 100 * train / all, walk: 100 * walk / all, drive: 100 * drive / all, none: 100 * none / all }, rides: { all, train, walk, drive, none } };
}

let splits: Map<string, [number, number]> | null = null;
let splitsLoading: Promise<void> | null = null;
/** True once `local-splits.json` is in (or known not to come). */
export const localSplitsReady = signal(false);

/** Fetch the file once, when the countries list first needs it. A missing file (not generated yet) leaves the sums to the built regions. */
export function loadLocalSplits() {
  splitsLoading ??= patientFetch(new URL("./local-splits.json", import.meta.url).href)
    .then((r) => (r.ok ? r.json() : null))
    .catch(() => null)
    .then((j: Record<string, [number, number]> | null) => setLocalSplits(j));
}
export function setLocalSplits(j: Record<string, [number, number]> | null) {
  splits = j && typeof j === "object" ? new Map(Object.entries(j)) : null;
  localSplitsReady.value = true;
}

/** A region's trips a day with no rail, null until its split is known. */
export function baselineLegs(id: CityId): BareLegs | null {
  const sp = splits?.get(id), all = cityById(id).localTrips;
  return sp && all ? { all, walk: all * sp[0] / 1000, none: all * sp[1] / 1000 } : null;
}

/** Every city and zone of a country (ISO code), built or not; a place with no country is left out. */
export const countryCities = (cc: string): CityId[] => CITIES.filter((c) => c.country === cc).map((c) => c.id);

/** The baselines of the countries' regions that `have` (built, or with a view) does not cover. */
export function unbuiltBaselines(ccs: Iterable<string>, have: (id: CityId) => boolean): BareLegs[] {
  loadLocalSplits();
  void localSplitsReady.value; // re-render when it arrives
  const out: BareLegs[] = [];
  for (const cc of ccs) for (const id of countryCities(cc)) {
    const b = have(id) ? null : baselineLegs(id);
    if (b) out.push(b);
  }
  return out;
}

/** The sums over `ids` (built) and the `countries`' other regions: one with a view (a bare one, opened
 * without being built) counts by that view, one with none by its baseline, a built one without a view yet by neither. */
export function countryModes(ids: CityId[], views: ReadonlyMap<CityId, DemandView>, built: ReadonlyMap<CityId, unknown>, countries: string[]) {
  const counted = new Set(ids), bareViews: (DemandView | undefined)[] = [];
  for (const cc of countries) for (const id of countryCities(cc)) {
    if (!counted.has(id) && !built.has(id) && views.has(id)) bareViews.push(views.get(id));
  }
  return sumModes([...ids.map((id) => views.get(id)), ...bareViews], unbuiltBaselines(countries, (id) => counted.has(id) || views.has(id) || built.has(id)));
}
