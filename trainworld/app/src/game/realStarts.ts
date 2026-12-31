import { cityById, isCity, type CityId } from "./cities";
import networks from "./realNetworks.json";
import { tCountry } from "../i18n";
import { tPlace } from "../i18n/places";

/** The built networks. A region is in one of them only. */
export const REAL_STARTS = networks.map(row => ({ ...row, regions: row.regions ?? [row.start] }))
  .filter(row => row.regions.every(isCity));
export const REAL_REGIONS: CityId[] = REAL_STARTS.flatMap(row => row.regions);

const countries = REAL_STARTS.filter(row => row.country);

export function clickRegion(regions: CityId[], id: CityId) {
  if (!REAL_REGIONS.includes(id)) return regions;
  return regions.includes(id) ? regions.filter(other => other !== id) : [...regions, id];
}

/** Every built region: the picked ones keep their places, since the first is the start, then the sheet's own start. */
export function allRegions(regions: CityId[], start: CityId | null) {
  return [...new Set([...regions, ...REAL_REGIONS.filter(id => id === start), ...REAL_REGIONS])];
}

export function widerNetwork(regions: CityId[]) {
  return countries.find(row => row.regions.some(id => regions.includes(id)) && row.regions.some(id => !regions.includes(id)));
}

/** The networks to open for the picked regions, in the order picked. `drop`: a network's regions left out. `name`: what
 * its picked regions are called together. */
export function partsOf(regions: CityId[]) {
  const rows = new Set(regions.map(id => REAL_STARTS.find(row => row.regions.includes(id))!));
  return Array.from(rows, row => {
    const picked = row.regions.filter(id => regions.includes(id));
    return {
      row, drop: row.regions.filter(id => !regions.includes(id)),
      name: row.country && picked.length > 1 ? tCountry(row.country) : tPlace(picked[0], cityById(picked[0]).name),
    };
  });
}
export type RealPick = ReturnType<typeof partsOf>[number];

/** The network picked where it is a whole country and nothing else. */
export function countryAlone(regions: CityId[]) {
  const parts = partsOf(regions);
  return parts.length === 1 && parts[0].row.country && !parts[0].drop.length ? parts[0] : undefined;
}

export function pickNames(regions: CityId[]) {
  const full = countries.filter(row => row.regions.every(id => regions.includes(id)));
  const seen = new Set<CityId>();
  return regions.flatMap(id => {
    if (seen.has(id)) return [];
    const whole = full.find(row => row.regions.includes(id));
    if (!whole) return [{ name: tPlace(id, cityById(id).name), regions: [id] }];
    whole.regions.forEach(member => seen.add(member));
    return [{ name: tCountry(whole.country!), regions: whole.regions }];
  });
}
