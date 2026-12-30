import { cityById, isCity, type CityId } from "./cities";
import networks from "./realNetworks.json";
import { tCountry } from "../i18n";
import { tPlace } from "../i18n/places";

export const REAL_STARTS = networks.map(row => ({ ...row, regions: row.regions ?? [row.start] }))
  .filter(row => row.regions.every(isCity))
  .sort((a, b) => a.regions.length - b.regions.length);

const countries = REAL_STARTS.filter(row => row.country);

export function networkOf(regions: CityId[]) {
  return REAL_STARTS.find(row => row.regions.length === regions.length && row.regions.every(id => regions.includes(id)));
}

export function clickRegion(regions: CityId[], id: CityId) {
  const row = REAL_STARTS.find(network => network.regions.includes(id));
  if (!row) return regions;
  return networkOf(regions) === row ? [] : row.regions;
}

export function widerNetwork(regions: CityId[]) {
  return countries.find(row => row.regions.some(id => regions.includes(id)) && row.regions.some(id => !regions.includes(id)));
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
