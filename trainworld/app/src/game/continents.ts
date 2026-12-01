// T-2124: each country's continent, for the Bicontinental achievement and continent leaderboards (T-4332).
// The UN's M49 regions (table in continents.json, shared with tools/country_table.mjs), with the Americas split at
// Panama (Central America and the Caribbean go with North America), Cyprus and the Caucasus in Asia as M49 has them,
// and countries that span continents split by position: Russia at the Urals (60°E), Kazakhstan at the Ural river
// (51.5°E), Egypt at the Suez Canal and its gulf (Sinai is Asia), Turkey at the Bosporus, the Sea of Marmara and the
// Dardanelles (Thrace is Europe), and overseas France/Netherlands by coordinates.

import { t } from "../i18n";
import continentsJson from "./continents.json";

export type Continent = "Africa" | "Asia" | "Europe" | "North America" | "South America" | "Oceania";
export type ContinentId = "africa" | "asia" | "europe" | "north-america" | "south-america" | "oceania";

interface ContinentRow { id: ContinentId; name: Continent; countries: string[] }
const ROWS = (continentsJson as { continents: ContinentRow[] }).continents;
export const CONTINENT_IDS: readonly ContinentId[] = ROWS.map((r) => r.id);
const TO_ID = new Map<Continent, ContinentId>(ROWS.map((r) => [r.name, r.id]));
const BY_ID = new Map<string, Continent>(ROWS.map((r) => [r.id, r.name]));
const OF = new Map<string, Continent>();
for (const r of ROWS) for (const cc of r.countries) OF.set(cc, r.name);

/** Thrace, west of the Bosporus (28.99°E, 41.01°N to 29.12°E, 41.22°N), the Sea of Marmara's north
 * shore and the Dardanelles (26.2°E, 40.03°N to 26.68°E, 40.4°N). */
function inThrace(lng: number, lat: number): boolean {
  if (lat >= 40.9) return lng < 28.99 + 0.62 * (lat - 41.01);
  if (lat >= 40.42) return lng < 27.3;
  return lng < 26.2 + 1.3 * (lat - 40.03);
}

/** The continent of a point in country `cc` (ISO 3166 alpha-2); null for a country not listed. */
export function continentOf(cc: string, lng: number, lat: number): Continent | null {
  if (cc === "RU") return lng > 60 ? "Asia" : "Europe"; // i18n-ignore
  if (cc === "KZ") return lng < 51.5 ? "Europe" : "Asia"; // i18n-ignore
  if (cc === "EG") return lng > 32.34 && (lat >= 29.95 || lng > 32.55 + 0.55 * (29.97 - lat)) ? "Asia" : "Africa"; // i18n-ignore
  if (cc === "TR") return inThrace(lng, lat) ? "Europe" : "Asia"; // i18n-ignore
  if (cc === "FR") {
    if (lng < -40) return lat < 10 ? "South America" : "North America"; // i18n-ignore
    if (lat < 0 && lng > 30) return "Africa"; // i18n-ignore
    return "Europe"; // i18n-ignore
  }
  if (cc === "NL") return lng < -40 ? "North America" : "Europe"; // i18n-ignore
  return OF.get(cc) ?? null;
}

export const continentId = (c: Continent): ContinentId => TO_ID.get(c)!;
export const continentEnglishName = (id: string): string => BY_ID.get(id) ?? id;

/** A continent (a stored `Continent` name) in the current language; any other text as it is. */
export function continentLabel(name: string): string {
  switch (name) {
    case "Africa": return t("continents.africa");
    case "Asia": return t("continents.asia");
    case "Europe": return t("continents.europe");
    case "North America": return t("continents.northAmerica");
    case "South America": return t("continents.southAmerica");
    case "Oceania": return t("continents.oceania");
    default: return name;
  }
}

/** A continent board id (e.g. `"north-america"`) in the current language. */
export const continentIdLabel = (id: string): string => continentLabel(continentEnglishName(id));
