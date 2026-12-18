// T-3116: writes shonei-server's trainworld_countries.json ({city id: lowercase ISO country}) from the
// registry, so the server can sum a game's per-city points into per-country boards; T-3132:
// trainworld_regions.json ({city id: realm id}, game/realms.ts's zoneRealm) for Community and region
// leaderboards; T-4332: trainworld_continents.json ({city id: continent id}, game/continents.ts's
// continentOf) for continent leaderboards.
// Rerun it, and redeploy the server, when a country's cities or the realms change. Usage (maps root):
//   node trainworld/tools/country_table.mjs [path to shonei-server]
// Each table keeps the entries already on disk for ids the registry no longer has (merged-away cities that old
// games still score on); the registry wins for ids it has.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";

const here = fileURLToPath(new URL(".", import.meta.url));
const reg = JSON.parse(readFileSync(join(here, "../app/src/game/registry.json"), "utf8"));
const { realms } = JSON.parse(readFileSync(join(here, "../app/src/game/realms.json"), "utf8"));
const { continents: continentRows } = JSON.parse(readFileSync(join(here, "../app/src/game/continents.json"), "utf8"));
const server = process.argv[2] ?? "C:/Users/anita/projects/shonei-server";
const registryIds = new Set(reg.cities.map((c) => c.id));
// Writes today's entries over the file's entries for ids outside the registry; returns the merged table.
function writeTable(file, fresh) {
  const out = join(server, file);
  const old = existsSync(out) ? JSON.parse(readFileSync(out, "utf8")) : {};
  const kept = Object.entries(old).filter(([id]) => !registryIds.has(id));
  const merged = { ...Object.fromEntries(kept), ...fresh };
  writeFileSync(out, JSON.stringify(merged) + "\n");
  console.log(`${file}: ${Object.keys(fresh).length} from the registry, ${kept.length} old ids kept -> ${out}`);
  return merged;
}
const table = {};
for (const c of reg.cities) if (c.country) table[c.id] = c.country.toLowerCase();
const countries = writeTable("trainworld_countries.json", table);
console.log(`${Object.keys(countries).length} cities, ${new Set(Object.values(countries)).size} countries`);

const known = new Set(realms.map((r) => r.id));
const byCountry = new Map(realms.flatMap((r) => (r.countries ?? []).map((cc) => [cc, r.id])));
const regions = {};
for (const c of reg.cities) {
  const realm = c.realm && known.has(c.realm) ? c.realm : byCountry.get(c.country ?? "");
  if (realm) regions[c.id] = realm;
}
writeTable("trainworld_regions.json", regions);

const continentByCountry = new Map(continentRows.flatMap((r) => r.countries.map((cc) => [cc, r.id])));
function inThrace(lng, lat) {
  if (lat >= 40.9) return lng < 28.99 + 0.62 * (lat - 41.01);
  if (lat >= 40.42) return lng < 27.3;
  return lng < 26.2 + 1.3 * (lat - 40.03);
}
function continentOf(cc, lng, lat) {
  if (cc === "RU") return lng > 60 ? "asia" : "europe";
  if (cc === "KZ") return lng < 51.5 ? "europe" : "asia";
  if (cc === "EG") return lng > 32.34 && (lat >= 29.95 || lng > 32.55 + 0.55 * (29.97 - lat)) ? "asia" : "africa";
  if (cc === "TR") return inThrace(lng, lat) ? "europe" : "asia";
  if (cc === "FR") {
    if (lng < -40) return lat < 10 ? "south-america" : "north-america";
    if (lat < 0 && lng > 30) return "africa";
    return "europe";
  }
  if (cc === "NL") return lng < -40 ? "north-america" : "europe";
  return continentByCountry.get(cc) ?? null;
}
const continents = {};
const unmapped = [];
for (const c of reg.cities) {
  if (!c.country || !Array.isArray(c.center)) continue;
  const cont = continentOf(c.country, c.center[0], c.center[1]);
  if (cont) continents[c.id] = cont;
  else unmapped.push(`${c.id}(${c.country})`);
}
writeTable("trainworld_continents.json", continents);
if (unmapped.length) console.warn(`unmapped continents (${unmapped.length}): ${unmapped.slice(0, 10).join(", ")}`);
