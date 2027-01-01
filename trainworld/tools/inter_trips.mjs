// T-3077: every registered zone's trips a day with other places, on the average day with no rail, as JSON
// {zone id: [longer trips and commutes, everyday outings]} at 3 significant digits: the registry's `interTrips`
// (pipeline/zones.py `inter_trips` writes them), which the map and the city view show where a solve has none
// (app/src/game/corridorFigures.ts `outsideTrips`).
//   node trainworld/tools/inter_trips.mjs
// The first figure is the market's corridor book, read from market-corridors.bin as a load reads it, and refused when the
// file is of other rows, drives or sim (run corridor_file.mjs first). The second adds up data/packs/<zone>.market.json's
// everyday outings across its lines at both ends, as sim zone_legs.rs `each_everyday` does. About 20 s on one core.
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { loadApp, marketDrives, marketRows } from '../checks/lib.mjs';
import init, { MarketPacks, day_factors } from '../app/src/wasm/demand/sim.js';

const at = (path) => new URL(path, import.meta.url);
await init({ module_or_path: readFileSync(at('../app/src/wasm/demand/sim_bg.wasm')) });
// game/cities.ts reads the view from the URL as it loads
globalThis.location ??= { search: '', hash: '', href: 'http://localhost/' };
const { marketWorld, REGISTRY, AVERAGE_DAY, DEMAND_DAYS, PURPOSE_KEYS } = await loadApp("export { marketWorld, REGISTRY } from '@app/src/game/cities.ts'; export { AVERAGE_DAY, DEMAND_DAYS } from '@app/src/game/days.ts'; export { PURPOSE_KEYS } from '@app/src/game/purposeTable.ts';");

const FILE_USED = 1; // corridor_file.rs
const packs = new MarketPacks(marketWorld(marketRows()));
let drives = marketDrives();
if (drives?.[0] === 0x1f && drives[1] === 0x8b) drives = new Uint8Array(gunzipSync(drives));
if (drives) packs.set_drives(drives);
packs.set_corridors(new Uint8Array(readFileSync(at('../app/src/game/market-corridors.bin'))));
const market = packs.market();
if (packs.corridors_state() !== FILE_USED) throw new Error(`market-corridors.bin is not of these rows, drives and sim (state ${packs.corridors_state()}): node trainworld/tools/corridor_file.mjs makes it again`);
const places = REGISTRY.market.places.length;
const book = market.table_summary(places).subarray(2);

const factors = day_factors(), P = PURPOSE_KEYS.length;
const rate = (purpose) => factors[DEMAND_DAYS.length * P * 5 + AVERAGE_DAY * P + purpose];
const longer = rate(PURPOSE_KEYS.indexOf('longer')), commute = rate(PURPOSE_KEYS.indexOf('work'));

/** the numbers of the JSON array `key` in `text`: parsing whole packs takes several times as long */
function numbers(text, key) {
  const from = text.indexOf(`"${key}"`);
  return from < 0 ? [] : JSON.parse(text.toString('latin1', text.indexOf('[', from), text.indexOf(']', from) + 1));
}
const everyday = new Float64Array(places);
for (const { id, place } of REGISTRY.cities) {
  const text = readFileSync(at(`../data/packs/${id}.market.json`));
  const far = numbers(text, 'everyday_place'), kind = numbers(text, 'everyday_kind'), trips = numbers(text, 'everyday_trips');
  for (let i = 0; i < far.length; i++) {
    if (far[i] === place) continue;
    // out and back; the everyday kinds follow the commutes in the sim's order
    const legs = 2 * trips[i] * rate(kind[i] + 1);
    everyday[place] += legs;
    everyday[far[i]] += legs;
  }
}

const round = (n) => Number(n.toPrecision(3));
console.log(JSON.stringify(Object.fromEntries(REGISTRY.cities.map(({ id, place }) => [id, [round(book[3 * place] * longer + book[3 * place + 1] * commute), round(everyday[place])]]))));
