// T-1148: the main thread's copy of the market's place-pair rule (app/src/game/marketRule.ts)
// against the sim's (sim/src/demand/intercity.rs) on the world's rows: for a few thousand pairs of
// places (near ones, far ones by road, across the Channel, to and from Hokkaido, across seas), the
// distance, the car's minutes to the far place, the reference minutes, the corridor's plane and car
// shares, the trips a day and the share of them that are holidays; and the longer trips' period shares on every kind of day; and
// Norway's pairs in the Demand window's table (pipeline/country_arcs.py), where the tree has one; Japan's visitors by region; and Toronto's whole corridor
// table, which the city's views read from the rows before anything is solved. Run after
// any change to the market's rule on either side.
//   node trainworld/checks/t1148-market-rule.mjs
import { existsSync, readFileSync } from 'node:fs';
import { PURPOSE_DAYS } from '../app/src/game/purposeTable.ts';
import { loadApp, marketDrives, marketRows, registry } from './lib.mjs';
import init, { MarketPacks, NetIn, day_factors } from '../app/src/wasm/demand/sim.js';

await init({ module_or_path: readFileSync(new URL('../app/src/wasm/demand/sim_bg.wasm', import.meta.url)) });
// game/cities.ts reads the view from the URL as it loads
globalThis.location ??= { search: '', hash: '', href: 'http://localhost/' };
const rule = await loadApp("export * from '@app/src/game/marketRule.ts'; export { borderRatios, bordersJson } from '@app/src/game/borderTable.ts'; export { marketWorld } from '@app/src/game/cities.ts';");
const reg = registry();
const rowsText = marketRows();
const rows = JSON.parse(rowsText);
// T-279: the routed drives on both sides, as the game gives them
const drives = marketDrives();
rule.setMarketDrives(drives);
const N = reg.market.places.length;
let fails = 0, worst, routed, modes, trips, api, row, kinds, pairs;

/** The market of these rows ({zone: row}) on both sides. */
function open(byZone) {
  rule.setMarketRows(byZone);
  // T-1277: the world as the game gives it the sim, its rows carrying each country's fare weight
  const packs = new MarketPacks(rule.marketWorld(JSON.stringify(byZone)));
  if (rule.bordersJson()) packs.set_borders(rule.bordersJson());
  routed = drives ? packs.set_drives(drives) : 0;
  api = packs.market();
  // a market with no network, so `market_trip_between` answers from the rows
  api.set_network_ll(new Float64Array(0), new Uint32Array(0), new Uint32Array(0), new Float32Array(0), new Float32Array(0), new Float32Array(0), NetIn.none());
  api.solve(0);
  modes = api.corridor_modes(); trips = api.corridor_trips();
  row = new Map(Object.values(byZone).map((r) => [r.place, r]));
}
open(rows);
const corridor = (a, b) => { const i = Math.min(a, b), j = Math.max(a, b); return i * N - (i * (i - 1)) / 2 + (j - i); };

const fail = (msg) => { if (fails++ < 20) console.log('  ' + msg); };
const near = (x, y, abs, rel = 0) => Math.abs(x - y) <= abs + rel * Math.abs(y);

// pairs: every place with a row, kinds of pair sampled by a fixed generator
const places = [...new Set(Object.values(rows).map((r) => r.place))].sort((a, b) => a - b);
let seed = 1148;
const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
const pick = () => places[Math.floor(rnd() * places.length)];
kinds = { near: [], far: [], channel: [], hokkaido: [], sea: [], ...(routed ? { ferry: [] } : {}) };
const want = 400;
const named = (n) => reg.market.places.findIndex((p) => p.name === n);
const fixed = [['London', 'Paris'], ['Paris', 'London'], ['Tokyo', 'Sapporo'], ['New York', 'Boston'], ['New York', 'Philadelphia'], ['Helsinki', 'Põhja-Eesti'], ['Berlin', 'Hamburg'], ['Taipei', 'Kaohsiung']].map(([a, b]) => [named(a), named(b)]).filter(([a, b]) => row.has(a) && row.has(b));
// near and far pairs within 1,500 km mostly routed (T-279); a ferry is rare, so up to 4e6 tries
for (let tries = 0; tries < 4e6 && Object.values(kinds).some((k) => k.length < want); tries++) {
  const a = pick(), b = pick();
  if (a === b) continue;
  const p = row.get(a), q = row.get(b);
  const km = rule.placeKm(p, q);
  const hk = (r) => r.country === 'JP' && r.lat > 41.4;
  const k = p.road !== q.road ? 'sea' : (p.country === 'GB') !== (q.country === 'GB') ? 'channel' : hk(p) !== hk(q) ? 'hokkaido' : rule.driveOf(a, b).ferries ? 'ferry' : km < 250 ? 'near' : 'far';
  if (kinds[k] && kinds[k].length < want) kinds[k].push([a, b]);
}
pairs = [...fixed, ...Object.values(kinds).flat()];
function compare(what) {
worst = { car: 0, ref: 0, air: 0, trips: 0, holiday: 0 };
const before = fails;
for (const [a, b] of pairs) {
  const h = api.market_trip_between(0, 0, a, -1, 0, b, -1);
  const c = rule.corridorOf(a, b), car = rule.carBetween(a, b);
  const label = `${reg.market.places[a].name} - ${reg.market.places[b].name}`;
  if (!near(c.km, h[8], 1e-6, 1e-7)) fail(`${label}: km ${c.km} against the sim's ${h[8]}`);
  const simCar = h[7] < 0 ? NaN : h[7];
  if (Number.isNaN(simCar) !== !car || (car && !near(car.total, simCar, 0.02, 1e-5))) fail(`${label}: car ${car?.total} min against the sim's ${simCar}`);
  const ref = c.refMin;
  if (!near(ref, h[17], 0.02, 1e-5)) fail(`${label}: reference ${ref} min against the sim's ${h[17]}`);
  const k = corridor(a, b);
  // T-1277: a corridor splits by the mean of its two ways, a plane weighing the departing country's fare
  const back = rule.corridorOf(b, a), air = 0.5 * (c.air + back.air), carShare = c.road ? 1 - air : 0;
  if (!near(air, modes[2 * k], 1e-4) || !near(carShare, modes[2 * k + 1], 1e-4)) fail(`${label}: plane ${air} car ${carShare} against the sim's ${modes[2 * k]} ${modes[2 * k + 1]}`);
  const t = rule.placeTrips(a, b);
  if (!near(2 * t, trips[k], 1e-6, 1e-5)) fail(`${label}: ${t} trips each way against the sim's ${trips[k] / 2}`);
  const holiday = rule.holidayShare(a, b);
  if (!near(holiday, h[29], 1e-4)) fail(`${label}: holiday share ${holiday} against the sim's ${h[29]}`);
  worst.holiday = Math.max(worst.holiday, Math.abs(holiday - h[29]));
  if (car) worst.car = Math.max(worst.car, Math.abs(car.total - simCar));
  if (Number.isFinite(ref)) worst.ref = Math.max(worst.ref, Math.abs(ref - h[17]));
  worst.air = Math.max(worst.air, Math.abs(air - modes[2 * k]));
  worst.trips = Math.max(worst.trips, trips[k] > 0 ? Math.abs(2 * t - trips[k]) / trips[k] : 0);
}
const nRouted = pairs.filter(([a, b]) => rule.driveOf(a, b) !== rule.RULE_DRIVE).length;
console.log(`${fails > before ? 'FAIL' : 'PASS'} t1148 place pairs${what}: ${pairs.length} (${Object.entries(kinds).map(([k, v]) => `${v.length} ${k}`).join(', ')}; ${nRouted} routed, of ${routed} in the drives table), worst car ${worst.car.toFixed(4)} min, reference ${worst.ref.toFixed(4)} min, plane share ${worst.air.toExponential(1)}, trips ${worst.trips.toExponential(1)} of theirs, holiday share ${worst.holiday.toExponential(1)}`);
}
/** Every corridor of `name`, as the workers send them to the page against `placeTable`. */
function compareTable(name, what) {
  const own = named(name), before = fails, v = api.place_rows(new Uint32Array([own])), sim = new Map();
  for (let i = 0; i < v.length; i += 7) if (v[i + 1] !== v[i + 2]) sim.set(v[i + 1] === own ? v[i + 2] : v[i + 1], v.subarray(i + 3, i + 7));
  const mine = rule.placeTable(own), sums = [0, 0];
  if (mine.length !== sim.size) fail(`${name}: ${mine.length} corridors against the sim's ${sim.size}`);
  for (const { other, longer, commute, air, car } of mine) {
    const s = sim.get(other);
    sums[0] += longer; sums[1] += commute;
    if (!s) fail(`${name} - ${reg.market.places[other].name}: not in the sim's table`);
    else [longer, commute, air, car].forEach((x, i) => { if (!near(x, s[i], i < 2 ? 1e-6 : 1e-4, 1e-5) && !(x !== x && s[i] !== s[i])) fail(`${name} - ${reg.market.places[other].name}: ${['longer trips', 'commute legs', 'plane share', 'car share'][i]} ${x} against the sim's ${s[i]}`); });
  }
  console.log(`${fails > before ? 'FAIL' : 'PASS'} t1148 ${name}'s table${what}: ${mine.length} corridors, ${sums[0].toFixed(0)} longer trips and ${sums[1].toFixed(0)} commute legs`);
}
compare('');
compareTable('Toronto', '');
// countrySums loads its own rows and drives. Give it the same files as the sim.
const fetchBefore = globalThis.fetch;
globalThis.fetch = async (url) => String(url).endsWith('market-drives.bin')
  ? new Response(drives, { status: drives ? 200 : 404 }) : new Response(rowsText);
try {
  if (!await rule.loadMarketRows()) throw new Error('could not load local market rows');
} finally {
  globalThis.fetch = fetchBefore;
}
const norway = await rule.countrySums('NO');
const totals = new Map();
for (const p of row.values()) if (p.country === 'NO') {
  for (const q of row.values()) if (q.country !== 'NO') {
    totals.set(q.country, (totals.get(q.country) ?? 0) + 2 * rule.placeTrips(p.place, q.place));
  }
}
if (!norway.size) fail('no country sums for Norway');
for (const [cc, total] of totals) {
  const sum = norway.get(cc);
  const long = sum ? rule.borderLong(['NO', cc].sort().join('|'), sum, 1) : 0;
  if (!near(long, total, 1e-6)) fail('NO-' + cc + ': country ' + long + ' vs places ' + total);
}
// T-8563: Japan's visitors by region are the trips between its places, each counted where it goes
const japan = [...row.values()].filter((r) => r.country === 'JP').map((r) => r.place), visitors = await rule.countryVisitors('JP');
const held = { home: 0, homeHolidays: 0 }, all = { home: 0, homeHolidays: 0 }, before = fails;
for (const v of visitors.values()) for (const k in held) held[k] += v[k];
for (const a of japan) for (const b of japan) if (a < b) {
  const t = rule.placeTrips(a, b);
  all.home += t;
  all.homeHolidays += t * rule.holidayShare(a, b);
}
if (visitors.size !== japan.length || !(all.home > 0)) fail(`Japan: visitors of ${visitors.size} places of ${japan.length}`);
for (const k in held) if (!near(held[k], all[k], 1e-6, 1e-9)) fail(`Japan's visitors, ${k}: ${held[k]} against the pairs' ${all[k]}`);
console.log(`${fails > before ? 'FAIL' : 'PASS'} t1148 Japan's visitors: ${held.home.toFixed(0)} a day over ${visitors.size} regions, ${held.homeHolidays.toFixed(0)} on holiday`);
// within what the table's three figures leave out
const table = new URL('../app/src/game/country-arcs.json', import.meta.url);
if (existsSync(table)) {
  const held = JSON.parse(readFileSync(table, 'utf8')).pairs.filter(([key]) => key.split('|').includes('NO')), before = fails;
  if (!held.length) fail('no pairs for Norway in country-arcs.json');
  let off = 0;
  for (const [key, long, commuters, multiplier] of held) {
    const sum = norway.get(key.split('|').find((c) => c !== 'NO'));
    const want = sum ? [rule.borderLong(key, sum, 1), sum.commuters, rule.borderShare(key, sum)] : [0, 0, 0];
    [long, commuters, multiplier].forEach((v, i) => {
      if (!near(v, want[i], 0, 0.01)) fail(`${key} in country-arcs.json: ${v} against the country view's ${want[i]}`);
      if (want[i]) off = Math.max(off, Math.abs(v / want[i] - 1));
    });
  }
  console.log(`${fails > before ? 'FAIL' : 'PASS'} t1148 country-arcs.json: Norway's ${held.length} pairs, at most ${(100 * off).toFixed(2)}% off`);
}
const sandbox = {};
for (const [key, value, commutes = 1] of [['FR|GB', 5], ['DE|FR', 0.2], ['CA|US', 3, 0.5]]) {
  const [a, b] = key.split('|');
  const sums = await rule.pairSums(a, b);
  sandbox[key] = [value / rule.borderShare(key, sums), commutes];
  const place = (cc) => places.find((p) => row.get(p).country === cc);
  pairs.push([place(a), place(b)]);
}
rule.borderRatios.value = sandbox;
open(rows);
compare(' with FR|GB at 5, DE|FR at 0.2 and CA|US at 3');
compareTable('Toronto', ' with CA|US at 3 and its commuters halved');
// the longer trips' period shares (days.rs share_out = SHARES x load factor for them)
// day_factors is [7 days][purposes][5 periods] then [7 days][purposes] rates (weekday, Saturday, Sunday, away, going out, coming back, average: days.rs DAY_KINDS),
// then [7 days] the longer trips' lean sign and touristy tilt (T-5958); the longer trips are the last purpose
const lf = day_factors(), SH = PURPOSE_DAYS.longer.out;
const DAYS = 7, PURPOSES = (lf.length - 2 * DAYS) / (DAYS * 6), LONGER = PURPOSES - 1;
const weekdayRate = lf[DAYS * PURPOSES * 5 + LONGER];
let dayFails = 0;
for (let d = 0; d < DAYS; d++) for (let q = 0; q < 5; q++) {
  const sim = SH[q] * weekdayRate * lf[(d * PURPOSES + LONGER) * 5 + q];
  if (!near(rule.longerShare(d, q), sim, 1e-5)) { dayFails++; console.log(`  day ${d} period ${q}: ${rule.longerShare(d, q)} against the sim's ${sim}`); }
}
console.log(`${dayFails ? 'FAIL' : 'PASS'} t1148 longer trips' period shares on ${DAYS} kinds of day`);
// London - Paris for the eye
const [L, P] = fixed[0] ?? [];
if (L >= 0) {
  const c = rule.corridorOf(L, P), car = rule.carBetween(L, P);
  console.log(`  London - Paris: ${c.km.toFixed(0)} km, car ${car.total.toFixed(1)} min (drive ${car.driveMin.toFixed(1)}, running $${car.runUsd.toFixed(2)}, parking ${car.parkMin.toFixed(1)}, ${car.crossings.map((x) => x.kind).join('+')}), plane ${c.flight?.total.toFixed(1)} min, plane share ${(100 * c.air).toFixed(1)}%, ${rule.placeTrips(L, P).toFixed(0)} trips a weekday each way`);
}
process.exit(fails || dayFails ? 1 : 0);
