// Run from maps: node trainworld/checks/removed-zone-ids.mjs
// Saves naming removed zones (T-1053): no zone ever shipped is lost (pipeline/freeze.py `classify`: each
// id once shipped the working registry lacks follows zone-successors.json to a registered zone, an entry of none or
// a plan row being rebuilt; else: python trainworld/pipeline/zone_successors.py), every successor's chain ends in a
// registered zone or a plan row not yet gated (pipeline/zone_successors.py's `dead`, the rule its `chosen` writes
// by), and saveFile's `zoneNow` and `currentZones` map a header's zone ids as docs/architecture.md 11 says.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { loadApp } from './lib.mjs';

const REG = 'trainworld/app/src/game/registry.json';
const have = new Set(JSON.parse(readFileSync(REG, 'utf8')).cities.map((c) => c.id));
const table = JSON.parse(readFileSync('trainworld/app/src/game/zone-successors.json', 'utf8'));
const PY = existsSync('venv/Scripts/python.exe') ? 'venv/Scripts/python.exe' : 'python';
const shipped = JSON.parse(execFileSync(PY, ['-I', 'trainworld/pipeline/freeze.py', 'shipped'], { encoding: 'utf8', windowsHide: true }));
assert.deepEqual(shipped.lost, [], `zones once shipped, now lost (no successor, no plan row being rebuilt): ${shipped.lost.join(' ')}; run python trainworld/pipeline/zone_successors.py`);
const rows = new Set(JSON.parse(readFileSync('trainworld/pipeline/world_plan.json', 'utf8')).metros.filter((r) => r.units && Object.keys(r.units).length).map((r) => r.id));
const lost = Object.keys(table).filter((start) => {
  const seen = new Set();
  for (let z = start; z !== null && !have.has(z) && !rows.has(z); z = table[z]) {
    if (seen.has(z) || !(z in table)) return true;
    seen.add(z);
  }
  return false;
});
assert.deepEqual(lost, [], `successor chains ending in no registered zone or plan row, or looping: ${lost.map((z) => `${z}=${table[z]}`).join(' ')}`);

const { zoneNow, currentZones, isThisWorld, NO_CITIES } = await loadApp('src/workers/saveFile.ts');

// zoneNow: registered ids as they are, removed ones through the table (chains too), else null
const reg = new Set(['nyc', 'hfd', 'nhv']), at = (z) => reg.has(z);
const t = { wnd: 'hfd', nlc: 'hfd', lit: null, old: 'wnd', a: 'b', b: 'a' };
assert.equal(zoneNow('nyc', at, t), 'nyc');
assert.equal(zoneNow('wnd', at, t), 'hfd');
assert.equal(zoneNow('old', at, t), 'hfd', 'followed through a later removal');
assert.equal(zoneNow('lit', at, t), null, 'removed with no successor');
assert.equal(zoneNow('made-up', at, t), null);
assert.equal(zoneNow('a', at, t), null, 'a loop ends');
// the real table: every registered id maps to itself
for (const z of have) assert.equal(zoneNow(z), z);

// currentZones on a header naming removed ids
const now = (z) => zoneNow(z, at, t);
const day = (d, fares) => ({ day: d, fares, running: 1, trains: 0, build: 0, rides: 10 });
const hour = (h, fares) => ({ hour: h, fares, running: 0, trains: 0, build: 0 });
const h = {
  game: 'anitabuilder', format: 1, city: 'nyc', region: 'northeast', clock: 400000, cash: 1, fleet: 0, ledger: [],
  fares: { base: 1.5, perKm: 0.1, byCity: true, cityScales: { wnd: 1.5, lit: 3, nyc: 2 } },
  schematic: ['wnd', 'nyc'],
  cities: ['nyc', 'wnd', 'nlc', 'lit', 'hfd', 'made-up'], start: 'wnd', opened: ['nyc', 'wnd', 'made-up', 'nlc', 'hfd'],
  regions: { hfd: { ledger: [day(2, 5)], hours: [hour(50, 1)] }, wnd: { ledger: [day(2, 3), day(3, 4)], hours: [hour(50, 2)] }, 'made-up': { ledger: [day(2, 7)], hours: [] }, '': { ledger: [day(2, 1)], hours: [] } },
  stars: { wnd: 300, nlc: 200, hfd: 250, lit: 100 },
  notes: { 4: [3, 'wnd'], 5: [7, 'nyc'], 6: [2, 'made-up'] },
};
const original = structuredClone(h);
const c = currentZones(h, now);
assert.deepEqual(c.fares, { ...h.fares, cityScales: { hfd: 1.5, nyc: 2 } });
const merged = (cityScales) => currentZones({ ...h, fares: { ...h.fares, cityScales } }, now).fares;
assert.deepEqual(merged({ wnd: 1.5, nlc: 1, hfd: 2 }).cityScales, { hfd: 2 });
assert.deepEqual(merged({ hfd: 2, nlc: 1, wnd: 1.5 }).cityScales, { hfd: 2 });
assert.deepEqual(merged({ nlc: 1, wnd: 1.5 }).cityScales, { hfd: 1 });
assert.deepEqual(merged({ wnd: 1.5, nlc: 1 }).cityScales, { hfd: 1 });
assert.ok(!('cityScales' in merged({ lit: 3 })));
assert.deepEqual(c.schematic, ['hfd', 'nyc']);
assert.deepEqual(currentZones({ ...h, schematic: ['wnd', 'nyc', 'nlc', 'lit'] }, now).schematic, c.schematic);
assert.deepEqual(currentZones({ ...h, schematic: [NO_CITIES] }, now).schematic, [NO_CITIES]);
assert.deepEqual(c.cities, ['nyc', 'hfd']);
assert.equal(c.start, 'hfd');
assert.deepEqual(c.opened, ['nyc', 'hfd'], 'mapped, in order, once each, unknown dropped');
assert.deepEqual(Object.keys(c.regions).sort(), ['', 'hfd']);
assert.deepEqual(c.regions.hfd.ledger.map((d) => [d.day, d.fares]), [[2, 5], [2, 3], [3, 4]], 'removed zone ledgers added to the successor (loadRegions sums a day listed twice)');
assert.deepEqual(c.regions[''].ledger.map((d) => [d.day, d.fares]).sort((a, b) => a[1] - b[1]), [[2, 1], [2, 7]],'no successor: outside every zone');
assert.deepEqual(c.stars, { hfd: 200 }, 'the earliest star; none for a zone dropped');
assert.deepEqual(c.notes, { 4: [3, 'hfd'], 5: [7, 'nyc'], 6: [2, 'made-up'] });
assert.deepEqual(h, original, 'the header passed in is not changed');
assert.equal(currentZones({ ...h, start: 'lit' }, now).start, undefined);
// a header naming only registered zones comes back equal
const plain = { ...h, fares: c.fares, schematic: c.schematic, cities: ['nyc', 'hfd'], start: 'nyc', opened: ['nyc', 'hfd'], regions: { hfd: h.regions.hfd, '': h.regions[''] }, stars: { hfd: 1 }, notes: { 5: [7, 'nyc'] } };
assert.deepEqual(currentZones(plain, now), plain);
// legacy NYC saves (no world, no cities) and this world's open; another world's do not
const world = JSON.parse(readFileSync(REG, 'utf8')).world;
assert.ok(isThisWorld({ ...h, region: undefined, cities: undefined }));
assert.ok(!isThisWorld({ ...h, city: 'tor', region: undefined, cities: undefined }));
assert.ok(isThisWorld({ ...h, region: world }));
assert.ok(isThisWorld({ ...h, city: 'tor', region: world }));
assert.ok(!isThisWorld({ ...h, region: world + '-other' }));
console.log(`removed-zone-ids: PASS (${Object.keys(table).length} successors, ${shipped.shipped} zones once shipped, ${shipped.pending.length} being rebuilt)`);
