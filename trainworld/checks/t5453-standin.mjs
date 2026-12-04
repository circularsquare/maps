// T-5453: unit tests of the kept demand result's stand-ins (app/src/workers/demandCache.ts), loaded in Node (22.18+
// strips the types). A provisional result written under an edited network leaves out deleted lines and stations and
// lines whose stops changed in number, so a load reads no undefined id and no line's loads of the wrong length; it is
// never an exact hit (the load solves again); a stand-in of other packs, levels or zones keeps its bubbles only where
// their zone's pack and level are the solve's.
//   node trainworld/checks/t5453-standin.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { CACHE_VERSION, canonical, coarseOf, fromStored, keptModes, noStandIn, standsIn, standsInNeed, toStored } from '../app/src/workers/demandCache.ts';

const P = 5;
const line = (stops, riders) => ({ ridersPerDay: riders, fullestPct: 40, boardings: Array(stops).fill(1), loads: Array.from({ length: P }, () => new Float32Array(2 * (stops - 1)).fill(riders)) });
const view = (lines, stations) => ({ version: 7, day: 0, round: 3, final: true, split: { rail: 1 }, trainShareByPeriod: [], peakHourFactor: [1], tripsPerDay: 10, railTripsPerDay: 5,
  lines: new Map(lines), stations: new Map(stations),
  purposes: new Map([['work', { lines: new Map(lines.map(([id, l]) => [id, { ridersPerDay: l.ridersPerDay, boardings: l.boardings, loads: l.loads }])), stations: new Map(stations) }]]) });
const st = (b) => ({ boardings: b, alightings: b });

// the figures on screen: of the network before the edit (lines A, B, C; stations s1-s4)
const shown = view([['A', line(3, 1)], ['B', line(2, 2)], ['C', line(4, 3)]], [['s1', st(1)], ['s2', st(2)], ['s3', st(3)], ['s4', st(4)]]);
const days = [0, 1, 2, 3].map(() => ({ view: shown, cities: new Map([['tokyo', { ...shown }], ['osaka', { ...shown }]]), intercity: null }));
// the network now: line B deleted, station s3 deleted, line C now 5 stops (was 4), a new line D, stations renumbered
const svc = {
  frame: 'f', fare: {},
  stations: [{ id: 's4', x: 4, y: 0 }, { id: 's1', x: 1, y: 0 }, { id: 's2', x: 2, y: 0 }, { id: 's5', x: 5, y: 0 }],
  lines: [{ id: 'C', stops: ['s1', 's2', 's4', 's5', 's1'], tph: 1, hopS: 1, dwellS: 1, cars: 4 }, { id: 'D', stops: ['s4', 's5'], tph: 1, hopS: 1, dwellS: 1, cars: 4 }, { id: 'A', stops: ['s1', 's2', 's4'], tph: 1, hopS: 1, dwellS: 1, cars: 4 }],
};
const canon = canonical(svc);
const ids = { ...canon, lineStops: svc.lines.map((l) => l.stops.length) };
const stored = toStored(days, ['tokyo'], ids);
for (const d of stored) {
  // no undefined place: every line and station index names one of today's
  for (const [i] of d.view.lines) assert.ok(Number.isInteger(i) && i >= 0 && i < ids.lineIds.length, `line index ${i}`);
  for (const [i] of d.view.stations) assert.ok(Number.isInteger(i) && i >= 0 && i < ids.stationIds.length, `station index ${i}`);
  assert.deepEqual(d.view.lines.map(([i]) => ids.lineIds[i]), ['A'], 'B deleted, C changed in stops: only A kept');
  assert.deepEqual(d.view.stations.map(([i]) => ids.stationIds[i]).sort(), ['s1', 's2', 's4'], 's3 deleted');
  for (const [, p] of d.view.purposes) {
    assert.deepEqual(p.lines.map(([i]) => ids.lineIds[i]), ['A']);
    assert.deepEqual(p.stations.map(([i]) => ids.stationIds[i]).sort(), ['s1', 's2', 's4']);
  }
  assert.deepEqual(d.cities.map(([id]) => id), ['tokyo'], 'only the solve\'s zones');
}
// a final's write (no stop counts) keeps every line the network has, as before
assert.deepEqual(toStored(days, ['tokyo'], canon)[0].view.lines.map(([i]) => canon.lineIds[i]).sort(), ['A', 'C']);

const key = { format: 13, demand: 'd', workers: 3, flags: '', packs: { tokyo: 'h1', osaka: 'h2:coarse', 'market:tokyo': 'm1' } };
const entry = { ...key, at: 0, round: 3, days: stored, standIn: true };
const back = fromStored(entry, ids, 0);
for (const d of back) {
  assert.equal(d.view.version, CACHE_VERSION);
  for (const k of d.view.lines.keys()) assert.notEqual(k, undefined);
  for (const k of d.view.stations.keys()) assert.notEqual(k, undefined);
  for (const [id, l] of d.view.lines) {
    const n = svc.lines.find((x) => x.id === id).stops.length;
    assert.ok(l.loads.every((p) => p.length === 2 * (n - 1)), `loads of ${id} fit its ${n} stops`);
  }
}
// fromStored on its own: an index past the network's end, or a line whose stops changed since, reads nothing
const raw = toStored(days, ['tokyo'], { stationIds: ['s1', 's2', 's3', 's4'], lineIds: ['A', 'B', 'C'] });
const fewer = fromStored({ ...key, at: 0, round: 3, days: raw }, { stationIds: ['s1', 's2'], lineIds: ['A', 'B', 'C'], lineStops: [3, 2, 5] }, 0);
assert.deepEqual([...fewer[0].view.lines.keys()], ['A', 'B'], 'C has 5 stops now, its loads 4');
assert.deepEqual([...fewer[0].view.stations.keys()], ['s1', 's2']);
assert.ok(![...fewer[0].view.purposes.get('work').lines.keys()].includes(undefined));

// a provisional result is never an exact hit: with the very same key it still stands in (shown, solved again, written over)
assert.equal(standsIn(entry, key), 'provisional');
assert.equal(standsIn({ ...entry, standIn: undefined }, key), null, 'a final with the same key is the very result');
assert.equal(noStandIn(entry, key), null);
assert.equal(standsIn({ ...entry, standIn: undefined }, { ...key, demand: 'e' }), 'demand');

// other packs, levels or zones: a stand-in; the bubbles kept only where their zone's pack and level are the solve's
const withModes = (city) => ({ ...entry, standIn: undefined, modes: { city, data: new Float32Array(8) } });
const rebuilt = { ...key, packs: { ...key.packs, tokyo: 'h1-new' } };
assert.equal(standsIn(withModes('tokyo'), rebuilt), 'pack tokyo');
assert.equal(noStandIn(withModes('tokyo'), rebuilt), null, 'a city pack rebuilt stands in');
assert.equal(keptModes(withModes('tokyo'), rebuilt), undefined, 'bubbles of a rebuilt pack dropped');
assert.ok(keptModes(withModes('osaka'), rebuilt), 'bubbles of an unchanged zone kept');
const fine = { ...key, packs: { ...key.packs, osaka: 'h2' } };
assert.equal(standsIn(withModes('osaka'), fine), 'pack osaka');
assert.equal(noStandIn(withModes('osaka'), fine), null, 'another level stands in');
assert.equal(keptModes(withModes('osaka'), fine), undefined, 'bubbles of a zone now fine dropped');
assert.ok(keptModes(withModes('tokyo'), fine), 'bubbles of tokyo kept');
const fewerZones = { ...key, packs: { tokyo: 'h1', kyoto: 'h3', 'market:tokyo': 'm1' } };
assert.equal(standsIn(withModes('tokyo'), fewerZones), 'zones');
assert.equal(noStandIn(withModes('tokyo'), fewerZones), null, 'other zones stand in');
assert.equal(keptModes(withModes('osaka'), fewerZones), undefined, 'bubbles of a zone no longer solved dropped');
assert.ok(keptModes(withModes('tokyo'), fewerZones));
// a newly reached zone: the kept result's zones filtered to the solve's are a subset of them, its key then equal, yet a stand-in
const subset = { ...key, packs: { tokyo: 'h1', osaka: 'h2:coarse', 'market:tokyo': 'm1' } };
const finalEntry = { ...subset, at: 0, round: 3, days: stored };
assert.equal(standsIn(finalEntry, subset), null, 'the key alone cannot tell');
assert.equal(standsInNeed(finalEntry, subset, 2, 3), 'zones', 'one of three zones not kept: stands in');
assert.equal(standsInNeed(finalEntry, subset, 2, 2), null, 'every zone kept: the very result');
assert.equal(standsInNeed(entry, key, 3, 3), 'provisional');
// bubbles of a malformed entry (no pack for their zone) are not kept
assert.equal(keptModes({ ...withModes('tokyo'), packs: {} }, { ...key, packs: {} }), undefined);
// a line with no loads or fewer than two stops fits nothing
const noLoads = toStored([{ ...days[0], view: view([['A', { ...line(3, 1), loads: [] }]], []) }], ['tokyo'], ids);
assert.deepEqual(noLoads[0].view.lines, [], 'no loads: not kept');

// (the in-flight final write and the market intersection are in demandClientCache.ts, which needs the page)
const src = readFileSync(new URL('../app/src/workers/demandClientCache.ts', import.meta.url), 'utf8');
const standIn = src.slice(src.indexOf('async writeStandIn()'), src.indexOf('private async writeStored'));
assert.ok(!/\+\+this\.cacheSeq/.test(standIn), 'a stand-in never supersedes a final write');
assert.ok(/this\.finalsInFlight\) return;/.test(standIn) && /s\.svc === svc/.test(standIn), 'bails for a final in flight or already shown');
assert.ok(/clearTimeout\(this\.standInTimer\);\r?\n\s+this\.finalsInFlight\+\+/.test(src), 'a final write clears the stand-in timer');
assert.ok(/map\(marketZone\)\.filter\(\(id\) => wanted\.includes\(id\)\)/.test(src), 'markets this session never downloads are left out of the log');

// the levels shown are the kept result's
assert.deepEqual(coarseOf(key.packs), ['osaka']);
assert.deepEqual(coarseOf(fine.packs), []);
// layout and flags still refuse
assert.equal(noStandIn(entry, { ...key, format: 12 }), 'format');
assert.equal(noStandIn(entry, { ...key, flags: 'x' }), 'flags');

console.log('t5453-standin: ok');
