// T-5453 stage 2: unit tests, loaded in Node (22.18+ strips the types). No browser.
//   node trainworld/checks/t5453-split-balance.mjs
// 1. The split pool's plan (app/src/workers/demandPlan.ts) on saves with and without measured costs (`demandCosts`):
//    without them a unit's cost is a guess from its trips, and a big guessed unit is held by every worker memory allows,
//    its periods split as if alone, so the busiest worker stays near the even share however far the guess is off.
//    Loads are judged by each save's true costs, which the guesses miss on purpose (as Belgrade's and Tokyo's did).
// 2. The early lookup's pack hold (openHold.ts, demandCache.ts `holdsAhead`, `saveNetKey`).
import { evenOut, Holding, MARKET_UNIT, measure, planHolding } from '../app/src/workers/demandPlan.ts';
import { OpenHold } from '../app/src/workers/openHold.ts';
import { demandCache } from './lib/demand-cache.mjs';

const { BUILD, holdsAhead, saveNetKey } = demandCache;

let fails = 0;
const ok = (cond, what) => { console.log(`${cond ? 'PASS' : 'FAIL'}  ${what}`); if (!cond) fails++; };
const P = [126, 125, 120, 120, 67];
const PSUM = P.reduce((a, b) => a + b, 0);
const MB = 2 ** 20, GB = 2 ** 30;
const TOTAL_MS = 1e6;
const byIndex = (n) => (w) => [0, 1, 2, 3, 4].filter((q) => q % n === w);
const sum = (a) => a.reduce((s, x) => s + x, 0);

/** a save's units: `trips` (the guess's input), `share` of the true passes, `mem` bytes */
const city = (id, trips, share, memMB) => ({ id, trips, share, mem: memMB * MB });
const trueCost = (u) => P.map((c) => (c * u.share * TOTAL_MS) / PSUM);

function belgrade() {
  return [city('belgrade', 1.2e6, 0.8, 600), ...Array.from({ length: 8 }, (_, i) => city('rs' + i, 6e4, 0.01, 25)), city(MARKET_UNIT, 0, 0.12, 300)];
}
function tokyo() {
  return [city('tokyo', 9e6, 0.55, 900), ...Array.from({ length: 12 }, (_, i) => city('jp' + i, 6e5, 0.025, 70)), city(MARKET_UNIT, 0, 0.15, 300)];
}
function northAmerica() {
  // trips falling as 1/rank; the true passes fall faster (the big cities' networks are denser), the market 35%
  const n = 160, trips = Array.from({ length: n }, (_, i) => 4e6 / (i + 1)), w = trips.map((t) => t ** 1.2), ws = sum(w);
  return [...trips.map((t, i) => city('na' + String(i).padStart(3, '0'), t, (0.65 * w[i]) / ws, 5 + t / 2e4)), city(MARKET_UNIT, 0, 0.35, 450)];
}

/** plan `units` on `n` workers through `Holding` as the game does (`stationsAhead`), measured costs seeded or not */
function plan(units, n, room, totalRoom, measured) {
  const h = new Holding(n);
  if (measured) h.seed(Object.fromEntries(units.map((u) => [u.id, trueCost(u)])));
  h.planAll(units.map((u) => ({ id: u.id, ...(u.id === MARKET_UNIT ? {} : { trips: u.trips }), mem: u.mem })), n, room, totalRoom, (w) => byIndex(n)(w));
  const holders = {}, solver = {};
  for (const u of units) { holders[u.id] = [...h.placedHolders(u.id)]; solver[u.id] = [...h.solver(u.id)]; }
  const truth = units.map((u) => ({ id: u.id, cost: trueCost(u), mem: u.mem }));
  return { holders, solver, ...measure(truth, n, holders, solver, room) };
}

/** every period of every unit solved by exactly one of its holders (T-3373 stage 2's exact sums rest on it) */
function sound(p, units, n) {
  for (const u of units) {
    const hs = p.holders[u.id], sv = p.solver[u.id];
    if (!hs?.length || new Set(hs).size !== hs.length || hs.some((w) => w < 0 || w >= n)) return `${u.id}: holders ${hs}`;
    if (sv?.length !== P.length || sv.some((w) => !hs.includes(w))) return `${u.id}: a period off its holders ${sv} / ${hs}`;
  }
  return '';
}

const ROOM = 3.3 * GB;
const AUTO = 1.3625 * GB;
const saves = [['Belgrade-like (1 huge city + 8 small)', belgrade], ['Tokyo-like (1 mega city + 12 medium)', tokyo], ['North-America-like (160 cities)', northAmerica]];
for (const [name, make] of saves) {
  const units = make();
  const base = sum(units.map((u) => u.mem));
  for (const measured of [false, true]) {
    const n = 3, totalRoom = base + 2.5 * GB;
    const p = plan(units, n, ROOM, totalRoom, measured);
    const mean = sum(p.load) / n, max = Math.max(...p.load), min = Math.min(...p.load);
    const tag = `${name}, ${n} workers, ${measured ? 'with' : 'without'} demandCosts`;
    ok(!sound(p, units, n), `${tag}: every period solved by exactly one holder ${sound(p, units, n)}`);
    ok(p.mem.every((m) => m <= ROOM) && sum(p.mem) <= totalRoom, `${tag}: within memory (${p.mem.map((m) => (m / MB).toFixed(0)).join(' / ')} MB, total ${(sum(p.mem) / GB).toFixed(2)} of ${(totalRoom / GB).toFixed(2)} GB)`);
    ok(max / mean <= 1.3, `${tag}: busiest worker ${(max / mean).toFixed(2)}x the even share (true costs; at most 1.3)`);
    ok(max / min <= 1.8, `${tag}: busiest / least busy ${(max / min).toFixed(2)} (at most 1.8)`);
  }
}

{
  // what the plan did before T-5453 stage 2: the guesses taken as measured (no `guess`). On Belgrade's true costs one
  // worker holds most of the load, so the cases above test the change, not an easy save
  const units = belgrade(), n = 3;
  const asKnown = planHolding({ units: units.map((u) => ({ id: u.id, mem: u.mem, cost: guessCost(units, u) })), workers: n, room: ROOM });
  const old = measure(units.map((u) => ({ id: u.id, cost: trueCost(u), mem: u.mem })), n, asKnown.holders, asKnown.solver);
  const skew = Math.max(...old.load) / Math.min(...old.load);
  ok(skew > 3, `Belgrade-like, guesses taken as measured (the old plan): busiest / least busy ${skew.toFixed(1)} (the 5.9x regression's shape)`);
}

{
  // Belgrade's real shape. The network is nearly all in one zone with 23% of the reached trips, which did 72% of
  // the passes; the other 8 zones' trips mostly cannot ride. Guessed by all their trips (the old guess) that zone fell
  // under the hedge, solved all 5 periods on one worker and got market periods too (1022 / 199 / 142 s). Guessed by
  // the trips the stations can serve (`guessTrips`, `servedShare`: here all of the big zone's, 5% of the others'),
  // the busiest worker stays near the even share.
  const others = [3.0, 3.0, 2.0, 3.08, 3.15, 1.66, 1.33, 0.24];
  const real = (served) => [city('beg', 5.31e6, 0.7, 600), ...others.map((t, i) => city('rs' + i, t * 1e6 * served, 0.0025, 25)), city(MARKET_UNIT, 0, 0.28, 300)];
  const n = 3, room = (u) => sum(u.map((x) => x.mem)) + 2.5 * GB;
  const byAll = real(1), byServed = real(0.05);
  const old = plan(byAll, n, ROOM, room(byAll), false), now = plan(byServed, n, ROOM, room(byServed), false);
  const over = (p) => Math.max(...p.load) / (sum(p.load) / n);
  ok(over(old) > 2, `Belgrade (1 dominant zone + 8 with few stations), guessed by all trips: busiest ${over(old).toFixed(2)}x the even share (the T-5504 skew)`);
  ok(over(now) <= 1.3 && !sound(now, byServed, n), `Belgrade, guessed by the trips its stations serve: busiest ${over(now).toFixed(2)}x the even share (at most 1.3), every period solved once`);
}

{
  // A copy costs its held bytes and the working memory of solving it. Belgrade's zone holds 6 MB and its
  // solve takes about 650 MB on each worker solving it; counted by held bytes, Auto's cap let 3 copies through.
  // The pool's room on an 8 GB budget and 3 workers (`DemandClientMemory.planRoom`): Auto 25% of it less the workers'
  // floors, 1.36 GB; a count picked on the Cores slider, all of it less the page, 6.76 GB.
  const MANUAL = 6.7625 * GB, n = 3;
  const units = [city('beg', 5.31e6, 0.7, 6), ...[0, 1, 2, 3, 4, 5, 6, 7].map((i) => city('rs' + i, 1.5e5, 0.0025, 2)), city(MARKET_UNIT, 0, 0.28, 300)];
  const solveMB = (id) => (id === 'beg' ? 650 : id === MARKET_UNIT ? 60 : 5);
  const specs = units.map((u) => ({ id: u.id, ...(u.id === MARKET_UNIT ? {} : { trips: u.trips }), mem: u.mem }));
  const placed = (h) => Object.fromEntries(units.map((u) => [u.id, [...h.placedHolders(u.id)]]));
  const loadOf = (h) => measure(units.map((u) => ({ id: u.id, cost: trueCost(u), mem: u.mem })), n, placed(h), Object.fromEntries(units.map((u) => [u.id, [...h.solver(u.id)]]))).load;
  const over = (load) => Math.max(...load) / (sum(load) / n);

  // the first load: costs measured (seeded), working memory not yet; the solve then measures it
  const first = new Holding(n);
  first.seed(Object.fromEntries(units.map((u) => [u.id, trueCost(u)])));
  first.capped = true;
  first.planAll(specs, n, ROOM, AUTO, byIndex(n));
  ok(first.placedHolders('beg').length === 1, `T-5504 Auto, first load (working memory unmeasured): the zone is held once, not copied`);
  const firstManual = new Holding(n);
  firstManual.seed(Object.fromEntries(units.map((u) => [u.id, trueCost(u)])));
  firstManual.planAll(specs, n, ROOM, MANUAL, byIndex(n));
  ok(firstManual.placedHolders('beg').length === 3, `T-5504 Cores picked, first load: the zone is copied to all 3 workers`);
  const work = [0, 1, 2].map((w) => Math.max(0, ...units.filter((u) => first.solver(u.id).includes(w)).map((u) => solveMB(u.id) * MB)));
  units.forEach((u) => first.noteMeasured(u.id, { mem: u.mem }));
  first.noteWork(work);
  const saved = first.savedCosts();
  ok(saved.beg?.[6] >= 600 && saved.beg[6] <= 660, `T-5504: the zone's saved copy bytes count its solve's working memory (${saved.beg?.[6]} MB, held 6)`);

  // The first plan must fit before any pack can report its held bytes.
  const reload = (totalRoom) => {
    const h = new Holding(n);
    h.capped = totalRoom === AUTO;
    h.seed(saved);
    h.planAll(specs, n, ROOM, totalRoom, byIndex(n));
    units.forEach((u) => h.noteMeasured(u.id, { mem: u.mem }));
    return h;
  };
  const auto = reload(AUTO), manual = reload(MANUAL);
  ok(auto.savedCosts().beg?.[6] === saved.beg[6], `T-5504: a reopened pack's held bytes leave the working part (${auto.savedCosts().beg?.[6]} MB)`);
  const copyMB = (h) => { const c = h.savedCosts(); return sum(units.map((u) => h.placedHolders(u.id).length * c[u.id][6])); };
  ok(auto.placedHolders('beg').length === 1 && copyMB(auto) <= AUTO / MB, `T-5504 Auto: the zone held once, the copies within the cap (${copyMB(auto).toFixed(0)} of ${(AUTO / MB).toFixed(0)} MB; busiest ${over(loadOf(auto)).toFixed(2)}x the even share)`);
  ok(manual.placedHolders('beg').length === 3 && over(loadOf(manual)) <= 1.3, `T-5504 Cores picked: the zone on all 3 workers, busiest ${over(loadOf(manual)).toFixed(2)}x the even share (at most 1.3), ${copyMB(manual).toFixed(0)} MB of ${(MANUAL / MB).toFixed(0)}`);
}

{
  // The two largest rows from boblovespi's NYC day 489 isolate the effect of the saved copy size.
  const nyc = [20783, 15668, 20810, 11630, 5576, 3676, 97];
  const market = [11592, 8898, 11353, 6185, 2209, 912, 128];
  const reload = (row) => {
    const h = new Holding(3);
    h.capped = true;
    h.seed({ nyc: row, [MARKET_UNIT]: market });
    h.planAll([{ id: 'nyc' }, { id: MARKET_UNIT }], 3, ROOM, AUTO, byIndex(3));
    return h;
  };
  const sized = reload(nyc), unsized = reload(nyc.slice(0, 6));
  ok(unsized.placedHolders('nyc').length === 1, 'Auto holds NYC once without saved MB');
  ok(sized.placedHolders('nyc').length > 1, 'Auto shares NYC before packs open with saved MB');
  const peak = (h) => Math.max(...h.loads());
  ok(peak(sized) < peak(unsized), `Auto sharing reduces the busiest worker from ${peak(unsized)} to ${peak(sized)} ms`);

  // A city edit solves New York alone: the periods the plan gave one worker to make up for the market are dealt evenly.
  const two = new Holding(2);
  two.seed({ nyc, [MARKET_UNIT]: market });
  two.planAll([{ id: 'nyc' }, { id: MARKET_UNIT }], 2, ROOM, Infinity, byIndex(2));
  const ms = nyc.slice(0, 5), all = 31, deal = [...two.solver('nyc')], loads = two.loads().join();
  const share = (at) => { const l = [0, 0]; at.forEach((w, q) => { l[w] += ms[q]; }); return Math.max(...l) / sum(ms); };
  const [even] = evenOut([{ at: deal, ms, todo: all }]);
  ok(share(deal) > 0.75 && share(even) <= 0.52, `a New York edit on 2 workers: the busiest has ${(100 * share(deal)).toFixed(0)}% as planned, ${(100 * share(even)).toFixed(0)}% dealt evenly (at most 52)`);
  two.noteNow(['nyc'], { nyc: even });
  ok(two.solver('nyc').join() === deal.join() && two.loads().join() === loads && two.now('nyc').join() === even.join(), 'the planner\'s own deal is unchanged by an edit');
  two.noteNow(['nyc'], { nyc: [0, 1, 2, 0, 1] });
  ok(two.now('nyc') === undefined, 'a map naming a worker that does not hold the city is dropped');
  const real = [28213, 19075, 25441, 19543, 11589], halves = [0, 0];
  evenOut([{ at: [1, 0, 0, 1, 0], ms: real, todo: all }])[0].forEach((w, q) => { halves[w] += real[q]; });
  ok(Math.max(...halves) / Math.min(...halves) <= 1.1, `the real New York save, where no single move helps: ${halves.join(' / ')} ms, within 10%`);
  const same = (z) => evenOut([z])[0].join() === z.at.join();
  ok([0, 1, 2, 3, 4].every((q) => same({ at: deal, ms, todo: 1 << q })), 'one period to do: nothing moves');
  ok(same({ at: deal, ms: ms.map((x, q) => (q === 1 ? -1 : x)), todo: all }), 'an unknown time: nothing moves');
  ok(new Set(evenOut([{ at: [0, 0, 0, 0, 1], ms: [1, 1, 1, 1, 100], todo: all }, { at: [1, 1, 1, 1, 1], ms, todo: all }])[0]).size === 2, 'no holder is emptied');
}

{
  // A pack can fit in the worker's existing heap, leaving no measured growth on open.
  const h = new Holding(1);
  h.planAll([{ id: 'beg', mem: 6 * MB }], 1, ROOM);
  h.noteMeasured('beg', { open: 1, cost: trueCost(belgrade()[0]) });
  h.noteWork([650 * MB]);
  ok(h.savedCosts().beg?.[6] === 656, 'A solve saves estimated held bytes plus working bytes when opening measured no growth');
}

/** the guess `Holding` makes for a unit with no measured costs (cities by trips, the market at 40% of the whole) */
function guessCost(units, u) {
  const cities = units.filter((x) => x.id !== MARKET_UNIT), trips = sum(cities.map((x) => x.trips));
  const ms = u.id === MARKET_UNIT ? (trips * 0.4) / 0.6 : u.trips;
  return P.map((c) => (c * ms) / PSUM);
}

{
  // no room for copies: the plan holds each unit once and never passes the pool's room to chase balance
  const units = tokyo(), n = 3, base = sum(units.map((u) => u.mem));
  const p = plan(units, n, ROOM, base, false);
  ok(Object.values(p.holders).every((h) => h.length === 1), 'Tokyo-like, room for no copy: every unit held once');
  ok(sum(p.mem) <= base, `Tokyo-like, room for no copy: total ${(sum(p.mem) / GB).toFixed(2)} GB within ${(base / GB).toFixed(2)}`);
  ok(!sound(p, units, n), `Tokyo-like, room for no copy: every period solved by exactly one holder ${sound(p, units, n)}`);
  // room for the market's two copies (its guess is the larger) and one of the city's: taken, the pool's room kept
  const one = plan(units, n, ROOM, base + 1.6 * GB, false);
  ok(sum(one.mem) <= base + 1.6 * GB && one.holders[MARKET_UNIT].length === 3 && one.holders.tokyo.length === 2, `Tokyo-like, room for 3 copies: the market on 3 workers, the city on 2 (${one.holders.tokyo}), total within room`);
  // a worker's own room: copies never put one over it
  const tight = plan(units, n, 1.3 * GB, Infinity, false);
  ok(tight.mem.every((m) => m <= 1.3 * GB) || !planHolding({ units: units.map((u) => ({ id: u.id, mem: u.mem, cost: trueCost(u) })), workers: n, room: 1.3 * GB }).fits, `Tokyo-like, 1.3 GB a worker: every worker within it (${tight.mem.map((m) => (m / MB).toFixed(0)).join(' / ')} MB)`);
}

{
  // one worker: nothing to split
  const units = belgrade();
  const p = plan(units, 1, ROOM, Infinity, false);
  ok(Object.values(p.holders).every((h) => h.length === 1 && h[0] === 0), 'one worker: everything held once on worker 0');
}

// ---- 2. the early lookup's pack hold ----
{
  const sent = [];
  const hold = new OpenHold();
  ok(!hold.hold(() => sent.push('a')) && !hold.on, 'not armed: an open goes at once');
  hold.arm();
  ok(hold.on && hold.hold(() => sent.push('b')) && hold.hold(() => sent.push('c')), 'armed: opens are held');
  ok(sent.join() === '', 'armed: nothing sent while held');
  hold.release();
  ok(sent.join() === 'b,c' && !hold.on, `released: every held open sent once, in order (${sent.join()})`);
  hold.release();
  ok(!hold.hold(() => sent.push('d')) && sent.join() === 'b,c', 'released again: nothing sent twice; later opens go at once');
  hold.arm(); hold.arm();
  hold.hold(() => sent.push('e'));
  hold.release();
  ok(sent.filter((x) => x === 'e').length === 1, 'armed twice: one queue, sent once');
}

{
  const snapshot = { stations: [], lines: [] };
  ok(holdsAhead({ ahead: { save: 'k', snapshot, build: BUILD } }, 'k'), 'holdsAhead: this build\'s network for this save key holds');
  ok(!holdsAhead({ ahead: { save: 'k', snapshot, build: 'other' } }, 'k'), 'holdsAhead: another build\'s network does not hold (its drop would cost the load its packs)');
  ok(!holdsAhead({ ahead: { save: 'k', snapshot } }, 'k'), 'holdsAhead: an ahead from before T-5453 (no build) does not hold');
  ok(!holdsAhead({ ahead: { save: 'other', snapshot, build: BUILD } }, 'k') && !holdsAhead(null, 'k'), 'holdsAhead: another save key, or none kept, does not hold');
}

{
  const track = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  const h = { city: 'tokyo', fares: { base: 2, perKm: 0.1, ref: 'JP' }, fleet: 3, mode: 'normal' };
  const k = await saveNetKey(track, h);
  ok(k === await saveNetKey(track.slice(), { ...h }), 'saveNetKey: the same inputs, the same key (a save written and loaded again)');
  ok(k === await saveNetKey(track, { ...h, fares: { ...h.fares, ref: 'US' } }), 'saveNetKey: the reference country changes no key (T-2679)');
  ok(k !== await saveNetKey(track, { ...h, fleet: 4 }) && k !== await saveNetKey(new Uint8Array([...track.slice(0, 11), 99]), h), 'saveNetKey: another fleet or network, another key (an edit)');
  // an eras tail (ERA2) of 4 bytes: pruned by autosaves, so not keyed (T-2588)
  const eras = new Uint8Array([...track, 9, 9, 9, 9, 4, 0, 0, 0, ...'ERA2'.split('').map((c) => c.charCodeAt(0))]);
  ok(k === await saveNetKey(eras, h), 'saveNetKey: the eras tail is not keyed');
}

console.log(fails ? `\n${fails} FAILED` : '\nall passed');
process.exit(fails ? 1 : 0);
