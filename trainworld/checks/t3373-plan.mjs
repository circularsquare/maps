// T-3373 B: unit tests of the holding planner (app/src/workers/demandPlan.ts), loaded in Node (22.18+ strips
// its types). No browser.   node trainworld/checks/t3373-plan.mjs
import { planHolding, everywhere, measure, spanOf, keepPlaced, Holding, MARKET_UNIT } from '../app/src/workers/demandPlan.ts';
import { isDeepStrictEqual } from 'node:util';

let fails = 0;
const ok = (cond, what) => { console.log(`${cond ? 'PASS' : 'FAIL'}  ${what}`); if (!cond) fails++; };
const P = [126, 125, 120, 120, 67];
const total = P.reduce((s, x) => s + x, 0);
const unit = (id, share, mem) => ({ id, cost: P.map((c) => (c * share * 1000) / total), mem });
const two = (w) => (w === 0 ? [0, 3, 4] : [1, 2]);
const byIndex = (n) => (w) => [0, 1, 2, 3, 4].filter((q) => q % n === w);
const max = (a) => Math.max(...a);

function sound(plan, units, n, room) {
  for (const u of units) {
    const hs = plan.holders[u.id], sv = plan.solver[u.id];
    if (!hs?.length || new Set(hs).size !== hs.length || hs.some((w) => w < 0 || w >= n)) return `${u.id}: bad holders ${hs}`;
    if (sv.length !== u.cost.length || sv.some((w) => !hs.includes(w))) return `${u.id}: a period solved off its holders ${sv} / ${hs}`;
  }
  const m = measure(units, n, plan.holders, plan.solver, room);
  if (m.load.some((x, w) => Math.abs(x - plan.load[w]) > 1e-6) || m.mem.some((x, w) => x !== plan.mem[w])) return 'loads or memory not its own';
  return '';
}

// a many-zone save: a market 30% of the passes, 170 cities of falling size (all-China's shape)
const china = [unit('market', 0.3, 450), ...Array.from({ length: 170 }, (_, i) => unit('z' + String(i).padStart(3, '0'), 0.7 * (1 / (i + 4)) / Array.from({ length: 170 }, (_, k) => 1 / (k + 4)).reduce((s, x) => s + x, 0), 3 + 300 / (i + 4)))];
// New York's shape: one city 3/4 of the work
const nyc = [unit('nyc', 0.75, 130), unit('market', 0.2, 185), unit('nhv', 0.03, 15), unit('hfd', 0.02, 15)];

for (const [name, units] of [['many zones', china], ['one dominant city', nyc]]) {
  for (const n of [1, 2, 3]) {
    const room = 1e12;
    const p = planHolding({ units, workers: n, room }, n === 2 ? two : byIndex(n));
    ok(!sound(p, units, n, room), `${name}, ${n} workers: every period of every unit solved by exactly one of its holders ${sound(p, units, n, room)}`);
    const today = everywhere(units, n, n === 2 ? two : byIndex(n));
    ok(max(p.load) <= max(today.load) + 1e-9, `${name}, ${n} workers: never slower than today's pool (${max(p.load).toFixed(0)} against ${max(today.load).toFixed(0)})`);
  }
}

{
  const p = planHolding({ units: china, workers: 1, room: 1e12 });
  ok(Object.values(p.holders).every((h) => h.length === 1 && h[0] === 0), 'one worker: everything held once on worker 0 (stage A)');
  const all = everywhere(china, 3, byIndex(3));
  ok(Object.values(all.holders).every((h) => h.length === 3) && !sound(all, china, 3, Infinity), 'everything everywhere is a plan too (today\'s pool)');
}

{
  const room = 1100;
  const p = planHolding({ units: china, workers: 2, room }, two);
  ok(p.fits && p.mem.every((m) => m <= room), `many zones, 2 workers within ${room} each: ${p.mem.map((m) => m.toFixed(0)).join(', ')}`);
  ok(p.holders.market.length === 1, 'many zones, 2 workers: the market (30%) held once');
  const even = (p.load[0] + p.load[1]) / 2;
  ok(max(p.load) <= even * 1.15 + 1e-9, `many zones, 2 workers: busiest within 15% of the even share (${(max(p.load) / even).toFixed(3)})`);
}

{
  const p = planHolding({ units: nyc, workers: 3, room: 1e12 }, byIndex(3));
  ok(p.holders.nyc.length >= 2 && new Set(p.solver.nyc).size >= 2, `one dominant city, 3 workers: the city copied with its periods split (${p.holders.nyc}, ${p.solver.nyc})`);
  const small = [unit('nyc', 0.75, 130), unit('market', 0.2, 140), unit('nhv', 0.03, 15), unit('hfd', 0.02, 15)];
  const tight = planHolding({ units: small, workers: 3, room: 144 }, byIndex(3));
  ok(tight.fits && tight.holders.nyc.length === 1, 'one dominant city, 3 workers, no room for a copy: held once, within room');
}

{
  const a = planHolding({ units: china, workers: 3, room: 900 }, byIndex(3));
  const b = planHolding({ units: china.slice().reverse(), workers: 3, room: 900 }, byIndex(3));
  ok(JSON.stringify(a.holders) === JSON.stringify(Object.fromEntries(Object.keys(a.holders).map((k) => [k, b.holders[k]]))) && JSON.stringify(a.solver) === JSON.stringify(Object.fromEntries(Object.keys(a.solver).map((k) => [k, b.solver[k]]))), 'the same plan whatever order the units come in');
  const ties = [unit('b', 0.5, 1), unit('a', 0.5, 1)];
  const t = planHolding({ units: ties, workers: 2, room: 10 });
  ok(t.holders.a[0] === 0 && t.holders.b[0] === 1, 'equal units: ties broken by id, then worker index');
}

{
  // a market-heavy save whose small zones take longer to open than to solve: some go to the market's worker
  const zones = Array.from({ length: 10 }, (_, i) => ({ ...unit('z' + i, 0.04, 5), open: 60 }));
  const units = [{ ...unit('market', 0.6, 400), open: 15 }, ...zones];
  const plain = planHolding({ units: units.map(({ open, ...u }) => u), workers: 2, room: 1e12, over: Infinity });
  const p = planHolding({ units, workers: 2, room: 1e12, over: Infinity });
  const m = p.holders.market[0];
  ok(spanOf(units, p) < spanOf(units, plain) && zones.some((z) => p.holders[z.id][0] === m), `opening counted: zones join the market's worker, load ${spanOf(units, p).toFixed(0)} against ${spanOf(units, plain).toFixed(0)}`);
}

{
  const p = planHolding({ units: [unit('big', 1, 50)], workers: 2, room: 10 });
  ok(!p.fits, 'a unit past every worker\'s room: the plan says it does not fit');
}

// stage 3's page-side dealing (`Holding`): zones as they are asked for, the market after them
{
  const h = new Holding(2), zones = Array.from({ length: 170 }, (_, i) => ['z' + i, 1e6 / (i + 4)]);
  for (const [id, c] of zones) h.holder(id, c);
  const m = h.holder(MARKET_UNIT), load = h.loads(), mean = (load[0] + load[1]) / 2;
  ok(m === 1 && Math.max(...load) <= mean * 1.15, `Holding, 2 workers: the market on the last, loads within 15% (${load.map((x) => (x / mean).toFixed(2)).join(', ')})`);
  ok(zones.every(([id]) => h.holder(id) === h.placed(id)) && h.holder('z0') === h.placed('z0'), 'Holding: a unit keeps its holder');
  const on1 = zones.filter(([id]) => h.placed(id) === 1).map(([id]) => id), was0 = zones.filter(([id]) => h.placed(id) === 0).map(([id]) => id);
  const moved = h.shrink(1);
  ok(moved.length === on1.length + 1 && moved.includes(MARKET_UNIT) && was0.every((id) => !moved.includes(id)) && zones.every(([id]) => h.placed(id) === 0) && h.placed(MARKET_UNIT) === 0, `Holding: a cut to 1 moves only what worker 1 held (${moved.length})`);
  // stage 7: grow / re-deal across 3 workers and drop closed units (market is 40% alone on worker 2, cities split evenly on 0 and 1)
  const redealt = h.redeal(3), load3 = h.loads(), mean3 = load3.reduce((s, x) => s + x, 0) / 3;
  ok(h.workers === 3 && h.placed(MARKET_UNIT) === 2 && Math.abs(load3[0] - load3[1]) <= mean3 * 0.05, `Holding: redeal to 3 balances city workers (${load3.map((x) => (x / mean3).toFixed(2)).join(', ')})`);
  ok(redealt.length > 0 && redealt.every((m) => m.from === 0 && m.to === h.placed(m.unit) && m.to > 0), `Holding: redeal reports moved units (${redealt.length})`);
  const beforeDrop = h.loads().reduce((s, x) => s + x, 0);
  h.drop('z0');
  const afterDrop = h.loads().reduce((s, x) => s + x, 0);
  ok(h.placed('z0') === undefined && afterDrop < beforeDrop && !h.redeal(2).some((m) => m.unit === 'z0'), 'Holding: drop forgets a closed unit');
}

// stage 8: copies of dominant cities / market, saved costs, between-solve re-deal, shrinkPlan, late zone
{
  const h = new Holding(2);
  const nycSpecs = [
    { id: 'nyc', trips: 76e6, mem: 160e6 },
    { id: 'li', trips: 5e5, mem: 10e6 },
    { id: 'nhv', trips: 4e5, mem: 10e6 },
    { id: MARKET_UNIT, mem: 200e6 },
  ];
  const specs = [...nycSpecs, { id: 'warsaw', trips: 1e6, mem: 20e6 }];
  const plan = (rows) => {
    const holding = new Holding(3);
    holding.seed(rows);
    holding.planAll(specs, 3, 1e9, 1.5e9, byIndex(3));
    return holding;
  };
  const guessed = plan(), partial = plan({
    nyc: [1, 1, 1, 0, 0, 4236, 32], [MARKET_UNIT]: [12, 2, 11, 0, 0, 1063, 105], warsaw: [0, 0, 328, 161, 160],
  });
  const placement = (p) => [p.loads(), specs.map(({ id }) => [p.placedHolders(id), p.solver(id)])];
  ok(isDeepStrictEqual(placement(partial), placement(guessed)) && new Set(partial.solver('nyc')).size === 3 &&
    !Object.keys(partial.savedCosts()).length, 'T-7252: partial NYC, market and Warsaw rows plan like guesses and split NYC three ways');
  partial.noteMeasured('nyc', { cost: [0.3, 2, 3, 4, 5] });
  for (const missing of [0, -1]) {
    partial.noteMeasured('nyc', { cost: [9, 9, missing, 9, 9] });
    ok(isDeepStrictEqual(partial.savedCosts().nyc, [1, 2, 3, 4, 5]), `T-7252: a ${missing} period preserves the earlier measurement`);
  }
  ok(isDeepStrictEqual(plan(partial.savedCosts()).savedCosts().nyc, [1, 2, 3, 4, 5]), 'T-7252: sub-ms pass survives saving and seeding');
  h.planAll(nycSpecs, 2, 1e9, 1.5e9, two);
  const nycH2 = h.placedHolders('nyc') ?? [];
  const nycS2 = h.solver('nyc') ?? [];
  ok(nycH2.length === 2 && nycS2.length === 5 && new Set(nycS2).size === 2, `stage 8: dominant city copied on 2 workers (${nycH2.join(',')}; periods ${nycS2.join(',')})`);
  // T-5453: no cost measured, so the market's 40% is a guess (measured 23-65%): copied too while the pool has room
  ok((h.placedHolders(MARKET_UNIT) ?? []).length === 2 && new Set(h.solver(MARKET_UNIT)).size === 2, `T-5453: a guessed market copied with the guessed city (${h.solver(MARKET_UNIT)})`);
  // 3 workers with measured NYC costs (NYC 76%, market 23%): dominant city copied across all 3, market held once
  h.seed({ nyc: [1520, 1500, 1450, 1450, 800, 1200, 160], li: [15, 15, 14, 14, 8, 50, 10], nhv: [12, 12, 11, 11, 6, 40, 10], [MARKET_UNIT]: [460, 450, 430, 430, 240, 900, 200] });
  h.planAll(nycSpecs, 3, 1e9, 1.5e9, byIndex(3));
  ok((h.placedHolders('nyc') ?? []).length === 3 && new Set(h.solver('nyc')).size === 3, `stage 8: dominant city copied on 3 workers (${(h.solver('nyc') ?? []).join(',')})`);
  // shrinkPlan 3 -> 2 drops worker 2 and re-deals nyc over [0, 1] without re-fetching nyc
  const sh = h.shrinkPlan(2);
  const nycCh = sh.find((c) => c.unit === 'nyc');
  ok(nycCh && nycCh.remove.includes(2) && nycCh.add.length === 0 && (h.placedHolders('nyc') ?? []).join(',') === '0,1', 'stage 8: shrinkPlan keeps surviving copies and re-deals periods');
  // totalRoom blocks copies that would exceed pool budget
  const hTight = new Holding(2);
  hTight.planAll(nycSpecs, 2, 1e9, 400e6, two);
  ok((hTight.placedHolders('nyc') ?? []).length === 1, 'stage 8: totalRoom prevents copies past pool budget');
  // market-heavy save copies market when room allows
  const hMkt = new Holding(2);
  hMkt.seed({ a: [100, 100, 100, 100, 100, 10, 20], b: [100, 100, 100, 100, 100, 10, 20], [MARKET_UNIT]: [800, 800, 800, 800, 800, 50, 200] });
  hMkt.planAll([{ id: 'a', trips: 1e6, mem: 20e6 }, { id: 'b', trips: 1e6, mem: 20e6 }, { id: MARKET_UNIT, mem: 200e6 }], 2, 1e9, 1e9);
  ok((hMkt.placedHolders(MARKET_UNIT) ?? []).length === 2 && new Set(hMkt.solver(MARKET_UNIT)).size === 2, 'stage 8: dominant market copied when room allows');
  // savedCosts round-trip + seed plans from saved costs
  const saved = hMkt.savedCosts();
  ok(saved.a?.length === 7 && saved[MARKET_UNIT]?.[0] === 800 && saved[MARKET_UNIT]?.[6] === 200, 'stage 8: savedCosts exports pass ms, open ms and mem MB');
  // maybeRedeal: stays put when balanced, re-deals when > 25% imbalanced
  const hRe = new Holding(2);
  hRe.noteMeasured('x', { cost: [100, 100, 100, 100, 100], mem: 50e6 });
  hRe.noteMeasured('y', { cost: [100, 100, 100, 100, 100], mem: 50e6 });
  hRe.planAll([{ id: 'x', trips: 50, mem: 50e6 }, { id: 'y', trips: 50, mem: 50e6 }], 2, 1e9, 1e9);
  ok(hRe.maybeRedeal(1e9, 1e9) === null, 'stage 8: maybeRedeal does nothing when balanced');
  hRe.noteMeasured('x', { cost: [1000, 1000, 1000, 1000, 1000], mem: 50e6 });
  const rd = hRe.maybeRedeal(1e9, 1e9);
  ok(rd !== null && (hRe.placedHolders('x') ?? []).length === 2, 'stage 8: maybeRedeal copies dominant unit when >25% imbalanced');
  // late-opened zone goes to least loaded worker
  const lateW = hRe.holders('late', () => 10)[0];
  ok(lateW === 0 || lateW === 1, 'stage 8: late-opened zone placed on a worker');
}

// T-5434: the re-deal after a load's first solve keeps the market (and what else it can) on its worker: a moved
// unit is downloaded and opened again (the market's 17 MB of drives and every market pack)
{
  for (const [name, zones, n] of [['Tokyo', 13, 3], ['Tokyo', 13, 4], ['Belgrade', 9, 2], ['Belgrade', 9, 3]]) {
    const all = n === 2 ? two : byIndex(n);
    const h = new Holding(n);
    const specs = Array.from({ length: zones }, (_, i) => ({ id: 'z' + i, trips: Math.round(2e7 / (i + 1) ** 1.5), mem: 1.2e9 / (i + 1) ** 1.5 }));
    specs.push({ id: MARKET_UNIT, mem: 0.29 * 2 ** 30 });
    h.planAll(specs, n, 3e9, 8e9, all);
    const was = new Map(specs.map((s) => [s.id, h.placedHolders(s.id).join()]));
    // measured: the market costlier than its 40% estimate, then its opening
    for (const s of specs) {
      const ms = s.id === MARKET_UNIT ? 9000 : 6000 * (s.trips / 2e7);
      h.noteMeasured(s.id, { cost: P.map((w) => (ms * w) / total), open: s.id === MARKET_UNIT ? 4000 : 1500 * (s.trips / 2e7) });
    }
    const imb = h.imbalance(), rd = h.maybeRedeal(3e9, 8e9, all) ?? [];
    ok(!rd.some((c) => c.unit === MARKET_UNIT) && h.placedHolders(MARKET_UNIT).join() === was.get(MARKET_UNIT),
      `T-5434: ${name}-like load (${zones} zones, ${n} workers, ${imb.toFixed(2)}x busiest): the re-deal leaves the market (moved ${rd.map((c) => c.unit).join(',') || 'none'})`);
  }
  // a plan whose workers are only named differently moves nothing
  const swapped = { holders: { a: [0], [MARKET_UNIT]: [1] }, solver: {}, load: [], mem: [], fits: true };
  const to = keepPlaced(swapped, [unit('a', 0.5, 9), unit(MARKET_UNIT, 0.5, 300)], new Map([['a', [1]], [MARKET_UNIT, [0]]]), 3);
  ok(to.join() === '1,0,2', `T-5434: a plan's workers are renamed to where its units are (${to.join()})`);
  // the renaming is the exact best one, where heaviest-overlap-first picks lose: [plan holders, old holders, mem]
  const keptBy = (cases, to) => cases.reduce((s, [hs, was, mem]) => s + mem * hs.filter((a) => was.includes(to[a])).length, 0);
  for (const [what, n, cases, want] of [
    ['2 workers, a copied city', 2, [[[0, 1], [0], 250], [[0], [1], 200]], '1,0'],
    ['2 workers, the market and a city', 2, [[[0], [0], 320], [[1], [0], 250], [[0], [1], 310]], '1,0'],
    ['3 workers', 3, [[[0], [0], 10], [[0], [1], 9], [[1], [0], 9]], '1,0,2'],
  ]) {
    const plan = { holders: Object.fromEntries(cases.map(([hs], i) => ['u' + i, hs])) };
    const r = keepPlaced(plan, cases.map((c, i) => unit('u' + i, 0.1, c[2])), new Map(cases.map(([, was], i) => ['u' + i, was])), n);
    ok(r.join() === want, `T-5434: exact renaming beats greedy, ${what}: ${r.join()} keeps ${keptBy(cases, r)}`);
  }
  // against every renaming, on random plans of up to 5 workers with copies
  let seed = 7, worse = 0;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const perms = (n) => (n === 0 ? [[]] : perms(n - 1).flatMap((p) => Array.from({ length: n }, (_, i) => [...p.slice(0, i), n - 1, ...p.slice(i)])));
  const some = (n) => { const s = Array.from({ length: n }, (_, w) => w).filter(() => rnd() < 0.4); return s.length ? s : [Math.floor(rnd() * n)]; };
  for (let t = 0; t < 300; t++) {
    const n = 2 + (t % 4), cases = Array.from({ length: 2 + Math.floor(rnd() * 6) }, () => [some(n), some(n), 1 + Math.floor(rnd() * 400)]);
    const plan = { holders: Object.fromEntries(cases.map(([hs], i) => ['u' + i, hs])) };
    const r = keepPlaced(plan, cases.map((c, i) => unit('u' + i, 0.1, c[2])), new Map(cases.map(([, was], i) => ['u' + i, was])), n);
    if (new Set(r).size !== n || keptBy(cases, r) < Math.max(...perms(n).map((p) => keptBy(cases, p)))) worse++;
  }
  ok(worse === 0, `T-5434: the renaming keeps the most of every renaming on 300 random plans (${worse} short)`);
  // a genuine imbalance still re-deals, keeping the market where it is
  const g = new Holding(2);
  g.noteMeasured('a', { cost: [100, 100, 100, 100, 100], mem: 50e6, open: 50 });
  g.noteMeasured('b', { cost: [100, 100, 100, 100, 100], mem: 50e6, open: 50 });
  g.noteMeasured(MARKET_UNIT, { cost: [100, 100, 100, 100, 100], mem: 3e8, open: 4000 });
  g.planAll([{ id: 'a', mem: 50e6 }, { id: 'b', mem: 50e6 }, { id: MARKET_UNIT, mem: 3e8 }], 2, 1e9, 1e9);
  const m0 = g.placed(MARKET_UNIT);
  g.noteMeasured('b', { cost: [2000, 2000, 2000, 2000, 2000] });
  const grd = g.maybeRedeal(1e9, 1e9) ?? [];
  ok(grd.length > 0 && g.placed(MARKET_UNIT) === m0 && !grd.some((c) => c.unit === MARKET_UNIT), `T-5434: a big imbalance re-deals cities, the market stays (${grd.map((c) => c.unit).join(',')})`);
}

console.log(fails ? `${fails} failed` : 'all passed');
process.exit(fails ? 1 : 0);
