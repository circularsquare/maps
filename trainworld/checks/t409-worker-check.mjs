// T-409: the market's pairs split by track network. Runs the real demand worker in Node (as
// t149-worker-check.mjs does) with the market, Boston and Philadelphia open, on three networks: a
// Boston line alone, a Philadelphia line alone, and both (no track between them). With both, the
// two lines must solve as two clusters, and each line's loads, its city's figures and its part of
// the market must equal those of the network holding that line alone, to the bit; the market's
// rail is the two parts' added, its trips counted once. Then an edit to the Boston line, timed to
// the worker's done, split and with the market's zones as one (`oneMarket`, `?perfOff=split`).
// Run from the maps root: node trainworld/checks/t409-worker-check.mjs
import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { ARTIFACTS, bundleDemandWorker, startWorker, workerPack as pack, marketPacks, marketRows } from './lib.mjs';
const wrapper = await bundleDemandWorker('t409');
const start = () => startWorker(wrapper);
// T-2527: four packs, so that each test line crosses a zone line. The Boston line runs from South Station
// to Providence, over the line between the Boston and Providence packs (two stops on each side of the
// Boston pack's southern edge, at the cells where its walking outings are); the Philadelphia line runs out
// to Lancaster County. Lines inside the Boston and Philadelphia packs alone carried no outing across a
// zone line (part 5 was 0 every period) and ~1e-7 of market rail.
const IDS = ['bos', 'pvd', 'phl', 'lcs'];
const LINES = {
  bos: [[-71.0552, 42.3523], [-71.2410, 42.0090], [-71.3140, 42.0090], [-71.4128, 41.8290]],
  phl: [[-75.1818, 39.9556], [-75.4830, 40.0420], [-75.7040, 40.0060], [-76.1000, 40.0200]],
};
// lib.mjs's network(), for these lines
const FRAME = { kind: 'equirect', lon: -73.985, lat: 40.758 }, R = 6371008.8, RAD = Math.PI / 180;
const xyOf = ([lon, lat]) => [R * (lon - FRAME.lon) * RAD * Math.cos(FRAME.lat * RAD), R * (lat - FRAME.lat) * RAD];
function network(ids, tph = { bos: [12, 10, 6], phl: [12, 10, 6] }) {
  const stXY = [], lineN = [], stops = [], times = [], tphs = [], cars = [], hopKm = [];
  for (const id of ids) {
    const s0 = stXY.length / 2, pts = LINES[id].map(xyOf), m = pts.length;
    for (const p of pts) stXY.push(...p);
    lineN.push(m);
    for (let k = 0; k < m; k++) stops.push(s0 + k);
    const t = new Array(6 * m).fill(0);
    for (let lev = 0; lev < 3; lev++) for (let k = 0; k < m - 1; k++) { t[lev * m + k] = 180; t[(3 + lev) * m + k + 1] = 180; }
    times.push(...t);
    tphs.push(...tph[id]);
    cars.push(6);
    const km = pts.slice(1).map((p, k) => Math.hypot(p[0] - pts[k][0], p[1] - pts[k][1]) / 1000);
    hopKm.push(...km, 0, ...km.slice().reverse(), 0);
  }
  return { frame: FRAME, stXY: new Float32Array(stXY), complex: new Uint32Array(stXY.length / 2).map((_, i) => i), lineN: new Uint32Array(lineN), stops: new Uint32Array(stops), times: new Float32Array(times), tph: new Float32Array(tphs), cars: new Float32Array(cars), fare: { base: 2.9, perKm: 0.1 }, hopKm: new Float32Array(hopKm) };
}
// T-377: the zones' market packs; T-776: the world market's rows, which the page sends with the first
const ROWS = marketRows();
const market = marketPacks(IDS);
const ROUNDS = 3;
const finals = (msgs, version) => [...new Map(msgs.filter((m) => m.kind === 'result' && !m.cluster && m.version === version && m.summary[0] === ROUNDS).map((m) => [m.period, m])).values()].sort((a, b) => a.period - b.period);
async function worker() {
  const k = start(); await k.next((m) => m.kind === 'boot');
  k.w.postMessage({ kind: 'init', packs: IDS.map(pack), intercity: market, rows: ROWS, periods: [0, 1, 2, 3, 4] });
  const r = await k.next((m) => m.kind === 'ready' || m.kind === 'failed'); assert.equal(r.kind, 'ready', r.error);
  return k;
}
async function solve(k, version, net, extra = {}) {
  const from = k.messages.length, t0 = performance.now();
  k.w.postMessage({ kind: 'solve', version, net, rounds: ROUNDS, ...extra });
  const done = await k.next((m) => (m.kind === 'done' && m.version === version) || m.kind === 'failed', from);
  assert.equal(done.kind, 'done', done.error);
  const plan = k.messages.slice(from).find((m) => m.kind === 'plan' && m.version === version);
  return { ms: Math.round(performance.now() - t0), results: finals(k.messages.slice(from), version), clusters: done.clusters, plan };
}
const same = (x, y, what) => { assert.equal(x.length, y.length, `${what} length`); for (let i = 0; i < x.length; i++) assert(Object.is(x[i], y[i]), `${what}[${i}] ${x[i]} vs ${y[i]}`); };
const noMs = (v) => Array.from(v).map((x, i) => (i === 4 ? 0 : x));

const out = {};
const run = async (ids) => { const k = await worker(); const r = await solve(k, 1, network(ids)); await k.w.terminate(); return r; };
const [bos, phl] = [await run(['bos']), await run(['phl'])];
const kb = await worker();
const both = await solve(kb, 1, network(['bos', 'phl']));
assert.equal(both.plan.solving.length, 2, `two clusters: ${JSON.stringify(both.plan.solving)}`);
const nb = 2 * 4; // route nodes of a 4-stop line
let walkersTaken = 0;
for (let q = 0; q < 5; q++) {
  const [B, b, p] = [both.results[q], bos.results[q], phl.results[q]];
  for (const f of ['seg', 'board', 'alight', 'loadOfCrush']) {
    same(B[f].slice(0, nb), b[f], `period ${q} Boston line ${f}`);
    same(B[f].slice(nb), p[f], `period ${q} Philadelphia line ${f}`);
  }
  same(noMs(B.citySummary.bos), noMs(b.citySummary.bos), `period ${q} Boston's summary`);
  same(noMs(B.citySummary.phl), noMs(p.citySummary.phl), `period ${q} Philadelphia's summary`);
  same(noMs(B.citySummary.pvd), noMs(b.citySummary.pvd), `period ${q} Providence's summary`);
  const [m, mb, mp] = [B.intercitySummary, b.intercitySummary, p.intercitySummary];
  // T-2527: real figures (the lines used to carry ~1e-7): the least over the periods is 23 and 3
  assert(mb[2] > 10 && mp[2] > 1, `period ${q}: both parts carry longer trips: ${mb[2]}, ${mp[2]}`);
  assert.equal(m[2], mb[2] + mp[2], `period ${q} market rail`);
  assert.equal(m[1], mb[1], `period ${q} market trips once`);
  assert.equal(mb[1], mp[1]);
  // the market's parts (marketParts.ts): longer trips, commutes, everyday legs across a zone line, then
  // four per purpose; each block's rail is the parts' added, its walkers those with no rail (the same
  // on any network) minus what each part's rail takes, the rest taken once
  const [P, Pb, Pp] = [B.intercityParts, b.intercityParts, p.intercityParts];
  // T-2527: the Boston line carries everyday rail across a zone line (the least over the periods is 0.8)
  assert(Pb[5] > 0.1 && Pb[4] > 1000, `period ${q}: everyday rail across a zone line: ${Pb[5]} of ${Pb[4]} legs`);
  // T-2573: and takes walkers (stops 2 and 3 serve Boston zone 597 and Providence zone 758, 2.5 km apart
  // across the pack line; 1.5, 1.4 and 0.25 walking legs in periods 0-2)
  walkersTaken += Pb[7] - Pb[6];
  const walkAt = new Map([[6, 7], ...Array.from({ length: (P.length - 8) >> 2 }, (_, k) => [8 + 4 * k + 2, 8 + 4 * k + 3])]);
  for (const base of walkAt.values()) assert(Object.is(Pb[base], Pp[base]), `period ${q} market parts[${base}] the same on any network`);
  const railAt = (i) => (i < 6 ? i % 2 === 1 : i >= 8 && (i - 8) % 4 === 1);
  same(P, P.map((_, i) => {
    if (walkAt.has(i)) { const w = Pb[walkAt.get(i)]; return Math.max(0, w - ((w - Pb[i]) + (w - Pp[i]))); }
    return railAt(i) ? Pb[i] + Pp[i] : Pb[i];
  }), `period ${q} market parts`);
  // T-1008: the corridors with rail (row, rail, commute rail), each part's added up
  const railOf = (r) => { const m = new Map(); for (let i = 0; i < r.corridorRail.length; i += 3) m.set(r.corridorRail[i], [r.corridorRail[i + 1], r.corridorRail[i + 2]]); return m; };
  const [rB, rb, rp] = [railOf(B), railOf(b), railOf(p)];
  same([...rB.keys()], [...new Set([...rb.keys(), ...rp.keys()])].sort((x, y) => x - y), `period ${q} corridors with rail`);
  for (const [j, [r, c]] of rB) same([r, c], [(rb.get(j)?.[0] ?? 0) + (rp.get(j)?.[0] ?? 0), (rb.get(j)?.[1] ?? 0) + (rp.get(j)?.[1] ?? 0)], `period ${q} corridor ${j}`);
  same(B.corridorShares, b.corridorShares, `period ${q} corridor shares`);
}
assert(walkersTaken > 1, `the Boston line takes walkers: ${walkersTaken} walking legs`);
out.figures = { periods: 5, lineLoadsCitySummariesMarketParts: 'identical', marketRail: both.results.map((r, q) => [r.intercitySummary[2], bos.results[q].intercitySummary[2], phl.results[q].intercitySummary[2]]),
  // everyday legs across a zone line: rail (both, Boston's, Philadelphia's), walkers, walkers with no rail
  marketEveryday: both.results.map((r, q) => [r.intercityParts[5], bos.results[q].intercityParts[5], phl.results[q].intercityParts[5], r.intercityParts[6], r.intercityParts[7]]) };
// an edit to the Boston line: split, Philadelphia's cluster is kept
const edit = network(['bos', 'phl'], { bos: [14, 10, 6], phl: [12, 10, 6] });
const back = network(['bos', 'phl']);
const timed = async (k, v0, extra) => {
  const runs = [];
  for (let i = 0; i < 2; i++) {
    const r = await solve(k, v0 + i, i % 2 ? back : edit, extra);
    runs.push({ ms: r.ms, clusters: r.clusters, solving: r.plan.solving });
  }
  return runs;
};
out.split = { first: both.ms, edits: await timed(kb, 2, {}) };
await kb.w.terminate();
const ko = await worker();
const one = await solve(ko, 1, network(['bos', 'phl']), { oneMarket: true });
assert.equal(one.plan.solving.length, 1, 'one cluster through the market');
out.oneMarket = { first: one.ms, edits: await timed(ko, 2, { oneMarket: true }), marketRailDiff: one.results.map((r, q) => r.intercitySummary[2] - both.results[q].intercitySummary[2]) };
await ko.w.terminate();
writeFileSync(join(ARTIFACTS, 't409', 't409-worker-check.json'), JSON.stringify(out, null, 1));
console.log(JSON.stringify(out));
console.log('PASS t409-worker-check');
