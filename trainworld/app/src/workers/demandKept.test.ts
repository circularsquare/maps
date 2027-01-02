// docs/demand-runtime.md "Solving clusters" (T-7598, T-7606): which figures an edit keeps, that figures with a hole
// in them never reach the page, that a city left alone solves nothing by itself (T-7621), and when an edit held behind
// a whole solve, a load's too (T-7944), goes and has its zone refined aside (T-7656); "Whose figures
// they are" (T-7920); and when the map shows a game being opened (T-7914).
// Run with: npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts

import type { PopView } from "./demandClusters";
import type { DemandNetwork, FromDemand, ToDemand } from "./demandProtocol";
import type { DemandClient } from "./demandClient";
import type { Service, Solve } from "./demandClientCores";
import type { JobCluster, Population } from "./demandWorkerState";

import "../game/testBrowser";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const { DemandApi, EverydayApi, IntercityApi } = await import("../wasm/demand/sim");
const { heldQ, holeIn, keptIn, LOCAL, setOn } = await import("./demandWorkerState");
const { sameView } = await import("./demandView");
const { TIMES_PER_STOP } = await import("../game/periods");
const ALL = 0b11111, DAY = [0, 1, 2, 3, 4];
/** a population of a kind holding the periods of `mask` solved */
const pop = (kind: { prototype: object }, mask = ALL) => Object.assign(Object.create(kind.prototype) as object, { solved_mask: () => mask }) as unknown as Population;

/** a zone's view of two lines: 3 stops of one running on past it, then 5 stops of one of its own */
const LINES = [3, 5], STOPS = 8, NODES = 2 * STOPS;
const zoneView = (): PopView => ({
  net: {
    stXY: Float32Array.from({ length: 2 * STOPS }, (_, k) => 1000 * k), complex: new Uint32Array(0), lineN: Uint32Array.from(LINES), stops: Uint32Array.from({ length: STOPS }, (_, k) => k),
    times: new Float32Array(TIMES_PER_STOP * STOPS).fill(100), tph: new Float32Array(DAY.length * LINES.length).fill(10), cars: Float32Array.of(8, 8), hopKm: new Float32Array(NODES).fill(1),
    fare: { base: 1, perKm: 0.1 }, span: new Float32Array(DAY.length * NODES).fill(0.5), gaps: new Float32Array(DAY.length * NODES).fill(1.5), stayS: new Float32Array(DAY.length * NODES).fill(20),
  } as unknown as DemandNetwork,
  stLocal: new Int32Array(0), nodeGlobal: new Uint32Array(NODES), pads: Uint32Array.of(0),
});
{
  const { periodSigs } = await import("./demandClusters");
  const { net } = zoneView();
  const { popFares } = await import("./popFares");
  for (const majority of [1, 2]) {
    const fareS = Float32Array.of(1, 2, ...Array(6).fill(majority));
    const market = popFares({ ...net, fareS, fare: { ...net.fare, perStop: -0.25 } }, null);
    assert(market.stopAt?.every((m, s) => m * market.perStop! === -0.25 * fareS[s]), "each call keeps its own fare as the majority changes");
  }
  const before = periodSigs(net);
  for (const perStop of [-0.1, 0.25, 0]) {
    const after = periodSigs({ ...net, fare: { ...net.fare, perStop } });
    assert(after.every((sig, q) => (sig === before[q]) === (perStop === 0)), "stop fare invalidates all periods and resets exactly");
  }
}
/** that view with line `l`'s `key` doubled in period `q` */
type Timed = "tph" | "times" | "span" | "gaps" | "stayS";
const moved = (key: Timed, l: number, q: number): PopView => {
  const v = zoneView(), a = v.net[key]!, o = l === 0 ? 0 : LINES[0], m = LINES[l], P = DAY.length;
  if (key === "tph") a[P * l + q] *= 2;
  else if (key === "times") for (const run of [0, 1]) for (let k = 0; k < m; k++) a[TIMES_PER_STOP * o + (run * P + q) * m + k] *= 2;
  else for (let k = 0; k < 2 * m; k++) a[q * NODES + 2 * o + k] *= 2;
  return v;
};

// what is kept
{
  const before = zoneView(), view = moved("tph", 1, 0);
  const a = pop(DemandApi), b = pop(DemandApi), now = DAY.map((q) => `cluster ${q}`);
  const c = { pops: [a, b], psig: now, views: new Map([[a, view], [b, view]]) } as unknown as JobCluster;
  // both accepted for the network as it is now; `b` was last set up on the one before
  for (const p of [a, b]) heldQ.set(p, now.map((s) => s + LOCAL));
  setOn.set(a, view);
  setOn.set(b, before);
  assert(keptIn(c, DAY, [b]) === 0b11110, "a period accepted on this network but set up on another is not kept once its zone is set up again");
  assert(keptIn(c, DAY, [a]) === ALL, "it is kept while the zone is left alone");
  setOn.set(b, view);
  assert(keptIn(c, DAY, [a, b]) === ALL, "and when the zone was last set up on this network");
  setOn.set(b, moved("tph", 1, 0));
  assert(keptIn(c, DAY, [b]) === ALL, "a period moved only elsewhere in the cluster is kept: the zone's own view is as it was");
  for (const key of ["tph", "times", "span", "gaps", "stayS"] as const) for (const q of DAY) {
    c.views.set(a, moved(key, 0, q));
    setOn.set(a, before);
    assert(keptIn(c, DAY, [a]) === (ALL & ~(1 << q)), `${key} moved in the view drop period ${q} alone, on a line that only crosses it too, as the sim does`);
  }
}

// which lines count for a zone
for (const key of ["tph", "times", "span", "gaps", "stayS"] as const) for (const q of DAY) {
  assert(!sameView(zoneView(), moved(key, 1, q)), `${key} of the zone's own line in period ${q} count`);
  assert(sameView(zoneView(), moved(key, 0, q)), `${key} of a line that only crosses it in period ${q} do not`);
}
// (an array of all 1s, or 0s for the extra stop seconds, is left out of a view)
for (const key of ["span", "gaps", "stayS"] as const) for (const l of [0, 1]) {
  const on = zoneView(), off = zoneView();
  on.net[key]!.fill(key === "stayS" ? 0 : 1);
  on.net[key]![l === 0 ? 0 : 2 * LINES[0]] = key === "stayS" ? 20 : 0.5;
  off.net[key] = key === "span" ? new Float32Array(0) : undefined;
  assert(sameView(on, off) === (l === 0) && sameView(off, on) === (l === 0), `${key} gone from the view count by their line`);
}

// what is a hole
{
  const a = pop(DemandApi), aHole = pop(DemandApi, 0b11011), e = pop(EverydayApi), market = pop(IntercityApi), marketHole = pop(IntercityApi, 0b11011);
  const hole = (pops: Population[], q = 2, pick?: (p: unknown) => boolean, elsewhere = false, totals: number[][] = [[1, 2]]) => holeIn([{ pops } as unknown as JobCluster], q, pick, elsewhere, totals);
  assert(hole([aHole]) === "commute period missing", "a commute period that is missing is a hole");
  assert(hole([aHole, e]) === "commute period missing", "with an outings layer too");
  assert(!hole([aHole, e], 1), "its other periods have none");
  assert(!hole([a, e]), "nor has a game with intercity off");
  assert(!hole([a, e, market]), "nor one with every population solved");
  assert(hole([a, e, marketHole]) === "market period missing", "a market period no worker holds is a hole");
  assert(!hole([a, e, marketHole], 2, undefined, true), "one the other worker holds is not");
  assert(!hole([a, aHole], 2, (p) => p !== aHole), "nor is a population this result does not count");
  assert(!hole([a], 2, undefined, false, [[0, 0], []]), "a zone with no trips has none");
  assert(hole([a], 2, undefined, false, [[1, 2], [1, NaN, 3]]) === "total not a number", "a total that is not a number is a hole");
}

// what the page does with one
const { DemandClientSolve } = await import("./demandClientSolve");
const { DemandClientPublish } = await import("./demandClientPublish");
const { DemandClientMemory } = await import("./demandClientMemory");
const { DemandClientCache } = await import("./demandClientCache");
const { demandUpdating, editsSettling, finalWorld } = await import("../game/demand");
const { DEMAND_DAYS } = await import("../game/days");
const { demandRecovered } = await import("../game/crashCount");
const { holeAsZero } = await import("./demandSums");
const { loadSizes, marketItem, ROUNDS, serviceSizes, wholeLeft } = await import("./demandLoadModel");
const { CITIES } = await import("../game/cities");

type SolveMsg = Extract<ToDemand, { kind: "solve" }>;
const network = (base = 1) => ({ fare: { base, perKm: 0.1 }, stations: [], lines: [] }) as unknown as Service;
const zone = CITIES[0].id;

const none = () => {}, no = () => false;
/** `o`, every member it lacks a function doing nothing */
const lax = <T extends object>(o: T): T => new Proxy(o, { get: (t, k) => (k in t ? t[k as keyof T] : none) });

function page(finalShown: boolean) {
  const solves: SolveMsg[] = [], went: Extract<ToDemand, { kind: "go" }>[] = [], did = { staleDone: 0, solveDone: 0, wrote: 0 };
  const h = {
    cur: null as Solve | null, waiting: null as { svc: Service; arrivedAt: number } | null, log: [] as Solve[], version: 0, computeN: 1, status: "ready",
    workers: [{ postMessage: (m: ToDemand) => { if (m.kind === "solve") solves.push(m); else if (m.kind === "go") went.push(m); } }],
    hold: null, versionBeforeGame: 0, gameSolved: finalShown, failed: "", holding: null, cacheSolve: null, idle: no, checkHold: none, latest: () => h.waiting?.svc ?? h.cur?.svc,
    fail(why: string) { h.failed = why; },
    packs: lax({ opened: new Set<string>(), solveNeed: () => new Set(), allOpen: () => true, firstZones: () => [], marketWanted: [], fetching: new Set(), fetchingUndecided: new Set(), fetchingBare: new Set(), bareOpen: new Set(), auxFetching: new Set(), auxOpen: new Set(), bareKept: new Map() }),
    levels: lax({ coarseOf: () => [], levelPosted: new Map(), leaving: () => [], levelChangePending: false }), bars: lax({ job: null }),
    asides: lax({ withFocus: <T,>(d: T) => d }),
    queries: lax({ pendingQueries: new Map(), aheadP: new Map(), modesP: null, inSums: <T,>(_m: unknown, _t: unknown, inline: () => T) => Promise.resolve(inline()), staleDone: () => { did.staleDone++; } }),
    solver: null as unknown as InstanceType<typeof DemandClientSolve>,
    pub: null as unknown as InstanceType<typeof DemandClientPublish>,
    memCtrl: null as unknown as InstanceType<typeof DemandClientMemory>,
    cache: null as unknown as InstanceType<typeof DemandClientCache>,
  };
  const client = h as unknown as DemandClient;
  h.solver = new DemandClientSolve(client);
  h.pub = new DemandClientPublish(client);
  h.memCtrl = Object.assign(new DemandClientMemory(client), { memShort: () => true, allReady: () => true });
  h.cache = Object.assign(new DemandClientCache(client), { cacheOn: true, writeStored: () => { did.wrote++; return Promise.resolve(true); } });
  const { solveDone } = h.pub;
  h.pub.solveDone = (s) => { did.solveDone++; solveDone.call(h.pub, s); };
  const view = { version: 0, day: 0, round: ROUNDS, final: finalShown, lines: new Map(), stations: new Map() };
  h.pub.days = DEMAND_DAYS.map(() => ({ view: finalShown ? view : null, cities: new Map(), intercity: null })) as unknown as typeof h.pub.days;
  const f0 = new Float32Array(0);
  const result = (period: number, more: object = {}, version = h.version) => h.solver.receive(0, { kind: "result", version, period, summary: [0, 1, 1, 0], citySummary: {}, intercitySummary: [], seg: f0, board: f0, alight: f0, loadOfCrush: f0, ms: 1, setupMs: 0, memBytes: 1, ...more } as unknown as FromDemand);
  const done = () => h.solver.receive(0, { kind: "done", version: h.version, memBytes: 5, localHeld: true } as unknown as FromDemand);
  const quiet = () => (h.memCtrl as unknown as { quietIn(): number }).quietIn() === 0;
  return { h, solves, went, did, asked: () => solves.length, result, done, quiet };
}
const HOLE = { hole: "commute period missing" };
async function settled({ pub }: ReturnType<typeof page>["h"]) {
  // A round can queue a zone refinement while it publishes.
  let tail: Promise<void>;
  do {
    tail = pub["dayQueue"];
    await tail;
  } while (tail !== pub["dayQueue"]);
}
const { gameLoadSeq, graphicsLossPlace, watchGraphics } = await import("../game/loading");
gameLoadSeq.value = 1;
const canvas: Record<string, () => void> = {};
watchGraphics({ addEventListener: (k: string, f: () => void) => { canvas[k] = f; } } as unknown as HTMLCanvasElement);
/** where the map's graphics would be lost now (T-7628) */
const lossPlace = () => { canvas.webglcontextlost(); canvas.webglcontextrestored(); return graphicsLossPlace(); };

// an edit already waiting at the second refusal
{
  const { h, asked, result } = page(true), later = network();
  h.solver.dispatch(network(), 0);
  result(0, HOLE);
  h.waiting = { svc: later, arrivedAt: 0 };
  result(0, HOLE);
  await settled(h);
  assert(asked() === 3 && h.cur!.svc === later && !h.waiting, "a waiting edit goes at once");
  assert(lossPlace() === "calculating", "the game's first whole solve is still to come");
}

{
  const { h, solves, asked, result } = page(true), first = network(), later = network(), shown = h.pub.days;
  h.pub.netWorld.set(first, 7);
  h.solver.dispatch(first, 0);
  assert(asked() === 1 && !solves[0].fresh, "an edit's solve may keep figures");
  result(0);
  result(1, HOLE);
  assert(asked() === 2 && solves[1].fresh && h.cur!.svc === first, "a hole asks for the same network again with nothing kept");
  assert(demandRecovered.peek() === "hole in figures: commute period missing, asked again", "and is told to twstats");
  result(2, HOLE, 1);
  assert(asked() === 2, "what the refused solve still sends is nothing");
  h.waiting = { svc: later, arrivedAt: 0 };
  h.solver.flush();
  assert(asked() === 2 && h.solver.firm(), "an edit waits for it as for any whole solve");
  h.waiting = null;
  result(0, HOLE);
  assert(asked() === 2 && !h.failed, "a second hole asks no more");
  assert(!h.solver.firm(), "and holds no edit back");
  await settled(h);
  assert(!demandUpdating.peek() && finalWorld.peek() === 7, "nothing waits for its figures");
  assert(lossPlace() === "game", "the game's first calculation is over");
  assert(h.pub.days === shown, "the last finished ones stay");
  for (const q of DAY) result(q);
  assert(h.pub.days === shown && asked() === 2, "none of it is taken any more");
  h.waiting = { svc: later, arrivedAt: 0 };
  h.solver.flush();
  assert(asked() === 3 && !solves[2].fresh && h.cur!.svc === later && demandUpdating.peek(), "a later edit goes as ever");
}
// a second hole with the workers in step (a zone just opened): they are let go, and what waits goes
{
  const { h, solves, went, did, asked, result, done, quiet } = page(true), later = network(), shown = h.pub.days;
  h.memCtrl.lastStir = -Infinity;
  const kept = h.pub as unknown as { localEdits: number; refreshTimer: number };
  kept.localEdits = 1; // the figures shown are an edit's local result
  h.packs.opened.add(zone);
  h.solver.dispatch(network(), 0);
  result(0, HOLE);
  assert(asked() === 2 && solves[1].barrier && !went.length, "a zone just opened is solved in step");
  assert(h.memCtrl.solving() && !quiet(), "the solve asked again runs");
  kept.refreshTimer = 0;
  result(0, HOLE);
  assert(!h.memCtrl.solving() && quiet(), "a solve refused twice is over before its workers are done");
  assert(went.length === 1 && went[0].version === h.version && went[0].round === ROUNDS, "its workers wait for no round");
  await settled(h);
  assert(h.pub.days === shown && !h.failed && !demandUpdating.peek(), "the last finished figures stay");
  assert(kept.localEdits === 1 && kept.refreshTimer, "and their refresh is still to come");
  done();
  assert(!did.solveDone && kept.localEdits === 1 && !did.wrote, "its `done` counts, caches and deals nothing");
  assert(did.staleDone === 1 && h.cur!.memBytes[0] === 5 && h.solver.doneBy.size === 1, "but its memory is noted and stale questions are asked again");
  h.waiting = { svc: later, arrivedAt: 0 };
  h.solver.flush();
  assert(asked() === 3 && h.cur!.svc === later, "the next solve goes");
}
// a first load, with nothing finished to keep: its figures show as they are
{
  const { h, went, did, asked, result, done } = page(false), told: string[] = [], wrote = () => did.wrote;
  const off = demandRecovered.subscribe((l) => void told.push(l));
  told.length = 0;
  h.packs.opened.add(zone);
  h.cache.packHashOf(zone).set("pack"); // (a write waits for it)
  h.solver.dispatch(network(), 0);
  const row = (round: number, trips = 10, rail = 5) => [round, trips, rail, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  // Publication schedules the cache check on a later task, and hashing finishes asynchronously.
  const writeCache = h.cache.writeCache.bind(h.cache);
  const cacheChecked = () => new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("No cache decision for the final result")), 5000);
    const version = h.version;
    h.cache.writeCache = async (solve) => {
      // A worker finishing with local figures can ask for a write before publication.
      const view = h.pub.days[0].view;
      await writeCache(solve);
      if (solve.version !== version || view?.version !== version || !view.final) return;
      clearTimeout(timer);
      resolve();
    };
  });
  const rounds = (holes: boolean) => {
    for (let r = 0; r <= ROUNDS; r++) for (const q of DAY) {
      if (holes && q === 1) result(q, { hole: "total not a number", summary: row(r, NaN, NaN), citySummary: { [zone]: row(r, NaN, NaN) } });
      else if (holes && q === 2) result(q, { ...HOLE, summary: row(r, 0, 0), citySummary: { [zone]: [] } });
      else if (holes && q === 3) result(q, { summary: row(r, 0, 0) });
      else result(q, { summary: row(r), citySummary: { [zone]: row(r) } });
    }
  };
  result(1, HOLE);
  assert(asked() === 2 && went.length === 0, "the first hole asks again here too");
  const solve = h.cur!;
  const incomplete = cacheChecked();
  rounds(true);
  done();
  await incomplete;
  assert(asked() === 2 && !h.failed && !solve.refused, "the second does not stop the load");
  assert(solve.published === ROUNDS && went.map((g) => g.round).join() === "1,2,3", "its rounds go on in step");
  const view = h.pub.days[0].view!;
  assert(view.version === solve.version && view.final && view.tripsPerDay === 20 && view.railTripsPerDay === 10, "the figures show, 0 where there is none");
  assert(!demandUpdating.peek() && !h.memCtrl.solving(), "and the load ends");
  assert(told.join("; ") === "hole in figures: commute period missing, asked again; hole in figures: total not a number, shown as they are", "one line for each solve");
  assert(did.solveDone === 1 && !did.wrote, "they are not cached");
  h.waiting = { svc: network(2), arrivedAt: 0 };
  await h.cache.writeStandIn();
  assert(!did.wrote, "nor as an edit's stand-in");
  h.waiting = null;
  h.solver.dispatch(network(), 0);
  const complete = cacheChecked();
  rounds(false);
  await complete;
  assert(h.pub.days[0].view!.railTripsPerDay === 25 && wrote() === 1, "a whole result after them is");
  h.waiting = { svc: network(2), arrivedAt: 0 };
  await h.cache.writeStandIn();
  assert(wrote() === 2,"and stands in for an edit's");
  off();
}
// what a hole shown anyway counts as
{
  const summary = [0, NaN, 1, 0];
  const r = { summary, citySummary: { [zone]: [] as number[] }, intercitySummary: [], seg: new Float32Array([1, NaN]), parts: { keys: ["work"], seg: new Float32Array([Infinity]) } };
  holeAsZero(r as unknown as Parameters<typeof holeAsZero>[0]);
  assert(summary.join() === "0,0,1,0" && [...r.seg].join() === "1,0" && r.parts.seg[0] === 0 && r.parts.keys[0] === "work", "every number that is not one is 0, in place");
  assert(r.citySummary[zone].length === 14 && r.citySummary[zone].every((v) => v === 0), "and so is a zone's missing row");
}
{
  const { h, solves, asked, result } = page(true);
  h.packs.opened.add(zone);
  h.solver.dispatch(network(), 0);
  assert(h.cur!.cities.length === 1, "the solve covers the zone");
  for (const q of DAY) result(q, q === 3 ? {} : { citySummary: { [zone]: [0, 1, 1, 0] } });
  assert(asked() === 2 && solves[1].fresh, "a zone one period lacks is a hole");
}

// a city left alone (docs/demand-runtime.md "Levels of detail"): it goes coarse with the quiet refresh, never by itself
const { DemandLod } = await import("./demandLodState");
const { DemandProgress } = await import("./demandProgress");
const { tripsWait } = await import("../game/tripsWait");
function tripsBars(h: ReturnType<typeof page>["h"]) {
  const bars = new DemandProgress(h as unknown as import("./demandClient").DemandClient);
  bars.progressSoon = bars.progress = none; // advance the clock explicitly
  Object.assign(h, { bars, placedHolders: () => [0] });
  Object.assign(h.packs, { broken: new Set(), downloads: new Map(), bytes: new Map(), packAcks: new Map(), marketOpenMs: 0, guessTrips: () => 1000 });
  return bars;
}
const { LOD_COARSE, LOD_FINE, VIEW_SETTLE_MS, EDIT_KEEP_MS, zonesGB, lodBudgetGB } = await import("./demandLod");
const { setDisplay, selection } = await import("../game/ui");
const clockAt = await import("../game/clock");
(await import("../game/loading")).takeGameLoadHold(); // (the page's first load is over)
{
  const [near, left, other] = CITIES.map((c) => c.id);
  const { activeCity } = await import("../game/cities");
  const { refiningZone } = await import("../game/demand");
  /** a page whose first whole solve is over, `near` and `left` open fine and `other` coarse, `left` no longer wanted fine */
  const waiting = async () => {
    const p = page(true), { h, result } = p, reopened: string[] = [], all = [near, left, other];
    const viewed = new Set<typeof near>();
    const levels = new DemandLod({
      knownReach: () => new Set(all), withoutBroken: (ids) => ids, viewedSet: () => viewed, waiting: no,
      refineAside: () => asides.refineAside(),
      refreshComes: () => h.pub.refreshComes(),
      flush: () => h.solver.flush(),
      isOpen: (id) => h.packs.opened.has(id), relevelable: (id) => h.packs.opened.has(id),
      reopen: (id) => { h.packs.opened.delete(id); reopened.push(id); levels.levelPosted.set(id, levels.openLevel(id)); },
    });
    (h as { levels: unknown }).levels = levels;
    const { DemandAside } = await import("./demandAside");
    const asides = new DemandAside(h as unknown as DemandClient);
    const started: string[] = [];
    asides["startFocus"] = () => { started.push(activeCity.peek()); };
    Object.assign(h.asides, { shownCoarse: (s: Solve) => asides.shownCoarse(s) });
    for (const id of all) { h.packs.opened.add(id); levels.levelPosted.set(id, id === other ? LOD_COARSE : LOD_FINE); }
    levels.lodZones = new Set(all);
    levels.fine = new Set([near, left]);
    for (const id of levels.fine) levels.touched.set(id, Date.now());
    Object.assign(h.packs, { solveNeed: () => new Set(all), allOpen: (need: Set<string>) => [...need].every((id) => h.packs.opened.has(id)) });
    const finish = (localHeld: boolean) => h.solver.receive(0, { kind: "done", version: h.version, memBytes: 5, localHeld } as unknown as FromDemand);
    const row = (r: number) => [r, 10, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const solved = async (localHeld: boolean | null) => {
      for (let r = 0; r <= ROUNDS; r++) for (const q of DAY) result(q, { summary: row(r), citySummary: Object.fromEntries(all.map((id) => [id, row(r)])) });
      if (localHeld !== null) finish(localHeld);
      await settled(h);
    };
    h.solver.dispatch(network(), 0);
    await solved(false);
    const pub = h.pub as unknown as { localAt: number; refreshTimer: unknown; refreshNow(): void };
    assert(p.asked() === 1 && !demandUpdating.peek(), "the first solve is over");
    levels.fine = new Set([near]);
    const check = () => { (levels as unknown as { lodApply(): void }).lodApply(); h.solver.flush(); };
    /** the zones opened again are open in every worker */
    const open = () => { for (const id of reopened) { h.packs.opened.add(id); levels.releveling.delete(id as typeof near); } h.solver.flush(); };
    return { ...p, levels, reopened, solved, finish, pub, check, open, viewed, started, asides, row };
  };
  const edited = async (local: boolean | null = true) => {
    const p = await waiting(), { h, levels } = p;
    levels.fine.add(left);
    levels.edited.set(other, Date.now());
    h.solver.dispatch(network(2), 0);
    h.pub.endLocal(h.cur!);
    await p.solved(local);
    levels["lodCheck"]();
    return p;
  };
  {
    const before = activeCity.peek();
    activeCity.value = other;
    const { levels, h, reopened, pub, open, asked, solves } = await edited();
    assert(levels.fine.has(other) && !reopened.length && asked() === 2 && refiningZone.peek() === null, "an unseen edit waits without showing a refinement");
    levels.levelPosted.set(other, levels.openLevel(other));
    assert(levels.levelPosted.get(other) === LOD_COARSE && h.solver.covers(h.cur!, levels.lodZones!), "a re-deal keeps the final valid");
    pub.refreshNow();
    assert(reopened.join() === other && asked() === 2, "the refresh opens the edited city first");
    open();
    assert(asked() === 3 && solves[2].refresh && !h.cur!.coarse!.includes(other) && !levels.refreshFine.size, "one quiet solve includes it fine");
    activeCity.value = before;
  }
  {
    const { h, levels, solved, reopened, finish } = await waiting();
    h.solver.dispatch(network(2), 0);
    h.pub.endLocal(h.cur!);
    await solved(true);
    const bars = tripsBars(h);
    h.solver.dispatch(network(3), 0);
    h.cur!.sentAt = 0;
    levels.edited.set(other, Date.now());
    bars.zoneProgress(10000);
    await solved(null);
    levels.lodSoon();
    await new Promise((resolve) => setTimeout(resolve, 0));
    bars.zoneProgress(11000);
    assert(reopened.join() === other && tripsWait.peek() !== null, "a whole final keeps the bar for refinement before done despite an earlier local edit");
    finish(false);
  }
  for (const select of [false, true]) for (const stage of ["waiting", "opening", "paused", "running"]) {
    const before = activeCity.peek();
    const { levels, viewed, reopened, open, asked, solves, pub, started } = await edited();
    if (stage !== "waiting") pub.refreshNow();
    if (stage === "running") open();
    if (stage === "paused") {
      clockAt.startClock(0).setRunning(false);
      setDisplay("recalcWhilePaused", false);
    }
    if (!select || stage === "running") activeCity.value = other;
    if (select) selection.value = { kind: "city", city: other };
    else {
      viewed.add(other);
      levels.viewAt = { id: other, at: Date.now() - VIEW_SETTLE_MS };
    }
    levels["lodCheck"]();
    if (stage === "running") {
      assert(started.join() === other && asked() === 3 && solves[2].refresh,
        select ? "refine the selected city in view during refresh" : "refine the settled view during refresh");
    } else {
      open();
      assert(reopened.join() === other && asked() === 3 && !solves[2].refresh, "view or selection brings the refinement forward: " + stage + ", select=" + select);
    }
    if (stage === "paused") {
      clockAt.clock.setRunning(true);
      setDisplay("recalcWhilePaused", true);
    }
    selection.value = null;
    activeCity.value = before;
  }
  {
    const before = activeCity.peek();
    const { h, levels, viewed, open, pub, asides, result, row } = await edited();
    pub.refreshNow();
    open();
    const main = h.cur!;
    const { newGot } = await import("./solveGot");
    Object.assign(h, { asides });
    asides["startFocus"] = () => { asides.fpool = { alive: true, end: none, go: none } as unknown as typeof asides.fpool; };
    asides.focusSoon = none;
    activeCity.value = other;
    viewed.add(other);
    levels.viewAt = { id: other, at: Date.now() - VIEW_SETTLE_MS };
    levels["lodCheck"]();
    assert(main.refresh && asides.frefine === other, "the quiet solve and side calculation overlap");
    const version = ++h.version;
    asides.fsolve = { ...main, version, cities: [other], got: newGot(ROUNDS), refresh: undefined };
    for (const q of DAY) result(q, { summary: row(ROUNDS), citySummary: { [other]: row(ROUNDS) },
      cluster: { cities: [other], market: false, lines: new Uint32Array() } }, main.version);
    await settled(h);
    const finished = h.pub.days[0].cities.get(other);
    assert(finished && h.pub.cityVersion.get(other) === main.version && asides.fsolve, "the cluster finishes before the first side round");
    const empty = new Float32Array();
    for (const period of DAY) asides["focusMessage"]({ kind: "result", period, version, summary: row(0), citySummary: { [other]: row(0) },
      seg: empty, board: empty, alight: empty, loadOfCrush: empty, intercitySummary: [] } as unknown as FromDemand);
    await settled(h);
    assert(!asides.fsolve && !asides.fshown.has(other) && h.pub.days[0].cities.get(other) === finished, "side round zero leaves the finished city alone");
    activeCity.value = before;
  }
  {
    const before = activeCity.peek();
    const { h, levels, viewed, open, pub, asked, solves } = await edited();
    pub.refreshNow();
    clockAt.startClock(0).setRunning(false);
    setDisplay("recalcWhilePaused", false);
    open();
    activeCity.value = other;
    viewed.add(other);
    levels.viewAt = { id: other, at: Date.now() };
    h.solver.flush();
    assert(asked() === 2, "the paused refresh waits while the pan settles");
    levels.viewAt.at -= VIEW_SETTLE_MS;
    levels["lodCheck"]();
    assert(asked() === 3 && !solves[2].refresh, "a settled view starts an ordinary solve for the already open pack while paused");
    clockAt.clock.setRunning(true);
    setDisplay("recalcWhilePaused", true);
    activeCity.value = before;
  }
  {
    const { levels, reopened, pub, h, solved, open } = await waiting();
    setDisplay("coarseDemand", true);
    levels.lodSwitched();
    levels["lodCheck"]();
    open();
    await solved(false);
    reopened.length = 0;
    levels.edited.set(other, Date.now());
    h.solver.dispatch(network(2), 0);
    h.pub.endLocal(h.cur!);
    await solved(true);
    assert(pub.refreshTimer, "a local edit while coarse owes a refresh");
    setDisplay("coarseDemand", false);
    levels.lodSwitched();
    levels["lodCheck"]();
    assert([near, left, other].every((id) => reopened.includes(id)), "switching less detail off reopens edited and unedited cities immediately");
  }
  {
    const { levels, reopened } = await edited();
    levels.edited.set(other, Date.now() - EDIT_KEEP_MS);
    levels["lodCheck"]();
    assert(levels.edited.has(other) && !reopened.length, "the edit entry survives while the city waits");
  }
  {
    const { levels, reopened, finish } = await edited(null);
    assert(!reopened.length, "endLocal holds the city before done");
    finish(false);
    levels["lodCheck"]();
    assert(reopened.join() === other, "without local figures the next check refines it");
  }
  {
    const { levels, check, reopened } = await edited();
    levels.fine.delete(left);
    const all = [near, left, other], used = zonesGB(all, new Set([near, left])), full = zonesGB(all, new Set(all));
    Object.defineProperty(navigator, "deviceMemory", { value: 8 * (used + full) / (2 * lodBudgetGB()), configurable: true });
    assert(used <= lodBudgetGB() && lodBudgetGB() < full, "only the posted levels fit");
    check();
    delete (navigator as { deviceMemory?: number }).deviceMemory;
    assert(!reopened.length, "a deferred promotion cannot evict another city");
  }
  {
    const { pub, open, asked, solves } = await edited();
    pub.refreshNow();
    clockAt.startClock(0);
    clockAt.clock.setRunning(false);
    setDisplay("recalcWhilePaused", false);
    pub.refreshNow();
    clockAt.clock.setRunning(true);
    pub.refreshNow();
    assert(asked() === 2, "resuming still waits for the pack");
    open();
    assert(asked() === 3 && solves[2].refresh, "the promotion still belongs to the refresh");
    setDisplay("recalcWhilePaused", true);
  }
  // T-8327: the edit's final still covers every pack. Only the check held for
  // the edit note can tell whether another calculation is needed.
  for (const refine of [false, true]) {
    const { h, levels, reopened, open, solved, asked } = await waiting();
    const bars = tripsBars(h);
    const at = (ms: number) => { bars.zoneProgress(ms); return tripsWait.peek(); };
    editsSettling.value = true;
    h.solver.dispatch(network(2), 0);
    h.cur!.sentAt = 0;
    if (refine) levels.edited.set(other, Date.now());
    levels["lodCheck"]();
    const before = at(10000)!;
    await solved(false);
    assert(!demandUpdating.peek() && !reopened.length && before.shown > 0 && at(11000)?.shown === before.shown,
      "the edit final keeps its bar while the level check is held");
    editsSettling.value = false;
    levels.lodSoon(2000);
    assert(at(12999)?.shown === before.shown, "the bar stands until the delayed level check runs");
    levels["lodCheck"]();
    if (!refine) {
      assert(!reopened.length && at(13000) === null, "a check opening nothing ends the wait on the next tick");
      continue;
    }
    const opening = at(13000)!;
    assert(reopened.join() === other && opening.shown >= before.shown && opening.leftMs! > 0,
      "the city going fine adds its calculation after two seconds without losing the bar");
    open();
    assert(asked() === 3 && at(14000)!.shown >= opening.shown, "the city's solve keeps the edit's bar");
    await solved(false);
    assert(at(15000) === null, "the bar ends with the city's final");
  }
  {
    const { h, levels, reopened, check, open, asked, solves } = await waiting();
    check();
    assert(!reopened.length && asked() === 1 && levels.leaving().join() === left, "a city left alone waits and sends nothing by itself");
    assert(levels.openLevel(left) === LOD_FINE, "sent to the workers again meanwhile, it stays fine");
    Object.defineProperty(navigator, "deviceMemory", { value: 1e-9, configurable: true });
    check();
    delete (navigator as { deviceMemory?: number }).deviceMemory;
    assert(reopened.join() === left && !h.packs.opened.has(left), "over the budget it goes at once");
    open();
    assert(asked() === 2 && !solves[1].refresh && demandUpdating.peek(), "with an ordinary solve");
  }
  {
    const { h, pub, levels, reopened, check, open, solved, asked, solves } = await waiting();
    check();
    h.solver.dispatch(network(2), 0);
    pub.localAt = 0;
    await solved(false);
    assert(pub.refreshTimer && pub.localAt > 0, "a whole solve with a city waiting owes a refresh, 2 minutes from its end");
    pub.refreshNow();
    assert(asked() === 2 && reopened.join() === left, "the city opens again first: a solve now would leave it out");
    h.solver.flush();
    assert(asked() === 2, "nothing goes until it is open");
    open();
    assert(asked() === 3 && !!solves[2].refresh && !demandUpdating.peek(), "then one solve goes, quietly");
    assert(h.cur!.cities.includes(left) && h.cur!.coarse!.includes(left), "with the city in it, coarse");
    pub.refreshTimer = 0;
    await solved(false);
    h.solver.flush();
    assert(asked() === 3 && !levels.leaving().length && !pub.refreshTimer, "and none after it");
  }
  {
    const { pub, open, asked, solves, h, solved } = await waiting();
    h.solver.dispatch(network(2), 0);
    await solved(false);
    pub.refreshNow();
    clockAt.startClock(0);
    clockAt.clock.setRunning(false);
    setDisplay("recalcWhilePaused", false);
    open();
    pub.refreshNow();
    assert(asked() === 2, "paused while it opens, nothing goes");
    clockAt.clock.setRunning(true);
    pub.refreshNow();
    assert(asked() === 3 && !!solves[2].refresh, "until the game runs");
    setDisplay("recalcWhilePaused", true);
  }
  {
    const { pub, levels, check, open, asked, solves, h, solved } = await waiting();
    h.solver.dispatch(network(2), 0);
    await solved(false);
    pub.refreshNow();
    levels.fine.add(other);
    check();
    open();
    assert(asked() === 3 && !solves[2].refresh && demandUpdating.peek(), "with another city gone fine meanwhile, an ordinary solve goes");
  }
  {
    const { pub, levels, check, open, asked, solves, h, solved } = await waiting();
    h.solver.dispatch(network(2), 0);
    await solved(false);
    pub.refreshNow();
    levels.fine.add(left);
    levels.levelPosted.set(left, LOD_FINE); // (looked at again before its pack was sent)
    open();
    assert(asked() === 2, "looked at again while it opens, it needs no solve");
    setDisplay("coarseDemand", true);
    check();
    open();
    assert(asked() === 3 && !solves[2].refresh && demandUpdating.peek(), "and that refresh is over: the player's less detail is an ordinary solve");
    setDisplay("coarseDemand", false);
  }
  {
    const { pub, levels, asked, solves, h, solved } = await waiting();
    levels.fine.add(left);
    h.solver.dispatch(network(2), 0);
    pub.localAt = 0;
    await solved(true);
    assert(pub.localAt > 0 && pub.refreshTimer, "an edit ending at its local result starts the 2 minutes at its end");
    pub.refreshNow();
    assert(asked() === 3 && !!solves[2].refresh, "and its refresh goes with no city waiting");
  }
}

// T-8155: a second hole with no local edit owes one quiet refresh, and a twice-refused refresh owes none
{
  const { h, solves, asked, result } = page(true), first = network(), shown = h.pub.days;
  const pub = h.pub as unknown as { localEdits: number; refreshTimer: number; refreshNow(): void };
  h.packs.opened.add(zone);
  h.solver.dispatch(first, 0);
  result(0, HOLE);
  pub.refreshTimer = 0;
  result(0, HOLE);
  await settled(h);
  assert(h.pub.days === shown && !h.failed && !demandUpdating.peek(), "the last finished figures stay");
  assert(pub.localEdits === 0 && !!pub.refreshTimer, "with no local edit, a twice-refused solve still owes a refresh");
  pub.refreshNow();
  assert(asked() === 3 && !!solves[2].refresh && !solves[2].fresh && h.cur!.svc === first, "the refresh asks for the same network again");
  pub.refreshTimer = 0;
  result(0, HOLE);
  assert(asked() === 4 && !!solves[3].refresh && !!solves[3].fresh, "a hole in the refresh retries once as a refresh");
  result(0, HOLE);
  await settled(h);
  assert(!pub.refreshTimer && asked() === 4, "refused twice again, the refresh owes no other");
  pub.refreshNow();
  assert(asked() === 4, "and running refreshNow dispatches nothing");
  // a rough solve refused once does not owe a refresh
  h.solver.dispatch(first, 0);
  h.cur!.rough = true;
  pub.refreshTimer = 0;
  result(0, HOLE);
  await settled(h);
  assert(!pub.refreshTimer && asked() === 5, "a refused rough solve owes no refresh");
}

// an edit held behind a whole solve: its zone in view is refined aside once edits have been quiet for a second
{
  const { DemandAside } = await import("./demandAside");
  const { activeCity } = await import("../game/cities");
  activeCity.value = zone;
  /** a page with an edit of the zone in view held behind an edit's solve that `plan` clusters go locally in */
  const held = (plan: number) => {
    const { h } = page(true), asides = new DemandAside(h as unknown as DemandClient);
    const starts: number[] = [];
    (asides as unknown as { startFocus(): void }).startFocus = () => void starts.push(performance.now());
    asides.focusSoon = none;
    (h as { asides: unknown }).asides = asides;
    Object.assign(h.levels, { lod: "auto", edited: new Map([[zone, Date.now() + 1000]]), levelFor: () => LOD_FINE });
    h.packs.opened.add(zone);
    h.solver.dispatch(network(), 0);
    Object.assign(h.packs, { solveNeed: () => new Set([zone]) });
    Object.assign(h.cur!, { barrier: false, localPlans: [plan] });
    /** an edit made `ago` ms ago */
    const edit = (ago: number) => {
      h.pub.editAt = performance.now() - ago;
      h.waiting = { svc: network(2), arrivedAt: performance.now() };
      h.solver.flush();
    };
    return { h, asides, starts, edit };
  };
  const after = (ms: number) => new Promise((r) => setTimeout(r, ms));
  const { h, asides, starts, edit } = held(0);
  edit(800);
  assert(h.waiting && h.solver.firm() && !starts.length, "the edit waits, and nothing starts at once");
  asides.refineAside();
  assert(!starts.length, "nor when the zone's level is looked at meanwhile");
  await after(100);
  edit(700);
  await after(200);
  assert(!starts.length, "a second edit starts the second again");
  await after(300);
  assert(starts.length === 1 && starts[0] >= h.pub.editAt + 1000, "then the zone is asked for once, a second after the last edit");
  const quick = held(1);
  quick.edit(900);
  await after(250);
  assert(quick.h.waiting && quick.h.solver.firm() && !quick.starts.length, "an edit that will go at the solve's local result asks for none");
  const opening = held(0);
  Object.assign(opening.h, { hold: {} });
  Object.assign(opening.h.cur!, { barrier: true, sentAt: performance.now() - 60_000 }); // (well past the share an edit stops it in)
  opening.edit(800);
  await after(300);
  assert(opening.h.waiting && opening.starts.length === 1, "one made while a load's card is up is asked for the same way");
  const loaded = held(0);
  loaded.edit(800);
  loaded.asides.endFocus(); // (as a new game does)
  delete (loaded.asides as { focusSoon?: unknown }).focusSoon;
  Object.assign(loaded.asides, { focusTarget: () => zone });
  loaded.asides.focusSoon();
  assert(loaded.starts.length === 1, "a new game's zone in view does not wait for the last game's edit to be quiet");
  await after(300);
  assert(loaded.starts.length === 1, "and that edit asks for nothing any more");
}

// a city in view gets a calculation of its own only with no load's card up and no finished figures of its own (T-6594, T-7080,
// T-7305); and nothing goes to the workers while a load's stations have come ahead of its network (T-7336)
{
  const { DemandClient } = await import("./demandClient");
  const { DemandClientPacks } = await import("./demandClientPacks");
  const { DemandAside } = await import("./demandAside");
  const { activeCity, viewedZone } = await import("../game/cities");
  const { demandByDay } = await import("../game/demand");
  const { zonesLoadForView } = await import("../game/zones");
  const { canEstimateZone } = DemandClient.prototype, { netOnItsWay } = DemandClientPacks.prototype;
  activeCity.value = viewedZone.value = zone;
  zonesLoadForView.value = true;
  /** the focus pools started for the reached city in view, a load's card up or not, showing `own` as the city's figures */
  const starts = (card: boolean, own?: { final: boolean; estimate?: true }) => {
    const { h } = page(false), asides = new DemandAside(h as unknown as DemandClient);
    demandByDay.value = DEMAND_DAYS.map(() => ({ view: null, cities: new Map(own ? [[zone, own]] : []), intercity: null })) as unknown as typeof demandByDay.value;
    let n = 0;
    (asides as unknown as { startFocus(): void }).startFocus = () => void n++;
    Object.assign(h, { asides, hold: card ? {} : null, canEstimateZone });
    Object.assign(h.packs, { ahead: null, selectedZone: () => null, solveNeed: () => new Set([zone]) });
    asides.focusSoon();
    return n;
  };
  assert(starts(true) === 0, "with a load's card up and no kept figures, the city in view starts no calculation of its own");
  assert(starts(false) === 1, "with the card gone, a reached city with no figures starts one");
  assert(starts(false, { final: false, estimate: true }) === 1, "and so does one with only an estimate");
  assert(starts(false, { final: true }) === 0, "one with finished figures of its own starts none");

  const { h, solves, asked, result, done } = page(true), next = network(2), ahead: { arrived?: boolean } = {};
  h.packs.opened.add(zone);
  h.solver.dispatch(network(), 0);
  const row = (r: number) => [r, 10, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let r = 0; r <= ROUNDS; r++) for (const q of DAY) result(q, { summary: row(r), citySummary: { [zone]: row(r) } });
  done();
  await settled(h);
  assert(h.cur!.published === ROUNDS, "the network in hand is solved");
  Object.assign(h.packs, { ahead, netOnItsWay, solveNeed: () => new Set([zone, CITIES[1].id]) });
  h.packs.opened.add(CITIES[1].id); // (so the network in hand would be solved again)
  h.solver.flush();
  assert(asked() === 1, "with a load's stations in and its network still to come, the network in hand is not sent again");
  h.waiting = { svc: next, arrivedAt: 0 };
  h.solver.flush();
  assert(asked() === 1 && h.waiting, "nor is the one waiting");
  ahead.arrived = true;
  h.solver.flush();
  assert(asked() === 2 && h.cur!.svc === next && !h.waiting && solves[1].version === h.version, "it goes once the load's network is in");
}

// a line with no stops, or one, adds nothing to a load's guessed size (T-7916)
{
  const stations = [{ x: 0, y: 0 }, { x: 1000, y: 0 }], size = (lines: number[][]) => JSON.stringify(Object.values(loadSizes({ stations, lines }, [zone], () => 1e6)).map((v) => (v instanceof Map ? [...v] : v)));
  assert(size([[], [0], [0, 1]]) === size([[0, 1]]), "lines under two stops count for nothing");
  assert(size([[], [1]]) === size([]), "nor when there are no others");
}

// a load runs to its end: an edit made meanwhile goes on top of it, sent once (T-7944)
{
  const { DemandClient } = await import("./demandClient");
  const { DemandAside } = await import("./demandAside");
  const { editHeld } = await import("../game/demand");
  const { activeCity } = await import("../game/cities");
  const { newGot } = await import("./solveGot");
  const real = DemandClient.prototype as unknown as { holdDone(): boolean; viewHasFinal: unknown; selectedAhead: unknown };
  const row = (r: number) => [r, 10, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  const sums = (r: number) => ({ summary: row(r), citySummary: { [zone]: row(r) } });
  /** a page with a whole solve of `zone` in hand: a load's, its card up, or (`solved`) a zone's just reached */
  const running = (solved = false) => {
    const p = page(solved), { h, result, asked } = p;
    Object.assign(h, { hold: solved ? null : {}, viewHasFinal: real.viewHasFinal, selectedAhead: real.selectedAhead });
    Object.assign(h.packs, { viewedSet: () => new Set([zone]), isOpen: () => true });
    h.packs.opened.add(zone);
    h.solver.dispatch(network(), 0);
    assert(asked() === 1 && p.solves[0].barrier, "it is solved in step");
    const passes = (from: number, to = from) => { for (let r = from; r <= to; r++) for (const q of DAY) result(q, sums(r)); };
    const edit = (svc = network(2)) => { h.waiting = { svc, arrivedAt: performance.now() }; h.solver.flush(); return svc; };
    /** `share` of the solve in hand has run, by its time left */
    const ran = (share: number) => {
      const at = performance.now(), s = h.cur!, client = h as unknown as DemandClient;
      s.sentAt = at - wholeLeft(client, s, serviceSizes(client, s.svc, s.cities), ROUNDS, at) * share / (1 - share);
    };
    return { ...p, passes, edit, ran, cardGoes: () => real.holdDone.call(h) };
  };
  {
    const { h, solves, passes, cardGoes, edit, ran, result } = running();
    const look = (city = zone, version = h.version) => h.solver.receive(0, {
      kind: "look", version, city, figures: { summary: DAY.map(() => row(0)), parts: DAY.map(() => [10, 5, 1, 0]), keys: ["work"] },
      days: [{ day: 0, mask: ALL, sums: new Float32Array(1), everyday: null }],
    });
    assert(solves[0].looks, "the load asks for mornings");
    look();
    await settled(h);
    const day = () => h.pub.days[0];
    assert(day().cities.get(zone)?.railTripsPerDay === 25 && day().view?.round === -1 && !day().view?.lines.size && !cardGoes(), "only a city's trips, with the card still up");
    const { query } = await import("./demandWorkerQuery");
    const { cities, roundsHeld, state, versions } = await import("./demandWorkerState");
    const { version, round } = day().view!;
    const { current, mine } = state, post = globalThis.postMessage;
    const transfers = (round: number) => {
      let answer: { stale: boolean; pairs: Float64Array | null } | undefined;
      globalThis.postMessage = reply => { answer = reply; };
      query({ kind: "transfers", version, round, city: zone, id: 1, nodes: new Uint32Array() });
      return answer;
    };
    try {
      state.current = version;
      state.jobCities.add(zone);
      cities.set(zone, pop(DemandApi, 1) as import("../wasm/demand/sim").DemandApi);
      for (const split of [undefined, { market: false }]) {
        versions.set(version, { clusters: [], stations: 0, railed: true, nodes: 0, rounds: ROUNDS, markets: [], split });
        state.mine = [0];
        roundsHeld[0] = -1;
        const early = transfers(round);
        assert(early?.stale && early.pairs === null, "a morning look cannot read transfers during a yield");
        roundsHeld[0] = 0;
        assert(transfers(0)?.pairs instanceof Float64Array, "a held round answers transfers");
        state.mine = [];
        assert(transfers(0)?.stale, "a worker with no periods holds no round");
      }
    } finally {
      globalThis.postMessage = post;
      versions.delete(version);
      cities.delete(zone);
      state.jobCities.delete(zone);
      Object.assign(state, { current, mine });
      roundsHeld.length = 0;
    }
    ran(0.2);
    edit();
    assert(solves.length === 2 && solves[1].barrier, "the morning edit restarts the load");
    look(zone, solves[0].version);
    look();
    await settled(h);
    assert(day().cities.get(zone)?.version === h.version && h.version !== solves[0].version, "the edit's morning replaces the previous one");
    const other = CITIES[1].id;
    look(other);
    await settled(h);
    Object.assign(h.asides, { refineOver: (days: unknown) => days });
    for (const q of DAY) result(q, { ...sums(0), cluster: { cities: [zone], market: false, lines: new Uint32Array() } });
    await settled(h);
    assert(day().cities.get(zone)?.round === 0 && day().cities.get(other)?.round === -1 && h.pub.pushed.size === 1, "a cluster replaces only its own morning");
    passes(0);
    await settled(h);
    assert(day().view?.round === 0 && !h.cur!.got.looks && !h.pub.pushed.size, "the whole round releases all looks and sums");
    const solved = running(true);
    assert(!solved.solves[0].looks, "a solve after the game has figures skips mornings");
  }
  {
    const { h, solves, asked, passes, edit, ran, cardGoes } = running();
    passes(0, 1);
    ran(0.5);
    const later = edit();
    assert(asked() === 1 && h.waiting && h.solver.firm(), "an edit during a load sends nothing");
    assert(!editHeld.peek() && !cardGoes(), "the time left stays the load's, and so does the card");
    passes(2);
    assert(cardGoes(), "the card goes at the load's own figures, the edit still waiting");
    passes(3);
    await settled(h);
    assert(asked() === 2 && h.cur!.svc === later && !h.waiting && !solves[1].barrier, "the edit goes once, after the final, not in step");
  }
  {
    const { h, solves, asked, passes, edit } = running();
    h.pub.unsettled = new Set([zone]);
    passes(0, 3);
    edit();
    assert(h.pub.days[0].view === null && asked() === 2 && !solves[1].barrier, "one made after the last pass, its final not shown yet, does not run the load again");
    await settled(h);
    assert(h.pub.days[0].view!.version === 1 && h.pub.days[0].view!.final && !h.pub.unsettled, "the load's final shows all the same, and its zones wait no more");
  }
  {
    const { h, asked, passes, edit } = running();
    passes(0, 1);
    edit(Object.assign(network(), { borders: "new" }));
    assert(asked() === 2 && !h.waiting, "a new border table goes at once");
    await settled(h); // (the figures on screen are every page's)
  }
  {
    const { h, asked, passes, edit } = running();
    passes(0, 1);
    h.versionBeforeGame = h.version; // (another game's network came in)
    passes(2, 3);
    assert(!h.gameSolved, "the last pass of the game before says nothing of this one");
    edit();
    assert(asked() === 2 && !h.waiting, "and this one's network does not wait for it");
    await settled(h);
  }
  for (const solved of [false, true]) {
    const early = running(solved), what = solved ? "a zone just reached" : "a load";
    early.ran(0.2);
    early.edit();
    assert(early.asked() === 2 && early.solves[1].barrier && early.h.cur!.restartFrom !== undefined, `an edit in the first 40% of ${what} starts it again`);
    early.ran(0.2);
    early.h.cur!.restartFrom = performance.now() - 110_000;
    early.edit(network(3));
    assert(early.asked() === 2 && early.h.waiting, "but not once those starts have taken as long as one solve");
    const past = running(solved);
    past.ran(0.5);
    past.edit();
    assert(past.asked() === 1 && past.h.waiting, `past 40% of ${what} it waits`);
    const fresh = running(solved);
    fresh.edit();
    assert(fresh.asked() === 2 && fresh.h.cur!.restartFrom !== undefined, `an edit before any of ${what} has run starts it again`);
  }
  // a worker of it runs out of memory while the edit's own zone is still opening
  {
    const { h, asked, passes, edit, ran, result, cardGoes } = running(), first = h.workers[0], N = 4;
    const worker = (i: number) => ({ postMessage: i === 0 ? first.postMessage : none, terminate: none });
    delete (h.memCtrl as { allReady?: unknown }).allReady;
    Object.assign(h, { computeN: N, workers: Array.from({ length: N + 1 }, (_, i) => worker(i)), start: { workers: [] }, canEstimateZone: no });
    Object.assign(h.memCtrl, { isReady: new Set([0, 1, 2, 3, 4]), spawn: worker });
    let open = false;
    Object.assign(h.packs, { acks: new Map(), ackedBy: [], allOpen: () => open && h.memCtrl.allReady() });
    passes(0);
    ran(0.5);
    const later = edit();
    assert(h.solver.firm() && h.waiting, "the edit waits for the load");
    h.solver.receive(0, { kind: "failed", error: "RangeError: WebAssembly.Memory.grow(): Maximum memory size exceeded" } as unknown as FromDemand);
    assert(h.memCtrl.ranOut && h.computeN === N / 2 && h.memCtrl.reopening(), "half the workers go and the one that died is replaced");
    result(1, HOLE);
    assert(asked() === 1 && !h.solver.firm(), "nothing is sent while it opens its zones, not for a hole in what the others still send either");
    h.memCtrl.reopened(0);
    assert(asked() === 1 && h.waiting, "nor while the edit's zone is opening");
    open = true;
    h.solver.flush();
    assert(asked() === 2 && h.cur!.svc === later && !h.waiting && h.solver.firm(), "then the edit goes, with nothing left to wait for");
    passes(0, ROUNDS);
    await settled(h);
    assert(h.gameSolved && cardGoes() && h.pub.days[0].view!.final, "and the load ends");
  }
  // its zone refined aside before the load has shown anything
  {
    const { h, result, edit, ran } = running(), asides = new DemandAside(h as unknown as DemandClient);
    activeCity.value = zone;
    (h as { asides: unknown }).asides = asides;
    ran(0.5);
    const svc = edit(), zeros = new Float32Array(16);
    const aside = () => {
      const got = newGot(ROUNDS);
      got.results = DAY.map((period) => ({ period, seg: zeros, board: zeros, alight: zeros, loadOfCrush: zeros, intercitySummary: [], ...sums(0) })) as unknown as typeof got.results;
      return { version: ++h.version, svc, layout: [{ id: "new", o: 0, n: 2, stops: ["a", "b"] }], got, published: 0, cities: [zone], markets: [] } as unknown as Solve;
    };
    asides.fpool = { alive: true, end: none } as unknown as typeof asides.fpool;
    asides.frefine = zone;
    asides.fsolve = aside();
    const load = h.cur!.version, pass = async (r: number) => { for (const q of DAY) result(q, sums(r), load); await settled(h); };
    const estimate = () => (h.pub.days as { view: { lines: Map<string, object> } | null }[])[0].view!.lines.get("new");
    asides.refineShown();
    await settled(h);
    assert(!asides.fshown.size && h.pub.days[0].view === null, "its figures wait while nothing is shown");
    await pass(0);
    assert((h.pub.days as { view: { version: number } | null }[])[0].view?.version === load && asides.fshown.has(zone), "and go in with the load's first");
    const first = estimate();
    asides.fshown.clear(); // (as a newer edit does: its zone is refined aside again)
    asides.refineShown();
    await settled(h);
    assert(first && estimate() && estimate() !== first, "a later estimate of the new line replaces an earlier one");
    await pass(1);
    const kept = estimate();
    assert(kept, "and stays over the load's next pass, which has no such line");
    const { daysOf } = h.pub, late = "the figures of a solve a newer one of the same zone replaced never show";
    let worked = 0;
    h.pub.daysOf = async (...of) => { worked++; const days = await daysOf.apply(h.pub, of); asides.fsolve = aside(); return days; };
    asides.fshown.clear();
    asides.refineShown();
    asides.fsolve = aside();
    await settled(h);
    assert(!worked && !asides.fshown.size && estimate() === kept, `${late}: replaced before their turn`);
    asides.refineShown();
    await settled(h);
    assert(worked === 1 && !asides.fshown.size && estimate() === kept, `${late}: and while they were worked out`);
    asides.endFocus();
  }
}

// whose figures they are (docs/demand-runtime.md)
{
  const { DemandClient } = await import("./demandClient");
  const { demandByDay } = await import("../game/demand");
  const { keyOf,serviceFromSnapshot } = await import("./demandClientCores");
  type Snap = Parameters<InstanceType<typeof DemandClient>["submitNetwork"]>[0];
  const snap = (base: number) => ({ stations: [], lines: [], fare: { base, perKm: 0.1 } }) as unknown as Snap;
  const row = (r: number) => [r, 10, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  const { submitNetwork, send, setAlone, linesNumbered } = DemandClient.prototype as unknown as { submitNetwork(s: Snap): void; send: unknown; setAlone: unknown; linesNumbered(repair: boolean): void };
  const empty = () => demandByDay.peek().every((d) => !d.view && !d.cities.size);
  /** a page showing the finished figures of `snap(1)`, one solve sent */
  const opened = async () => {
    const p = page(false), { h, result } = p;
    const client = Object.assign(h, { submitNetwork, send, setAlone, linesNumbered, lastKey: "", pauseHolds: no });
    Object.assign(h.packs, { ensure: () => h.solver.flush() });
    h.packs.opened.add(zone);
    const submit = (base: number) => client.submitNetwork(snap(base)), number = (repair = false) => client.linesNumbered(repair);
    const rounds = (from: number, to: number, version = h.version) => { for (let r = from; r <= to; r++) for (const q of DAY) result(q, { summary: row(r), citySummary: { [zone]: row(r) } }, version); };
    submit(1);
    rounds(0, ROUNDS);
    await settled(h);
    assert(h.pub.days[0].view!.final && h.pub.settled, "the game's figures are finished");
    return { ...p, client, submit, number, rounds, shown: demandByDay.peek() };
  };
  {
    const { bordersPending } = await import("../game/borderTable");
    const { world } = await import("../game/world");
    const { client, rounds, h } = await opened();
    const before = world.peek(), held = snap(2);
    world.value = { version: 5, save: { stations: [], lines: [] }, nodes: new Map(), edges: [], lineStats: {} } as unknown as import("../game/types").WorldView;
    bordersPending.value = true;
    client.submitNetwork(held);
    world.value = { ...world.peek()!, version: 6 };
    bordersPending.value = false;
    client.submitNetwork(held);
    rounds(0, ROUNDS);
    await settled(h);
    world.value = before;
    assert(finalWorld.peek() === 5, "a network held for borders belongs to the world it arrived with");
  }
  {
    const { asked, submit, number, shown } = await opened();
    const { gameStamp } = await import("./clockSaves");
    const { sentNetwork } = await import("../game/demand");
    const game = gameStamp.peek(), sent = sentNetwork.peek()!;
    number();
    gameStamp.value++;
    assert(empty(), "no figures show under a new numbering before its network comes");
    submit(1);
    assert(demandByDay.peek() === shown && asked() === 1, "the same network brings them back and is not solved again");
    const same = sentNetwork.peek();
    assert(same?.game === gameStamp.peek() && same.svc === sent.svc && same.version === sent.version,
      "the same service answers for the new game only once its snapshot is known");
    gameStamp.value = game;
  }
  {
    const { h, asked, submit, number, rounds } = await opened();
    submit(2);
    const { version } = h;
    number();
    rounds(0, ROUNDS);
    await settled(h);
    assert(empty(), "nor does what their solve ends with meanwhile");
    submit(2);
    assert(demandByDay.peek()[0].view?.version === version && asked() === 2, "which shows once that network comes");
  }
  {
    const { h, asked, solves, result, submit, number, rounds, shown } = await opened();
    submit(2);
    assert(demandByDay.peek() === shown && asked() === 2,"an edit's solve leaves the figures");
    const old = h.version;
    rounds(0, 1, old);
    number();
    submit(3);
    assert(empty() && !h.pub.settled, "another network empties them");
    assert(asked() === 4 && solves[2].only?.length === 0 && !solves[3].only, "the workers stop the solve before it and start its own");
    result(0, HOLE, old);
    rounds(2, ROUNDS, old);
    await settled(h);
    assert(empty() && asked() === 4, "what the solve before it sends late shows nothing and starts nothing");
    rounds(0, ROUNDS);
    await settled(h);
    assert(demandByDay.peek()[0].view?.version === h.version,"the new network's own figures show");
  }
  {
    // a publish under way as the new network comes: its days are being worked out
    const { h, submit, number, rounds } = await opened(), { inSums } = h.queries as unknown as { inSums: (...a: unknown[]) => Promise<unknown> };
    submit(2);
    let go!: () => void, started!: () => void, begun = false;
    const wait = new Promise<void>((r) => { go = r; });
    const start = new Promise<void>((r) => { started = r; });
    Object.assign(h.queries, { inSums: async (...a: unknown[]) => { begun = true; started(); await wait; return inSums(...a); } });
    rounds(0, ROUNDS);
    await Promise.race([start, settled(h)]);
    assert(begun, "the last solve's days are being worked out");
    number();
    submit(3);
    go();
    await settled(h);
    assert(empty(), "they are not shown once done");
  }
  {
    // a load's kept result ahead of its network
    const { CACHE_FORMAT, canonical, DEMAND_KEY, toStored } = await import("./demandCache");
    const { holdForGameLoad, loadComplete } = await import("../game/loading");
    /** a load begins over the game of `opened`, the kept result of `snap(base)` found; what then shows */
    const ahead = async (p: Awaited<ReturnType<typeof opened>>, base: number) => {
      const { h, shown } = p, svc = serviceFromSnapshot(snap(base));
      Object.assign(h.packs, { nearOf: () => ({ near: [] }), wantsMarket: () => [], aheadHold: { release: none } });
      const stored = { format: CACHE_FORMAT, demand: DEMAND_KEY, workers: 1, flags: "", packs: {}, at: 0, round: ROUNDS, days: toStored(shown, [], canonical(svc)) };
      holdForGameLoad();
      Object.assign(h.cache, { early: { svc, key: keyOf(svc) }, aheadDue: true });
      await h.cache.tryCache(svc, stored as unknown as Parameters<typeof h.cache.tryCache>[1]);
      return demandByDay.peek();
    };
    {
      const p = await opened(), { h, asked, submit, number, rounds } = p;
      submit(2);
      rounds(0, ROUNDS);
      const kept = await ahead(p, 3), sent = asked();
      assert(h.cache.cacheShown() && demandUpdating.peek(), `it shows, still to be solved (${h.cache.cacheLog?.miss})`);
      await settled(h);
      assert(demandByDay.peek() === kept, "the last game's solve puts nothing in it");
      number();
      assert(demandByDay.peek() === kept, "it stays as its lines are numbered");
      submit(3);
      assert(demandByDay.peek() === kept && asked() === sent + 1, "and as its network comes, which is solved");
    }
    for (const [repair, what] of [[false, "a second load"], [true, "a repair"]] as const) {
      const p = await opened(), { h, submit, number } = p;
      await ahead(p, 3);
      assert(h.cache.cacheShown(), "a first load's shows");
      if (!repair) number();
      number(repair);
      assert(empty() && !h.cache.early, `${what} before its network came drops it`);
      submit(4);
      assert(empty(), "and it stays gone");
    }
    {
      const p = await opened(), { h, asked, submit, number, shown } = p;
      assert(!demandUpdating.peek(), "a finished game calculates nothing");
      await ahead(p, 1);
      assert(demandByDay.peek() === shown && h.cache.cacheLog?.miss === "in hand", "the kept result of the network in hand is not shown over its figures");
      number();
      submit(1);
      assert(demandByDay.peek() === shown && asked() === 1 && !demandUpdating.peek(), "opened again, that game has its figures and calculates nothing");
    }
    loadComplete();
  }
}

// docs/track-and-service.md "Fares and the ledgers": the cities the clock neither charges nor pays in, their data missing (T-8534)
{
  const { effect } = await import("@preact/signals");
  const { DemandClientPacks } = await import("./demandClientPacks");
  const { demandByDay, missingCities } = await import("../game/demand");
  const { holdForGameLoad, loadComplete, takeGameLoadHold } = await import("../game/loading");
  const { CACHE_FORMAT, canonical, DEMAND_KEY, toStored } = await import("./demandCache");
  const { keyOf } = await import("./demandClientCores");
  const [a, b] = CITIES.map((c) => c.id), row = (r: number) => [r, 10, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  const p = page(false), { h, result, did } = p;
  let reach = [a, b];
  const packs = new DemandClientPacks(h as unknown as DemandClient, false);
  Object.assign(packs, { held: null, stateHold: false, reachedSet: () => new Set(reach), nearOf: () => ({ near: [], markets: [] }), marketZones: () => new Set(), ensure: () => packs.noteMissing() });
  Object.assign(h, { packs });
  Object.assign(h.asides, { fshown: new Map() });
  Object.assign(h.levels, { releveling: new Set() });
  takeGameLoadHold();
  loadComplete();
  const stop = effect(() => { demandByDay.value; packs.noteMissing(); }); // (as the client's own)
  const missing = () => [...missingCities.peek()].sort().join();
  const fails = (item: string, of = item) => { packs.opened.delete(item); (packs as unknown as { unreachable(...x: unknown[]): void }).unreachable(item, of, "a test", false); };
  const downloads = (id: string) => { (packs as unknown as { recovered(item: string): void }).recovered(id); packs.opened.add(id); packs.noteMissing(); };
  /** the network solved for the cities open now, to its final */
  const solved = async (base: number) => {
    h.solver.dispatch(network(base), 0);
    const { cities } = h.cur!;
    for (let r = 0; r <= ROUNDS; r++) for (const q of DAY) result(q, { summary: row(r), citySummary: Object.fromEntries(cities.map((id) => [id, row(r)])) });
    await settled(h);
    assert(h.pub.days[0].view!.final && h.pub.days[0].view!.version === h.version, "the network is solved");
  };
  for (const id of [a, b]) h.cache.packHashOf(id).set("pack");

  packs.opened.add(a);
  fails(marketItem(a), a);
  assert(missing() === "", "a city whose trips to other cities alone are missing still pays");
  fails(b);
  assert(missing() === b, "a city whose own pack failed doesn't, at once");
  await solved(1);
  assert(missing() === b, "nor after a final without it");
  await h.cache.writeCache(h.cur!);
  assert(!did.wrote && h.cache.cacheLog?.skip === "missing", "which is not kept for the next load");
  downloads(b);
  assert(missing() === b, "nor once its pack is in, its figures still to come");
  await solved(2);
  assert(missing() === "", "it pays from the final that includes it");
  fails(b);
  assert(missing() === "", "and on, while those figures stand, when its pack fails again");
  await solved(3);
  assert(missing() === b, "until a final leaves it out");
  reach = [a];
  packs.noteMissing();
  assert(missing() === "", "a city the network no longer reaches is not missing");
  reach = [a, b];
  packs.noteMissing();
  assert(missing() === b, "until it is reached again, its pack still failing");

  // another game, whose kept figures have both cities and whose packs are all refused
  downloads(b);
  await solved(4);
  const svc = network(5), days = toStored(h.pub.days, [a, b], canonical(svc));
  fails(b);
  await solved(6);
  assert(missing() === b, "the last game's city");
  holdForGameLoad();
  packs.noteMissing();
  assert(missing() === "", "none while another game opens");
  fails(a);
  Object.assign(h.cache, { early: { svc, key: keyOf(svc) } });
  await h.cache.tryCache(svc, { format: CACHE_FORMAT, demand: DEMAND_KEY, workers: 1, flags: "", packs: { [a]: "x", [b]: "x" }, at: 0, round: ROUNDS, days } as unknown as Parameters<typeof h.cache.tryCache>[1]);
  assert(h.cache.cacheShown(), `its kept figures show (${h.cache.cacheLog?.miss})`);
  takeGameLoadHold();
  loadComplete();
  packs.noteMissing();
  assert(missing() === "", "the lines earn those figures' fares, so they pay");
  await solved(5);
  assert(missing() === [a, b].sort().join(), "until this load's own final, with no city in it");
  stop();
  missingCities.value = new Set();
}

// a game is on the map from its own state, its figures still to come (T-7914)
{
  const { choosing, gameLoadSeq, gameStateIn, holdForGameLoad, loadComplete, mapBlank, startGameWait, takeGameLoadHold } = await import("../game/loading");
  holdForGameLoad(); // (as a page starts: held, no game picked yet)
  gameLoadSeq.value = 0;
  startGameWait("a");
  holdForGameLoad("a");
  assert(!choosing.peek() && mapBlank.peek(), "nothing shows before the first game's state");
  gameStateIn();
  assert(!mapBlank.peek(), "the first game shows from its state, without figures");
  takeGameLoadHold();
  loadComplete();
  holdForGameLoad("a", true);
  gameStateIn();
  assert(!mapBlank.peek(), "the same game loaded again stays on the map");
  takeGameLoadHold();
  loadComplete();
  holdForGameLoad("b");
  assert(mapBlank.peek(), "nor before a second game's");
  gameStateIn();
  assert(!mapBlank.peek(), "a second game shows from its state too");
}

// docs/ui-panels.md "Time left and bars" (T-8380)
{
  const { newTally, notePiece, notePlan, noteRests, planOf } = await import("../game/loadLeft");
  const { h } = page(false);
  h.solver.dispatch(network(), 0);
  const bars = tripsBars(h), client = h as unknown as DemandClient, s = h.cur!;
  const a = { c: 0, id: zone, ev: false, q: 0 }, b = { ...a, id: "b", c: 1 };
  const plan = planOf([a, b], new Map());
  let sizes = { cities: new Map([[zone, 10000], ["b", 20000]]), groups: [{ ms: 0, cities: [zone, "b"] }], share: [1], zones: 2, stops: 2 };
  const t = newTally();
  s.tally = t;
  s.sentAt = 0;
  notePlan(t, 0, plan, 0);
  const left = (now: number, to = ROUNDS, only = false) => bars["left"](s, sizes, to, now, only);
  const exact = (now: number, why: string, to = ROUNDS, only = false) =>
    assert(left(now, to, only) === wholeLeft(client, s, sizes, to, now, only), why);
  const initial = left(0);
  notePiece(t, 0, a, 0, 80, 80);
  assert(left(100) === initial - 100, "time passes while a finished piece waits");
  exact(200, "a different target has its own sum", 0);
  assert(left(499) === initial - 499, "another target did not replace the sum");
  exact(500, "a finished piece counts after half a second");
  const beforeRest = left(500);
  noteRests(t, 1, 0, -1, [b]);
  assert(left(600) === beforeRest - 100, "a rest waits too");
  exact(1000, "a rest counts after half a second");
  s.tally = newTally();
  notePlan(s.tally, 0, plan, 0);
  exact(1010, "new tally with the same plan");
  sizes = { ...sizes, cities: new Map([[zone, 30000], ["b", 20000]]) };
  exact(1020, "new network sizes");
  notePlan(s.tally, 0, planOf([a], new Map()), 0);
  exact(1030, "replacement plan");
  notePlan(s.tally, 1, planOf([b], new Map()), 0);
  h.computeN = 2;
  exact(1040, "another worker");
  s.tally.plans = [];
  exact(1050, "plans cleared");
  const owner = [0];
  Object.assign(h, { holding: { solver: (id: string) => id === zone ? owner : [0] } });
  owner[0] = 1;
  exact(1060, "a changed deal before plans arrive");
  h.computeN = 1;
  notePlan(s.tally, 0, planOf([a, b], new Map(), 0), 0);
  s.ahead = { cities: [zone], key: zone };
  const ahead = { byRound: [], published: -1, roundAt: [1060] };
  s.got.clusterRes = new Map([[zone, ahead]]);
  exact(1070, "all groups");
  exact(1070, "only the group ahead", ROUNDS, true);
  ahead.published = 0;
  exact(1080, "a pass ahead published", ROUNDS, true);
  ahead.roundAt[0] = 1080;
  exact(1090, "changed pass time", ROUNDS, true);
  exact(1100, "all groups after the pass ahead");
  s.published = 0;
  exact(1110, "a whole pass published");
  const speed = localStorage.getItem;
  try {
    const prior = left(1110);
    localStorage.getItem = () => "2";
    assert(left(1111) === prior - 1, "a new starting speed waits for the next sum");
    exact(1610, "the next sum reads the starting speed");
  } finally { localStorage.getItem = speed; }
}

// docs/ui-panels.md "Time left and bars" (T-8380). Panning can add a city before the current solve finishes.
{
  const { newTally, notePlan, planOf } = await import("../game/loadLeft");
  const { h } = page(false);
  h.solver.dispatch(network(), 0);
  const bars = tripsBars(h), s = h.cur!, fetching = CITIES[1].id;
  const client = h as unknown as DemandClient;
  s.cities = [zone];
  s.tally = newTally();
  notePlan(s.tally, 0, planOf([{ c: 0, id: zone, ev: false, q: 0 }], new Map()), 0);
  client.packs.opened.add(zone);
  client.packs.fetching.add(fetching);
  client.packs.solveNeed = () => new Set([zone, fetching]);
  Object.assign(h.levels, { releveling: new Set() });
  const sums = new Set();
  for (let now = 8000; now < 9000; now += 100) {
    bars.zoneProgress(now);
    assert(bars.zoneWaits.has(fetching) && bars["sums"].size === 1, "the new city's wait leaves the running solve's sum intact");
    for (const sum of bars["sums"].values()) sums.add(sum);
  }
  assert(sums.size === 2, "the running solve sums twice in ten ticks while another city loads");
  bars.endTrips();
}

// docs/ui-panels.md "Status and busy tags" (T-8327). A final can arrive before the
// packs for the next calculation, or the clock that advances the tag can stop entirely.
{
  const { DemandClient } = await import("./demandClient");
  const { BAR_TOP } = await import("../game/loadBarCore");
  function calculating(edit = false) {
    const { h } = page(edit);
    h.solver.dispatch(network(), 0);
    const s = h.cur!;
    s.sentAt = 0;
    const client = h as unknown as DemandClient;
    const bars = tripsBars(h);
    Object.assign(h.levels, { releveling: new Set() });
    bars.zoneProgress(edit ? 0 : 8000);
    assert(tripsWait.peek() !== null, "calculation showed before the final");
    return { client, bars, s };
  }
  for (const queued of [false, true]) {
    const { client, bars, s } = calculating();
    const svc = queued ? network(2) : s.svc;
    if (queued) {
      client.waiting = { svc, arrivedAt: 9000 };
      client.pub.uncovered.push({ svc: new WeakRef(svc), minute: 0 });
    }
    s.published = ROUNDS;
    client.gameSolved = true;
    bars.zoneProgress(9000);
    const before = tripsWait.peek()!.shown;
    s.refinedAt = 10000;
    demandUpdating.value = false;
    client.waiting ??= { svc, arrivedAt: s.refinedAt };
    client.packs.solveNeed = () => new Set([zone]);
    bars.zoneProgress(10000);
    const start = tripsWait.peek()!;
    assert(before > 0 && start.shown >= before, "queued and same-network calculations both carry the wait across the final");
    bars.zoneProgress(11000);
    assert(start.leftMs !== null && start.leftMs > 0 && tripsWait.peek()?.leftMs === start.leftMs, "finished work adds no time while packs open");
    bars.endTrips();
  }
  {
    const { client, bars, s } = calculating();
    client.gameSolved = true;
    client.packs.opened.add(zone);
    client.packs.solveNeed = () => new Set([zone]);
    client.levels.levelPosted.set(zone, LOD_FINE);
    Object.assign(s, { cities: [zone], newZones: true, showEstimates: false, published: 0 });
    const left = wholeLeft(client, s, serviceSizes(client, s.svc, s.cities), ROUNDS, 9000);
    bars.zoneProgress(9000);
    const reached = tripsWait.peek()!;
    assert(reached.leftMs === left && reached.shown > 0.5, "a newly reached city's barrier uses its measured rounds");
    client.memCtrl.editTimed = { ms: 22000, workers: client.computeN };
    client.levels.levelPosted.set(zone, LOD_COARSE);
    bars.zoneProgress(9500);
    const changed = tripsWait.peek()!;
    assert(changed.leftMs === left + 22000 && changed.shown === reached.shown,
      "a detail change reserves the follow-on before the final without stepping back");
    bars.endTrips();
  }
  {
    const { client, bars, s } = calculating(true);
    client.memCtrl.editTimed = { ms: 22000, workers: client.computeN };
    const item = marketItem(zone);
    client.packs.fetching.add(item);
    bars.zoneProgress(9000);
    const downloading = tripsWait.peek()!;
    assert(downloading.leftMs! > 13000 + 22000, "a market still downloading after a pan counts its opening and the solve");
    s.published = ROUNDS;
    s.refinedAt = 10000;
    demandUpdating.value = false;
    bars.zoneProgress(10000);
    assert(tripsWait.peek()!.shown >= downloading.shown, "the market keeps the wait alive across the final");
    client.packs.opened.add(item);
    bars.zoneProgress(11000);
    assert(tripsWait.peek()!.leftMs === 22000, "once open only the same-network calculation remains");
    bars.endTrips();
  }
  for (const share of [0.5, 0.95]) {
    const { unitsLeft } = await import("./demandLoadModel");
    const { client, bars, s } = calculating(true);
    client.memCtrl.editTimed = { ms: 22000, workers: client.computeN };
    s.work = [{
      stage: 1, busy: true, at: 0, done: [0, 2], of: [0, 10], unitMs: [0, 0],
      left: [0, 90000], blind: [0, 0], cur: 10000, curSize: 0, sizeMs: [0, 0],
      ran: [0, 24000], ranExp: [0, 20000], ranN: [0, 2], viewLeft: [0, 0], viewBlind: [0, 0],
      curView: false, leftQ: [], ranQ: [], expQ: [], nQ: [], curQ: -1,
    }];
    const left = unitsLeft(s, 1, 0)!.ms;
    const now = left * share / (1 - share);
    s.work[0].at = now;
    const at = (ms: number) => { bars.zoneProgress(ms); return tripsWait.peek()!; };
    const before = at(now);
    assert(!s.barrier && Math.abs(before.shown - share) < 1e-6, "edit reached " + share);
    client.packs.opened.add(zone);
    client.packs.solveNeed = () => new Set([zone]);
    const opened = at(now + 500);
    assert(opened.leftMs === unitsLeft(s, 1, now + 500)!.ms + 22000 && opened.shown >= before.shown,
      "a pack opened during the edit adds the next calculation at " + share);
    s.published = ROUNDS;
    const days = at(now + 1000);
    assert(days.leftMs === 22000 && days.shown >= opened.shown, "the weekend figures still belong to the same wait");
    s.refinedAt = now + 1500;
    demandUpdating.value = false;
    const stale = at(s.refinedAt);
    client.waiting = { svc: s.svc, arrivedAt: s.refinedAt };
    const pending = at(s.refinedAt + 2000);
    assert(stale.shown >= days.shown && pending.shown >= stale.shown && pending.leftMs === 22000,
      "the stale final and two seconds waiting to send keep the bar and count one solve");
    client.solver.flush();
    assert(client.cur !== s && !client.waiting, "flush sent the same network again");
    client.cur!.sentAt = now + 3500;
    const sent = at(now + 4000);
    assert(sent.shown >= pending.shown, "sending the follow-on keeps the bar");
    client.cur!.published = ROUNDS;
    client.cur!.refinedAt = now + 5000;
    demandUpdating.value = false;
    bars.zoneProgress(now + 5000);
    assert(tripsWait.peek() === null, "the new pack is covered and the bar ends");
  }
  // Two early edits restart a load. Only the market opening in the last second
  // requires another calculation of the same network.
  {
    const { editStamp } = await import("../game/editCap");
    const { client, bars } = calculating();
    client.memCtrl.editTimed = { ms: 22000, workers: client.computeN };
    const at = (now: number) => { bars.zoneProgress(now); return tripsWait.peek()!; };
    for (const base of [2, 3]) {
      const now = base * 10000, svc = network(base);
      client.cur!.published = 0;
      const beforeEdit = at(now - 1000);
      editStamp.value++;
      bars.network(false, true);
      client.pub.uncovered.push({ svc: new WeakRef(svc), minute: 0 });
      client.solver.dispatch(svc, now);
      client.cur!.sentAt = now;
      const restarted = at(now);
      assert(restarted.leftMs === wholeLeft(client, client.cur, serviceSizes(client, svc, []), ROUNDS, now)
        && restarted.shown < beforeEdit.shown, "each restart moves the bar back without reserving a second calculation");
    }
    const load = client.cur!, end = 1230000;
    load.published = ROUNDS - 1;
    const before = at(end - 1000);
    assert(before.shown === BAR_TOP, "a restarted load with no queue can reach the top");
    client.packs.opened.add(marketItem(zone));
    const late = at(end - 500);
    assert(late.leftMs === before.leftMs! + 22000 && late.shown === before.shown,
      "a late market adds time without lowering a full bar");
    load.published = ROUNDS;
    client.gameSolved = true;
    const final = at(end);
    assert(final.leftMs === 22000 && final.shown >= late.shown, "the late market is counted once through the final");
    load.refinedAt = end;
    client.pub.uncovered = [];
    client.solver.dispatch(load.svc, end);
    client.cur!.sentAt = end;
    const next = at(end + 1000);
    assert(next.leftMs === 21000 && next.shown >= final.shown, "the follow-on counts down the last edit time without restarting");
    demandUpdating.value = false;
    bars.zoneProgress(end + 22000);
    assert(tripsWait.peek() === null, "the bar ends when the follow-on finishes");
  }
  {
    const { client } = calculating();
    DemandClient.prototype.settleIdle.call(client);
    assert(tripsWait.peek() === null, "going idle clears the tag without another tick");
  }
  {
    const { client } = calculating();
    Object.assign(client.packs, { onOpen: [], onAuxOpen: [], onBareOpen: [] });
    DemandClient.prototype.fail.call(client, "test failure");
    assert(tripsWait.peek() === null, "a failure clears the tag without another tick");
  }
}

console.log("demandKept.test.ts: ok");
// the page's modules keep timers going
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
