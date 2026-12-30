// docs/ui-demand-views.md "Travel time to here" (T-3418)
import "../game/testBrowser";
import type { DemandApi } from "../wasm/demand/sim";
import type { Query } from "./demandWorkerState";
import type { TravelPin } from "./demandProtocol";

const { activeCity } = await import("../game/cities");
const { demandAskTurn } = await import("../game/demand");
const { DemandQueries } = await import("./demandQueries");
const { DemandClientPacks } = await import("./demandClientPacks");
const { cities, bare, versions, state } = await import("./demandWorkerState");
const { query } = await import("./demandWorkerQuery");
const city = activeCity.peek(), point = { city, x: 0, y: 0 };
const failed: string[] = [];
function check(ok: unknown, why: string) { if (!ok) failed.push(why); }

// A pack that last held a service can still return that service's station walks.
const api = {
  travel_pin: () => Float64Array.of(0, 0, 0, 5, 6),
  cell_h3: () => BigUint64Array.of(9n << 52n), cell_xy: () => Float32Array.of(0, 0),
  travel_cells: (_cells: Uint32Array, times: Float32Array, cell: number) => Float32Array.of(times.length ? 99 : 4 + cell),
} as unknown as DemandApi;
cities.set(city, api);
const solve = { version: 7, cities: [] as string[], plan: { cities: [] as { id: string; by: number }[] } };
const h: any = {
  log: [solve], holding: {}, computeN: 2, auxAt: 2, placedHolders: () => [1], start: { loads: [] },
  asides: { fshown: new Map() }, pub: { cityVersion: new Map(), lookVersion() {}, askTurn() { demandAskTurn.value++; } },
  levels: { releveling: new Set(), lodShown() {} }, memCtrl: { allReady: () => true },
  solver: { doneBy: new Set([0, 1]) }, cur: solve, checkHold() {},
};
const packs = new DemandClientPacks(h, false), queries = new DemandQueries(h);
h.packs = packs;
h.queries = queries;
let stale = false;
h.workers = [0, 1, 2].map(i => ({ postMessage(msg: Query) {
  check(i === (packs.bareOpen.has(city) ? 2 : 1), "Question sent to a worker without the pack");
  const post = globalThis.postMessage;
  globalThis.postMessage = (reply: any) => {
    const pending = queries.pendingQueries.get(msg.id)!;
    queries.pendingQueries.delete(msg.id);
    pending.done([reply]);
  };
  try {
    if (stale) globalThis.postMessage({ kind: "travel", id: msg.id, answer: null, stale: true });
    else query(msg);
  } finally { globalThis.postMessage = post; }
} }));
const walk = (answer: unknown) => (answer as TravelPin | null)?.times?.length === 0;
packs.opened.add(city);
check(walk(await queries.travel(city, -1, point)), "Deleting all lines leaves walks in a previously solved city");
check(walk(await queries.travel(city, 7, point)), "A prefetched city outside the solve answers walks");
const area = { pin: { ...point, cell: 0, times: Float32Array.of(10) }, res: 9,
  west: -180, east: 180, south: -90, north: 90, road: 1, pinRoad: 1 };
for (const version of [-1, 7]) {
  const cells = await queries.travel(city, version, area);
  check(cells instanceof Float64Array && cells[2] === 4, "A walking city ignores times from an unrelated service");
}

const moved = await queries.travel(city, 7, { ...area, pin: { ...area.pin, cell: 1 } });
check(moved instanceof Float64Array && moved[2] === 5, "Moving the pin replaces times without a clear");

packs.opened.delete(city);
const sweep = packs.sweep;
packs.sweep = () => {};
packs.fetchCity = () => {};
const downloading = queries.travel(city, -1, point);
queries.travelDestination(undefined);
check(await downloading === "noCell", "Leaving a downloading city frees the travel query before the bytes arrive");
packs.sweep = sweep;
let opened = false;
packs.fetchCity = (id, mode) => {
  opened = mode === "bare";
  packs.bareOpen.set(id, {} as never);
  bare.set(id, { a: api } as never);
};
check(walk(await queries.travel(city, -1, point)) && opened, "A destination outside the loaded packs opens on demand");
packs.bareOpen.clear();
packs.broken.set(city, 0);
check(await queries.travel(city, -1, point) === "noCell", "A broken pack rejects the pin");
packs.broken.clear();

packs.opened.add(city);
solve.cities.push(city);
solve.plan.cities.push({ id: city, by: 1 });
h.cur = { ...solve, version: 8, refresh: { shown: false } };
h.solver.doneBy.clear();
stale = true;
let turn = demandAskTurn.peek();
const waiting = queries.travel(city, 7, point);
check(await waiting === null && queries.askedStale(waiting), "A quiet refresh tracks the missed question");
h.cur.refused = true;
h.solver.doneBy = new Set([0, 1]);
queries.staleDone();
check(demandAskTurn.peek() > turn, "A refused refresh wakes the travel map");
stale = false;
state.current = 8;
const refreshed = { ...api, travel_pin: () => Float64Array.of(0, 0, 0) } as unknown as DemandApi;
cities.set(city, refreshed);
versions.set(8, { clusters: [{ cities: [city], pops: [], views: new Map([[refreshed, {}]]) } as never],
  stations: 1, nodes: 0, rounds: 3, railed: true, markets: [] });
check(walk(await queries.travel(city, 7, point)), "After refusal the refreshed service answers a pin with no station in reach");

packs.opened.delete(city);
h.levels.releveling.add(city);
turn = demandAskTurn.peek();
check(await queries.travel(city, 7, point) === null, "Wait while the pack reopens");
packs.openEverywhere(city);
check(demandAskTurn.peek() > turn, "A relevel wakes the map even if the next solve is paused");
h.cur = solve;
state.current = solve.version;
versions.set(solve.version, { clusters: [{ cities: [city], pops: [], views: new Map() } as never],
  stations: 1, nodes: 0, rounds: 3, railed: true, markets: [] });
check(await queries.travel(city, 7, point) === null, "A replacement pack cannot turn a settled transit pin into a walking pin");
check(await queries.travel(city, 7, area) === null, "A paused relevel must retain transit colours under Updating");
packs.opened.delete(city);
h.levels.releveling.add(city);
turn = demandAskTurn.peek();
check(await queries.travel(city, 7, area) === null, "A reopening city waits for its pack");
packs.openFails.set(city, 1);
packs.ensure = () => {};
h.workers = [];
packs.openRejected({ id: city, market: false, error: "test" }, false);
check(demandAskTurn.peek() > turn && !queries.travelOpen(city), "A failed reopen wakes the map and removes the broken city");
if (failed.length) throw new Error(failed.join("\n"));
