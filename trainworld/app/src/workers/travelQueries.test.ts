// docs/ui-demand-views.md "Isochrone map" (T-3418)
import "../game/testBrowser";
import init from "../wasm/demand/sim";
import type { DemandApi } from "../wasm/demand/sim";
import type { Query } from "./demandWorkerState";
import type { TravelPin } from "./demandProtocol";

const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
await init({ module_or_path: readFileSync(new URL("../wasm/demand/sim_bg.wasm", import.meta.url)) });
const { activeCity, CITIES } = await import("../game/cities");
const { demandAskTurn } = await import("../game/demand");
const { DemandQueries } = await import("./demandQueries");
const { DemandClientPacks } = await import("./demandClientPacks");
const { cities, bare, versions, state, setOn, auxJobs } = await import("./demandWorkerState");
const { query, answerWaiting } = await import("./demandWorkerQuery");
const city = activeCity.peek(), point = { city, x: 0, y: 0 };
const failed: string[] = [];
function check(ok: unknown, why: string) { if (!ok) failed.push(why); }

// A pack that last held a service can still return that service's station walks.
const api = {
  travel_pin: () => Float64Array.of(0, 0, 0, 5, 6),
  real_cells: () => 1, cell_h3: () => BigUint64Array.of(9n << 52n), cell_xy: () => Float32Array.of(0, 0),
  travel_park: () => 3, travel_drives: () => Float32Array.of(27),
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
let stale = false, closed = false;
const other = CITIES.find(c => c.id !== city)!.id;
packs.viewedSet = () => new Set();
h.solver.doneBy.clear();
packs.auxOpen.add(city);
packs.auxFetching.add(city);
state.aux = true;
h.workers = [0, 1, 2].map(i => ({ postMessage(msg: Query) {
  if (!("id" in msg)) { closed = true; return; }
  check(i === (state.aux ? 2 : 1), "Question sent to a worker without the pack");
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
const area = { pin: { ...point, cell: 0, times: Float32Array.of(10), park: 3 }, res: 9,
  west: -180, east: 180, south: -90, north: 90, road: 1, pinRoad: 1 };
for (const version of [-1, 7]) {
  const cells = await queries.travel(city, version, area);
  check(cells instanceof Float64Array && cells[2] === 4, "A walking city ignores times from an unrelated service");
}

const moved = await queries.travel(city, 7, { ...area, pin: { ...area.pin, cell: 1 } });
check(moved instanceof Float64Array && moved[2] === 5, "Moving the pin replaces times without a clear");
const drive = await queries.travel(city, 7, { ...area, byCar: true });
check(drive instanceof Float64Array && drive[2] === 27 && drive[3] === moved![3 as never], "A drive comes in the same rows");
const again = await queries.travel(city, 7, area);
check(again instanceof Float64Array && again[2] === 4, "And leaves the network's times as they were");

// T-8614: a trip opened from bubbles is asked about by their cells, for a commute and another purpose, and a map click's by its points.
const asks: string[] = [];
const said = (what: string) => (...args: number[]) => { asks.push(`${what} ${args.join()}`); return new Float64Array(35); };
const layer = { trip: said("purpose points"), trip_cells: said("purpose cells"), purpose_count: () => 9 };
bare.set(city, { a: { ...api, trip: said("points"), trip_cells: said("cells"), solved_mask: () => 1 }, e: layer } as never);
const noPost = globalThis.postMessage;
globalThis.postMessage = () => {};
for (const ends of [{ cells: [3, 8] }, { cells: [8, 3], purpose: 6 }, {}]) query({ kind: "trip", id: 0, city, version: 7, round: 0, from: [0, 0], to: [0, 0], ...ends } as never);
globalThis.postMessage = noPost;
check(asks.length === 15 && asks[0] === "cells 0,3,8" && asks[5] === "purpose cells 6,0,8,3" && asks[10].startsWith("points 0,"), `Trips were asked as ${asks.join("; ")}`);
bare.delete(city);

const sweep = packs.sweep;
packs.sweep = () => {};
queries.travelDestination(other);
check(closed && !packs.auxOpen.has(city), "Leaving closes the travel-only helper copy");
packs.opened.delete(city);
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
packs.auxOpen.add(city);
let setups = 0;
const refreshed = { ...api, travel_pin: () => Float64Array.of(0, 0, 0),
  set_network() { setups++; return 0; }, set_fare_inputs() {} } as unknown as DemandApi;
cities.set(city, refreshed);
const view = {} as never;
versions.set(7, { clusters: [{ sig: "new", cities: [city], pops: [], views: new Map([[refreshed, view]]) } as never],
  stations: 1, nodes: 0, rounds: 3, railed: true, markets: [] });
setOn.set(refreshed, view);
state.current = 7;
state.busy = true;
const pendingPin = queries.travel(city, 7, point);
await Promise.resolve();
check(queries.pendingQueries.size === 1, "The helper queues a pin during setup");
state.busy = false;
const post = globalThis.postMessage;
globalThis.postMessage = (reply: any) => {
  queries.pendingQueries.get(reply.id)!.done([reply]);
  queries.pendingQueries.delete(reply.id);
};
answerWaiting();
globalThis.postMessage = post;
check(walk(await pendingPin), "The helper answers as soon as setup ends");
const u = new Uint32Array(), f = new Float32Array();
auxJobs.set(7, { version: 7, rounds: 3, net: { stXY: f, complex: u, lineN: u, stops: u, times: f, tph: f,
  cars: f, hopKm: f, fare: { base: 0, perKm: 0 } } } as never);
setOn.set(refreshed, {} as never);
check(walk(await queries.travel(city, 7, point)) && setups === 1, "Restore a city set back by cellModes");
check(walk(await queries.travel(city, 7, point)) && setups === 1, "Reuse that setup on the next hover");
packs.auxOpen.clear();
check(await queries.travel(city, 7, point) === null, "A temporarily unavailable helper copy keeps the pin");
state.aux = false;
const away = { ...area, pin: { ...area.pin, city: other, times: new Float32Array() } };
h.cur = { ...solve, version: 8, refresh: { shown: false } };
h.solver.doneBy.clear();
stale = true;
let turn = demandAskTurn.peek();
const waiting = queries.travel(city, 7, away);
check(await waiting === null && queries.askedStale(waiting), "A quiet refresh tracks the missed question");
h.cur.refused = true;
h.solver.doneBy = new Set([0, 1]);
queries.staleDone();
check(demandAskTurn.peek() > turn, "A refused refresh wakes the travel map");
stale = false;
state.current = 8;
versions.set(8, { clusters: [{ cities: [city], pops: [], views: new Map([[refreshed, {}]]) } as never],
  stations: 1, nodes: 0, rounds: 3, railed: true, markets: [] });
h.log.push(h.cur);
check(await queries.travel(city, 8, away) instanceof Float64Array, "After refusal the sent service answers the other city");

packs.opened.delete(city);
h.levels.releveling.add(city);
turn = demandAskTurn.peek();
check(await queries.travel(city, 7, away) === null, "Wait while the pack reopens");
packs.openEverywhere(city);
check(demandAskTurn.peek() > turn, "A relevel wakes the map even if the next solve is paused");
h.cur = solve;
state.current = solve.version;
versions.set(solve.version, { clusters: [{ cities: [city], pops: [], views: new Map() } as never],
  stations: 1, nodes: 0, rounds: 3, railed: true, markets: [] });
check(await queries.travel(city, 7, away) === null, "A paused relevel must retain transit colours under Updating");
packs.opened.delete(city);
h.levels.releveling.add(city);
turn = demandAskTurn.peek();
check(await queries.travel(city, 7, away) === null, "A reopening city waits for its pack");
packs.openFails.set(city, 1);
packs.ensure = () => {};
h.workers = [];
packs.openRejected({ id: city, market: false, error: "test" }, false);
check(demandAskTurn.peek() > turn && !queries.travelOpen(city), "A failed reopen wakes the map and removes the broken city");

// T-8614: a trip's cell ids are read only by the zone they came from: with the focus on another, it is asked by its points.
const sent: string[] = [];
const q2 = new DemandQueries({
  log: [], holding: null, computeN: 1, auxAt: 1,
  asides: { fpool: null, fversions: new Map(), wakeFocusAsks() {} },
  packs: { isOpen: () => true, isBare: () => false, fetching: new Set(), fetchingBare: new Set() },
  workers: [{ postMessage(m: any) { sent.push(`${m.city} ${m.cells ?? "points"}`); q2.pendingQueries.get(m.id)!.done([]); } }],
} as never);
(q2 as any).viaRound = (_key: string, run: (t: object) => unknown) => run({ solve: { layout: [] }, version: 7, view: 7, round: 0 });
const known = { zone: city, cells: [3, 8] as [number, number] };
for (const focus of [city, other, city]) {
  activeCity.value = focus;
  await q2.trip([0, 0], [1, 1], -1, known);
}
check(sent.join("; ") === `${city} 3,8; ${other} points; ${city} 3,8`, `Cells across a focus change: ${sent.join("; ")}`);
(q2 as any).viaRound = (_key: string, run: (t: object) => unknown) => { activeCity.value = other; return run({ solve: { layout: [] }, version: 7, view: 7, round: 0 }); };
check((await q2.trip([0, 0], [1, 1], -1, known)) === null && sent.length === 3, "A focus change before the question is sent ends it");
activeCity.value = city;
if (failed.length) throw new Error(failed.join("\n"));
