// docs/demand-runtime.md "Warm-up and the worker pool" (T-6924). A local edit only displaces the touched city.
import type { DemandApi, EverydayApi, IntercityApi } from "../wasm/demand/sim";
import type { JobCluster, Query, SolveJob } from "./demandWorkerState";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "" };
const { answerWaiting, query } = await import("./demandWorkerQuery");
const { cities, everyday, held, holdFinal, pruneVersions, state, versions } = await import("./demandWorkerState");
const values = () => new Float32Array([1]);
function pop() {
  let shown = "";
  return {
    keep_shown(sig: string) { shown = sig; }, drop_shown() { shown = ""; },
    shown_sig: () => shown, solved_mask: () => 1, shown_mask: () => 2,
  };
}
const commute = () => ({
  ...pop(), flow_rail_day: values, flows_day: values, purpose_timing_day: values,
  shown_flow_rail_day: values, shown_flows_day: values, shown_purpose_timing_day: values,
  sub_sums_day: () => new Float32Array([1]), shown_sub_sums_day: () => new Float32Array([2]),
  cell_modes_day: () => new Float32Array(6).fill(1), cell_unreach_day: () => new Float32Array(2).fill(1), shown_cell_modes_day: () => new Float32Array(8).fill(2),
} as unknown as DemandApi);
const a = commute(), other = commute();
const e = { ...pop(), selection_sparse_day: values, shown_selection_sparse_day: values, purpose_count: () => 1,
  cell_modes_day: () => new Float32Array(6).fill(1), cell_modes_of_day: () => new Float32Array(6).fill(1), cell_unreach_day: () => new Float32Array(2).fill(1),
  shown_cell_modes_day: () => new Float32Array(8).fill(2) } as unknown as EverydayApi;
const city = "untouched", sig = "first";
const pops = [a, e, other];
const cluster = { cities: [city, "edited"], sig, pops, views: new Map(pops.map(p => [p, {}])) } as unknown as JobCluster;
versions.set(1, { clusters: [cluster], stations: 2, railed: true, nodes: 0, rounds: 3, markets: [] });
cities.set(city, a);
everyday.set(city, e);
for (const p of pops) holdFinal(p, sig);
state.current = 2;
held.delete(other);

function ask(msg: Query) {
  let result: Record<string, unknown> | undefined;
  const post = globalThis.postMessage;
  globalThis.postMessage = (reply: Record<string, unknown>) => { result = reply; };
  try { query(msg); } finally { globalThis.postMessage = post; }
  if (!result) throw new Error(`Missing ${msg.kind} reply`);
  return result;
}
const pick = { city, version: 1, round: 3, id: 1, end: 0, cells: new Uint32Array([0]) };
for (const split of [undefined, { market: false }]) {
  versions.get(1)!.split = split;
  for (const p of [a, e]) holdFinal(p, sig);
  if (!split && !ask({ ...pick, kind: "station", station: 0 }).stale) throw new Error("Station riders still need a retry");
  for (const mask of [1, 2]) {
    if (mask === 2) {
      held.delete(a);
      a.keep_shown(sig);
      if (!ask({ ...pick, kind: "purposes" }).stale) throw new Error("Missing everyday figures must invalidate the answer");
      held.delete(e);
      e.keep_shown(sig);
    }
    const rail = ask({ ...pick, kind: "flowRail" });
    const purposes = ask({ ...pick, kind: "purposes" });
    const flows = ask({ ...pick, kind: "flows", sums: values() });
    if (rail.stale || rail.mask !== mask || !rail.sums || purposes.stale || purposes.mask !== mask || !purposes.work || !purposes.everyday || flows.stale || !flows.packed)
      throw new Error("A local selection must survive both another city's edit and its own");
    if (split && [rail, purposes, flows].some(r => !Array.isArray(r.pops) || r.pops.length !== 1 || r.pops[0] !== city))
      throw new Error("Split answers must identify the city they cover");
    // T-7552: the bubbles' questions too, every number and mask from the same final
    const sums = ask({ ...pick, kind: "subSums" }), school = ask({ ...pick, kind: "purposeModes", purpose: 0 }), cells = ask({ ...pick, kind: "cellModes", sums: values() });
    const all = (v: unknown, n: number) => v instanceof Float32Array && v.length === n && v.every((x) => x === mask);
    if (sums.stale || sums.mask !== mask || !all(sums.sums, 1) || !all(sums.everyday, 8) || school.stale || school.mask !== mask || !all(school.modes, 8) || cells.stale || !all(cells.modes, 8))
      throw new Error("A connected city's bubbles must be answered from the last final while a newer network is solved (T-7552)");
  }
}

const { REGISTRY } = await import("../game/cities");
const { intercityHead } = await import("./demandSums");
const { MARKET_POP } = await import("./demandProtocol");
const packed = (rail: number) => {
  const v = new Float64Array(intercityHead("icSel", REGISTRY.market.places.length) + 1);
  v[1] = rail;
  return v;
};
const marketPart = () => ({
  ...pop(), selection_rail_day: () => packed(1), shown_selection_rail_day: () => packed(2),
  zone_legs_day: () => new Float64Array(8).fill(1), shown_zone_legs_day: () => new Float64Array(8).fill(2),
  airport_legs_day: () => new Float64Array(3).fill(1), shown_airport_legs_day: () => new Float64Array(3).fill(2),
} as unknown as IntercityApi);
const part = marketPart(), part2 = marketPart();
state.intercity = { selection_all_day: () => packed(0), zone_legs_day: () => new Float64Array(8), airport_legs_day: () => new Float64Array(3) } as unknown as IntercityApi;
const sq = { xy: new Float32Array([0, 0]), share: values() };
const market = { ...cluster, market: true, cities: [], pops: [part, other], part } as JobCluster;
const version = versions.get(1)!;
version.clusters.push(market);
e.drop_shown();
for (const split of [undefined, { market: true }]) {
  version.split = split;
  market.part = part;
  holdFinal(part, sig);
  for (const mask of [1, 2]) {
    if (mask === 2) {
      held.delete(part);
      part.keep_shown(sig);
    }
    const r = ask({ ...pick, kind: "icSel", sq });
    if (r.stale || r.mask !== mask || !(r.packed instanceof Float64Array) || r.packed[1] !== mask)
      throw new Error("Longer trips and their mask must come from the same final");
    if (split && (!Array.isArray(r.pops) || r.pops.length !== 1 || r.pops[0] !== MARKET_POP))
      throw new Error("Split longer trips must cover the market");
    if (!ask({ ...pick, end: 1, kind: split ? "bareSquares" : "icSel" }).stale)
      throw new Error("Missing zone figures must retry before using airport squares");
  }
  market.part = null;
  const missing = ask({ ...pick, kind: "icSel", sq });
  if (!missing.stale || missing.mask !== 0 || missing.packed !== null)
    throw new Error("A forgotten market part must leave the selection stale");
}

// T-7552: the trips with other places, from the market's last final. `real`: a zone the market has
const real = REGISTRY.cities[0].id, one = new Float32Array(2);
const reg = (version: number) => ask({ id: 1, city: real, version, round: 3, kind: "regLegs", xy: one, kinds: 1 });
const air = (version: number) => ask({ id: 1, city: real, version, round: 3, kind: "airLegs", xy0: one, w0: values(), xy1: one, w1: values() });
const rail = (r: Record<string, unknown>) => (r.stale || !r.mask ? null : ((r.legs ?? r.legs0) as Float64Array)[1]);
version.split = undefined;
market.part = part;
for (const p of [part, other]) holdFinal(p, sig);
if (rail(reg(1)) !== 1 || rail(air(1)) !== 1) throw new Error("A market held solved answers from its own figures");
held.delete(part);
part.keep_shown(sig);
if (rail(reg(1)) !== 2 || rail(air(1)) !== 2) throw new Error("A market being solved answers from its last final");
// a newer network splits the market in two and gives the old part to one half, solved first: neither network's figures
// are whole then, so neither is answered from that part alone, whose trips would be some of one and none of the other's
const of = (sig: string, part: IntercityApi): JobCluster => ({ ...market, sig, part, pops: [part] });
versions.set(9, { ...version, clusters: [of("half", part), of("rest", part2)] });
holdFinal(part, "half");
if (rail(reg(9)) !== null || rail(air(9)) !== null || rail(reg(1)) !== null || rail(air(1)) !== null) throw new Error("Trips are dropped when a market part serves another cluster of a newer network");
holdFinal(part2, "rest");
if (rail(reg(9)) !== 2) throw new Error("Both halves solved: each half's trips once");
// two parts swapped between two clusters: the half solved is never counted beside the other's old figures
versions.set(8, { ...version, clusters: [of("a", part), of("b", part2)] });
versions.set(9, { ...version, clusters: [of("a2", part2), of("b2", part)] });
holdFinal(part, "a"); holdFinal(part2, "b");
if (rail(reg(8)) !== 2) throw new Error("The setup of the swap is wrong");
held.delete(part2); part2.keep_shown("b");
holdFinal(part, "b2");
if (rail(reg(8)) !== null || rail(reg(9)) !== null) throw new Error("Trips are counted twice or dropped when two market parts swap clusters");
market.part = null;
if (rail(reg(1)) !== null) throw new Error("A forgotten part's trips must never be left out of an answer");
market.part = part;
const intercity = state.intercity;
state.intercity = null;
version.markets = [0];
const none = reg(1);
version.markets = [];
if (none.stale || !(none.legs instanceof Float64Array) || none.legs.length) throw new Error("No market at all is an answer: no trips with other places");
state.intercity = intercity;
versions.delete(8); versions.delete(9);

// the networks on screen outlive any number of newer ones
const nets = new Map(Array.from({ length: 12 }, (_, v) => [v, null]));
pruneVersions(nets, { version: 11, onScreen: [0, 3] } as SolveJob);
if ([...nets.keys()].join() !== "0,3,8,9,10,11") throw new Error(`Networks kept: ${[...nets.keys()].join()}`);

function capture(fn: () => void) {
  const replies: Record<string, unknown>[] = [];
  const post = globalThis.postMessage;
  globalThis.postMessage = (reply: Record<string, unknown>) => { replies.push(reply); };
  try { fn(); } finally { globalThis.postMessage = post; }
  return replies;
}
state.current = 2;
state.busy = true;
state.pending = { version: 4 } as SolveJob;
const askWait = (version: number) => ({ ...pick, version, kind: "station", station: 0, wait: true } as Query);
if (capture(() => query(askWait(3))).length)
  throw new Error("A waiting question must stay parked while the worker is busy");
state.busy = false;
const flushed = capture(() => answerWaiting());
if (flushed.length !== 1 || !flushed[0].stale || flushed[0].version !== 3)
  throw new Error("A dropped version must not stay parked behind a different pending job");
const ahead = capture(() => query(askWait(5)));
if (ahead.length !== 1 || !ahead[0].stale || ahead[0].version !== 5)
  throw new Error("A question for a newer version not pending must answer stale at once");
if (capture(() => query(askWait(4))).length)
  throw new Error("A question for the pending version must wait for it");
state.pending = null;
const settled = capture(() => answerWaiting());
if (settled.length !== 1 || !settled[0].stale || settled[0].version !== 4)
  throw new Error("Clearing the pending job must release its waiting question");
