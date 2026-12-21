// docs/demand-runtime.md "Warm-up and the worker pool" (T-6924). A local edit only displaces the touched city.
import type { DemandApi, EverydayApi, IntercityApi } from "../wasm/demand/sim";
import type { JobCluster, Query, SolveJob } from "./demandWorkerState";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "" };
const { answerWaiting, query } = await import("./demandWorkerQuery");
const { cities, everyday, held, holdFinal, state, versions } = await import("./demandWorkerState");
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
} as unknown as DemandApi);
const a = commute(), other = commute();
const e = { ...pop(), selection_sparse_day: values, shown_selection_sparse_day: values, purpose_count: () => 1 } as unknown as EverydayApi;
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
const part = {
  ...pop(), selection_rail_day: () => packed(1), shown_selection_rail_day: () => packed(2),
} as unknown as IntercityApi;
state.intercity = { selection_all_day: () => packed(0) } as unknown as IntercityApi;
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
