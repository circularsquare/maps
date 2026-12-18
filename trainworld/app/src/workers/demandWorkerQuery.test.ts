// docs/demand-runtime.md "Warm-up and the worker pool" (T-6924). A local edit only displaces the touched city.
import type { DemandApi, EverydayApi } from "../wasm/demand/sim";
import type { JobCluster, Query } from "./demandWorkerState";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "" };
const { query } = await import("./demandWorkerQuery");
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
