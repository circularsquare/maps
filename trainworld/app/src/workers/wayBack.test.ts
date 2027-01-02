// docs/demand-runtime.md "A way back"
// Run with: npm run test:ts --prefix trainworld/app src/workers/wayBack.test.ts
import "../game/testBrowser";
import init from "../wasm/demand/sim";
import type { DemandApi, NetIn } from "../wasm/demand/sim";
import type { DemandNetwork } from "./demandProtocol";

const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
await init({ module_or_path: readFileSync(new URL("../wasm/demand/sim_bg.wasm", import.meta.url)) });
const { activeCity, cityToWorld } = await import("../game/cities");
const { PERIODS, TIMES_PER_STOP } = await import("../game/periods");
const { cityReach, periodSigs, reachView, splitClusters } = await import("./demandClusters");
const { sameView } = await import("./demandView");
const { withWayBack } = await import("./demandWorkerTools");
const { setupAuxCity } = await import("./demandWorkerPlan");
const { auxJobs, cities } = await import("./demandWorkerState");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const city = activeCity.peek(), box: [number, number, number, number] = [0, 0, 0, 0];
const PASS = -1, NO_BOARD = -2;
/** lines over stations at `at` (metres from the city's middle); `limit`: each route node's stop limit, none where null */
function network(at: [number, number][], lines: number[][], limit: (line: number, run: number, stop: number) => number | null): DemandNetwork {
  const stops = lines.flat(), lineN = lines.map((l) => l.length), nodes = 2 * stops.length;
  const limits = lines.flatMap((l, i) => [0, 1].flatMap((run) => l.map((_, k) => limit(i, run, k) ?? 1)));
  return {
    stXY: Float32Array.from(at.flatMap(([x, y]) => { const w = cityToWorld(x, y, city); return [w.x, w.y]; })), complex: Uint32Array.from(at, (_, i) => i),
    lineN: Uint32Array.from(lineN), stops: Uint32Array.from(stops), times: new Float32Array(TIMES_PER_STOP * stops.length).fill(600),
    tph: new Float32Array(PERIODS.length * lines.length).fill(6), cars: new Float32Array(lines.length).fill(4), hopKm: new Float32Array(nodes).fill(3),
    fare: { base: 1, perKm: 0.1 }, span: Float32Array.from({ length: PERIODS.length * nodes }, (_, k) => limits[k % nodes]),
  };
}
const viewOf = (n: DemandNetwork) => reachView(n, splitClusters(n, [{ id: city, box }], null, 1)[0], cityReach(n, city, box));

// out of the city on one line and back on another, each one way, changing 60 km away
{
  const n = withWayBack(network([[0, 0], [3000, 0], [6000, 0], [60000, 0], [60000, 60000], [0, 60000]], [[0, 1, 2, 3], [3, 4, 5, 0]], (_, run) => (run ? PASS : null)));
  const { net } = viewOf(n);
  assert(net.stops.length < n.stops.length, "the loop leaves the city's reach");
  assert(n.wayBack!.length === 0 && !net.wayBack, "everyone on the loop rides round to get home");
  assert(withWayBack({ ...net }).wayBack!.length > 0, "the city's own part alone would say they can't");
}

// docs/demand-runtime.md "The local solve after an edit": a wait or a gap at the stop where a view cuts a line is past the view
{
  const at: [number, number][] = [[0, 0], [3000, 0], [6000, 0], [60000, 0], [63000, 0], [66000, 0]], nodes = 2 * at.length;
  const view = (key?: "stayS" | "gaps", stop = 0) => {
    const n = network(at, [[0, 1, 2, 3, 4, 5]], () => null), none = key === "gaps" ? 1 : 0;
    if (key) n[key] = Float32Array.from({ length: PERIODS.length * nodes }, (_, k) => (k % nodes === stop ? 60 : none));
    return viewOf(n);
  };
  const base = view();
  assert(base.net.stops.length === 4, "the view ends one stop past the city");
  for (const key of ["stayS", "gaps"] as const) {
    const sigs = (stop: number) => periodSigs(view(key, stop).net).join();
    assert(sameView(base, view(key, 3)) && sigs(3) === periodSigs(base.net).join(), `${key} at the cut stop leaves the view as it was`);
    assert(!sameView(base, view(key, 2)) && sigs(2) !== periodSigs(base.net).join(), `${key} at the stop before it counts`);
  }
}

// nobody boards at the third station
const shut = () => network([[0, 0], [3000, 0], [6000, 0]], [[0, 1, 2]], (_, run, k) => (k === (run ? 0 : 2) ? NO_BOARD : null));
{
  const n = withWayBack(shut()), list = n.wayBack!;
  assert([...list].join() === "0,0,1" && withWayBack(n).wayBack === list, "one station has no way back, worked out once");
  const view = viewOf(n), has = (wayBack?: number[]) => viewOf({ ...n, wayBack: wayBack && Uint32Array.from(wayBack) });
  assert([...view.net.wayBack!].join() === "0,0,1", "a city's part has its stations' numbers");
  assert(!has([4, 4, 4]).net.wayBack && sameView(has([4, 4, 4]), has()), "one number throughout is the same as none");
  assert(sameView(view, has([5, 5, 2])) && !sameView(view, has([0, 1, 1])) && !sameView(view, has()), "views differ by who is grouped with whom");
  const before = periodSigs(view.net), after = periodSigs(has([0, 1, 1]).net);
  assert(before.length === PERIODS.length && before.every((sig, q) => sig !== after[q]), "another list changes every period's key");
  // a group made elsewhere renumbers this one
  const keys = (wayBack: number[]) => { const c = splitClusters({ ...n, wayBack: Uint32Array.from(wayBack) }, [{ id: city, box }], null, 1)[0]; return [c.sig, c.shape, ...c.psig]; };
  const own = keys([0, 0, 1]), renumbered = keys([0, 0, 2]), regrouped = keys([0, 1, 1]);
  assert(own.length === 2 + PERIODS.length && own.join() === renumbered.join(), "another number for the same group changes no key");
  assert(own.every((key, i) => key !== regrouped[i]), "another grouping changes them all");
  assert([...has([2, 2, 5]).net.wayBack!].join() === "0,0,1" && [...has([5, 5, 2]).net.wayBack!].join() === "1,1,0", "the order of the numbers stays");
}

// the Trip panel's own copy of a city
{
  let given = "";
  const api = { cell_xy: () => Float32Array.of(0, 0), set_fare_inputs() {}, set_network: (...args: unknown[]) => { given = [...(args[6] as NetIn).way_back].join(); return 0; } } as unknown as DemandApi;
  cities.set(city, api);
  auxJobs.set(1, { version: 1, rounds: 3, net: shut() } as never);
  const own = setupAuxCity(city, 1);
  assert(own && [...own.views.get(api)!.net.wayBack!].join() === "0,0,1" && given === "0,0,1", `its view has the list: ${given}`);
}
