// T-8337: docs/ui-map.md "Picking". A ready grid changes the work, never the hit or its priority.
import "./testLocation";
import type { Overlay } from "./overlay";
import type { DemandView } from "../game/demand";
import type { LineInput, WorldView } from "../game/types";
import { MARK_STRIDE, M_BAD } from "./markData";

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
const { startClock } = await import("../game/clock");
startClock(500);
const { pick } = await import("./pick");
const { markAt } = await import("./gradeMarks");
const { pointLevels } = await import("./pointGrid");
const { stretchOnEdge, runRowsOf } = await import("./runRows");

function assert(ok: unknown, why: string): asserts ok {
  if (!ok) throw new Error(why);
}

function work(far: number) {
  const count = far + 3;
  const marks = new Float32Array(MARK_STRIDE * count), junctions = new Float32Array(2 * count);
  for (let i = 0; i < count; i++) {
    const x = i < 3 ? [2, -2, 2][i] : 10000 + i;
    marks.set([x, 0, M_BAD, 0, 1], i * MARK_STRIDE);
    junctions[i * 2] = x;
  }
  const net = { junctions, junctionIds: Array.from({ length: count }, (_, i) => i + 1) };
  let projected = 0;
  const ov = {
    camMatrix: new Float64Array(16),
    renderer: { net, stationAt: () => -1, laneReachPx: 0 },
    toScreenInto(x: number, y: number, out: Float64Array, at = 0) {
      projected++;
      out[at] = x;
      out[at + 1] = y;
    },
  } as unknown as Overlay;
  const hit = (x: number, y: number) => {
    const mark = markAt(ov, marks, x, y, 15);
    const sel = pick(ov, x, y, false);
    assert(sel?.kind === "junction", "expected a junction");
    return [mark, sel.node].join(",");
  };
  // Before the first timer runs, every hit uses the full loop.
  const spots = Array.from({ length: 200 }, (_, i) => [(i % 20 - 10) / 2, Math.floor(i / 20) - 5] as const);
  const full = spots.map(([x, y]) => hit(x, y));
  pointLevels(marks, MARK_STRIDE).for(20, true);
  pointLevels(junctions, 2).for(10, true);
  spots.forEach(([x, y], i) => assert(hit(x, y) === full[i], `different hit at ${x},${y}`));
  projected = 0;
  assert(hit(0, 0) === "0,3", "first equally near mark and last junction win");
  return projected;
}

assert(work(20) === work(2020), "distant marks and junctions added projections");

// T-8398: docs/ui-map.md "Hover tags on the network".
const stops = ["A", "B", "C", "D"];
const row = (edge: number, stretch: number, lo = 0, hi = 1) => [edge, 0, lo, hi, 0, stretch, -1];
const rows = runRowsOf([0, 3, ...row(1, 1), ...row(1, 2), ...row(2, 3), 3, ...row(1, 0), ...row(3, 1), ...row(4, 4)]);
const passes = stretchOnEdge(stops, rows, undefined, 1);
assert(passes instanceof Set && passes.size === 3 && [1, 2, 3].every(i => passes.has(i)), "all directions crossing this point");
assert(stretchOnEdge(stops, rows, undefined, 2) === 2, "turnback after the last stop");
assert(stretchOnEdge(stops, rows, undefined, 3) === 1, "return on different track");
const back = ["D", "X", "B", "A"];
assert(stretchOnEdge(stops, rows, back, 3) === 2, "return between shared stops");
assert(stretchOnEdge(stops, rows, back, 4) === 0, "return turnback");
assert(stretchOnEdge(stops, rows, ["Y", "X", "B", "A"], 3) === -1, "outside shared stops");
const mirror = runRowsOf([1, 1, ...row(1, 0), 0]);
assert(stretchOnEdge(stops, mirror, undefined, 1) === 0, "mirror uses outward stretch");
const loop = ["A", "B", "C", "A"];
const oneWay = runRowsOf([0, 1, ...row(2, 2), 0]);
assert(stretchOnEdge(loop, oneWay, undefined, 2) === 2, "one-way loop");
assert(stretchOnEdge(loop, rows, ["A", "C", "B", "A"], 4) === 0, "two-way loop returns to the first stop");
assert(stretchOnEdge(stops, undefined, undefined, 1) === -1, "bus without rows");
assert(stretchOnEdge(stops, rows, undefined, 5) === -1, "piece outside the run");
assert(stretchOnEdge(["A"], rows, undefined, 1) === -1, "no stretch");

g.addEventListener ??= () => {};
const { dailyRiders, edgeRiders, riderRows, serviceRows } = await import("./trackHover");
const { demandByDay, demandView } = await import("../game/demand");
const line = { id: "a", stops: ["A", "B"] } as LineInput;
const lines = new Map<string, { loads: Float32Array[]; backCount?: number }>([
  ["a", { loads: [Float32Array.of(12, 30)] }],
  ["b", { loads: [Float32Array.of(50, 20)] }],
]);
demandByDay.value = demandByDay.peek().map(day => ({ ...day, view: { lines } as unknown as DemandView }));
const running = { status: "running", periods: 3, rows: { trains: [0, 1, 0], weekend: [100, 0, 0, 1, 0, 0, 0, 0] }, runRows: mirror };
const other = { ...line, id: "b" };
const point = { edge: 1, fraction: 0.5 };
for (const status of ["planned", "inactive", "broken", "running"]) {
  const w = { lineStats: { a: { ...running, status }, b: running } } as unknown as WorldView;
  const tag = edgeRiders(w, 1, [line]);
  assert(status === "running" ? tag[0]?.includes("42") : !tag.length, status + " with retained riders");
  assert(riderRows(w, [line, other], point).day === (status === "running" ? 112 : 70), status + " on shared track");
}
const stopped = { lineStats: { a: { ...running, rows: { trains: [0, 0, 0], weekend: [100, 1, 0, 0, 0, 0, 0, 0] } }, b: running } } as unknown as WorldView;
assert(!edgeRiders(stopped, 1, [line]).length, "no retained riders at zero trains in Level");
assert(!riderRows(stopped, [line], 0, true).rows.length, "zero service on a route is not waiting for figures");
assert(riderRows(stopped, [line, other], point).day === 70, "zero trains add nothing on shared track");

for (const pending of [{ ...running, status: "owed" }, { ...running, runRows: undefined }]) {
  const waiting = { lineStats: { a: pending, b: running } } as unknown as WorldView;
  const total = riderRows(waiting, [other, line], point);
  assert(total.day === null && !total.rows.length, "withhold partial total while service or run rows are owed");
}
const weekends = { lineStats: { a: { ...running, periods: 4, rows: {
  trains: [0, 0, 0, 0], weekend: [100, 1, 0, 0, 0, 2, 0, 0, 0, 0],
} } } } as unknown as WorldView;
assert(riderRows(weekends, [line], point).day === 42, "the last weekend row alone can carry riders");
assert(riderRows(weekends, [line], 0).day === 42, "weekend-only service on a known interval");

const returnOnly = { lineStats: { a: { ...running, runRows: runRowsOf([0, 0, 1, ...row(1, 0)]) } } } as unknown as WorldView;
Object.assign(document, { createElement: () => ({ append() {} }) });
const bare = { track: true, profit: { bare: true, upkeep: 10, fares: 0, running: 0, km: 1, noFigures: false } };
for (const service of [returnOnly, weekends]) {
  const riders = riderRows(service, [line], point);
  const speed = serviceRows("train", riders, { speed: -1 });
  const profit = serviceRows("train", riders, bare);
  assert(riders.day === 42 && speed.length === 1 && speed[0] === riders.rows[0], "missing speed leaves riders visible");
  assert(profit.length === 2 && profit[0] === riders.rows[0] && typeof profit[1] !== "string", "bare upkeep beside riders in Profit");
}
const noService = riderRows(stopped, [line], point);
const noTrains = serviceRows("train", noService, { speed: -1 });
assert(noTrains.length === 1 && noTrains[0] === serviceRows("train", noService, bare)[0], "no trains replaces the rider count in both views");
assert(!serviceRows("bus", { day: null, rows: [] }, { speed: null }).length, "pending figures do not mean no service");
assert(serviceRows("bus", { day: 0, rows: ["0"] }, { speed: null })[0] === "0", "zero riders with service");

const short = runRowsOf([1, 1, ...row(1, 0, 0, .4), 0]);
for (const runRows of [short, undefined]) {
  const terminal = { lineStats: { a: { ...running, runRows } } } as unknown as WorldView;
  assert(riderRows(terminal, [line], { ...point, stroke: 0 }, true).day === 42, "picked stroke beyond the run or while rows are missing");
  assert(!edgeRiders(terminal, 1, [line]).length, "bare track cannot borrow a line stroke");
}

const asymmetric = { ...line, stops };
lines.set("a", { loads: [Float32Array.of(100, 12, 300, 17, 25, 30)], backCount: 4 });
const unshared = runRowsOf([0, 1, ...row(1, 1), 3, ...row(1, 0), ...row(2, 1), ...row(1, 2)]);
const partial = { lineStats: {
  a: { ...running, runRows: unshared, backRun: ["Y", "X", "B", "A"] },
  b: { ...running, runRows: runRowsOf([1, 1, ...row(2, 0), 0]) },
} } as unknown as WorldView;
assert(dailyRiders(partial, demandView.peek(), asymmetric, point) === 42, "skip an uncovered return and keep both valid passes");
assert(!edgeRiders(partial, 2, [asymmetric]).length, "no covered stretch at the point");
assert(riderRows(partial, [asymmetric, other], { edge: 2, fraction: .5 }).day === 70, "uncovered return leaves the other line's riders");
const twice = runRowsOf([0, 0, 3, ...row(1, 0), ...row(1, 0), ...row(1, 1)]);
const repeated = { lineStats: { a: { ...running, runRows: twice, backRun: back } } } as unknown as WorldView;
assert(dailyRiders(repeated, demandView.peek(), asymmetric, point) === 42, "two return stretches mapped to one outward stretch count once each");

// On 2746 both runs pass in the same direction, on different stop intervals.
const overlap = runRowsOf([0, 1, ...row(2746, 1), 1, ...row(2746, 11)]);
const loads = new Float32Array(24);
loads[0] = 300;
loads[1] = 12;
loads[22] = 400;
loads[23] = 30;
lines.set("a", { loads: [loads] });
const w = { lineStats: { a: { ...running, runRows: overlap } } } as unknown as WorldView;
const on = [{ ...line, stops: Array.from({ length: 13 }, (_, i) => String(i)) }];
assert(edgeRiders(w, 2746, on)[0]?.includes("42"), "exclude the opposite directions running elsewhere");
assert(riderRows(w, on, { edge: 2746, fraction: .5, stroke: 0 }).day === 42, "covered passes take priority over the stroke");

// On 7434 three stops divide a single piece. Both directions share each interval.
const cuts = [0, .06, .42, .87, 1];
const own = cuts.slice(0, -1).flatMap((lo, i) => row(7434, 25 + i, lo, cuts[i + 1]));
const returning = [3, 2, 1, 0].flatMap(i => row(7434, 15 - i, cuts[i], cuts[i + 1]));
const divided = runRowsOf([0, 4, ...own, 4, ...returning]);
const long = Array.from({ length: 42 }, (_, i) => String(i));
for (const [i, f] of [.03, .06, .5, 1].entries()) {
  assert(stretchOnEdge(long, divided, undefined, 7434, f) === 25 + i, "stretch under pointer at " + f);
}
assert(stretchOnEdge(long, divided, undefined, 7434) === 27, "direct lookup uses the midpoint");
