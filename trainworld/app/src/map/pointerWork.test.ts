// How much work a pointer move does: the same with thousands more things far away.
// Run with: npm run test:ts --prefix trainworld/app src/map/pointerWork.test.ts
import "./testLocation";
import { LEVEL_M, type LineInput, type TrackEdge, type TrackNode, type WorldView } from "../game/types";
import type { DrawnEdge, NetworkBuffers } from "./networkTypes";
import type { Overlay } from "./overlay";
import type { DemandView } from "../game/demand";
import type { Tools } from "./tools";
import { MARK_STRIDE, M_BAD } from "./markData";

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
g.addEventListener ??= () => {};
const { startClock } = await import("../game/clock");
startClock(500);
const { bpPicked, dragNodes } = await import("../game/blueprintPick");
const { buildLevel, buildModes, selection, setSingleTrack, setTrackType, stationChoice, tool } = await import("../game/ui");
const { TRACK_SPECS } = await import("../game/trackKinds");
const { world } = await import("../game/world");
const { anchor, toLocal } = await import("./geo");
const { NodeDrag } = await import("./nodeDrag");
const { pick } = await import("./pick");
const { markAt } = await import("./gradeMarks");
const { pointLevels } = await import("./pointGrid");
const { stretchOnEdge, runRowsOf } = await import("./runRows");
const { joinPoint, slotTargetsAt, snap, trackEndPts } = await import("./trackSnap");
const { wrongTrack } = await import("./wrongTrack");
const { hidden } = await import("./visibility");

function assert(ok: unknown, why: string): asserts ok {
  if (!ok) throw new Error(why);
}

// T-8337: docs/ui-map.md "Picking". A ready grid changes the work, never the hit or its priority.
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

// T-8336 (docs/architecture.md "Drawing and picking"): a pointer move of the select, track and station tools asks an index
// near the pointer, or the few selected ids. It never walks the network: a move over twenty pieces costs the same walks
// with 2,000 more pieces far away. The first move after an edit may walk it, to make the indexes. Reading one item by its place
// or id (`edgeOf`'s binary search) is no walk, but a move may not read as many as there are pieces.
// A new reader of the pointer gets a row in `moves`.

/** items handed out by a walk (an iteration, `find`, `filter`, ...), and items read one by one, by place or id */
let walked = 0, itemsRead = 0;
const WALKS = new Set<PropertyKey>([Symbol.iterator, "values", "entries", "keys", "forEach", "map", "filter", "find", "findIndex", "findLast", "some", "every", "reduce", "flatMap", "slice", "includes", "indexOf"]);
function counted<T extends object>(list: T, size: number): T {
  return new Proxy(list, {
    get(t, k) {
      if (k === "get" || (typeof k === "string" && /^\d+$/.test(k))) itemsRead++;
      const v = Reflect.get(t, k, t) as unknown;
      if (typeof v !== "function") return v;
      return (...a: unknown[]) => {
        if (WALKS.has(k)) walked += size;
        return (v as (...a: unknown[]) => unknown).apply(t, a);
      };
    },
  });
}

/** px per local unit, and the screen point of local (0, 0) */
const PX = 2, AT = 400;
/** the longitude and latitude of local (x, y) */
function lngLat(x: number, y: number) {
  const { lng, lat } = anchor(), at = { lng: lng + x / toLocal(lng + 1, lat)[0], lat };
  for (let i = 0; i < 6; i++) at.lat -= (toLocal(lng, at.lat)[1] - y) / (toLocal(lng, at.lat + 1e-4)[1] - toLocal(lng, at.lat)[1]) * 1e-4;
  return at;
}

/** Twenty pieces of 400 m by (0, 0), 20 m apart: planned double track, but piece 1 built, piece 2 a one-way single and piece 3
 * cut short at the pointer. `far` more lie 100 km off. */
function game(far: number) {
  const nodes = new Map<number, TrackNode>(), edges: TrackEdge[] = [], edgePts = new Map<number, Float32Array>(), edgeDraw = new Map<number, DrawnEdge>();
  for (let i = 0; i < 20 + far; i++) {
    const y = i < 20 ? (i - 3) * 20 : 100_000 + i * 20, x0 = i === 3 ? 0 : -200, built = i === 1, tracks = i === 2 ? 1 : 2;
    for (const [id, x] of [[2 * i, x0], [2 * i + 1, 200]]) nodes.set(id, { id, x, y, ...lngLat(x, y), level: 0, ports: 1, builtPorts: built ? 1 : 0, flying: false, platform: 0 });
    edges.push({ id: i, a: 2 * i, b: 2 * i + 1, tracks, built, off: false, hsr: false, lengthM: 200 - x0, cost: 0, levelMin: 0, levelMax: 0, lines: [], ...(tracks === 1 ? { oneWay: 1 } : {}) } as unknown as TrackEdge);
    const along = (dy: number) => Float32Array.from([x0, y + dy, 0, 0.5 * (x0 + 200), y + dy, 0, 200, y + dy, 0]);
    edgePts.set(i, along(0));
    if (tracks > 1) edgeDraw.set(i, { rails: [along(-2), along(2)], order: [0, 1], lane: 0 });
  }
  const w = {
    version: 1 + far, nodes: counted(nodes, nodes.size), edges: counted(edges, edges.length), lineStats: {},
    save: { stations: [], lines: [], links: [], cash: 0 },
    movePlan: { groupCount: 1, edges: new Map(), nodes: new Map([[2, { root: 0, off: false, x: 0, y: 0 }]]), anchors: new Map(), rails: new Map() },
  } as unknown as WorldView;
  const net = { edgePts: counted(edgePts, edgePts.size), edgeDraw: counted(edgeDraw, edgeDraw.size), stationCount: 0, stationIds: [] } as unknown as NetworkBuffers;
  const toScreen = (x: number, y: number): [number, number] => [AT + x * PX, AT + y * PX];
  const overlay = {
    camMatrix: new Float64Array(16), globe: false, toScreen,
    toScreenInto: (x: number, y: number, out: Float64Array, at = 0) => { [out[at], out[at + 1]] = toScreen(x, y); },
    renderer: { net, laneOffPx: 4, laneReachPx: 8, builtRailHalfPx: 1, bpRailHalfPx: 1, stationStyle: { boxes: false, hidden: false } },
  };
  const tools = {
    overlay, start: null, alts: [], pickNet: net, noSnap: false, freeClick: false, autoProbe: null, edgesAt_: null, lay: null,
    snapMap: { w, n: net }, screen: toScreen, pxPerMetre: () => PX, freeLevel: () => 0, platFor: () => 200, lastStationTrack: () => null,
    trackEndPts, joinPoint(...a: [never, number, number]) { return joinPoint(this as unknown as Tools, ...a); },
  } as unknown as Tools;
  const drag = { overlay, map: { getZoom: () => 16 } };
  return { w, net, tools, hit: (x: number, y: number) => NodeDrag.prototype.hit.call(drag as never, ...toScreen(x, y)) };
}
type Game = ReturnType<typeof game>;
const snapAt = (o: Game, x: number, y: number) => snap(o.tools, ...([AT + x * PX, AT + y * PX] as const), lngLat(x, y));
const wrongAt = (o: Game, x: number, y: number) => wrongTrack(o.tools, AT + x * PX, AT + y * PX);

const none = { edges: [], stations: [] };
/** a move, the state it is made in, and what it must answer */
const moves: { name: string; set?: (o: Game) => void; move: (o: Game) => unknown; want: (r: never) => boolean }[] = [
  { name: "a handle, select tool, a selected piece", set: () => { tool.value = "select"; selection.value = { kind: "track", edge: 3 } as never; },
    move: (o) => o.hit(0, 0), want: (r: { node: number } | null) => r?.node === 6 },
  { name: "a handle, select tool, a picked blueprint piece", set: () => { tool.value = "select"; bpPicked.value = { edges: [3], stations: [] }; },
    move: (o) => o.hit(0, 0), want: (r: { node: number } | null) => r?.node === 6 },
  { name: "a handle, select tool, picked built track has none", set: () => { tool.value = "select"; bpPicked.value = { edges: [1], stations: [], built: true }; },
    move: (o) => o.hit(200, -40), want: (r: unknown) => r === null },
  { name: "the points of a pick", set: () => { bpPicked.value = { edges: [5, 3], stations: [] }; },
    move: () => dragNodes(bpPicked.peek()), want: (r: number[]) => r.join() === "6,7,10,11" },
  { name: "a handle, track tool", move: (o) => o.hit(0, 0), want: (r: { node: number } | null) => r?.node === 6 },
  { name: "a handle, track tool, its point moved but not yet the track drawn", set: (o) => { Object.assign(o.w.nodes.get(6)!, lngLat(0, 5000)); },
    move: (o) => o.hit(0, 0), want: (r: { node: number } | null) => r?.node === 6 },
  { name: "no handle, track tool", move: (o) => o.hit(100, 10), want: (r: unknown) => r === null },
  { name: "track tool, an end", move: (o) => snapAt(o, 0, 0), want: (r: { kind: string; node: number }) => r.kind === "node" && r.node === 6 },
  { name: "track tool, along a piece", move: (o) => snapAt(o, 100, 0), want: (r: { kind: string; edge: number }) => r.kind === "edge" && r.edge === 3 },
  { name: "track tool, open ground", move: (o) => snapAt(o, 0, 20_000), want: (r: { kind: string }) => r.kind === "free" },
  { name: "track tool, blueprints hidden", set: () => { hidden.blueprints = true; }, move: (o) => snapAt(o, 100, 0), want: (r: { kind: string }) => r.kind === "free" },
  { name: "single track, a double's loose end from beside it", set: () => { setSingleTrack(true); },
    move: (o) => snapAt(o, 3, 5), want: (r: { kind: string; node: number }) => r.kind === "node" && r.node === 6 },
  { name: "single track from a one-way end, the marks of a double's tracks",
    set: (o) => { setSingleTrack(true); o.tools.start = { end: { kind: "node", node: 4 }, ...lngLat(-200, -20), ring: null } as never; },
    move: (o) => slotTargetsAt(o.tools, o.w, o.net, 6, true)?.slots.map((s) => s.match), want: (r: unknown[]) => r?.join() === "match,conflict" },
  { name: "station tool, on track", set: () => { tool.value = "station"; }, move: (o) => snapAt(o, 100, 0), want: (r: { kind: string; edge: number }) => r.kind === "edge" && r.edge === 3 },
  { name: "station tool, past a loose end", set: () => { tool.value = "station"; }, move: (o) => snapAt(o, -15, 0), want: (r: { kind: string; node: number }) => r.kind === "node" && r.node === 6 },
  { name: "station tool, blueprints hidden", set: () => { tool.value = "station"; hidden.blueprints = true; }, move: (o) => snapAt(o, 100, 0), want: (r: { kind: string }) => r.kind === "free" },
  // T-8760 (docs/ui-building.md "Drawing track" and "Placing stations"): resting on incompatible track says why.
  { name: "wrongTrack, train on monorail", set: (o) => { o.w.edges[3].kind = TRACK_SPECS.monorail.id; },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === "Monorail track can only join other monorail track." },
  { name: "wrongTrack, monorail on train", set: () => { setTrackType("monorail"); },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === "Monorail track can only join other monorail track." },
  { name: "wrongTrack, rubber-tired on train", set: () => { setTrackType("rubberTyred"); },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === "Rubber-tired metro track can only join other rubber-tired metro track." },
  { name: "wrongTrack, tram on train", set: () => { setTrackType("tram"); },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === null },
  { name: "wrongTrack, own type", move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === null },
  { name: "wrongTrack, open ground", set: () => { setTrackType("monorail"); },
    move: (o) => wrongAt(o, 0, 20_000), want: (r: string | null) => r === null },
  { name: "wrongTrack, hidden track", set: () => { setTrackType("monorail"); hidden.blueprints = true; },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === null },
  { name: "wrongTrack, monorail station on train", set: () => { tool.value = "station"; stationChoice.value = "monorail"; },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === "Monorails can't run here." },
  { name: "wrongTrack, train station on tram", set: (o) => { tool.value = "station"; stationChoice.value = "rail"; o.w.edges[3].kind = TRACK_SPECS.tram.id; },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === "Trains can't run here." },
  { name: "wrongTrack, tram stop on train", set: () => { tool.value = "station"; stationChoice.value = "tram"; },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === "Tram stops can only go on tram track." },
  { name: "wrongTrack, station on own family", set: (o) => { tool.value = "station"; stationChoice.value = "rail"; o.w.edges[3].hsr = true; },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === null },
  { name: "wrongTrack, station on another level", set: () => { tool.value = "station"; stationChoice.value = "monorail"; buildLevel.value = 1; },
    move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === null },
  { name: "wrongTrack, station on ramp at far-level end", set: (o) => {
      tool.value = "station"; stationChoice.value = "monorail"; buildLevel.value = 1;
      o.w.edges[3].levelMin = 0; o.w.edges[3].levelMax = 2;
      const ramp = (dy: number) => Float32Array.from([0, dy, 0, 100, dy, LEVEL_M, 200, dy, 2 * LEVEL_M]);
      o.net.edgePts.set(3, ramp(0));
      (o.net.edgeDraw as Map<number, DrawnEdge>).set(3, { rails: [ramp(-2), ramp(2)], order: [0, 1], lane: 0 });
    }, move: (o) => wrongAt(o, 0, 0), want: (r: string | null) => r === null },
  { name: "wrongTrack, station on ramp at matching level", set: (o) => {
      tool.value = "station"; stationChoice.value = "monorail"; buildLevel.value = 1;
      o.w.edges[3].levelMin = 0; o.w.edges[3].levelMax = 2;
      const ramp = (dy: number) => Float32Array.from([0, dy, 0, 100, dy, LEVEL_M, 200, dy, 2 * LEVEL_M]);
      o.net.edgePts.set(3, ramp(0));
      (o.net.edgeDraw as Map<number, DrawnEdge>).set(3, { rails: [ramp(-2), ramp(2)], order: [0, 1], lane: 0 });
    }, move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === "Monorails can't run here." },
  { name: "wrongTrack, moved blueprint track at planned spot", set: (o) => {
      setTrackType("monorail");
      const movedPts = new Map(o.net.edgePts);
      const movedDraw = new Map(o.net.edgeDraw);
      const at = (dy: number) => Float32Array.from([0, -100 + dy, 0, 100, -100 + dy, 0, 200, -100 + dy, 0]);
      movedPts.set(3, at(0));
      movedDraw.set(3, { rails: [at(-2), at(2)], order: [0, 1], lane: 0 });
      const planned = { edgePts: counted(movedPts, movedPts.size), edgeDraw: counted(movedDraw, movedDraw.size), stationCount: 0, stationIds: [] } as unknown as NetworkBuffers;
      (o.tools as unknown as { snapMap: { w: WorldView; n: NetworkBuffers } }).snapMap = { w: o.w, n: planned };
    }, move: (o) => wrongAt(o, 100, -100), want: (r: string | null) => r === "Monorail track can only join other monorail track." },
  { name: "wrongTrack, moved blueprint track silent at old spot", set: (o) => {
      setTrackType("monorail");
      const movedPts = new Map(o.net.edgePts);
      const movedDraw = new Map(o.net.edgeDraw);
      const at = (dy: number) => Float32Array.from([0, -100 + dy, 0, 100, -100 + dy, 0, 200, -100 + dy, 0]);
      movedPts.set(3, at(0));
      movedDraw.set(3, { rails: [at(-2), at(2)], order: [0, 1], lane: 0 });
      const planned = { edgePts: counted(movedPts, movedPts.size), edgeDraw: counted(movedDraw, movedDraw.size), stationCount: 0, stationIds: [] } as unknown as NetworkBuffers;
      (o.tools as unknown as { snapMap: { w: WorldView; n: NetworkBuffers } }).snapMap = { w: o.w, n: planned };
    }, move: (o) => wrongAt(o, 100, 0), want: (r: string | null) => r === null },
  { name: "wrongTrack, 12 px beside track, station tool", set: () => { tool.value = "station"; stationChoice.value = "monorail"; },
    move: (o) => wrongAt(o, 100, -14), want: (r: string | null) => r === "Monorails can't run here." },
  { name: "wrongTrack, 12 px beside track, track tool", set: () => { setTrackType("monorail"); },
    move: (o) => wrongAt(o, 100, -14), want: (r: string | null) => r === null },
];

const failed: string[] = [];
for (const m of moves) {
  const count = [0, 2000].map((far) => {
    const o = game(far);
    world.value = o.w;
    buildModes.value = { monorail: true, rubberTyred: true };
    tool.value = "track";
    setTrackType(2);
    stationChoice.value = "rail";
    buildLevel.value = 0;
    setSingleTrack(false);
    selection.value = null;
    bpPicked.value = none;
    hidden.blueprints = false;
    m.set?.(o);
    m.move(o); // (makes the indexes)
    walked = itemsRead = 0;
    const got = m.move(o);
    if (!m.want(got as never)) failed.push(`${m.name}, ${far} pieces far away: answered ${JSON.stringify(got)}`);
    return { walked, itemsRead };
  });
  if (count[1].walked !== count[0].walked) failed.push(`${m.name}: a move walks ${count[0].walked} items by 20 pieces and ${count[1].walked} with 2,000 more far away`);
  if (count[1].itemsRead >= 2000) failed.push(`${m.name}: a move reads ${count[1].itemsRead} pieces with 2,000 far away`);
}
assert(!failed.length, `\n${failed.join("\n")}`);
// (what the tools import keeps trying to load the world's data on a timer, so the process would never end)
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
