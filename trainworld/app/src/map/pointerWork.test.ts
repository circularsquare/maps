// How much work a pointer move does: the same with thousands more things far away.
// Run with: npm run test:ts --prefix trainworld/app src/map/pointerWork.test.ts
import "./testLocation";
import type { TrackEdge, TrackNode, WorldView } from "../game/types";
import type { DrawnEdge, NetworkBuffers } from "./networkTypes";
import type { Overlay } from "./overlay";
import type { Tools } from "./tools";
import { MARK_STRIDE, M_BAD } from "./markData";

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
g.addEventListener ??= () => {};
const { startClock } = await import("../game/clock");
startClock(500);
const { bpPicked, dragNodes } = await import("../game/blueprintPick");
const { selection, singleTrack, tool } = await import("../game/ui");
const { world } = await import("../game/world");
const { anchor, toLocal } = await import("./geo");
const { NodeDrag } = await import("./nodeDrag");
const { pick, stretchLookup } = await import("./pick");
const { markAt } = await import("./gradeMarks");
const { pointLevels } = await import("./pointGrid");
const { joinPoint, slotTargetsAt, snap, trackEndPts } = await import("./trackSnap");
const { hidden } = await import("./visibility");
const stretchesOnEdge = stretchLookup();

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

let reads = 0;
const lines = {
  count: 4,
  edge: new Proxy([2, 1, 1, 1], { get(a, k) { reads++; return Reflect.get(a, k); } }),
  colour: Uint32Array.of(1, 2, 2, 3),
  stretch: Float32Array.of(1, 4, 5, 6),
} as unknown as NetworkBuffers["lines"];
assert(stretchesOnEdge(lines, 1, 1).get(2) === 4 && reads === 2, "first line stops the search");
const found = stretchesOnEdge(lines, 1, 3);
assert(found.get(2) === 4 && found.get(3) === 6, "keep first stretch and resume for other lines");
reads = 0;
stretchesOnEdge(lines, 1, 3);
assert(reads === 0, "same piece with a missing stroke reread segments");
assert(stretchesOnEdge(lines, 2, 1).get(1) === 1, "piece changed");
assert(stretchesOnEdge({ ...lines, stretch: Float32Array.of(7) }, 2, 1).get(1) === 7, "lines changed");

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
  { name: "single track, a double's loose end from beside it", set: () => { singleTrack.value = true; },
    move: (o) => snapAt(o, 3, 5), want: (r: { kind: string; node: number }) => r.kind === "node" && r.node === 6 },
  { name: "single track from a one-way end, the marks of a double's tracks",
    set: (o) => { singleTrack.value = true; o.tools.start = { end: { kind: "node", node: 4 }, ...lngLat(-200, -20), ring: null } as never; },
    move: (o) => slotTargetsAt(o.tools, o.w, o.net, 6, true)?.slots.map((s) => s.match), want: (r: unknown[]) => r?.join() === "match,conflict" },
  { name: "station tool, on track", set: () => { tool.value = "station"; }, move: (o) => snapAt(o, 100, 0), want: (r: { kind: string; edge: number }) => r.kind === "edge" && r.edge === 3 },
  { name: "station tool, past a loose end", set: () => { tool.value = "station"; }, move: (o) => snapAt(o, -15, 0), want: (r: { kind: string; node: number }) => r.kind === "node" && r.node === 6 },
  { name: "station tool, blueprints hidden", set: () => { tool.value = "station"; hidden.blueprints = true; }, move: (o) => snapAt(o, 100, 0), want: (r: { kind: string }) => r.kind === "free" },
];

const failed: string[] = [];
for (const m of moves) {
  const count = [0, 2000].map((far) => {
    const o = game(far);
    world.value = o.w;
    tool.value = "track";
    singleTrack.value = false;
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
