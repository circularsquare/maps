// T-8336 (docs/architecture.md "Drawing and picking"): a pointer move of the select, track and station tools asks an index
// near the pointer, or the few selected ids. It never walks the network: a move over twenty pieces costs the same walks
// with 2,000 more pieces far away. The first move after an edit may walk it, to make the indexes. Reading one item by its place
// or id (`edgeOf`'s binary search) is no walk, but a move may not read as many as there are pieces.
// A new reader of the pointer gets a row in `moves`.
// Run with: npm run test:ts --prefix trainworld/app src/map/pointerTools.test.ts
import "./testLocation";
import type { TrackEdge, TrackNode, WorldView } from "../game/types";
import type { DrawnEdge, NetworkBuffers } from "./networkTypes";
import type { Tools } from "./tools";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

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
const { joinPoint, slotTargetsAt, snap, trackEndPts } = await import("./trackSnap");
const { hidden } = await import("./visibility");

/** items handed out by a walk (an iteration, `find`, `filter`, ...), and items read one by one, by place or id */
let walked = 0, read = 0;
const WALKS = new Set<PropertyKey>([Symbol.iterator, "values", "entries", "keys", "forEach", "map", "filter", "find", "findIndex", "findLast", "some", "every", "reduce", "flatMap", "slice", "includes", "indexOf"]);
function counted<T extends object>(list: T, size: number): T {
  return new Proxy(list, {
    get(t, k) {
      if (k === "get" || (typeof k === "string" && /^\d+$/.test(k))) read++;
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
    walked = read = 0;
    const got = m.move(o);
    if (!m.want(got as never)) failed.push(`${m.name}, ${far} pieces far away: answered ${JSON.stringify(got)}`);
    return { walked, read };
  });
  if (count[1].walked !== count[0].walked) failed.push(`${m.name}: a move walks ${count[0].walked} items by 20 pieces and ${count[1].walked} with 2,000 more far away`);
  if (count[1].read >= 2000) failed.push(`${m.name}: a move reads ${count[1].read} pieces with 2,000 far away`);
}
assert(!failed.length, `\n${failed.join("\n")}`);
console.log(`PASS pointerTools.test.ts: ${moves.length} moves cost the same with 2,000 pieces far away`);
// (the clock's timer would keep the process alive)
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
