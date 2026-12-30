// docs/ui-map.md "Stations" (One-platform stations)
// T-8383: the station tool's ghost finds the track at a point without a pass over every piece, on each pointer move.
// Run with: npm run test:ts --prefix trainworld/app src/map/stationNear.test.ts
import "../game/testBrowser";
import type { WorldView } from "../game/types";
import type { ClockEdge, ClockState } from "../workers/protocol";
import type { NetworkBuffers } from "./networkTypes";
import type { Snap } from "./toolParts";
import type { Tools } from "./tools";

const { startClock } = await import("../game/clock");
startClock(0);
// (first, as in the app: `game/world` and what it imports load each other)
await import("../workers/clockClient");
const { clickWorld, setClickBase } = await import("./clickMap");
const { anchor } = await import("./geo");
const { boxParts } = await import("./stationTool");
const { platformShape, reversed } = await import("./stationGeometry");
const { stationOutside } = await import("./stationSide");
const { world } = await import("../game/world");
const { pendingClear, pendingOutside } = await import("../game/pending");
const { toWorld } = await import("../workers/clockSnapshot");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
type Spot = Exclude<Snap, { kind: "free" }>;

const STEP = 100;
const edge = (id: number, a: number, b: number, more: Partial<ClockEdge> = {}) =>
  ({ id, a, b, tracks: 1, oneWay: 1, join: 0, built: true, lengthM: STEP, kind: 0, lines: [], ...more }) as unknown as ClockEdge;
/** Two chains of 10 one-way singles from loose ends 0 and 20, each into a double by the track `join` (1 left, 2 right), one
 * that ends in a loop, and 2,000 pieces elsewhere. */
const JOINS = [[0, 1], [20, 2]] as const;
const edges = [
  ...JOINS.flatMap(([n, join]) => [
    ...Array.from({ length: 10 }, (_, i) => edge(n + i, n + i, n + i + 1, { join: i === 9 ? join << 2 : 0 })),
    edge(n + 10, n + 10, n + 11, { tracks: 2, oneWay: 0 }),
  ]),
  edge(40, 40, 41), edge(41, 41, 41, { join: 2 }),
  ...Array.from({ length: 2000 }, (_, i) => edge(1000 + i, 1000 + 2 * i, 1001 + 2 * i)),
];
const line = (e: Pick<ClockEdge, "a" | "b">) => Float32Array.of(e.a * STEP, e.a * 3, 0, (e.a + (e.b > e.a ? 1 : 0.5)) * STEP, (e.a + 1) * 3, 0);
const edgePts = new Map(edges.map((e) => [e.id, line(e)]));
const tools = () => ({ lay: null, pickNet: { edgePts, lines: { count: 0, edge: [], colour: [] } } as unknown as NetworkBuffers }) as unknown as Tools;

const state = {
  version: 1, edges, nodes: [], lines: [], loads: [], flatLoads: [], markers: [], periods: [], hours: [], keeps: [], buildings: [], cash: 0, builtCost: 0, blueprintCost: 0,
} as unknown as ClockState;
const plain = toWorld(state);
let reads = 0;
const counted = new Proxy(plain.edges, { get: (l, k) => { if (typeof k === "string" && /^\d/.test(k)) reads++; return Reflect.get(l, k, l) as unknown; } });
world.value = { ...plain, edges: counted } as WorldView;
setClickBase(state);

/** the ghost's track and the side of its one platform at `h` */
const box = (tk: Tools, h: Spot) => {
  const b = boxParts(tk, h);
  return b && { ways: b.ways.map((w) => [...Array.from(w)]), side: b.outside?.(platformShape(b.ways, 0, 50)) };
};
/** The same by a plain filter over every piece. */
function byFilter(h: Spot) {
  const all = plain.edges as unknown as ClockEdge[], pts = (e: ClockEdge, n: number) => (e.a === n ? edgePts.get(e.id)! : reversed(edgePts.get(e.id)!));
  const at = (n: number) => all.filter((e) => e.a === n || e.b === n);
  if (h.kind === "node") {
    const ways = at(h.node).map((e) => pts(e, h.node)), sh = platformShape(ways, 0, 50);
    return { ways: ways.map((w) => [...w]), side: stationOutside(h.node, at(h.node)[0], at, (n, id) => pts(all.find((e) => e.id === id)!, n), sh.ax, sh.ay, false) };
  }
  // (the piece stood on as two, either way from the station's own node)
  const e = all.find((x) => x.id === h.edge)!, ways = boxParts(tools(), h)!.ways, sh = platformShape(ways, 0, 50);
  const halves = [{ ...e, id: -1, a: -1, join: e.join >> 2 << 2, lengthM: STEP / 2 }, { ...e, id: -2, b: -1, join: e.join & 3, lengthM: STEP / 2 }] as ClockEdge[];
  const side = stationOutside(-1, halves[0], (n) => (n === -1 ? halves : at(n).filter((x) => x.id !== h.edge)),
    (n, id) => (n === -1 ? ways[id === -1 ? 0 : 1] : pts(all.find((x) => x.id === id)!, n)), sh.ax, sh.ay, false);
  return { ways: ways.map((w) => [...Array.from(w)]), side };
}
const end = (n: number): Spot => ({ kind: "node", node: n, lx: n * STEP, ly: n * 3 }) as Spot;
const along = (e: number, f: number): Spot => ({ kind: "edge", edge: e, lx: (e + f) * STEP, ly: (e + f) * 3 }) as Spot;
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

const tk = tools();
box(tk, end(0));
for (const [first] of JOINS) for (let i = 0; i < 10; i++) for (const h of [end(first), end(first + i), along(first + i, 0.05 + i / 11)]) {
  reads = 0;
  const got = box(tk, h), read = reads;
  assert(same(got, byFilter(h)), `the box and its side as a filter finds them, ${JSON.stringify([h, got, byFilter(h)])}`);
  assert(read < 1000, `no pass over every piece: ${read} read at ${JSON.stringify(h)}`);
}
const [left, right] = JOINS.map(([n]) => box(tk, end(n))!.side);
assert(left && left === -right!, `each chain is followed to its double, whose track decides: ${left}, ${right}`);
assert(same(box(tk, end(40)), byFilter(end(40))) && box(tk, end(40))!.side === right, "a loop at a point is one piece");

// Edits that wait for their state, seen at once: a second piece at the loose end the pointer is past, then the first one undone.
const patch = (more: { edges?: ClockEdge[]; goneEdges?: number[] }) =>
  pendingOutside({ edges: [], nodes: [], goneEdges: [], goneNodes: [], pts: [], anchor: anchor().version, ...more }, 2);
const joined = edge(5000, 5001, 0);
edgePts.set(joined.id, Float32Array.of(-STEP, 0, 0, 0, 0, 0));
patch({ edges: [joined] });
assert(clickWorld()!.edges.length === edges.length + 1, "the piece waits");
assert(box(tk, end(0))!.ways.length === 2, "the box lies along both pieces");
patch({ goneEdges: [0] });
assert(same(box(tk, end(0))!.ways, [[...reversed(edgePts.get(joined.id)!)]]), "along the one left");
patch({ goneEdges: [joined.id] });
assert(box(tk, end(0)) === null && box(tk, along(0, 0.5)) === null, "no ghost past an end undone, nor on its piece");
pendingClear();
assert(same(box(tk, end(0)), byFilter(end(0))), "and as before without the edits");
console.log("stationNear: ok");
// (the page fetches its sounds a moment after it starts)
(globalThis as unknown as { process: { exit(code: number): void } }).process.exit(0);
