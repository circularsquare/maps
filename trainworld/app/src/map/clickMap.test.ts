// docs/track-and-service.md "Pieces, reshaping and moving"
// T-8183: the track tool's map has a piece's rails where Construct will lay them, a pending move's before a waiting push's.
// Run with: npm run test:ts --prefix trainworld/app src/map/clickMap.test.ts
import "./testLocation";
import type { WorldView } from "../game/types";
import type { PlaneRails } from "../workers/railPolylines";
import { anchor, makeAnchor, setAnchor } from "./geo";
import type { NetworkBuffers } from "./networkTypes";

(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
// (first, as in the app: `game/world` and what it imports load each other)
await import("../workers/clockClient");
const { plannedMap } = await import("./clickMap");
const { packPtsToLocal, plannedRails } = await import("./movePlan");
const { slotLines } = await import("./trackStrokes");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const line = (y: number) => Float64Array.of(0, y, 0, 100, y, 0);
const rails = (...ys: number[]): PlaneRails => ({ tracks: ys.map(line), keys: ys.map((_, i) => i), order: ys.map((_, i) => i), leads: [], leadBuilt: [], leadClose: [], leadEnd: [] });
const edge = (id: number, built: boolean) => ({ id, a: 0, b: 1, tracks: 2, built, lengthM: 100 });
const base = { edges: [edge(1, true), edge(2, false), edge(3, true)], nodes: new Map(), lines: [] };
const world = (more: object) => ({ ...base, ...more }) as unknown as WorldView;
const push = (...of: [number, PlaneRails][]) => new Map([[7, { rails: new Map(of), boxes: [] }]]);
const net = () => ({ edgePts: new Map([1, 2, 3].map(id => [id, packPtsToLocal(line(0))])), edgeDraw: new Map() }) as unknown as NetworkBuffers;
/** The y of each of piece `id`'s rails on the track tool's map. */
const seen = (w: WorldView, id: number) => {
  const map = plannedMap({ w, n: net() });
  return slotLines(map.n!.edgePts.get(id)!, { id }).map(l => l[1]);
};
const at = (...ys: number[]) => ys.map(y => packPtsToLocal(line(y))[1]);
const same = (a: number[], b: number[]) => a.length === b.length && a.every((y, i) => Math.abs(y - b[i]) < 1e-4);

const none = world({}), from = { w: none, n: net() };
assert(plannedMap(from) === from, "nothing waiting leaves the click map as it is");

const pushed = world({ heldRails: push([1, rails(7, 2)], [2, rails(8, 3)]) });
assert(same(seen(pushed, 1), at(7, 2)), "a waiting push alone moves the rails to click");
assert(same(seen(pushed, 2), at(8, 3)), "planned track's too");
assert(same(seen(pushed, 3), at(0)), "a piece with no push stays");
assert(plannedMap({ w: pushed, n: net() }).w === pushed, "a push moves no line or node");

const plan = { groupCount: 1, edges: new Map(), nodes: new Map(), anchors: new Map(), rails: new Map([[1, rails(20, 15)]]) };
const both = world({ heldRails: push([1, rails(7, 2)], [3, rails(6, 1)]), movePlan: plan });
assert(same(seen(both, 1), at(20, 15)), "a piece with a move and a push takes the move");
assert(same(seen(both, 3), at(6, 1)), "a push elsewhere still shows beside a move");

const y = plannedRails(pushed).get(1)!.tracks[0][1];
setAnchor(makeAnchor(anchor().lng + 1, anchor().lat + 1, anchor().version + 1));
const moved = plannedRails(pushed).get(1)!.tracks[0][1];
assert(moved !== y && same([moved], at(7)), "the rails follow the local frame");
console.log("clickMap: ok");
