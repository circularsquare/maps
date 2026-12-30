// docs/track-and-service.md "Pieces, reshaping and moving"
// T-8183: the track tool's map has a piece's rails where Construct will lay them, a pending move's before a waiting push's.
// Run with: npm run test:ts --prefix trainworld/app src/map/clickMap.test.ts
import "./testLocation";
import type { WorldView } from "../game/types";
import type { ClockState } from "../workers/protocol";
import type { PlaneRails } from "../workers/railPolylines";
import { anchor, makeAnchor, setAnchor } from "./geo";
import type { NetworkBuffers } from "./networkTypes";

(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
// (first, as in the app: `game/world` and what it imports load each other)
await import("../workers/clockClient");
const { clickWorld, plannedMap, setClickBase } = await import("./clickMap");
const { buildMovePlanDraw, packPtsToLocal, plannedRails } = await import("./movePlan");
const { slotLines } = await import("./trackStrokes");
const { hidden } = await import("./visibility");
const { world: shownWorld } = await import("../game/world");
const { pendingClear, pendingOutside, pendingTaken } = await import("../game/pending");
const { toWorld } = await import("../workers/clockSnapshot");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const line = (y: number) => Float64Array.of(0, y, 0, 100, y, 0);
const rails = (...ys: number[]): PlaneRails => ({ tracks: ys.map(line), keys: ys.map((_, i) => i), order: ys.map((_, i) => i), leads: [], leadBuilt: [], leadClose: [], leadEnd: [], rounds: [] });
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

// Planned tracks on a built piece: the track tool has every track, the overlay only the built ones (the rest are drawn already).
const lanes: [number[], number][] = [[[9, 4, 0], 0], [[9, 4, 0], 1], [[9, 4, 0], 2], [[6, 1], 0], [[6, 1], 1]];
for (const [ys, planned] of lanes) {
  // (the added track is the last by id, whatever its slot)
  const byId = [...ys.filter((_, s) => s !== planned), ys[planned]];
  const sent = { ...rails(...byId), order: ys.map(y => byId.indexOf(y)) };
  const w = world({ edges: [{ ...edge(1, true), tracks: ys.length, plannedSlots: [planned] }], heldRails: push([1, sent]) }), n = net(), what = `${ys.length} tracks, slot ${planned} planned`;
  assert(same(seen(w, 1), at(...ys)), `${what}: each slot on its own rail`);
  const strokes = buildMovePlanDraw(w, n)!.strokes!, drawn = Array.from({ length: strokes.count }, (_, i) => strokes.seg[i * 4 + 1]);
  const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length, on = at(...byId), added = on.pop()!;
  // (two built tracks side by side are one stroke at their middle)
  assert(Math.abs(mean([...new Set(drawn)]) - mean(on)) < 1 && drawn.every(y => Math.abs(y - added) > 1), `${what}: the overlay draws the built ones, got ${drawn}`);
}

hidden.blueprints = true;
assert(plannedMap(from) === from && same(seen(pushed, 1), at(0)), "with blueprints hidden a pushed rail stays as drawn");
assert(same(seen(both, 1), at(20, 15)) && same(seen(both, 3), at(0)), "but not a pending move's");
hidden.blueprints = false;
assert(same(seen(both, 3), at(6, 1)), "and shown again");

// An edit's own word brings the pushes it changed, before the next state: a station planned, one more, the first undone.
const station = (id: number, r: PlaneRails | null) => [id, r && { rails: new Map([[1, r]]), boxes: [] }] as const;
const state = {
  version: 1, edges: [], nodes: [], lines: [], loads: [], flatLoads: [], markers: [], periods: [], hours: [], keeps: [], buildings: [], cash: 0, builtCost: 0, blueprintCost: 0,
  heldPatch: { full: true, entries: new Map([station(7, rails(7, 2))]) },
} as unknown as ClockState;
const send = (...entries: ReturnType<typeof station>[]) => pendingOutside({
  edges: [], nodes: [], goneEdges: [], goneNodes: [99], pts: [], anchor: anchor().version, heldPatch: { full: false, entries: new Map(entries) },
}, 2);
const pushedTo = () => plannedRails(clickWorld()!).get(1)?.tracks.map(t => t[1]) ?? [];
shownWorld.value = toWorld(state);
setClickBase(state);
assert(same(pushedTo(), at(7, 2)), "the state's push");
send(station(7, rails(12, 3)));
assert(same(pushedTo(), at(12, 3)), "an edit moves the push at once");
send(station(8, rails(30, 25)), station(7, null));
assert(same(pushedTo(), at(30, 25)), "another station's, the first one gone");
send(station(8, null));
assert(!pushedTo().length, "no push is left after the last");
pendingClear();
assert(same(pushedTo(), at(7, 2)), "and the state's again without the edits");
// T-8381: a state read before a landing, posted after the landing's patch, leaves that patch on
send(station(7, rails(12, 3)));
pendingTaken(1, { rows: true, money: true });
assert(same(pushedTo(), at(12, 3)), "an older state keeps the newer patch");
pendingTaken(2, { rows: true, money: true });
assert(same(pushedTo(), at(7, 2)), "a state read after it takes it off");

const y = plannedRails(pushed).get(1)!.tracks[0][1];
setAnchor(makeAnchor(anchor().lng + 1, anchor().lat + 1, anchor().version + 1));
const moved = plannedRails(pushed).get(1)!.tracks[0][1];
assert(moved !== y && same([moved], at(7)), "the rails follow the local frame");
console.log("clickMap: ok");
