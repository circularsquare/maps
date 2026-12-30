// docs/track-and-service.md "Pieces, reshaping and moving"
// T-8183: the track tool's map has a piece's rails where Construct will lay them, a pending move's before a waiting push's.
// Run with: npm run test:ts --prefix trainworld/app src/map/clickMap.test.ts
import "./testLocation";
import type { WorldView } from "../game/types";
import type { ClockNode, ClockState } from "../workers/protocol";
import type { PlaneRails } from "../workers/railPolylines";
import { anchor, makeAnchor, setAnchor } from "./geo";
import type { NetworkBuffers } from "./networkTypes";

(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
// (first, as in the app: `game/world` and what it imports load each other)
await import("../workers/clockClient");
const { clickWorld, plannedMap, setClickBase } = await import("./clickMap");
const { withPlannedSlots, linesById, lineEntryRows, LINE_FADED, LINE_BLUEPRINT } = await import("../workers/railPolylines");
const { nodeAsPlanned } = await import("../workers/heldRails");
const { movePlanRootForEdge, parseMovePlan, buildMovePlanDraw, packPtsToLocal, plannedRails } = await import("./movePlan");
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
const row = (piece: number) => [7, 0, 0, piece, 0, 0, 0, 1, LINE_FADED, 0, 0, 0, 0, 0, 0, 0, 0];
const route = Float64Array.of(2, ...row(1), ...row(3));
const [onMove, onBuilt] = lineEntryRows(linesById(route, plan.rails).get(7)!);
assert(onMove.flags === (LINE_FADED | LINE_BLUEPRINT) && onBuilt.flags === LINE_FADED, "only the part over moved rails draws with blueprint track");
const both = world({ heldRails: push([1, rails(7, 2)], [3, rails(6, 1)]), movePlan: plan });
assert(same(seen(both, 1), at(20, 15)), "a piece with a move and a push takes the move");
assert(same(seen(both, 3), at(6, 1)), "a push elsewhere still shows beside a move");

// Planned tracks on a built piece: the track tool has every track, the overlay only the built ones (the rest are drawn already).
const lanes: [number[], number][] = [[[9, 4, 0], 0], [[9, 4, 0], 1], [[9, 4, 0], 2], [[6, 1], 0], [[6, 1], 1]];
for (const [ys, planned] of lanes) {
  // (the added track is the last by id, whatever its slot)
  const byId = [...ys.filter((_, s) => s !== planned), ys[planned]];
  const sent = { ...rails(...byId), order: ys.map(y => byId.indexOf(y)) };
  const laid = rails(...ys.map(y => y - 30));
  const combined = withPlannedSlots(laid, sent, [planned]);
  assert(same(combined.tracks.map(t => t[1]), ys.map((y, slot) => slot === planned ? y : y - 30)), "only the planned slot follows the move");
  const movePlan = { ...plan, rails: new Map([[1, sent]]) };
  for (const source of [{ heldRails: push([1, sent]) }, { movePlan }, { movePlan, heldRails: push([1, laid]) }]) {
    const w = world({ edges: [{ ...edge(1, true), tracks: ys.length, plannedSlots: [planned] }], ...source }), n = net(), what = `${ys.length} tracks, slot ${planned} planned`;
    assert(same(seen(w, 1), at(...ys)), `${what}: each slot on its own rail`);
    const strokes = buildMovePlanDraw(w, n)!.strokes!, drawn = Array.from({ length: strokes.count }, (_, i) => strokes.seg[i * 4 + 1]);
    const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length, on = at(...byId), added = on.pop()!;
    // (two built tracks side by side are one stroke at their middle)
    assert(Math.abs(mean([...new Set(drawn)]) - mean(on)) < 1 && drawn.every(y => Math.abs(y - added) > 1), `${what}: the overlay draws the built ones, got ${drawn}`);
  }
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

const box = (id: number) => [0, 2, 0, 1, NaN, NaN, id, 5, 0, 100, 250, 1, 0, 120, 1, 0];
const move = Float64Array.of(1, 0, 2, 0, ...box(11), ...box(12), 1, 0, 1, 0, 0, ...box(13), ...box(14));
const parsed = parseMovePlan(move)!;
const stop = (id: number, stationBuilt: boolean) => ({
  id, x: 100, y: 0, lng: 0, lat: 0, name: String(id), stationBuilt, platform: 120, heading: 0, builtPorts: 0, ports: 1, level: 0,
}) as ClockNode;
const waiting = stop(11, false), built = stop(12, true);
const moveStop = (n: ClockNode) => nodeAsPlanned(n, parsed.nodes.get(n.id), (x, y) => [x, y]);
const placed = moveStop(waiting);
assert(placed === moveStop(waiting) && placed.y === 250 && placed.level === 1 && placed.lat === 250, "the worker keeps the planned row");
assert(moveStop(built) === built, "a built station stays where trains run");
const nearby = nodeAsPlanned(stop(13, false), parsed.stations.get(13), (x, y) => [x, y]);
assert(nearby.y === 250 && nearby.lat === 250, "the neighbouring stop follows the push");
const withSide = { ...stop(14, true), plannedFrame: { slotOffs: [4], faces: [] } };
const projected = nodeAsPlanned(withSide, parsed.stations.get(14), (x, y) => [x, y]);
assert(projected.y === 0 && projected.plannedFrame?.at?.y === 250 && projected.plannedFrame.slotOffs[0] === 0, "only the added side follows the move");
assert(movePlanRootForEdge(parsed, { id: 9, a: 13, b: 14 }) === null, "a nearby station gives its piece no move controls");
const patchStops = (nodes: ClockNode[], movePlanRows?: Float64Array) => pendingOutside({
  edges: [], nodes, goneEdges: [], goneNodes: [], pts: [], anchor: anchor().version, movePlanRows,
}, 2);
patchStops([placed, built], move);
const afterMove = clickWorld()!;
assert(afterMove.nodes.get(11)?.y === 250 && afterMove.nodes.get(12)?.y === 0, "the edit moves only the waiting station");
assert(afterMove.save.stations.filter(s => s.num === 11 && s.y === 250).length === 1, "one station at the new place");
const overlay = buildMovePlanDraw(afterMove, net())!;
assert(overlay.stationIds.length === 1 && overlay.stationIds[0] === 12, "only the built station gets a second box");
const pushedBox = parsed.nodes.get(12)!;
const released = { ...pushedBox, y: 0, slotOffs: [], faces: [] };
const afterRelease = {
  ...afterMove,
  heldRails: new Map([[12, { rails: new Map(), boxes: [pushedBox] }]]),
  movePlan: { ...parsed, nodes: new Map(), stations: new Map([[12, released]]) },
};
assert(!buildMovePlanDraw(afterRelease, net())?.stationIds.length, "a released push leaves no box over the built station");
patchStops([waiting, built]);
const discarded = clickWorld()!;
assert(!discarded.movePlan && discarded.nodes.get(11)?.y === 0 && discarded.save.stations.length === 2, "Discard puts the station back once");
pendingClear();

const y = plannedRails(pushed).get(1)!.tracks[0][1];
setAnchor(makeAnchor(anchor().lng + 1, anchor().lat + 1, anchor().version + 1));
const moved = plannedRails(pushed).get(1)!.tracks[0][1];
assert(moved !== y && same([moved], at(7)), "the rails follow the local frame");
console.log("clickMap: ok");
