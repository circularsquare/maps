// docs/ui-demand-views.md "Line width by riders": when a line keeps its last width, and when it has none.
import "./testLocation";
import { asProfileMeta } from "./profiles";
import type { DemandView } from "../game/demand";
import type { WorldView } from "../game/types";
import type { NetworkBuffers } from "./networkTypes";

location.search = "?patch=check";
(globalThis as { document?: unknown }).document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
const { buildLayers, fillWork, PENDING, ridersWidths, widthDays, widthsNow } = await import("./demandLayers");
const { checkPatches } = await import("../game/worldDiff");
const { rowKey } = await import("./trainSlots");

function assert(ok: unknown, label: string): asserts ok {
  if (!ok) throw new Error(label);
}

type Line = { num: number; stops: string; running?: boolean; bus?: boolean };
const world = (...lines: Line[]) => ({
  save: { lines: lines.map(({ num, stops }) => ({ id: String(num), num, stops: [...stops] })) },
  lineStats: Object.fromEntries(lines.map(({ num, running = true, bus }) => [num, { status: running ? "running" : "broken", ...(bus ? { bus: {} } : {}) }])),
}) as unknown as WorldView;
/** Final trips: riders each way on each stretch, by line number */
const trips = (of: Record<number, number[]>) => ({
  final: true,
  lines: new Map(Object.entries(of).map(([id, r]) => [id, { loads: [Float32Array.from([...r, ...[...r].reverse()])] }])),
}) as unknown as DemandView;

const first = { num: 1, stops: "abc" }, second = { num: 2, stops: "de" };
const both = trips({ 1: [10, 20], 2: [5] }), without2 = trips({ 1: [10, 20] });
const local = [{ ...without2, final: false }], whole = [{ ...both, final: false }], final = [both];
assert(widthDays([], local, false, true) === local, "first estimate");
assert(widthDays(local, whole, false, true) === whole, "more lines");
assert(widthDays(whole, [...whole], false, true) === whole, "same coverage");
assert(widthDays(whole, final, false, false) === final, "finished trips");
assert(widthDays(final, whole, false, true) === final, "estimate after final");
assert(widthDays([], final, false, true) === final, "kept final");
assert(widthDays(final, [without2], false, true) === final, "keep widths while updating");
for (const updating of [true, false]) assert(!widthDays([], final, true, updating).length, "no widths before the network");
assert(!widthDays(final, [null], false, true).length, "drop widths without a view");
const held = ridersWidths(world(first, second), [both], 0, "all", null);
assert(held.busiest === 40 && held.widths.size === 2, "both ways together");

assert(ridersWidths(world(first, second), [without2], 0, "all", held).widths.get(2) === held.widths.get(2), "a line that newer trips have nothing for keeps its width");
assert(!ridersWidths(world(first, second), [both, without2], 1, "all", null).widths.has(2), "another day's width is never taken over");

const now = (w: WorldView) => widthsNow(w, held).widths;
assert(now(world(first, { num: 2, stops: "xyz" })).has(1) && !now(world(first, { num: 2, stops: "xyz" })).has(2), "a new line with a deleted one's number has no width");
assert(!now(world(first)).has(2) && now(world(first, second)).get(2) === held.widths.get(2)!.own, "undoing a deletion gives the width back");
const same = world(first, second);
assert(widthsNow(same, held) === widthsNow(same, held), "nothing changed, the same object");

for (const bus of [false, true]) {
  const stopped = world(first, { ...second, running: false, bus });
  assert(widthsNow(stopped, held).widths.has(2), "a line that stops keeps its width until newer trips are in");
  assert(ridersWidths(stopped, [without2], 0, "all", held).widths.has(2) === !bus, "then a bus or ferry has none");
}

console.log("demandLayers: which lines keep their last widths; ok");

// docs/ui-map.md "How full": a period matters only where a line gains or loses figures.
assert(checkPatches(), "compare patched rows with a whole build");
const net = {
  lines: { count: 2, colour: [1, 2], stretch: [0, 0] },
  lineTable: [0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, ...new Float32Array(12)],
  sampleStroke: [0, 1], meta: new Float32Array([0, 0, 3]),
} as unknown as NetworkBuffers;
const view = { lines: new Map([
  ["1", { loads: [new Float32Array(4)] }],
  ["2", { loads: [new Float32Array(2), new Float32Array(2), new Float32Array(2)] }],
]) } as unknown as DemandView;
function build(level: number, network = net, w = same) {
  const original = console.error;
  try {
    console.error = (...args) => { throw new Error(args.join(" ")); };
    return buildLayers(network, w, view, level, null);
  } finally {
    console.error = original;
  }
}
const one = rowKey(1, 0), two = rowKey(2, 0);
const initial = build(0), wholeBefore = fillWork.whole;
const missing = build(1);
assert(missing.fill.get(one)?.[0] === PENDING, "line one loses figures");
assert(build(2).fill === missing.fill && fillWork.lastRows === 0, "identical coverage keeps the fill");
const back = build(0);
assert(back.fill.get(one)?.[0] === 0, "line one regains figures");
for (const layer of [missing, back]) {
  assert(layer.fillChanged?.keys.size === 1 && layer.fillChanged.keys.has(one), "only line one changed");
  assert(layer.fill.get(two) === initial.fill.get(two), "line two kept its row");
}
assert(fillWork.whole === wholeBefore, "no whole fill at a turn");

const kept = {
  lines: { count: 1, colour: [0], stretch: [0] },
  lineTable: Float32Array.of(0, 2, 50, 50, 2, 2, 50, 50),
  sampleStroke: [0, 0, 0, 0], meta: Float32Array.of(0, 0, 1),
} as unknown as NetworkBuffers;
const running = { num: 0, stops: "ab" };
build(0, kept, world(running));
kept.meta = asProfileMeta(Float32Array.of(0, 0, 2));
const added = build(0, kept, world(running, { num: 1, stops: "", running: false }));
assert(added.fill.has(rowKey(1, 1)), "New line keeps the first line's return samples");
