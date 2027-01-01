// docs/architecture.md "11. Saves": a save numbers lines densely, so a deleted line's number goes to the next line. Each
// line's own fare multiple and money history must move with it (written under the old numbers, they went to other lines).
// Run with: npm run test:ts --prefix trainworld/app src/workers/lineFaresSave.test.ts
import * as sim from "../wasm/track/sim";
import { meanStopDiscount } from "../game/fareCurve";
import { TRACK_SPECS } from "../game/trackKinds";
import { trainTypeOf } from "../game/trainTypes";
const { default: init, TrackApi } = sim;
import type { EditOp } from "./protocol";
import type { SaveHeader } from "./saveFile";

Object.assign(globalThis, {
  location: { search: "", hash: "", href: "http://localhost/", hostname: "localhost" },
  postMessage: () => {},
});
const { savedLines, newModel } = await import("./clockPanic");
const { apply, savedLineRecords } = await import("./clockEdits");
const { goneLineFares, loadFares, tidyLineFares } = await import("./clockFares");
const { loadLineDays, savedLineDays } = await import("./clockMoney");
const { cs } = await import("./clockState");
const { EDGE_INFO_STRIDE, LINE_INFO_STRIDE } = await import("./infoRows");
const { decodeSave, encodeSave, SAVE_FORMAT } = await import("./saveFile");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
await init({ module_or_path: readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url)) });

// docs/track-and-service.md "Fares and the ledgers"
for (const [km, mul, expected] of [[1, 1, -0.2], [1, 1.5, -0.3], [5, 1, -0.5], [1, 0, 0]]) {
  const amount = meanStopDiscount(sim, [[0, 2.5], [5, 2.5], [20, 6.5]], -0.5, km, mul);
  assert(Math.abs(amount - expected) < 1e-6, "estimate limits the discount at the average rate on a mean hop");
}

let a = newModel();
a.set_cash(1e9);
const DAY = 10;

/** An edit as the clock worker makes it, with the fares it tidies after one that can take a line away or bring it back. */
function edit(op: EditOp): number {
  const r = apply(op);
  assert(r.r === 0, `${op.op}: ${r.why ?? a.issue_kinds()}`);
  if (op.op === "removeLine" || op.op === "undo") tidyLineFares(a, op.op === "removeLine" ? op.line : undefined);
  return r.line ?? -1;
}
const edgeIds = () => { const rows = a.edges_info(); return Array.from({ length: rows.length / EDGE_INFO_STRIDE }, (_, i) => rows[i * EDGE_INFO_STRIDE]); };
/** A line on track of its own at `y`. */
function newLine(name: string, y: number): number {
  const before = new Set(edgeIds());
  assert(a.add_route(Float64Array.of(0, 0, -1500, y, 0, 0, 0, 1500, y, 0), new Float64Array(), 2, false) === 0, `${name}'s track: ${a.issue_kinds()}`);
  const track = edgeIds().find((e) => !before.has(e))!;
  const stops = [-1000, 1000].map((x) => {
    assert(a.add_station(2, track, x, y, 120, `${name} ${x}`) === 0, `${name}'s station: ${a.issue_kinds()}`);
    return a.last_stations()[0];
  });
  return edit({ op: "addLine", stops, name, colour: "#cc0000" });
}
const lineIds = () => { const rows = a.lines_info(); return new Map(Array.from({ length: rows.length / LINE_INFO_STRIDE }, (_, i) => [a.line_name(rows[i * LINE_INFO_STRIDE]), rows[i * LINE_INFO_STRIDE]])); };
/** Each line's own multiple and money history, by its name. */
const records = () => new Map([...lineIds()].map(([name, id]) => [name, JSON.stringify({ mul: cs.fares.lines?.[id] ?? 1, days: savedLineDays()[id] ?? [] })]));

const [one, two, three, four] = ["One", "Two", "Three", "Four"].map((name, i) => newLine(name, i * 2000));
edit({ op: "fareLine", line: two, mul: 1.2 });
const original = cs.fares.nodes;
edit({ op: "fares", perStop: -0.1 });
assert(cs.fares.nodes === original, "stop price keeps the curve");
edit({ op: "fares", nodes: original });
assert(cs.fares.perStop === -0.1, "curve keeps the stop price");
edit({ op: "fareLine", line: three, mul: 1.5 });
edit({ op: "fareLine", line: four, mul: 0.8 });
edit({ op: "removeLine", line: one });
const copy = edit({ op: "copyLine", line: three, name: "Copy" });
// an undo takes back no fare change; it brings a deleted line back with the multiple it was last given
edit({ op: "fareLine", line: four, mul: 0.7 });
edit({ op: "removeLine", line: four });
assert(cs.fares.lines?.[four] === undefined, "a deleted line's multiple goes");
edit({ op: "undo" });
loadLineDays(Object.fromEntries([one, two, three, four, copy].map((id, i) => [id, [DAY - 1, i + 1, 0.5, DAY, i + 1.25, 0.5]])), DAY);

const want = new Map([["Two", 1.2, 2], ["Three", 1.5, 3], ["Four", 0.7, 4], ["Copy", 1, 5]].map(([name, mul, k]) => [name as string, JSON.stringify({ mul, days: [DAY - 1, k, 0.5, DAY, Number(k) + 0.25, 0.5] })]));
function same(when: string) {
  const got = records();
  assert(got.size === want.size, `${when}: lines ${[...got.keys()]}`);
  for (const [name, w] of want) assert(got.get(name) === w, `${when}: line ${name} has ${got.get(name)}, want ${w}`);
}
same("before the save");

const old = lineIds();
const header = {
  game: "anitabuilder", format: SAVE_FORMAT, level: TrackApi.save_level(), city: "nyc", clock: DAY * 86400, cash: a.cash(),
  ...savedLineRecords(savedLines(a).lineIds, cs.fares, savedLineDays(), cs.lineNotes, a),
} as SaveHeader;
const file = await encodeSave(header, a.save());

const saved = await decodeSave(file);
a = newModel();
assert(a.load(saved.track), "the save loads");
a.set_cash(1e9);
cs.fares = loadFares(saved.header.fares);
assert(cs.fares.perStop === -0.1, "stop price survives renumbering and reload");
edit({ op: "fares", perStop: 0 });
assert(!("perStop" in cs.fares), "zero is omitted");
goneLineFares.clear();
loadLineDays(saved.header.lineDays, DAY);
assert([...lineIds()].every(([name, id]) => id === old.get(name)! - 1), `the load closes the gap line One left: ${[...lineIds()]}`);
same("after the load");

const fresh = newLine("New", 10_000);
assert(fresh === copy, `a line made after the load takes the number the copy had: ${fresh}, not ${copy}`);
assert(records().get("New") === JSON.stringify({ mul: 1, days: [] }), `a line made after the load has ${records().get("New")}`);

// docs/ui-building.md "Markers and clicks": a stop click on the line being drawn (`autoFast`) sets its type, and no edit after it does
a.set_route_kind(TRACK_SPECS.highSpeed.id);
a.set_route_hsr(true);
const other = newLine("Fast", 12_000), stops = [...a.line_stops(other)];
const typeOf = (line: number) => trainTypeOf(a.line_type(line));
assert(typeOf(edit({ op: "addLine", stops, name: "Started", colour: "#cc0000", autoFast: true })) === "highSpeed", "a line started on high-speed track");
const drawn = edit({ op: "addLine", stops, name: "Drawn", colour: "#cc0000" });
assert(apply({ op: "setStops", line: drawn, stops: [stops[0], 999_999], autoFast: true }).r !== 0, "no such station");
edit({ op: "setStops", line: drawn, stops: [stops[1], stops[0]] });
assert(typeOf(drawn) === "train", "a refused click leaves no line being drawn");
edit({ op: "setStops", line: drawn, stops: stops.slice(0, 1) });
edit({ op: "toggleStop", line: drawn, station: stops[1], autoFast: true });
assert(typeOf(drawn) === "highSpeed", "the click sets the type");
edit({ op: "setStops", line: other, stops: [stops[1], stops[0]] });
assert(typeOf(other) === "train", "the next edit, on another line, leaves that line's type");

console.log("lineFaresSave: each line keeps its fare multiple and money history through a save and load; ok");
