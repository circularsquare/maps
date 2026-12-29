// docs/architecture.md "Workers": the quiet sweep checks a line's joins only once its layout is in; its other checks don't wait.
// Run with: npm run test:ts --prefix trainworld/app src/workers/clockInvariants.test.ts
import "../map/testLocation";
import { newBand } from "../map/bandConstants";
import { kAtY, WORLD_ANCHOR } from "../map/geo";
import type { LineEntry } from "../map/networkLines";
import type { DrawnLineRow, LineRails } from "./protocol";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

let tick = () => {};
let sent: { kind: string; message?: string; breaks?: { cause: string; opening?: boolean }[] }[] = [];
Object.assign(globalThis, {
  self: globalThis,
  postMessage: (m: (typeof sent)[number]) => { sent.push(m); },
  setInterval: (fn: () => void) => { tick = fn; return 0; },
});
const { cs } = await import("./clockState");
const { drawnLines, stateRows } = await import("./clockMain");
const { settlePass } = await import("./linePlaces");
const { startInvariants, checkEditInvariants } = await import("./clockInvariants");
const { i5Breaks, LINE_ALT, LINE_STRIDE } = await import("./railPolylines");

// Line 1's two rows are drawn 12 m apart, and the sim no longer has the rows it was drawn from.
const k = kAtY(0, WORLD_ANCHOR);
const row = (entry: number, y: number): DrawnLineRow => ({
  run: 0, entry, piece: entry, key: 0, dir: 0, from: 0, to: 1, flags: 0, appEntry: entry, stretch: 0, branch: -1, drawnBy: -1,
  lane: 0, across: new Float32Array(2), pts: Float64Array.of(entry * k, y, 0, (entry + 1) * k, y, 0),
});
const line: LineRails = { key: Float64Array.of(1), rows: [row(0, 0), row(1, 12 * k)], strokes: [] };
const { rails, entries } = drawnLines();
(rails as Map<number, LineRails>).set(1, line);
entries.set(1, { rails: line, rowSegs: Int32Array.of(0, 1, 1, 2), strokes: {
  band: newBand(2), seg: Float32Array.of(0, 0, k, 0, k, 12 * k, 2 * k, 12 * k), lane: new Uint8Array(4), flags: new Float32Array(2),
} } as unknown as LineEntry);

// (the kept rows count as up to date with the last read, though none was made)
Object.defineProperty(stateRows, "readNumber", { value: -1 });
let simChecks = 0;
cs.api = {
  set_invariants: () => {}, owed_left: () => 0, peek_changed_lines: () => [], invariant_lines: () => Uint32Array.of(1),
  check_invariants_pushes: () => "",
  check_invariants_edit: () => JSON.stringify([{ cause: "edit check" }]),
  check_invariants_lines: () => { simChecks++; return JSON.stringify([{ cause: "line check" }]); },
  i5_branch_breaks: (lines: Float64Array) => lines[0] ? Float64Array.of(0, Infinity) : new Float64Array(),
  line_polylines_of: () => Float64Array.of(0), stop_stand_points_of: () => Float64Array.of(0), line_name: () => "1",
} as unknown as typeof cs.api;

/** What one sweep reports */
async function sweep(): Promise<string[]> {
  sent = [];
  simChecks = 0;
  tick();
  await cs.messages;
  const errors = sent.filter((m) => m.kind === "error").map((m) => m.message);
  assert(!errors.length, `the sweep failed: ${errors}`);
  assert(simChecks === 1, "every sweep has the sim's own checks");
  return sent.flatMap((m) => m.breaks ?? []).map((b) => b.cause);
}

startInvariants();
async function editedSweep(when: string) {
  cs.edited = true;
  await sweep();
  checkEditInvariants();
  const breaks = sent.flatMap(m => m.breaks ?? []);
  assert(breaks.length >= 3 && breaks.every(b => !b.opening), `edit ${when} tags both sim and drawn faults as later`);
}
await editedSweep("before the first sweep");
cs.edited = false;
for (const when of ["first", "next"]) {
  const pending = await sweep();
  assert(pending.includes("kept rows out of date"), `the ${when} sweep before the layout still checks the kept rows: ${pending}`);
  assert(!pending.includes("drawn gap"), `the ${when} sweep before the layout leaves the joins: ${pending}`);
}
settlePass(rails, { keys: new Map([[1, line.key]]), traffic: undefined, rows: Float64Array.of(0), places: new Int16Array(), held: 0 }, (p) => p);
checkEditInvariants();
const placed = await sweep();
assert(placed.includes("drawn gap") && placed.includes("kept rows out of date"), `once the layout is in the joins are checked too: ${placed}`);
checkEditInvariants();
assert(sent.flatMap(m => m.breaks ?? []).every(b => b.opening), "layout follow-up and later sweeps still belong to the unedited save");
await editedSweep("after layout");

const empty = new Float64Array(1 + LINE_STRIDE);
empty[0] = 1;
empty[1 + 8] = LINE_ALT;
const [fault] = i5Breaks(cs.api!, empty, new Float64Array(), cs.frame);
assert(fault.cause === "branch off its rail" && fault.at === undefined, "an empty branch has no map location");

console.log("clockInvariants: the joins wait for the layout, the other checks don't; ok");
