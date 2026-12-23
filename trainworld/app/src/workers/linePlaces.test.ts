// docs/architecture.md "Workers": a layout shows only on the very rows it was made from.
// Run with: npm run test:ts --prefix trainworld/app src/workers/linePlaces.test.ts
import "../map/testLocation";
import { placeLooks, PLACE_STRIDE, setPlaces } from "../map/linePlace";
import { sameBytes } from "../same";
import { askPlaces as askFor, placeFigures, placesFinal, setTrafficWidths, settlePass, whenPlaced, type PlaceAsk, type Placed, type PlacePass } from "./linePlaces";
import type { ClockLine, LineRails, TrafficWidths } from "./protocol";
import { drawnRows, joinLines, LINE_PT_STRIDE, LINE_STRIDE, lineRailsOf, linesById } from "./railPolylines";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const fs = "node:fs";
const { readFileSync } = await import(/* @vite-ignore */ fs);
const wasm = readFileSync(new URL("../wasm/track/sim_bg.wasm", import.meta.url));
let fetched = 0;

/** The real worker's code, run when a test says so. */
const inWorker = {} as { onmessage: (e: { data: PlaceAsk }) => void; postMessage: (out: Placed) => void };
class FakeWorker {
  static made: FakeWorker[] = [];
  ended = false;
  ask!: PlaceAsk;
  onmessage!: (e: { data: Placed }) => void;
  onerror!: (e: { message: string; preventDefault: () => void }) => void;
  constructor() { FakeWorker.made.push(this); }
  postMessage(ask: PlaceAsk) { this.ask = ask; }
  terminate() { this.ended = true; }
  finish() {
    inWorker.postMessage = (data) => this.onmessage({ data });
    inWorker.onmessage({ data: this.ask });
  }
}
Object.assign(globalThis, { self: inWorker, Worker: FakeWorker, fetch: async () => { fetched++; return new Response(wasm); } });
await import("./linePlaces.worker");

const task = () => new Promise((r) => setTimeout(r));
/** The `n`th worker made */
async function worker(n: number): Promise<FakeWorker> {
  for (const until = Date.now() + 30_000; FakeWorker.made.length < n && Date.now() < until;) await task();
  assert(FakeWorker.made.length === n, `${n} workers, not ${FakeWorker.made.length}`);
  return FakeWorker.made[n - 1];
}

/** Line 1 has two stretches, the others one. */
const lines = [[1, 2, 3], [4, 5], [6, 7]].map((stops, i) => ({ id: i + 1, stops })) as ClockLine[];
const askPlaces = (rails: ReadonlyMap<number, LineRails>) => askFor(rails, lines);

/** `rails`' rows are laid out already, so a read of them starts nothing. */
async function nothingOwed(rails: ReadonlyMap<number, LineRails>, why: string) {
  const made = FakeWorker.made.length;
  askPlaces(rails);
  await task();
  await task();
  assert(FakeWorker.made.length === made, `no pass is owed ${why}`);
}

/** One line's packed rows at plane height `y`, a row for each stretch between `xs`, with a point every 500 m */
function packedLine(id: number, y: number, xs: number[]): Float64Array {
  const rows: number[] = [], pts: number[] = [], east = xs[1] > xs[0];
  for (let k = 0; k + 1 < xs.length; k++) {
    const n = Math.round(Math.abs(xs[k + 1] - xs[k]) / 500) + 1;
    rows.push(id, 0, k, id * 10 + k, 0, east ? 0 : 1, 0, Math.abs(xs[k + 1] - xs[k]), 0, k, k, k, k + 1, -1, -1, pts.length / LINE_PT_STRIDE, n);
    for (let i = 0; i < n; i++) pts.push(xs[k] + (xs[k + 1] - xs[k]) * i / (n - 1), y, 0, 0, east ? 1 : -1, 0, 0);
  }
  assert(rows.length === (xs.length - 1) * LINE_STRIDE, "a line row's columns");
  return Float64Array.from([xs.length - 1, ...rows, ...pts]);
}

const world = (p: Float64Array) => p;
const railsOf = (...lines: Float64Array[]) => new Map(lines.map((buf): [number, LineRails] => [buf[1], lineRailsOf(buf, world)]));
const passes: PlacePass[] = [];
whenPlaced((pass) => passes.push(pass));
const taken = () => passes.length;

const one = packedLine(1, 0, [0, 3000, 6000]), two = packedLine(2, 5, [6000, 0]), far = packedLine(3, 20_000, [0, 6000]);
const rails = railsOf(one, two);

setPlaces(false);
askPlaces(rails);
await task();
assert(!fetched && !FakeWorker.made.length, "with the switch off nothing starts");
assert(placesFinal(rails), "with the switch off the drawing is checked at once");
setPlaces(true);
assert(placesFinal(new Map()) && !placesFinal(rails), "the drawing isn't checked before its layout");
await nothingOwed(new Map(), "without lines");
assert(!fetched, "without lines the module is not fetched");

const apart = linesById(joinLines([one, two, far]));
assert(apart.size === 3 && [one, two, far].every((buf) => sameBytes(apart.get(buf[1]), buf)), "joined rows come apart as they were");

// Two asks in one task share a pass.
askPlaces(rails);
askPlaces(rails);
const first = await worker(1);
first.finish();
assert(first.ended && taken() === 1, "a finished pass ends its worker");

// Dropped before it was taken (a load in place, a rebuild after a panic), it is asked for again though no row changed.
askPlaces(rails);
const again = await worker(2);
await nothingOwed(rails, "while one of the same rows is under way");
again.finish();
assert(again.ended && taken() === 2, "a dropped pass is made again");

// The next read asks while an answer still waits; taking the answer ends that second pass.
askPlaces(rails);
const spare = await worker(3);
assert(!placesFinal(rails), "nor while the answer waits to be taken");
const pass = passes[1], placed = settlePass(rails, pass, world);
assert(placesFinal(rails), "it is checked once the layout is taken");
assert(spare.ended, "a pass taken ends one of the same rows");
await nothingOwed(rails, "once a pass is taken");
assert(placed.size === 2, "both lines are placed");
for (const [id, lr] of placed) {
  assert(lr.key === rails.get(id)!.key, "a placed line keeps the sim's rows as its key");
  for (const row of drawnRows(lr)) assert(row.places!.length / PLACE_STRIDE === row.pts.length / 3, "one place a point");
  assert(drawnRows(lr).some((row) => row.places!.some((v) => v)), `line ${id} is moved off its track`);
}

const dropped = (why: string, now: Map<number, LineRails>) => assert(!settlePass(now, pass, world).size, `a pass is dropped after ${why}`);
dropped("a changed line", new Map([...rails, ...railsOf(packedLine(2, 9, [6000, 0]))]));
dropped("a line changed and changed back", new Map([...rails, ...railsOf(two.slice())]));
dropped("a deleted line", railsOf(one));
dropped("an added line", new Map([...rails, ...railsOf(far)]));
dropped("a line swapped for another", new Map([[1, rails.get(1)!], ...railsOf(far)]));

// A change ends the pass under way, and an answer already on its way from it.
for (const [id, lr] of placed) rails.set(id, lr);
await nothingOwed(rails, "for the places a pass gave");
rails.set(3, railsOf(packedLine(3, 10, [0, 6000])).get(3)!);
askPlaces(rails);
const early = await worker(4);
rails.set(3, railsOf(far).get(3)!);
askPlaces(rails);
assert(early.ended, "a change ends the pass under way");
early.finish();
const late = await worker(5);
assert(taken() === 2 && !late.ended, "an ended pass's answer is not taken");
late.finish();
assert(taken() === 3 && fetched === 1, "the next pass's is, on the module compiled for the first");
const added = settlePass(rails, passes[2], world);
assert(added.size === 1 && added.has(3), `only the added line is new, not ${[...added.keys()]}`);
rails.set(3, added.get(3)!);

// Line 2 moves away, so line 1 goes back to its own track without a change to its rows.
rails.set(2, railsOf(packedLine(2, -20_000, [6000, 0])).get(2)!);
askPlaces(rails);
(await worker(6)).finish();
const parted = settlePass(rails, passes[3], world);
assert(parted.size === 2 && parted.has(1) && parted.has(2), `lines 1 and 2 are placed anew, not ${[...parted.keys()]}`);
assert(parted.get(1) !== rails.get(1) && parted.get(1)!.key === one, "a line placed anew is a new object of the same rows");

// A failure is not passed on to the page, nor tried again before a row changes.
function fail(w: FakeWorker) {
  let handled = 0;
  const logged = console.error;
  console.error = () => { handled++; };
  w.onerror({ message: "out of memory", preventDefault: () => { handled++; } });
  console.error = logged;
  assert(w.ended && handled === 2, "a failed pass is logged and ended");
}
rails.delete(3);
askPlaces(rails);
const failing = await worker(7);
assert(!placesFinal(rails), "a changed drawing isn't checked before its own layout");
fail(failing);
assert(placesFinal(rails), "a layout that failed is final, so the drawing is checked");
assert(taken() === 4, "a failed pass gives no places");
await nothingOwed(rails, "for rows a pass failed on");
rails.set(3, railsOf(far).get(3)!);
askPlaces(rails);
const last = await worker(8);
await nothingOwed(new Map(), "once every line is gone");
assert(last.ended, "the last line's deletion ends the pass under way");

// Riders' widths are laid out with the lines' rows as they are, and their number comes back with the places.
const riders = (figures: number, widths: [number, number[]][]): TrafficWidths =>
  ({ kind: "trafficWidths", game: 1, figures, widths: new Map(widths.map(([id, w]) => [id, Float32Array.from(w)])), plain: 0.75, faded: 0.25 });
const both = railsOf(one, two), was = Array.from(both.values(), (lr) => lr.key);
askPlaces(both);
const plain = await worker(9);
assert(!plain.ask.riders, "no riders are laid out before any come");
plain.finish();
for (const [id, lr] of settlePass(both, passes[4], world)) both.set(id, lr);
assert(placeFigures === undefined, "Line view's places alone have no figures");
setTrafficWidths(riders(1, [[1, [2, 4]], [2, [3]]]));
assert(placesFinal(both), "Line view's places are in, whatever Traffic still waits for");
askPlaces(both);
const older = await worker(10);
assert(older.ask.riders?.join() === "2,4,3", `each row has its stretch's width, not ${older.ask.riders?.join()}`);
older.finish();
// Newer widths replace that pass, and its answer still waiting to be taken. Line 2's are of other stretches.
setTrafficWidths(riders(2, [[1, [2, 4]], [2, [3, 3]]]));
askPlaces(both);
const newer = await worker(11);
assert(newer.ask.riders?.join() === "2,4,0.75", "a line with other stretches counts as one without figures");
assert(!settlePass(both, passes[5], world).size && placeFigures === undefined && !newer.ended, "a pass of older widths is dropped");
setTrafficWidths(riders(3, [[1, [1, 4]], [2, [3]]]));
askPlaces(both);
assert(newer.ended, "newer widths end the pass under way");
(await worker(12)).finish();
const wide = settlePass(both, passes[6], world);
assert(wide.size === 2 && placeFigures === 3, "the figures' number comes back with the places");
for (const [id, lr] of wide) {
  assert(was.includes(lr.key), "a line placed for its riders keeps the sim's rows");
  for (const row of drawnRows(lr)) assert(placeLooks(row.places!, row.pts.length / 3) === 2, "a place a point in each view");
  both.set(id, lr);
}
await nothingOwed(both, "once the riders' places are taken");
// A width no place can hold is told of once a layout.
const warn = console.warn;
let warned = 0;
console.warn = () => { warned++; };
setTrafficWidths(riders(4, [[1, [90, 90]], [2, [3]]]));
askPlaces(both);
(await worker(13)).finish();
console.warn = warn;
assert(warned === 1, `places past their limit are told of once, not ${warned} times`);
// Without rail lines the widths come back at once, so that buses take theirs.
const passed = taken();
setTrafficWidths(riders(5, []));
await nothingOwed(new Map(), "without rail lines");
assert(taken() === passed + 1 && !settlePass(new Map(), passes[passed], world).size && placeFigures === 5, "widths without rail lines are answered");
await nothingOwed(new Map(), "once they are");
assert(taken() === passed + 1, "and answered once");
setTrafficWidths(undefined);
askPlaces(both);
const loaded = await worker(14);
assert(placeFigures === undefined && !loaded.ask.riders, "a load clears the riders");

// When Traffic's first layout fails, Line view's places stay, and the next change to a line lays out both views.
const take = () => { for (const [id, lr] of settlePass(both, passes[taken() - 1], world)) both.set(id, lr); };
const looks = () => Array.from(both.values()).flatMap(drawnRows).map((row) => placeLooks(row.places!, row.pts.length / 3));
loaded.finish();
take();
setTrafficWidths(riders(6, [[1, [2, 4]], [2, [3]]]));
askPlaces(both);
fail(await worker(15));
await nothingOwed(both, "for widths a pass failed on");
assert(placeFigures === undefined && looks().every((n) => n === 1), "Line view's places stay when Traffic's fail");
both.set(2, railsOf(packedLine(2, 9, [6000, 0])).get(2)!);
askPlaces(both);
(await worker(16)).finish();
take();
assert(placeFigures === 6 && looks().every((n) => n === 2), "a changed line brings Traffic's places");

console.log("linePlaces: a layout's life, what drops it and what it changes; ok");
