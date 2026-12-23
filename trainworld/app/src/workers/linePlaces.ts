// With `placesOn`, the clock worker's side of the lines' layout. A pass lays out every line at once in a worker of its
// own, and shows only if each line still has the very rows the pass was given (`LineRails.key`, compared by reference),
// and Traffic's widths are still those it was given. A pass is owed whenever neither the one under way nor the last one
// settled was given the rows and widths of now.
import wasmUrl from "../wasm/track/sim_bg.wasm?url";
import { BAND_SHARE } from "../map/bandConstants";
import { placeLooks, PLACE_STRIDE, placesOn } from "../map/linePlace";
import { LINE_K, lineRampPx } from "../map/strokeWidth";
import { widthsOn } from "../map/trafficHold";
import { sameBytes } from "../same";
import type { ClockLine, LineRails, TrafficWidths } from "./protocol";
import { drawnPoints, joinLines, LINE_FADED, lineEntryRows, lineRailsOf, linesById, run0StretchOf } from "./railPolylines";
import { initWasm } from "./wasmInit";

/** `widths`: `line_places`' own, a line's, a slot's and a lone line's at zooms 15, 14 and 13. `riders`: each row's width in
 * Traffic (line widths), absent for Line view's places alone */
export interface PlaceAsk { module: WebAssembly.Module; rows: Float64Array; widths: Float64Array; riders?: Float64Array }
/** The rows with points added where a place bends, and each point's place (`placeLooks` table rows). `held`: how many of
 * the places' values are past the most they can store */
export interface Placed { rows: Float64Array; places: Int16Array; held: number }
/** The rows each line had when a pass was asked for, and Traffic's widths */
interface Given { keys: ReadonlyMap<number, Float64Array>; traffic: TrafficWidths | undefined }
export interface PlacePass extends Placed, Given {}

let compiled: Promise<WebAssembly.Module> | undefined;
let running: Given & { worker?: Worker } | undefined;
/** What the last pass taken or failed was given. One dropped before it was taken stays owed. */
let settled: Given | undefined;
/** The last widths received since a load; none before Traffic's first opening */
let traffic: TrafficWidths | undefined;
/** `TrafficWidths.figures` of the pass whose places the lines have */
export let placeFigures: number | undefined;
export function setTrafficWidths(widths: TrafficWidths | undefined) {
  traffic = widths;
  if (!widths) placeFigures = undefined;
}
let arrived: (pass: PlacePass) => void = () => {};
export function whenPlaced(fn: (pass: PlacePass) => void) { arrived = fn; }

const compile = () => initWasm(async () => {
  const r = await fetch(wasmUrl);
  if (!r.ok) throw new Error(`HTTP ${r.status}`); // i18n-ignore: diagnostics
  return WebAssembly.compile(await r.arrayBuffer());
}, "line places").catch((err) => { // i18n-ignore: diagnostics
  compiled = undefined;
  throw err;
});

/** The glue can't let go of its WASM instance, so a pass gives its memory back only with its worker. */
function end() {
  running?.worker?.terminate();
  running = undefined;
}

const ofRows = (rails: ReadonlyMap<number, LineRails>, given: Given | undefined) =>
  given?.keys.size === rails.size && Array.from(given.keys).every(([id, key]) => rails.get(id)?.key === key);
const madeOf = (rails: ReadonlyMap<number, LineRails>, given: Given | undefined) => given?.traffic === traffic && ofRows(rails, given);

/** Whether the lines of `rails` have their places in Line view: a layout of their rows was taken, or failed. */
export const placesFinal = (rails: ReadonlyMap<number, LineRails>) => !placesOn || !rails.size || ofRows(rails, settled);

/** Each packed row's width in Traffic, the rows line by line as `joinLines` puts them. */
function ridersOf({ keys }: Given, { widths, plain, faded }: TrafficWidths, lines: readonly ClockLine[]): Float64Array {
  const byId = new Map(lines.map((l) => [l.id, l]));
  return Float64Array.from(Array.from(keys).flatMap(([id, key]) => {
    const l = byId.get(id), had = widths.get(id), rows = lineEntryRows(key);
    const own = l && had && widthsOn(had, l.stops.map(String));
    if (!own) return rows.map(() => plain);
    const stretchOf = run0StretchOf(l);
    return rows.map((q) => q.flags & LINE_FADED ? faded : own[stretchOf(q)] ?? faded);
  }));
}

/** Lay out the lines of `rails` if a pass is owed, ending one under way for other rows or widths. `lines` are theirs. It
 * begins in the next task, so of the states of one task only the last is laid out. */
export function askPlaces(rails: ReadonlyMap<number, LineRails>, lines: readonly ClockLine[]) {
  if (!placesOn || madeOf(rails, running) || madeOf(rails, settled)) return;
  end();
  if (!rails.size && !traffic) return;
  const given: Given = { keys: new Map(Array.from(rails, ([id, lr]) => [id, lr.key])), traffic };
  const pass: typeof running = running = { ...given };
  const settle = (then: () => void) => {
    if (running !== pass) return;
    end();
    then();
  };
  const failed = (err: unknown) => settle(() => {
    settled = given;
    console.error("line places:", err); // i18n-ignore: diagnostics
  });
  const begin = async () => {
    if (running !== pass) return;
    // Nothing to lay out, but Traffic waits for its widths' number
    if (!given.keys.size) return settle(() => arrived({ rows: joinLines([]), places: new Int16Array(), held: 0, ...given }));
    const module = await (compiled ??= compile());
    if (running !== pass) return;
    const rows = joinLines([...given.keys.values()]), riders = given.traffic && ridersOf(given, given.traffic, lines);
    const widths = Float64Array.from([15, 14, 13].flatMap((zoom) => {
      const line = lineRampPx(zoom, 1, 1);
      return [line, BAND_SHARE * line, LINE_K * line];
    }));
    const w = pass.worker = new Worker(new URL("./linePlaces.worker.ts", import.meta.url), { type: "module" });
    w.onmessage = (e: MessageEvent<Placed>) => settle(() => {
      if (e.data.held) console.warn(`line places: ${e.data.held} values are held at 32 line widths, so some lines are drawn too near their track`); // i18n-ignore: diagnostics
      arrived({ ...e.data, ...given });
    });
    w.onmessageerror = () => failed("its answer could not be read"); // i18n-ignore: diagnostics
    w.onerror = (e) => {
      // Unhandled, it goes on to the page as an error of the clock worker's.
      e.preventDefault();
      failed(e.message);
    };
    w.postMessage({ module, rows, widths, riders } satisfies PlaceAsk, [rows.buffer]);
  };
  setTimeout(() => void begin().catch(failed));
}

/** Settle `pass`: the lines of `rails` it draws elsewhere than they are, none when any line or the widths have changed since
 * it began. */
export function settlePass(rails: ReadonlyMap<number, LineRails>, pass: PlacePass, world: (p: Float64Array) => Float64Array): Map<number, LineRails> {
  const out = new Map<number, LineRails>();
  if (!madeOf(rails, pass)) return out;
  // (a pass asked for while this one waited to be taken is of the same rows and widths)
  end();
  settled = pass;
  placeFigures = pass.traffic?.figures;
  const words = placeLooks(pass.places, drawnPoints(pass.rows)) * PLACE_STRIDE;
  let at = 0;
  for (const [id, rows] of linesById(pass.rows)) {
    const was = rails.get(id)!, next = at + drawnPoints(rows) * words;
    const now = { ...lineRailsOf(rows, world, pass.places.subarray(at, next)), key: was.key };
    at = next;
    if (!samePlaces(was, now)) out.set(id, now);
  }
  return out;
}

/** `a` and `b` are of the same sim rows. */
const samePlaces = (a: LineRails, b: LineRails) => (["rows", "strokes"] as const).every((k) =>
  a[k].every((row, i) => sameBytes(row.pts, b[k][i].pts) && sameBytes(row.places, b[k][i].places)));
