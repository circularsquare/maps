// With `?places=1`, the clock worker's side of the lines' layout. A pass lays out every line at once in a worker of its
// own, and shows only if each line still has the very rows the pass was given (`LineRails.key`, compared by reference).
// A pass is owed whenever neither the one under way nor the last one settled was given the rows of now.
import wasmUrl from "../wasm/track/sim_bg.wasm?url";
import { BAND_SHARE } from "../map/bandConstants";
import { PLACE_STRIDE, placesOn } from "../map/linePlace";
import { LINE_K, lineRampPx } from "../map/strokeWidth";
import { sameBytes } from "../same";
import type { LineRails } from "./protocol";
import { drawnPoints, joinLines, lineRailsOf, linesById } from "./railPolylines";
import { initWasm } from "./wasmInit";

/** `widths`: `line_places`' own, a line's, a slot's and a lone line's at zooms 15, 14 and 13 */
export interface PlaceAsk { module: WebAssembly.Module; rows: Float64Array; widths: Float64Array }
/** The rows with points added where a place bends, and a table row a point */
export interface Placed { rows: Float64Array; places: Int16Array }
/** The rows each line had when a pass was asked for */
type Keys = ReadonlyMap<number, Float64Array>;
export interface PlacePass extends Placed { keys: Keys }

let compiled: Promise<WebAssembly.Module> | undefined;
let running: { keys: Keys; worker?: Worker } | undefined;
/** The last pass taken or failed. One dropped before it was taken stays owed. */
let settled: Keys | undefined;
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

const madeOf = (rails: ReadonlyMap<number, LineRails>, keys: Keys | undefined) =>
  keys?.size === rails.size && Array.from(keys).every(([id, key]) => rails.get(id)?.key === key);

/** Lay out the lines of `rails` if a pass is owed, ending one under way for other rows. It begins in the next task, so of
 * the states of one task only the last is laid out. */
export function askPlaces(rails: ReadonlyMap<number, LineRails>) {
  if (!placesOn || madeOf(rails, running?.keys) || madeOf(rails, settled)) return;
  end();
  if (!rails.size) return;
  const keys: Keys = new Map(Array.from(rails, ([id, lr]) => [id, lr.key]));
  const pass: typeof running = running = { keys };
  const settle = (then: () => void) => {
    if (running !== pass) return;
    end();
    then();
  };
  const failed = (err: unknown) => settle(() => {
    settled = keys;
    console.error("line places:", err); // i18n-ignore: diagnostics
  });
  const begin = async () => {
    if (running !== pass) return;
    const module = await (compiled ??= compile());
    if (running !== pass) return;
    const rows = joinLines([...keys.values()]);
    const widths = Float64Array.from([15, 14, 13].flatMap((zoom) => {
      const line = lineRampPx(zoom, 1, 1);
      return [line, BAND_SHARE * line, LINE_K * line];
    }));
    const w = pass.worker = new Worker(new URL("./linePlaces.worker.ts", import.meta.url), { type: "module" });
    w.onmessage = (e: MessageEvent<Placed>) => settle(() => arrived({ ...e.data, keys }));
    w.onmessageerror = () => failed("its answer could not be read"); // i18n-ignore: diagnostics
    w.onerror = (e) => {
      // Unhandled, it goes on to the page as an error of the clock worker's.
      e.preventDefault();
      failed(e.message);
    };
    w.postMessage({ module, rows, widths } satisfies PlaceAsk, [rows.buffer]);
  };
  setTimeout(() => void begin().catch(failed));
}

/** Settle `pass`: the lines of `rails` it draws elsewhere than they are, none when any line has changed since it began. */
export function settlePass(rails: ReadonlyMap<number, LineRails>, pass: PlacePass, world: (p: Float64Array) => Float64Array): Map<number, LineRails> {
  const out = new Map<number, LineRails>();
  if (!madeOf(rails, pass.keys)) return out;
  // (a pass asked for while this one waited to be taken is of the same rows)
  end();
  settled = pass.keys;
  let at = 0;
  for (const [id, rows] of linesById(pass.rows)) {
    const was = rails.get(id)!, next = at + drawnPoints(rows) * PLACE_STRIDE;
    const now = { ...lineRailsOf(rows, world, pass.places.subarray(at, next)), key: was.key };
    at = next;
    if (!samePlaces(was, now)) out.set(id, now);
  }
  return out;
}

/** `a` and `b` are of the same sim rows. */
const samePlaces = (a: LineRails, b: LineRails) => (["rows", "strokes"] as const).every((k) =>
  a[k].every((row, i) => sameBytes(row.pts, b[k][i].pts) && sameBytes(row.places, b[k][i].places)));
