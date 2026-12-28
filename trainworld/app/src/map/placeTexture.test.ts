// docs/code-map.md "Map, rendering and strokes": a save whose lines' places need more texture rows than the graphics card takes draws every line on its own track, and is
// picked there; and no network texture asks for spare rows past what the card takes.
// Run with: npm run test:ts --prefix trainworld/app src/map/placeTexture.test.ts
import "./testLocation";
import type { NetworkBuffers, Strokes } from "./networkTypes";
import type { StrokeVao } from "./rendererParts";
import { PLACE_TEXTURE_WIDTH } from "./linePlace";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const g = globalThis as Record<string, unknown>;
g.document ??= { visibilityState: "visible", documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } }, addEventListener() {}, fonts: { ready: Promise.resolve() } };
const { NetworkRenderer } = await import("./renderer");
const { keepTexture, strokePlaces } = await import("./rendererStrokes");

const LIMIT = 6;
const made: { width: number; rows: number }[] = [], sent: { rows: number; data: Int16Array }[] = [];
const calls: Record<string, (...a: any[]) => unknown> = {
  texImage2D: (_t, _l, _i, width: number, rows: number) => made.push({ width, rows }),
  texSubImage2D: (_t, _l, _x, _y, _w, rows: number, _f, _k, data: Int16Array) => sent.push({ rows, data }),
};
const r = new NetworkRenderer();
r.gl = new Proxy(calls, { get: (t, k: string) => t[k] ?? (() => ({})) }) as unknown as WebGL2RenderingContext;
r.textureMax = LIMIT;
Object.assign(r, { bandOn: 1, bandShiftM: 5, placesClosed: 1 });

/** the network's lines with `rows` texture rows of places, put on the card */
function draw(rows: number) {
  const lines = { places: new Int16Array(rows * PLACE_TEXTURE_WIDTH * 4).fill(7), count: 0 } as unknown as Strokes;
  r.lines ??= { res: [] } as unknown as StrokeVao;
  r.net = { lines } as unknown as NetworkBuffers;
  made.length = sent.length = 0;
  strokePlaces(r, r.lines, lines);
  assert(r.place, "a network with places has a place look");
  return { ...r.place, reach: r.placeReach, rows:made.map((t) => t.rows).join() };
}

const full = draw(LIMIT);
assert(full.rows === `${LIMIT}` && sent[0].rows === LIMIT && sent[0].data[0] === 7, `a table that just fits is sent whole, with no spare rows past the limit: ${full.rows}`);
assert(full.width > 0 && full.closed === 1 && full.reach > 0,"its lines are at their places");

const over = draw(LIMIT + 1);
assert(over.rows === "1" && sent.every((s) => s.data.every((v) => v === 0)), "a table past the limit is drawn from zeros");
assert(over.width === 0 && over.closed === 0 && over.reach === 0,"clicks and trains are on the lines' own tracks too");

const back = draw(1);
assert(back.rows === "5" && back.width > 0 && back.closed === 1, `a table that fits again is used, with its spare rows: ${back.rows}`);

made.length = 0;
const other = new Float32Array((LIMIT + 1) * 4), kept = keepTexture(r, null, other, "rgba32f", 1);
assert(kept.rows === LIMIT + 1 && keepTexture(r, kept, other, "rgba32f", 1) === kept && made.length === 1, "any other table past the limit is never cut short, nor made again each time");

console.log("placeTexture.test.ts: all assertions passed");
