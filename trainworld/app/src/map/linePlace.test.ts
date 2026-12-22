// docs/code-map.md "Map, rendering and strokes" — CPU and shader must agree on each stored place.
import "./testLocation";
import { PLACE_GLSL, PLACE_SCALE, PLACE_STRIDE, PLACE_TEXTURE_WIDTH, placeAt, placeKeys, placeLodError } from "./linePlace";
import { BAND_SHARE, placeRow } from "./bandConstants";
import { lineRampPx } from "./strokeWidth";
import { StrokeBuilder } from "./trackStrokes";

function assert(ok: unknown, label: string): asserts ok {
  if (!ok) throw new Error(label);
}

// A row past 15 bits and across a texture row boundary.
const row = 40215;
const table = new Int16Array((row + 1) * PLACE_STRIDE);
const base = row * PLACE_STRIDE;
const keys = [13, 14, 15, 15.9, 16.1, 17.2, 18.5];
for (let k = 0; k < keys.length; k++) {
  table[base + k * 2] = k * 321 - 200;
  table[base + k * 2 + 1] = 1100 - k * k;
  table[base + 14 + k] = Math.round(k * PLACE_SCALE / 6);
}
table[base + 21] = 3 * PLACE_SCALE;
assert(placeKeys(table, row).join() === keys.join(), "swap keys");
assert(placeKeys(table, -1).join() === "13,14,15,17.2,18.5", "fixed keys");
{
  const rows = new Int16Array(3 * PLACE_STRIDE);
  const error = () => placeLodError(rows, 0, 1, 2, 0.5, [1, 2, 3], 0.25);
  assert(!error(), "constant places");
  for (let k = 0; k < 3; k++) {
    for (const word of [2 * k, 2 * k + 1, 14 + k]) {
      rows[PLACE_STRIDE + word] = PLACE_SCALE / 2;
      assert(error() === (k + 1) * (word >= 14 ? 0.125 : 0.5), "place bend or width step");
      rows[2 * PLACE_STRIDE + word] = PLACE_SCALE;
      assert(!error(), "linear places");
    }
  }
}
const source = PLACE_GLSL.slice(PLACE_GLSL.indexOf("float placeWord"), PLACE_GLSL.indexOf("vec2 placeOffset"))
  .replace(/(float|vec3) (placeWord|placeKey|placeScale|placeAt)\(/g, "function $2(")
  .replace(/\b(int|float) (\w+)\s*=/g, "let $2 =")
  .replace(/\b(int|float) (\w+)/g, "$2")
  .replace("i / 4", "Math.floor(i / 4)").replace("pixel /", "Math.floor(pixel /").replace("), 0)[", ")), 0)[");
const shader = new Function("env", `with (env) {
  ${source}
  return placeAt;
}`)({
  float: Number, u_line_places: table,
  ivec2: (x: number, y: number) => [x, y],
  texelFetch: (a: Int16Array, [x, y]: number[]) => a.subarray((y * PLACE_TEXTURE_WIDTH + x) * 4),
  vec3: (x: number, y = x, z = x) => [x, y, z],
  mix: (a: number | number[], b: number | number[], t: number) =>
    Array.isArray(a) ? a.map((x, i) => x + ((b as number[])[i] - x) * t) : a + ((b as number) - a) * t,
  exp2: (x: number) => 2 ** x,
  clamp: (x: number, a: number, b: number) => Math.max(a, Math.min(b, x)),
});
for (const zoom of [10, ...keys, 13.5, 14.25, 15.7, 15.99, 16, 16.02, 16.4, 18, 20]) {
  const cpu = placeAt(table, row, zoom), gpu = shader(-1, row, zoom);
  assert(cpu.every((v, i) => Math.abs(v - gpu[i]) < 1e-9), "place mismatch at " + zoom);
  assert(placeAt(table, -1, zoom).every(v => v === 0) && shader(0, row, zoom).every((v: number) => v === 0), "missing place");
}
for (const [i, zoom] of keys.entries()) {
  const [x, y, width] = placeAt(table, row, zoom);
  assert(x * PLACE_SCALE === table[base + i * 2] && y * PLACE_SCALE === table[base + i * 2 + 1], "wrong move");
  assert(width * PLACE_SCALE === table[base + 14 + i], "wrong width");
  for (const d of [-1e-7, 1e-7]) assert(Math.abs(width - placeAt(table, row, zoom + d)[2]) < 1e-6, "width step");
}
{
  // Two lines on tracks 4 m apart in one bundle: the second is stored a slot from the first at each key up to the swap.
  const swap = 16.3, perM = (zoom: number) => 2 ** zoom / 78271.5 / lineRampPx(zoom, 1, 1);
  const two = new Int16Array(2 * PLACE_STRIDE);
  for (const row of [0, 1]) two[row * PLACE_STRIDE + 21] = Math.round((swap - 13) * PLACE_SCALE);
  for (const [k, zoom] of [13, 14, 15, swap - 0.1].entries()) two[PLACE_STRIDE + 2 * k] = Math.round((BAND_SHARE - 4 * perM(zoom)) * PLACE_SCALE);
  for (let zoom = 13; zoom <= swap - 0.1; zoom += 0.05) {
    const gap = 4 * perM(zoom) + placeAt(two, 1, zoom)[0] - placeAt(two, 0, zoom)[0];
    assert(Math.abs(gap - BAND_SHARE) < 0.002, `bundled neighbours ${gap} line widths apart at ${zoom}`);
  }
}
const pts = [0, 0, 0, 3, 0, 0, 6, 0, 0, 6.01, 0, 0];
const rows = new Int16Array(4 * PLACE_STRIDE);
for (let i = 0; i < 4; i++) rows[i * PLACE_STRIDE] = i * PLACE_SCALE;
for (const reverse of [false, true]) {
  const builder = new StrokeBuilder(true, 0.1);
  builder.add(pts, 0, 0, 0, reverse, 0, 0, 0, undefined, undefined, undefined, undefined, undefined, undefined, undefined, rows);
  const s = builder.keepLine();
  assert(s.count === 2 && s.places?.length === 3 * PLACE_STRIDE, "keep one place per surviving point");
  for (const i of [0, 1]) for (const side of [0, 1]) {
    const expected = (reverse ? [3, 1, 0] : [0, 1, 3])[i + side];
    assert(placeAt(s.places, placeRow(s.band!, i, side), 13)[0] === expected, "reversal moved a point");
  }
}
