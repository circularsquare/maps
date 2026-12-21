// docs/code-map.md "Map, rendering and strokes" — CPU and shader must agree on each stored place.
import "./testLocation";
import { PLACE_GLSL, PLACE_SCALE, PLACE_STRIDE, PLACE_TEXTURE_WIDTH, placeAt, placeKeys, placeLodError } from "./linePlace";
import { placeRow } from "./bandConstants";
import { StrokeBuilder } from "./trackStrokes";

function assert(ok: unknown, label: string): asserts ok {
  if (!ok) throw new Error(label);
}

// Exercise the signed low word and a texture row boundary.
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
  .replace(/(float|vec3) (placeWord|placeKey|placeAt)\(/g, "function $2(")
  .replace(/\b(int|float|ivec4) (\w+)\s*=/g, "let $2 =")
  .replace(/\b(int|float|ivec4) (\w+)/g, "$2")
  .replace("i / 4", "Math.floor(i / 4)").replace("pixel /", "Math.floor(pixel /").replace("), 0)[", ")), 0)[");
const shader = new Function("env", `with (env) {
  ${source}
  return placeAt;
}`)({
  float: Number, u_line_places: table,
  ivec2: (x: number, y: number) => [x, y],
  texelFetch: (a: Int16Array, [x, y]: number[]) => a.subarray((y * PLACE_TEXTURE_WIDTH + x) * 4),
  vec3: (x: number, y = x, z = x) => [x, y, z],
  mix: (a: number[], b: number[], t: number) => a.map((x, i) => x + (b[i] - x) * t),
  clamp: (x: number, a: number, b: number) => Math.max(a, Math.min(b, x)),
});
const ref = { x: (row << 16) >> 16, y: row >> 16 };
for (const zoom of [10, ...keys, 13.5, 14.25, 15.7, 15.99, 16, 16.02, 16.4, 18, 20]) {
  const cpu = placeAt(table, row, zoom), gpu = shader({ w: -1 }, ref, zoom);
  assert(cpu.every((v, i) => Math.abs(v - gpu[i]) < 1e-9), "place mismatch at " + zoom);
  assert(placeAt(table, -1, zoom).every(v => v === 0) && shader({ w: 0 }, ref, zoom).every((v: number) => v === 0), "missing place");
}
for (const [i, zoom] of keys.entries()) {
  const [x, y, width] = placeAt(table, row, zoom);
  assert(x * PLACE_SCALE === table[base + i * 2] && y * PLACE_SCALE === table[base + i * 2 + 1], "wrong move");
  assert(width * PLACE_SCALE === table[base + 14 + i], "wrong width");
  for (const d of [-1e-7, 1e-7]) assert(Math.abs(width - placeAt(table, row, zoom + d)[2]) < 1e-6, "width step");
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
