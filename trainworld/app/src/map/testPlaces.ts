// Hand-made place rows, and `PLACE_GLSL` run in JS, for the tests that hold it to its CPU twins.
import { PLACE_GLSL, PLACE_KEYS, PLACE_SCALE, PLACE_STRIDE, PLACE_TEXTURE_WIDTH } from "./linePlace";

type Three = [number, number, number];

/** `count` points' rows, each by `place` (east, south, share), its move larger toward each next one stored so a wrong one or a wrong scale shows. */
export function placeRows(count: number, place: (i: number) => Three) {
  const rows = new Int16Array(count * PLACE_STRIDE);
  for (let i = 0; i < count; i++) {
    const [x, y, share] = place(i).map((v) => Math.round(v * PLACE_SCALE)), o = i * PLACE_STRIDE;
    for (let k = 0; k <= PLACE_KEYS.length; k++) rows.set([x * (1 + k / 8), y * (1 + k / 8)], o + 2 * k);
    rows.fill(share, o + 2 * PLACE_KEYS.length + 2, o + PLACE_STRIDE);
  }
  return rows;
}

const js = (s: string) => s
  .replace(/^\/\*\*.*$/gm, "")
  .replace(/(float|vec2|vec3|ivec4) (place\w+)\(/g, "function $2(")
  .replace(/\b(int|float|vec2|ivec4) (\w+)\s*=/g, "let $2 =")
  .replace(/\b(int|float|vec2|vec3) (\w+)/g, "$2")
  .replace("i / 4", "Math.floor(i / 4)")
  .replace(/pixel \/ (\d+)/, "Math.floor(pixel / $1)");

/** The shader's `placeAt` and `placeBetween` over `table`, and one screen component of its `placeOffset` (`dir` and `nrm` that component). */
export function placeShader(table: Int16Array, look = 0) {
  const at = PLACE_GLSL.indexOf("vec2 placeOffset");
  const { placeAt, placeBetween, placeOffset } = new Function("env", `with (env) {
    ${js(PLACE_GLSL.slice(PLACE_GLSL.indexOf("ivec4 placeTexel"), at))}
    ${js(PLACE_GLSL.slice(at)).replace("delta / max(length(delta), 1e-9)", "unit(delta)")}
    return { placeAt, placeBetween, placeOffset };
  }`)({
    float: Number, int: Math.trunc, u_line_places: table, u_place_look: look,
    ivec2: (x: number, y: number) => [x, y],
    texelFetch: (a: Int16Array, [x, y]: number[]) => a.subarray((y * PLACE_TEXTURE_WIDTH + x) * 4),
    vec2: (x: number, y: number) => ({ x, y }),
    vec3: (x: number, y = x, z = x) => [x, y, z],
    mix: (a: number | number[], b: number | number[], t: number) =>
      Array.isArray(a) ? a.map((x, i) => x + ((b as number[])[i] - x) * t) : a + ((b as number) - a) * t,
    clamp: (x: number, a: number, b: number) => Math.max(a, Math.min(b, x)),
    dot: (a: { x: number; y: number }, b: { x: number; y: number }) => a.x * b.x + a.y * b.y,
    unit: ({ x, y }: { x: number; y: number }) => { const l = Math.max(Math.hypot(x, y), 1e-9); return { x: x / l, y: y / l }; },
  });
  return { placeAt, placeBetween, placeOffset } as {
    placeAt: (mark: number, row: number, scale: number) => Three;
    placeBetween: (ref: { x: number; y: number; z: number }, scale: number) => Three;
    placeOffset: (move: { x: number; y: number }, delta: { x: number; y: number }, dir: number, nrm: number, width: number) => number;
  };
}
