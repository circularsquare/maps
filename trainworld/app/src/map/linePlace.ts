import { LINE_PX, lineRampPx } from "./strokeWidth";

export let placesOn = typeof window !== "undefined" && new URLSearchParams(window.location.search).get("places") === "1";
export function setPlaces(on: boolean) { placesOn = on; }

export const PLACE_STRIDE = 22, PLACE_SCALE = 1024, PLACE_TEXTURE_WIDTH = 2048;
export function checkPlaceLayout(layout: Uint32Array) {
  if (layout[0] !== PLACE_STRIDE || layout[1] !== PLACE_SCALE) throw new Error("line place layout mismatch");
}
/** How many rows each of `points` has in `places`: Line view's, and after it Traffic's once that is laid out too. A
 * point is named by its first row, and a view's (`look`: 0 Line, 1 Traffic) is that many on. */
export const placeLooks = (places: Int16Array, points: number) => places.length / (points * PLACE_STRIDE);

const halfSwap = 0.2 / 2;
const keys = [13, 14, 15, -halfSwap, halfSwap, 17.2, 18.5];
const relative = (i: number) => i === 3 || i === 4;
const widths = 2 * keys.length;
const swapAt = PLACE_STRIDE - 1;
const swapZoom = (table: Int16Array, base: number) => keys[0] + table[base + swapAt] / PLACE_SCALE;
const keyZoom = (i: number, swap: number) => keys[i] + (relative(i) ? swap : 0);

export function placeKeys(table: Int16Array, row: number) {
  if (row < 0) return keys.filter((_, i) => !relative(i));
  const swap = swapZoom(table, row * PLACE_STRIDE);
  return keys.map((_, i) => keyZoom(i, swap));
}

/** The most in any of a point's `looks`. Below zoom 15 only the first three keys contribute. Between keys the error is
 * bounded by the endpoints. */
export function placeLodError(table: Int16Array, lo: number, v: number, hi: number, t: number, keyScale: readonly number[], widthWeight: number, looks: number) {
  if (lo === v && v === hi) return 0;
  const read = (row: number, word: number) => row < 0 ? 0 : table[row * PLACE_STRIDE + word];
  const error = (word: number) => read(v, word) - (1 - t) * read(lo, word) - t * read(hi, word);
  let worst = 0;
  for (let from = 0; from < looks * PLACE_STRIDE; from += PLACE_STRIDE) for (let k = 0; k < keyScale.length; k++) {
    const stray = Math.hypot(error(from + 2 * k), error(from + 2 * k + 1)) + widthWeight * Math.abs(error(from + widths + k));
    worst = Math.max(worst, stray * keyScale[k]);
  }
  return worst / PLACE_SCALE;
}

/** How many line widths a fixed distance on the ground is, times a constant. A line drawn a fixed number of widths from
 * its neighbour has a move that goes straight with this, not with the zoom, so places between two keys are read by it. */
const placeScale = (zoom: number) => 2 ** (zoom - keys[0]) / lineRampPx(zoom, 1, 1);
/** The zoom to read places at for lines drawn `size` times their width: where the ground is as many line widths at size 1
 * as it is now on screen. Never under the first key, below which a place no longer changes. */
export function placeZoom(zoom: number, size: number) {
  if (size === 1) return zoom;
  const scale = placeScale(zoom) / size;
  let at = Math.max(keys[0], zoom);
  // (from the first key up a line widens slower than the ground does, so each step lands nearer)
  for (let i = 0; i < 16; i++) at = Math.max(keys[0], keys[0] + Math.log2(scale * lineRampPx(at, 1, 1)));
  return at;
}
/** Zoomed-out copies of the strokes are checked only at the first three keys (`placeLodError`), so they hold up to here. */
export const PLACE_COPY_ZOOM = keys[2];
const float = (v: number) => v.toFixed(4);
/** `lineRampPx(zoom, 1, 1)` in the shader. */
const LINE_RAMP_GLSL = LINE_PX.slice(1).reduce((below, [z, px], i) => {
  const from = LINE_PX[i][0];
  return `mix(${below}, ${float(px)}, clamp((zoom - ${float(from)}) / ${float(z - from)}, 0.0, 1.0))`;
}, float(LINE_PX[0][1]));

/** East and south in line widths, then the share: 0 at a line's full width, 1 at a slot's. */
export function placeAt(table: Int16Array, row: number, zoom: number, look = 0): [number, number, number] {
  if (row < 0) return [0, 0, 0];
  const base = (row + look) * PLACE_STRIDE;
  const swap = swapZoom(table, base);
  const key = (i: number) => keyZoom(i, swap);
  let i = 0;
  while (i < keys.length - 2 && zoom > key(i + 1)) i++;
  const lo = placeScale(key(i));
  const t = Math.max(0, Math.min(1, (placeScale(zoom) - lo) / (placeScale(key(i + 1)) - lo)));
  const read = (at: number, step: number) => (table[base + at] * (1 - t) + table[base + at + step] * t) / PLACE_SCALE;
  return [read(i * 2, 2), read(i * 2 + 1, 2), read(widths + i, 1)];
}

/** Whether a point neither moves nor narrows its line at any zoom in any of its `looks`. */
export function placeRests(table: Int16Array, row: number, looks: number) {
  for (let r = row; r < row + looks; r++) {
    for (let i = r * PLACE_STRIDE, end = i + swapAt; i < end; i++) if (table[i]) return false;
  }
  return true;
}

const fixed = keys.flatMap((_, i) => relative(i) ? [] : [i]);
const reaches = new WeakMap<ArrayBufferLike, { rows: number; most: number[] }>();
/** The farthest any row of `table` moves its line at `zoom` in any view, line widths. A buffer's rows are only ever added to, so
 * each is read once. The swap keys differ from row to row, so all between two fixed keys count. */
export function placeReach(table: Int16Array, zoom: number) {
  let r = reaches.get(table.buffer);
  if (!r) reaches.set(table.buffer, (r = { rows: 0, most: keys.map(() => 0) }));
  for (const rows = table.length / PLACE_STRIDE; r.rows < rows; r.rows++) {
    const base = r.rows * PLACE_STRIDE;
    for (let k = 0; k < keys.length; k++) r.most[k] = Math.max(r.most[k], Math.hypot(table[base + 2 * k], table[base + 2 * k + 1]));
  }
  let i = 0;
  while (i < fixed.length - 2 && zoom > keys[fixed[i + 1]]) i++;
  return Math.max(...r.most.slice(fixed[i], fixed[i + 1] + 1)) / PLACE_SCALE;
}

// (the swap keys lie between the third key and the sixth, so only a zoom between those reads the row's swap zoom; a
// move's two words share a texel, as `PLACE_STRIDE` is even)
export const PLACE_GLSL = `
uniform highp isampler2D u_line_places;
uniform bool u_places;
uniform float u_place_zoom;
uniform int u_place_look; // 0 Line view's rows, 1 Traffic's
ivec4 placeTexel(int i) {
  int pixel = i / 4;
  return texelFetch(u_line_places, ivec2(pixel % ${PLACE_TEXTURE_WIDTH}, pixel / ${PLACE_TEXTURE_WIDTH}), 0);
}
float placeWord(int i) {
  return float(placeTexel(i)[i % 4]) / ${PLACE_SCALE}.0;
}
vec3 placeKey(int base, int k) {
  int i = base + 2*k;
  ivec4 move = placeTexel(i);
  return vec3(float(move[i % 4]) / ${PLACE_SCALE}.0, float(move[i % 4 + 1]) / ${PLACE_SCALE}.0, placeWord(base + ${widths} + k));
}
float placeScale(float zoom) {
  return exp2(zoom - ${keys[0]}.0) / ${LINE_RAMP_GLSL};
}
vec3 placeAt(float mark, int row, float zoom) {
  if (mark >= 0.0) return vec3(0.0);
  int base = (row + u_place_look) * ${PLACE_STRIDE};
  float swapZoom = zoom > ${keys[2].toFixed(1)} && zoom <= ${keys[5].toFixed(1)} ? ${keys[0]}.0 + placeWord(base + ${swapAt}) : 0.0;
  float lo = ${keys[0]}.0;
  float hi = ${keys[1]}.0;
  int k = 0;
${keys.slice(2).map((z, i) => `  if (zoom > hi) { lo = hi; hi = ${relative(i + 2) ? "swapZoom + " : ""}${z.toFixed(1)}; k = ${i + 1}; }`).join("\n")}
  float from = placeScale(lo);
  float t = clamp((placeScale(zoom) - from) / (placeScale(hi) - from), 0.0, 1.0);
  return mix(placeKey(base, k), placeKey(base, k+1), t);
}
/** The place between a segment's two ends, \`ref\` as bandConstants.ts \`placeRefs\` writes it. */
vec3 placeBetween(vec3 ref, float zoom) {
  return mix(placeAt(-ref.x, int(ref.x) - 1, zoom), placeAt(-ref.y, int(ref.y) - 1, zoom), ref.z);
}
/** A move (line widths east, south) on screen, for something going \`delta\` in local units and \`dir\` on screen. */
vec2 placeOffset(vec2 move, vec2 delta, vec2 dir, vec2 nrm, float width) {
  vec2 axis = delta / max(length(delta), 1e-9);
  return width * (dot(move, axis) * dir + dot(move, vec2(axis.y, -axis.x)) * nrm);
}
`;
