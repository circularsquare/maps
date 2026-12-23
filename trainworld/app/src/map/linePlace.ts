import { localExtras } from "../game/localExtras";
import { lineRampPx } from "./strokeWidth";

/** Lines are drawn at their stored places. The clock worker, whose URL lacks the page query, is given the page's value. */
export let placesOn = localExtras() || new URLSearchParams(globalThis.location?.search).get("places") === "1";
export function setPlaces(on: boolean) { placesOn = on; }

export const PLACE_STRIDE = 14, PLACE_SCALE = 1024, PLACE_TEXTURE_WIDTH = 2048;
export function checkPlaceLayout(layout: Uint32Array) {
  if (layout[0] !== PLACE_STRIDE || layout[1] !== PLACE_SCALE) throw new Error("line place layout mismatch");
}
/** How many rows each of `points` has in `places`: Line view's, and after it Traffic's once that is laid out too. A
 * point is named by its first row, and a view's (`look`: 0 Line, 1 Traffic) is that many on. */
export const placeLooks = (places: Int16Array, points: number) => places.length / (points * PLACE_STRIDE);

/** The zooms places are stored at. The last is past where bundles have opened anywhere (`placesClosed`): a slot's distance
 * from its track grows with the ground until then. */
export const PLACE_KEYS = [13, 14, 15, 17.2] as const;
/** How many line widths a fixed distance on the ground is, times a constant, for lines drawn `size` times their width. A
 * line a fixed number of widths from its neighbour has a move that goes straight with this, not with the zoom, so places
 * are read by it. */
export const placeScale = (zoom: number, size: number) => 2 ** (zoom - PLACE_KEYS[0]) / lineRampPx(zoom, 1, size);
/** The scales a row has a move for. At 0 the ground is nothing, and a line is at its bundle's middle plus its slot. */
const scales: readonly number[] = [0, ...PLACE_KEYS.map((zoom) => placeScale(zoom, 1))];
/** The shares come after the moves, one a zoom: the first zoom's holds further out too. */
const shareAt = (k: number) => 2 * scales.length + Math.max(0, k - 1);
/** Zoomed-out copies of the strokes are checked only up to the third zoom (`placeLodError`), so they hold up to here. */
export const PLACE_COPY_SCALE = scales[3];

/** The most in any of a point's `looks`, over the first of `scales`, one for each of `keyScale` (what a line width is at its
 * worst while that move counts). Between two zooms the error is bounded by theirs, but the slot's and the first zoom's add up
 * between them. */
export function placeLodError(table: Int16Array, lo: number, v: number, hi: number, t: number, keyScale: readonly number[], widthWeight: number, looks: number) {
  if (lo === v && v === hi) return 0;
  const read = (row: number, word: number) => row < 0 ? 0 : table[row * PLACE_STRIDE + word];
  const error = (word: number) => read(v, word) - (1 - t) * read(lo, word) - t * read(hi, word);
  let worst = 0;
  for (let from = 0; from < looks * PLACE_STRIDE; from += PLACE_STRIDE) {
    const stray = (k: number) => keyScale[k] * (Math.hypot(error(from + 2 * k), error(from + 2 * k + 1)) + (k === 1 ? 0 : widthWeight * Math.abs(error(from + shareAt(k)))));
    worst = Math.max(worst, stray(0) + stray(1));
    for (let k = 2; k < keyScale.length; k++) worst = Math.max(worst, stray(k));
  }
  return worst / PLACE_SCALE;
}

/** Which of `scales` one is read from; the next is read with it. */
function keyBelow(scale: number) {
  let i = 0;
  while (i < scales.length - 2 && scale > scales[i + 1]) i++;
  return i;
}

/** East and south in line widths, then the share: 0 at a line's full width, 1 at a slot's. As stored: what is drawn is
 * this times how closed the bundles are (`placesClosed`). */
export function placeAt(table: Int16Array, row: number, scale: number, look = 0): [number, number, number] {
  if (row < 0) return [0, 0, 0];
  const base = (row + look) * PLACE_STRIDE;
  const i = keyBelow(scale);
  const t = Math.min(1, (scale - scales[i]) / (scales[i + 1] - scales[i]));
  const read = (a: number, b: number) => (table[base + a] * (1 - t) + table[base + b] * t) / PLACE_SCALE;
  return [read(i * 2, i * 2 + 2), read(i * 2 + 1, i * 2 + 3), read(shareAt(i), shareAt(i + 1))];
}

/** Whether a point neither moves nor narrows its line at any zoom in any of its `looks`. */
export function placeRests(table: Int16Array, row: number, looks: number) {
  for (let i = row * PLACE_STRIDE, end = i + looks * PLACE_STRIDE; i < end; i++) if (table[i]) return false;
  return true;
}

const reaches = new WeakMap<ArrayBufferLike, { rows: number; most: number[] }>();
/** The farthest any row of `table` moves its line at `scale` in any view, line widths. A buffer's rows are only ever added to, so
 * each is read once. */
export function placeReach(table: Int16Array, scale: number) {
  let r = reaches.get(table.buffer);
  if (!r) reaches.set(table.buffer, (r = { rows: 0, most: scales.map(() => 0) }));
  for (const rows = table.length / PLACE_STRIDE; r.rows < rows; r.rows++) {
    const base = r.rows * PLACE_STRIDE;
    for (let k = 0; k < scales.length; k++) r.most[k] = Math.max(r.most[k], Math.hypot(table[base + 2 * k], table[base + 2 * k + 1]));
  }
  const i = keyBelow(scale);
  return Math.max(r.most[i], r.most[i + 1]) / PLACE_SCALE;
}

const float = (v: number) => v.toFixed(12);
// (a move's two words share a texel, as `PLACE_STRIDE` is even)
export const PLACE_GLSL = `
uniform highp isampler2D u_line_places;
uniform bool u_places;
uniform float u_place_scale; // placeScale
uniform float u_place_closed; // how closed the bundles are (rendererParts.ts placesClosed), below 0 with places off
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
  return vec3(float(move[i % 4]) / ${PLACE_SCALE}.0, float(move[i % 4 + 1]) / ${PLACE_SCALE}.0, placeWord(base + ${shareAt(0)} + (k == 0 ? 0 : k - 1)));
}
vec3 placeAt(float mark, int row, float scale) {
  if (mark >= 0.0) return vec3(0.0);
  int base = (row + u_place_look) * ${PLACE_STRIDE};
  float lo = ${float(scales[0])};
  float hi = ${float(scales[1])};
  int k = 0;
${scales.slice(2).map((s, i) => `  if (scale > hi) { lo = hi; hi = ${float(s)}; k = ${i + 1}; }`).join("\n")}
  float t = clamp((scale - lo) / (hi - lo), 0.0, 1.0);
  return mix(placeKey(base, k), placeKey(base, k+1), t);
}
/** The place between a segment's two ends, \`ref\` as bandConstants.ts \`placeRefs\` writes it. */
vec3 placeBetween(vec3 ref, float scale) {
  return mix(placeAt(-ref.x, int(ref.x) - 1, scale), placeAt(-ref.y, int(ref.y) - 1, scale), ref.z);
}
/** A move (line widths east, south) on screen, for something going \`delta\` in local units and \`dir\` on screen. */
vec2 placeOffset(vec2 move, vec2 delta, vec2 dir, vec2 nrm, float width) {
  vec2 axis = delta / max(length(delta), 1e-9);
  return width * (dot(move, axis) * dir + dot(move, vec2(axis.y, -axis.x)) * nrm);
}
`;
