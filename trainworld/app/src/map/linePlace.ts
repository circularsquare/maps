export let placesOn = typeof window !== "undefined" && new URLSearchParams(window.location.search).get("places") === "1";
export function setPlaces(on: boolean) { placesOn = on; }

export const PLACE_STRIDE = 22, PLACE_SCALE = 1024, PLACE_TEXTURE_WIDTH = 2048;
export function checkPlaceLayout(layout: Uint32Array) {
  if (layout[0] !== PLACE_STRIDE || layout[1] !== PLACE_SCALE) throw new Error("line place layout mismatch");
}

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

/** Below zoom 15 only the first three keys contribute. Between keys the error is bounded by the endpoints. */
export function placeLodError(table: Int16Array, lo: number, v: number, hi: number, t: number, keyScale: readonly number[], widthWeight: number) {
  if (lo === v && v === hi) return 0;
  const read = (row: number, word: number) => row < 0 ? 0 : table[row * PLACE_STRIDE + word];
  const error = (word: number) => read(v, word) - (1 - t) * read(lo, word) - t * read(hi, word);
  let worst = 0;
  for (let k = 0; k < keyScale.length; k++) {
    const stray = Math.hypot(error(2 * k), error(2 * k + 1)) + widthWeight * Math.abs(error(widths + k));
    worst = Math.max(worst, stray * keyScale[k]);
  }
  return worst / PLACE_SCALE;
}

/** East and south in line widths, then the share bundled. */
export function placeAt(table: Int16Array, row: number, zoom: number): [number, number, number] {
  if (row < 0) return [0, 0, 0];
  const base = row * PLACE_STRIDE;
  const swap = swapZoom(table, base);
  const key = (i: number) => keyZoom(i, swap);
  let i = 0;
  while (i < keys.length - 2 && zoom > key(i + 1)) i++;
  const t = Math.max(0, Math.min(1, (zoom - key(i)) / (key(i + 1) - key(i))));
  const read = (at: number, step: number) => (table[base + at] * (1 - t) + table[base + at + step] * t) / PLACE_SCALE;
  return [read(i * 2, 2), read(i * 2 + 1, 2), read(widths + i, 1)];
}

export const PLACE_GLSL = `
uniform highp isampler2D u_line_places;
uniform bool u_places;
uniform float u_place_zoom;
float placeWord(int i) {
  int pixel = i / 4;
  return float(texelFetch(u_line_places, ivec2(pixel % ${PLACE_TEXTURE_WIDTH}, pixel / ${PLACE_TEXTURE_WIDTH}), 0)[i % 4]) / ${PLACE_SCALE}.0;
}
vec3 placeKey(int base, int k) {
  return vec3(placeWord(base + 2*k), placeWord(base + 2*k + 1), placeWord(base + ${widths} + k));
}
vec3 placeAt(ivec4 endData, ivec4 ref, float zoom) {
  if (endData.w >= 0) return vec3(0.0);
  int base = ((ref.y << 16) | (ref.x & 65535)) * ${PLACE_STRIDE};
  float swapZoom = ${keys[0]}.0 + placeWord(base + ${swapAt});
  float lo = ${keys[0]}.0;
  float hi = ${keys[1]}.0;
  int k = 0;
${keys.slice(2).map((z, i) => `  if (zoom > hi) { lo = hi; hi = ${relative(i + 2) ? "swapZoom + " : ""}${z.toFixed(1)}; k = ${i + 1}; }`).join("\n")}
  return mix(placeKey(base, k), placeKey(base, k+1), clamp((zoom-lo)/(hi-lo), 0.0, 1.0));
}
vec2 placeOffset(vec2 move, vec2 dir, vec2 nrm) {
  vec2 delta = a_seg.zw - a_seg.xy;
  vec2 axis = delta / max(length(delta), 1e-9);
  return u_width.x * (dot(move, axis) * dir + dot(move, vec2(axis.y, -axis.x)) * nrm);
}
`;
