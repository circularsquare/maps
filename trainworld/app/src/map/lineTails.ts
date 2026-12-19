// T-5459: the track a line table row carries on along past either end, so a train overhanging a through terminus
// (T-3053) follows the curved track its platform box follows rather than the straight tangent. Made by the network
// worker (`rowTails`), read by the train shader (`TAIL_GLSL`) and networkEval.ts (`tailAt`) alike.

import { WORLD_ANCHOR, kAtY } from "./geo";
import type { AltWayPts } from "./runRows";

/** Points a row end's tail holds, and metres between them; past the last it runs straight on. */
export const TAIL_N = 16, TAIL_STEP_M = 10;
/** RG texels per row: per end (start, then end), a header (x 1 where it has a tail) and `TAIL_N` points, each the
 * offset (local units) from the row's own end point `(j + 1) * TAIL_STEP_M` m out. */
export const TAIL_ROW = 2 * (TAIL_N + 1);
/** RG texels per line header after the rows' tails: 1 texel `(throat0, throat1)` plus 4 way slots `(run * 2 + end)`,
 * each 2 texels: `(s0, s1)` and `(firstTexel, pointCount)`. */
export const WAY_HDR = 9;

/** Texel of row `row`'s tail past its start (`end` 0, d < 0) or its end (1, d > length). */
export const tailBase = (row: number, end: number) => row * TAIL_ROW + end * (TAIL_N + 1);
/** Texel of line `line`'s way/throat header in `lineTail` laid out for `tailRows` line-table rows. */
export const wayHeader = (tailRows: number, line: number) => tailRows * TAIL_ROW + line * WAY_HDR;

/** Throat length (m) at the end of `run` for `line`, read from `lineTail`'s header, 0 when absent. */
export function throatAt(t: ArrayLike<number> | undefined, tailRows: number, line: number, run: number): number {
  if (!t || tailRows <= 0 || line < 0) return 0;
  const h = wayHeader(tailRows, line);
  return (h + 1) * 2 <= t.length ? t[h * 2 + (run & 1)] : 0;
}

/** Offset (local units) from the row's own end point at distance `s` (m) along a partner way of `count` points from
 * texel `first` covering `[s0, s1]`. Runs straight on past either end (for through-Terminal overhangs). */
export function wayAt(t: ArrayLike<number>, first: number, count: number, s0: number, s1: number, s: number): [number, number] {
  const u = ((s - s0) / Math.max(s1 - s0, 1e-6)) * (count - 1);
  const j = Math.max(0, Math.min(Math.floor(u), count - 2)), f = u - j;
  const x0 = t[(first + j) * 2], y0 = t[(first + j) * 2 + 1];
  const x1 = t[(first + j + 1) * 2], y1 = t[(first + j + 1) * 2 + 1];
  return [x0 + (x1 - x0) * f, y0 + (y1 - y0) * f];
}

/** `wayAt` in the train shader (`u_tail`: RG32F, `texW` wide). */
export const waysGlsl = (texW: number) => `
vec2 wayAt(int first, int count, float s0, float s1, float s) {
  float u = (s - s0) / max(s1 - s0, 1e-6) * float(count - 1);
  int j = clamp(int(floor(u)), 0, count - 2);
  vec2 p0 = texelFetch(u_tail, tc(first + j, ${texW}), 0).xy;
  vec2 p1 = texelFetch(u_tail, tc(first + j + 1, ${texW}), 0).xy;
  return mix(p0, p1, u - float(j));
}`;

/** The offset `e` m out along the tail at texel `o` (`tailBase`), local units. As `TAIL_GLSL`'s `tailAt`. */
export function tailAt(t: ArrayLike<number>, o: number, e: number): [number, number] {
  const u = e / TAIL_STEP_M, j = Math.min(Math.floor(u), TAIL_N - 1), f = u - j;
  const x0 = j > 0 ? t[(o + j) * 2] : 0, y0 = j > 0 ? t[(o + j) * 2 + 1] : 0;
  const x1 = t[(o + j + 1) * 2], y1 = t[(o + j + 1) * 2 + 1];
  return [x0 + (x1 - x0) * f, y0 + (y1 - y0) * f];
}

/** `tailAt` in the train shader (`u_tail`: RG32F, `texW` wide); `rendererShaders.ts` `lineAtX` checks the header. */
export const tailGlsl = (texW: number) => `
vec2 tailAt(int o, float e) {
  float u = e / ${TAIL_STEP_M.toFixed(1)};
  int j = min(int(floor(u)), ${TAIL_N - 1});
  vec2 p0 = j > 0 ? texelFetch(u_tail, tc(o + j, ${texW}), 0).xy : vec2(0.0);
  vec2 p1 = texelFetch(u_tail, tc(o + j + 1, ${texW}), 0).xy;
  return mix(p0, p1, u - float(j));
}`;

/** Polyline `p` (x, y, z triples) from fraction `f` of its length on, towards its a end (`toA`) or its b end: x, y pairs. */
function wayFrom(p: ArrayLike<number>, f: number, toA: boolean): number[] {
  const n = Math.floor(p.length / 3);
  if (n < 2) return [];
  let total = 0;
  for (let k = 0; k + 1 < n; k++) total += Math.hypot(p[k * 3 + 3] - p[k * 3], p[k * 3 + 4] - p[k * 3 + 1]);
  let left = f * total, k = 0;
  for (; k + 2 < n; k++) {
    const l = Math.hypot(p[k * 3 + 3] - p[k * 3], p[k * 3 + 4] - p[k * 3 + 1]);
    if (left <= l) break;
    left -= l;
  }
  const l = Math.hypot(p[k * 3 + 3] - p[k * 3], p[k * 3 + 4] - p[k * 3 + 1]), g = l > 1e-12 ? Math.min(1, left / l) : 0;
  const out = [p[k * 3] + (p[k * 3 + 3] - p[k * 3]) * g, p[k * 3 + 1] + (p[k * 3 + 4] - p[k * 3 + 1]) * g];
  if (toA) for (let i = k; i >= 0; i--) out.push(p[i * 3], p[i * 3 + 1]);
  else for (let i = k + 1; i < n; i++) out.push(p[i * 3], p[i * 3 + 1]);
  return out;
}

const TAIL_MAX_HOPS = 8;

function wayLen(w: readonly number[]): number {
  let t = 0;
  for (let k = 0; k + 3 < w.length; k += 2) t += Math.hypot(w[k + 2] - w[k], w[k + 3] - w[k + 1]);
  return t;
}

/** Writes way `w` (x, y pairs from the row's end out) as the tail at texel `o`, or none where it has no length. */
function putTail(out: Float32Array, o: number, w: readonly number[] | null) {
  out.fill(0, o * 2, (o + TAIL_N + 1) * 2);
  if (!w || w.length < 4) return;
  const step = TAIL_STEP_M * kAtY(w[1], WORLD_ANCHOR);
  let k = 0, at = 0, dx = 0, dy = 0, seen = false;
  for (let j = 1; j <= TAIL_N; j++) {
    const want = j * step;
    // the segment holding `want`, or the last with length (straight on past the way's end)
    for (; k + 3 < w.length; k += 2) {
      const sx = w[k + 2] - w[k], sy = w[k + 3] - w[k + 1], l = Math.hypot(sx, sy);
      if (l > 1e-12) { dx = sx / l; dy = sy / l; seen = true; }
      if (at + l >= want) break;
      at += l;
    }
    if (!seen) return;
    const kk = Math.min(k, w.length - 2), r = want - at;
    out[(o + j) * 2] = w[kk] + dx * r - w[0];
    out[(o + j) * 2 + 1] = w[kk + 1] + dy * r - w[1];
  }
  out[o * 2] = 1;
}

/** What `rowTails` reads of the network: an edge's points and ends, and the edge carrying on through a node from another
 * (networkLines.ts `continuingEdge`, T-5119's rule for the line stroke past a terminus), -1 none. */
export interface TailLook {
  pts(id: number): ArrayLike<number> | undefined;
  ends(id: number): { a: number; b: number } | undefined;
  onward(node: number, from: number): number;
}

/** Both tails of line table row `row`, run along `path` (`edge << 1 | reversed`) over windows `wins` (from, to per entry,
 * fractions a to b; none: whole): past a cut inside a piece (a station placed mid-piece) the rest of that piece, past a
 * node the piece carrying on through it. */
export function rowTails(out: Float32Array, row: number, path: readonly number[], wins: readonly number[], look: TailLook) {
  for (const end of [0, 1]) {
    const o = tailBase(row, end);
    if ((o + TAIL_N + 1) * 2 > out.length) return;
    const k = end ? path.length - 1 : 0, p = path[k], e = p >> 1, toB = (end === 1) !== ((p & 1) === 1);
    const f = toB ? wins[k * 2 + 1] ?? 1 : wins[k * 2] ?? 0, pts = look.pts(e), ends = look.ends(e);
    let w: number[] | null = null;
    if (p !== undefined && pts && ends) {
      if (toB ? f < 1 - 1e-6 : f > 1e-6) w = wayFrom(pts, f, !toB);
      // Carries on over as many onward pieces as the tail's reach needs: a split piece must curve like an unsplit one.
      let node = toB ? ends.b : ends.a, cur = e;
      const seen = new Set([e]);
      for (let hop = 0; hop < TAIL_MAX_HOPS; hop++) {
        if (w && w.length >= 4 && wayLen(w) >= TAIL_N * TAIL_STEP_M * kAtY(w[1], WORLD_ANCHOR)) break;
        const e2 = look.onward(node, cur), p2 = look.pts(e2), n2 = look.ends(e2);
        if (!p2 || !n2 || seen.has(e2)) break;
        seen.add(e2);
        const from = n2.a === node, next = wayFrom(p2, from ? 0 : 1, !from);
        w = w ? w.concat(next.slice(2)) : next;
        node = from ? n2.b : n2.a;
        cur = e2;
      }
    }
    putTail(out, o, w);
  }
}

/** Writes line `line`'s throats and partner-platform way slots into `out` (laid out for `tailRows` line-table rows),
 * storing each way's points as offsets from its row's own end point in `samples` (world units) so they survive
 * `localNetwork` anchor moves. Returns the next free point texel cursor. */
export function rowWays(
  out: Float32Array,
  tailRows: number,
  line: number,
  backSlot: number,
  lineTable: ArrayLike<number>,
  samples: ArrayLike<number>,
  throat: readonly [number, number] | undefined,
  ways: readonly AltWayPts[] | undefined,
  wayWorld: readonly Float64Array[] | undefined,
  cursor: number,
): number {
  const h = wayHeader(tailRows, line);
  if ((h + WAY_HDR) * 2 > out.length) return cursor;
  out[h * 2] = throat?.[0] ?? 0;
  out[h * 2 + 1] = throat?.[1] ?? 0;
  if (!ways?.length || !wayWorld?.length) return cursor;
  for (let k = 0; k < ways.length; k++) {
    const w = ways[k], pts = wayWorld[k];
    if (!pts || pts.length < 4) continue;
    const count = pts.length / 2;
    if ((cursor + count) * 2 > out.length) break;
    const row = w.run === 1 && backSlot >= 0 ? backSlot : line;
    const rev = w.run === 1 && backSlot < 0;
    const first = lineTable[row * 4], nSamples = lineTable[row * 4 + 1];
    if (nSamples < 2) continue;
    const atEnd = (w.end === 1) !== rev;
    const refSample = atEnd ? first + nSamples - 1 : first;
    const rx = samples[refSample * 2], ry = samples[refSample * 2 + 1];
    const slot = h + 1 + (w.run * 2 + w.end) * 2;
    out[slot * 2] = w.s0;
    out[slot * 2 + 1] = w.s1;
    out[(slot + 1) * 2] = cursor;
    out[(slot + 1) * 2 + 1] = count;
    for (let j = 0; j < count; j++) {
      out[(cursor + j) * 2] = pts[j * 2] - rx;
      out[(cursor + j) * 2 + 1] = pts[j * 2 + 1] - ry;
    }
    cursor += count;
  }
  return cursor;
}
