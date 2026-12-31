// T-7086, T-6477: per-line throat lengths, partner-platform ways, and past-stop platform walks packed into `lineTail`
// (`u_tail` RG32F). Made by the network worker (`rowWays`), read by the train shader (`waysGlsl`) and CPU evaluators
// (`wayAt`, `throatAt`) alike.

import type { WayPts } from "./runRows";

/** RG texels per line header: 1 texel `(throat0, throat1)` plus 4 `(firstEntryTexel, entryCount)` texels indexed by
 * `run * 2 + end`. Each entry is `WAY_ENTRY` RG texels: `(place, isWalk)`, `(s0, s1)`, `(firstPtTexel, ptCount)`. */
export const WAY_HDR = 5;
export const WAY_ENTRY = 3;

/** Texel of line `line`'s way/walk/throat header in `lineTail`. */
export const wayHeader = (line: number) => line * WAY_HDR;

/** Throat length (m) at the end of `run` for `line`, read from `lineTail`'s header, 0 when absent. */
export function throatAt(t: ArrayLike<number> | undefined, line: number, run: number): number {
  if (!t || line < 0) return 0;
  const h = wayHeader(line);
  return (h + 1) * 2 <= t.length ? t[h * 2 + (run & 1)] : 0;
}

/** Offset (local units) from the row's own end point at distance `s` (m) along a way or walk of `count` points from
 * texel `first` covering `[s0, s1]`, clamped at both ends. */
export function wayAt(t: ArrayLike<number>, first: number, count: number, s0: number, s1: number, s: number): [number, number] {
  const u = Math.max(0, Math.min(1, (s - s0) / Math.max(s1 - s0, 1e-6))) * (count - 1);
  const j = Math.min(Math.floor(u), count - 2), f = u - j;
  const x0 = t[(first + j) * 2], y0 = t[(first + j) * 2 + 1];
  const x1 = t[(first + j + 1) * 2], y1 = t[(first + j + 1) * 2 + 1];
  return [x0 + (x1 - x0) * f, y0 + (y1 - y0) * f];
}

/** `wayAt` in the train shader (`u_tail`: RG32F, `texW` wide), `into` metres past `s0` on a way `span` metres long. */
export const waysGlsl = (texW: number) => `
vec2 wayAt(int first, int count, float span, float into) {
  float u = clamp(into / max(span, 1e-6), 0.0, 1.0) * float(count - 1);
  int j = min(int(floor(u)), count - 2);
  vec2 p0 = texelFetch(u_tail, tc(first + j, ${texW}), 0).xy;
  vec2 p1 = texelFetch(u_tail, tc(first + j + 1, ${texW}), 0).xy;
  return mix(p0, p1, u - float(j));
}`;

/** Writes line `line`'s throats, partner-platform ways, and past-stop walks into `out`, storing each polyline's points
 * as offsets from its row's own end point in `samples` (world units) so they survive `localNetwork` anchor moves.
 * `wayWorld` holds world-converted points for `ways` followed by `walks`. Returns the next free point texel cursor. */
export function rowWays(
  out: Float32Array,
  line: number,
  backSlot: number,
  lineTable: ArrayLike<number>,
  samples: ArrayLike<number>,
  throat: readonly [number, number] | undefined,
  ways: readonly WayPts[] | undefined,
  walks: readonly WayPts[] | undefined,
  wayWorld: readonly Float64Array[] | undefined,
  cursor: number,
): number {
  const h = wayHeader(line);
  if ((h + WAY_HDR) * 2 > out.length) return cursor;
  out[h * 2] = throat?.[0] ?? 0;
  out[h * 2 + 1] = throat?.[1] ?? 0;
  if (!wayWorld?.length) return cursor;
  const nWays = ways?.length ?? 0;
  // Group valid entries by `run * 2 + end`, keeping walks in input order so the own walk comes first for fallback.
  const groups: { w: WayPts; pts: Float64Array; isWalk: number }[][] = [[], [], [], []];
  const add = (w: WayPts, pts: Float64Array | undefined, isWalk: number) => {
    if (!pts || pts.length < 4) return;
    groups[w.run * 2 + w.end].push({ w, pts, isWalk });
  };
  if (ways) for (let k = 0; k < nWays; k++) add(ways[k], wayWorld[k], 0);
  if (walks) for (let k = 0; k < walks.length; k++) add(walks[k], wayWorld[nWays + k], 1);
  for (let g = 0; g < 4; g++) {
    const list = groups[g];
    if (!list.length) continue;
    const run = g >> 1, end = g & 1;
    const row = run === 1 && backSlot >= 0 ? backSlot : line;
    const rev = run === 1 && backSlot < 0;
    const first = lineTable[row * 4], nSamples = lineTable[row * 4 + 1];
    if (nSamples < 2) continue;
    const atEnd = (end === 1) !== rev;
    const refSample = atEnd ? first + nSamples - 1 : first;
    const rx = samples[refSample * 2], ry = samples[refSample * 2 + 1];
    const entriesAt = cursor;
    if ((entriesAt + list.length * WAY_ENTRY) * 2 > out.length) continue;
    cursor += list.length * WAY_ENTRY;
    let written = 0;
    for (const { w, pts, isWalk } of list) {
      const count = pts.length / 2;
      if ((cursor + count) * 2 > out.length) break;
      const e = entriesAt + written * WAY_ENTRY;
      out[e * 2] = w.place;
      out[e * 2 + 1] = isWalk;
      out[(e + 1) * 2] = w.s0;
      out[(e + 1) * 2 + 1] = w.s1;
      out[(e + 2) * 2] = cursor;
      out[(e + 2) * 2 + 1] = count;
      for (let j = 0; j < count; j++) {
        out[(cursor + j) * 2] = pts[j * 2] - rx;
        out[(cursor + j) * 2 + 1] = pts[j * 2 + 1] - ry;
      }
      cursor += count;
      written++;
    }
    if (written) {
      out[(h + 1 + g) * 2] = entriesAt;
      out[(h + 1 + g) * 2 + 1] = written;
    }
  }
  return cursor;
}
