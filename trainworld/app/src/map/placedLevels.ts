import { LEVEL_M } from "../game/types";

/** The elevations a segment passes, in order and each once: where it starts, the top of a
 * bridge (T-656) or the bottom of a dip, where it ends (T-707: a ramp names both its levels).
 * `pts` x, y, height (m) triples; `level` when there are none. `verts` the drawn route's own vertices, x and y first of
 * four: `pts` goes on with a flyover's legs (T-8221), so the route's ends are the points nearest its first and last vertex. */
export function placedLevels(pts: ArrayLike<number>, verts: ArrayLike<number>, level: number): number[] {
  if (pts.length < 3) return [level];
  let hi = -Infinity, lo = Infinity;
  for (let i = 2; i < pts.length; i += 3) {
    hi = Math.max(hi, pts[i] / LEVEL_M);
    lo = Math.min(lo, pts[i] / LEVEL_M);
  }
  const at = (v: number, other: number) => {
    if (verts.length < 4) return pts[other + 2] / LEVEL_M;
    let best = 0, near = Infinity;
    for (let i = 0; i < pts.length; i += 3) {
      const d = Math.hypot(pts[i] - verts[v], pts[i + 1] - verts[v + 1]);
      if (d < near) [near, best] = [d, i];
    }
    return pts[best + 2] / LEVEL_M;
  };
  const a = at(0, 0), b = at(verts.length - 4, pts.length - 3);
  const seq = [a];
  if (hi > Math.max(a, b) + 0.25) seq.push(hi);
  if (lo < Math.min(a, b) - 0.25) seq.push(lo);
  seq.push(b);
  return [...new Set(seq.map(Math.round))];
}
