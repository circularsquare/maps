import { THIN_M } from "./busRoads";
import { eastStep, kAtY, toLocal, WORLD_ANCHOR } from "./geo";
import { ShapeGrid } from "./shapeGrid";

interface Segment {
  x: number;
  y: number;
  dx: number;
  dy: number;
  length: number;
  start: number;
}

type Interval = [number, number];
const cache = new WeakMap<number[], Interval[]>();
const EPS = 1e-7;

/** Muted lines miss the selection pass. Allow half a CSS pixel for Float32 rounding
 * where only one of two overlapping routes has a cut. topSeg takes squared distances. */
export function selectedPickLimit2(selected: number, muted: number, distance2: number): number | null {
  return selected === muted ? null : (Math.sqrt(distance2) + 0.5) ** 2;
}

// Project the shorter pass onto the longer so extra vertices on the return are
// harmless. Lateral separation varies linearly, so the two ends suffice.
function overlap(a: Segment, b: Segment, tolerance: number, spans: Interval[]) {
  // Keep dot products unnormalised until clipping so a reversed segment's
  // projection cancels exactly at its shared endpoints.
  const back = -(a.dx * b.dx + a.dy * b.dy);
  const across = a.dx * b.dy - a.dy * b.dx;
  if (back <= Math.abs(across)) return;
  const dx = b.x - a.x, dy = b.y - a.y;
  const along = dx * a.dx + dy * a.dy, length2 = a.dx * a.dx + a.dy * a.dy;
  const from = Math.max(0, (along - length2) / back), to = Math.min(1, along / back);
  if (from >= to) return;
  const offset = a.dx * dy - a.dy * dx;
  if (Math.max(Math.abs(offset + across * from), Math.abs(offset + across * to)) > tolerance * a.length) return;
  const onA = (t: number) => a.start + ((along - back * t) / length2) * a.length;
  spans.push([onA(to), onA(from)], [b.start + from * b.length, b.start + to * b.length]);
}

/** Both passes of a retrace, in BusLayer's cumulative Mercator metres. The
 * world anchor keeps the calculation independent of the current camera. */
export function twoWayIntervals(route: number[]): readonly Interval[] {
  const known = cache.get(route);
  if (known) return known;
  const grid = new ShapeGrid<Segment>(128);
  const spans: Interval[] = [];
  let start = 0;
  let [x, y] = toLocal(route[0], route[1], WORLD_ANCHOR);
  for (let i = 2; i < route.length; i += 2) {
    const [next, ey] = toLocal(route[i], route[i + 1], WORLD_ANCHOR);
    const dx = eastStep(next - x), ex = x + dx;
    const length = Math.hypot(dx, ey - y);
    if (!length) continue;
    const seg = { x, y, dx, dy: ey - y, length, start };
    const left = Math.min(x, ex), right = Math.max(x, ex), top = Math.min(y, ey), bottom = Math.max(y, ey);
    const tolerance = THIN_M * kAtY((y + ey) / 2, WORLD_ANCHOR);
    for (const other of grid.box(left - tolerance, top - tolerance, right + tolerance, bottom + tolerance)) {
      if (length >= other.length) overlap(seg, other, tolerance, spans);
      else overlap(other, seg, tolerance, spans);
    }
    grid.add(seg, left, top, right, bottom);
    start += length;
    x = ex;
    y = ey;
  }
  const merged: Interval[] = [];
  for (const span of spans.sort((a, b) => a[0] - b[0])) {
    const last = merged[merged.length - 1];
    // Projection roundoff at a shared vertex must not leave a sliver between passes.
    if (last && span[0] <= last[1] + EPS) last[1] = Math.max(last[1], span[1]);
    else merged.push(span);
  }
  cache.set(route, merged);
  return merged;
}

/** Queries along one route arrive in increasing distance order. */
export function routeWay(line: { oneWay: boolean; route: number[] }) {
  const both = line.oneWay ? twoWayIntervals(line.route) : null;
  let i = 0;
  return (s: number): 1 | 3 => {
    if (!both) return 3;
    while (i < both.length && both[i][1] < s) i++;
    return i < both.length && both[i][0] <= s ? 3 : 1;
  };
}

/** Profit stops and retrace boundaries can coincide. Keep the original distances for ferry dashes. */
export function splitRoute(seg: Float32Array, cum: Float64Array, start: number, end: number, run: number,
  stops: number[], both: readonly Interval[], emit: (x: number, y: number, u: number, v: number, from: number) => void) {
  let j = 1, k = 0;
  for (let i = start; i < end; i++) {
    const x = seg[i * 4], y = seg[i * 4 + 1], u = seg[i * 4 + 2], v = seg[i * 4 + 3];
    const s = cum[i], t = i + 1 < end ? cum[i + 1] : run;
    let from = s, ax = x, ay = y;
    for (;;) {
      const stop = j < stops.length - 1 ? stops[j] : Infinity;
      const boundary = k < both.length * 2 ? both[k >> 1][k & 1] : Infinity;
      const cut = Math.min(stop, boundary);
      if (cut >= t - EPS) break;
      if (cut === stop) j++;
      if (cut === boundary) k++;
      if (cut <= from + EPS) continue;
      const f = (cut - s) / (t - s);
      const bx = x + f * (u - x), by = y + f * (v - y);
      emit(ax, ay, bx, by, from);
      ax = bx;
      ay = by;
      from = cut;
    }
    emit(ax, ay, u, v, from);
  }
}
