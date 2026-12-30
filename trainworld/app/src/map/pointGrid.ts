import { CellLevels } from "./cellIndex";
import type { Overlay } from "./overlay";

const SCRATCH = new Float64Array(6);

/**
 * The pointer in local units, and local units per CSS px with a quarter to spare (T-180), when the
 * camera has no perspective: local units are mercator, so screen position is then an affine
 * function of them, the same scale every way. Null with perspective (the map cannot be pitched
 * now) or no camera; `topSeg` then projects every segment.
 */
export function pointerLocal(ov: Overlay, px: number, py: number): [number, number, number] | null {
  const m = ov.camMatrix;
  if (!m) return null;
  // on the globe (T-033) the camera is affine only near a point: taken round the pointer's own
  // place, close enough for the narrowing within a few slops
  let x0 = 0, y0 = 0;
  if (ov.globe) {
    const at = ov.screenToLocal(px, py);
    if (!at) return null;
    [x0, y0] = at;
  } else if (m[3] !== 0 || m[7] !== 0) return null;
  const L = 1000, p = SCRATCH;
  ov.toScreenInto(x0, y0, p, 0);
  ov.toScreenInto(x0 + L, y0, p, 2);
  ov.toScreenInto(x0, y0 + L, p, 4);
  const a = (p[2] - p[0]) / L, d = (p[3] - p[1]) / L, b = (p[4] - p[0]) / L, e = (p[5] - p[1]) / L;
  const det = a * e - b * d;
  const pxPerUnit = Math.min(Math.hypot(a, d), Math.hypot(b, e));
  if (!det || !Number.isFinite(det) || !(pxPerUnit > 0)) return null;
  const sx = px - p[0], sy = py - p[1];
  return [x0 + (e * sx - b * sy) / det, y0 + (a * sy - d * sx) / det, 1.25 / pxPerUnit];
}

const grids = new WeakMap<Float32Array, CellLevels>();

export function pointLevels(points: Float32Array, stride: number): CellLevels {
  let levels = grids.get(points);
  if (!levels) {
    const count = points.length / stride;
    levels = new CellLevels(() => {
      const boxes = new Float32Array(4 * count);
      for (let i = 0; i < count; i++) {
        boxes[4 * i] = boxes[4 * i + 2] = points[stride * i];
        boxes[4 * i + 1] = boxes[4 * i + 3] = points[stride * i + 1];
      }
      return boxes;
    }, count);
    grids.set(points, levels);
  }
  return levels;
}

/** One cell per point, so sorting restores source order without deduplication. Null keeps the
 * full hit test available while the requested level builds or the reach is unsupported. */
export function pointsNear(points: Float32Array, stride: number, x: number, y: number, reach: number): number[] | null {
  if (!points.length) return [];
  const grid = pointLevels(points, stride).for(reach);
  if (!grid) return null;
  const hits: number[] = [];
  grid.near(x, y, reach, (i) => {
    if (Math.abs(points[i * stride] - x) <= reach && Math.abs(points[i * stride + 1] - y) <= reach) hits.push(i);
  });
  return hits.sort((a, b) => a - b);
}

export function pointsAt(ov: Overlay, points: Float32Array, stride: number, px: number, py: number, radius: number) {
  const at = pointerLocal(ov, px, py);
  return at && pointsNear(points, stride, at[0], at[1], radius * at[2]);
}
