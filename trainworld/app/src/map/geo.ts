// Coordinates. "Local units" are web mercator metres (mercator 0..1 times the earth's
// circumference) relative to the draw anchor; a metre on the ground is `k` local units, where
// k = 1 / cos(lat) (`kAtY`, `kAtLat`). Float32 precision depends on the size of the offset.
//
// The draw anchor follows the view (T-307, docs/world.md "Clock worker, renderer and pick"): when
// the view centre exceeds both the pixel reach and the ground minimum, the anchor moves to
// the nearest grid point so the worker can restore precision near the view. The
// main thread asks the clock worker for the new anchor (workers/clockClient.ts `followView`); the
// worker posts the kept network relative to it, and the main thread switches `anchor()` when that
// post arrives, so the network drawn and every local-unit conversion change together. Caches in
// local units rebuild with the world it comes with, or key on `anchor().version`.
//
// The demand views follow it too (T-317): every disc set (bubbles, a selection's ends, longer
// trips) is built relative to the anchor in force and keeps that anchor with it
// (`DemandOverlay` draws each set with its own anchor's matrix, the hover finders turn the pointer
// into each set's local units), and is rebuilt when `anchor().version` changes (the signal
// `anchorVersion`, map/anchorVersion.ts). Disc sizes use k at the disc (`kAtY`, `kAtLat`).

import type { Map as MlMap } from "maplibre-gl";
import { greatCircleM } from "../game/frame";

export const EARTH_C = 40075016.686;
/** CSS px a local unit spans at `zoom` (512 px tiles). */
export const pxPerUnitAt = (zoom: number) => (512 * 2 ** zoom) / EARTH_C;
/** Local units a CSS px spans at `zoom`. */
export const unitPerPxAt = (zoom: number) => EARTH_C / (512 * 2 ** zoom);
const RAD = Math.PI / 180;

/** A draw anchor: where local units are measured from. `version` 0 is HOME_ANCHOR; each move of
 * the anchor takes the next. */
export interface Anchor {
  lng: number;
  lat: number;
  /** its mercator 0..1 position */
  merc: [number, number];
  version: number;
}

function mercY(lat: number) {
  const s = Math.sin(lat * RAD);
  return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
}

export function makeAnchor(lng: number, lat: number, version: number): Anchor {
  return { lng, lat, merc: [(lng + 180) / 360, mercY(lat)], version };
}

/** Layout measures from the equator so its distances and cache keys survive a camera move. */
export const WORLD_ANCHOR = makeAnchor(0, 0, 0);

/** What a map shows, as degrees west, south, east, north, `pad` more each way. Over 180 a side runs on past it: compare
 * with `boxHolds` and `boxesMeet` (game/frame.ts). */
export function viewBox(map: Pick<MlMap, "getBounds">, pad = 0): [number, number, number, number] {
  const b = map.getBounds();
  return [b.getWest() - pad, b.getSouth() - pad, b.getEast() + pad, b.getNorth() + pad];
}

/** The copies of the world a flat view shows: MapLibre's flat map repeats it east and west (docs/world.md "Over 180"). */
export interface Copies {
  /** how many worlds east each lies, the one nearest the view's middle first */
  at: readonly number[];
  /** the view's middle, mercator x */
  mid: number;
}
export const ONE_COPY: Copies = { at: [0], mid: 0.5 };
/** The copies in a view from mercator x `x0` to `x1`. */
export function copiesIn(x0: number, x1: number): Copies {
  if (!(x1 - x0 < 100)) return ONE_COPY;
  const mid = (x0 + x1) / 2, first = Math.floor(mid), at = [first];
  for (let k = Math.floor(x0); k < x1; k++) if (k !== first) at.push(k);
  return { at, mid };
}
/** How many worlds east of itself a place at mercator x is shown: in the copy nearest the view's middle. A view inside
 * one world leaves it where it is, so a line right round the world from the view isn't torn there. */
export function copyOf(c: Copies, mx: number): number {
  return c.at.length === 1 && c.at[0] === 0 ? 0 : Math.round(c.mid - mx);
}
export type Pts = Float32Array | Float64Array;
export type PointsById = Pick<ReadonlyMap<number, Pts>, "get">;

export function edgeBox(p: Pts): Float64Array {
  let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity;
  for (let j = 0; j + 2 < p.length; j += 3) {
    a = Math.min(a, p[j]); c = Math.max(c, p[j]);
    b = Math.min(b, p[j + 1]); d = Math.max(d, p[j + 1]);
  }
  return Float64Array.of(a, b, c, d);
}

export function writeLocal(d: Float32Array, offset: number, w: ArrayLike<number>, stride: number, at = anchor(), width = stride) {
  const [dx, dy] = anchorShift(WORLD_ANCHOR, at);
  for (let k = 0; k < w.length; k += stride, offset += width) {
    d[offset] = w[k] + dx;
    d[offset + 1] = w[k + 1] + dy;
    for (let j = 2; j < width; j++) d[offset + j] = w[k + j];
  }
}

/** a polyline (x, y pairs) with the points within `tol` of the way between their kept neighbours dropped (Douglas and
 * Peucker), its ends kept */
export function simplifyLine(p: number[], tol: number): number[] {
  const m = p.length / 2;
  if (m <= 2) return p;
  const keep = new Uint8Array(m);
  (keep[0] = 1), (keep[m - 1] = 1);
  const stack = [0, m - 1];
  while (stack.length) {
    const b = stack.pop()!, a = stack.pop()!;
    const ax = p[a * 2], ay = p[a * 2 + 1], dx = p[b * 2] - ax, dy = p[b * 2 + 1] - ay, l2 = dx * dx + dy * dy;
    let worst = -1, wi = -1;
    for (let i = a + 1; i < b; i++) {
      const t = l2 > 0 ? Math.max(0, Math.min(1, ((p[i * 2] - ax) * dx + (p[i * 2 + 1] - ay) * dy) / l2)) : 0;
      const ex = p[i * 2] - ax - dx * t, ey = p[i * 2 + 1] - ay - dy * t, dd = ex * ex + ey * ey;
      if (dd > worst) (worst = dd), (wi = i);
    }
    if (worst > tol * tol) (keep[wi] = 1), stack.push(a, wi, wi, b);
  }
  const out: number[] = [];
  for (let i = 0; i < m; i++) if (keep[i]) out.push(p[i * 2], p[i * 2 + 1]);
  return out;
}

export function worldToLocal(w: Float64Array, at = anchor(), stride = 3): Float32Array {
  const d = new Float32Array(w.length);
  writeLocal(d, 0, w, stride, at);
  return d;
}

export function worldSegments(p: Float64Array, visit: (ax: number, ay: number, bx: number, by: number) => void) {
  for (let k = 0; k + 5 < p.length; k += 3) {
    visit(p[k], p[k + 1], p[k + 3], p[k + 4]);
  }
}

/** New York's anchor, for the first view. */
export const HOME_ANCHOR = makeAnchor(-73.98, 40.73, 0);

let current = HOME_ANCHOR;
/** The anchor local units are measured from now (in a worker: the one it was last told). */
export function anchor(): Anchor {
  return current;
}
export function setAnchor(a: Anchor) {
  current = a;
}

/** A float32 offset rounds by at most 2^-24 of its size, or 1/16 CSS px at this reach. */
const ANCHOR_REACH_PX = 2 ** 20;
/** Keep the minimum reach beyond the grid's half-diagonal so tiny pans can't flip anchors. */
export const ANCHOR_REACH_M = 100_000;
/** Degrees, leaving at most about 80 km of ground to the nearest grid point. */
export const ANCHOR_GRID_DEG = 1;

/** Nearest anchor grid point for (lng, lat), clamped away from the poles, or null for non-finite coords. */
export function anchorGrid(lng: number, lat: number): [number, number] | null {
  if (!Number.isFinite(lng) || !Number.isFinite(lat)) return null;
  const g = ANCHOR_GRID_DEG;
  return [
    Math.max(-180, Math.min(180, Math.round(lng / g) * g)),
    Math.max(-80, Math.min(80, Math.round(lat / g) * g)),
  ];
}

/** Where the anchor should go for a view centred at (lng, lat) at `zoom`, or null to stay at `a`. */
export function anchorWanted(lng: number, lat: number, zoom: number, a: Anchor): [number, number] | null {
  const to = anchorGrid(lng, lat);
  if (!to) return null;
  if (Math.hypot(...toLocal(lng, lat, a)) * pxPerUnitAt(zoom) <= ANCHOR_REACH_PX) return null;
  // near on the ground but over 180, local units are a world away
  if (greatCircleM(lng, lat, a.lng, a.lat) <= ANCHOR_REACH_M && Math.abs(lng - a.lng) < 180) return null;
  return to[0] === a.lng && to[1] === a.lat ? null : to;
}

/** lng/lat -> local units */
export function toLocal(lng: number, lat: number, a: Anchor = current): [number, number] {
  return [((lng + 180) / 360 - a.merc[0]) * EARTH_C, (mercY(lat) - a.merc[1]) * EARTH_C];
}
/** lng/lat -> mercator 0..1, as `toLocal` works it out: `(m - a.merc) * EARTH_C` is `toLocal` to the
 * bit, so positions kept as these move to a new anchor without the lng/lat again (T-1170) */
export function toMerc01(lng: number, lat: number): [number, number] {
  return [(lng + 180) / 360, mercY(lat)];
}

// Use the same conversion as placedAt, including when a run continues from an unanswered edit.
export function samePosition(start: { lng: number; lat: number }, point: { lx: number; ly: number }): boolean {
  const [lng, lat] = toLngLat(point.lx, point.ly);
  return start.lng === lng && start.lat === lat;
}

/** local units -> mercator 0..1 (the input space of MapLibre's mainMatrix) */
export function localToMerc(x: number, y: number, a: Anchor = current): [number, number] {
  return [a.merc[0] + x / EARTH_C, a.merc[1] + y / EARTH_C];
}

/** local units -> lng/lat */
export function toLngLat(x: number, y: number, a: Anchor = current): [number, number] {
  const [mx, my] = localToMerc(x, y, a);
  const lat = (Math.atan(Math.sinh(Math.PI * (1 - 2 * my))) * 180) / Math.PI;
  return [mx * 360 - 180, lat];
}

/** Column-major 4x4: local units of anchor `a` -> mercator 0..1. */
export function localToMercMatrix(a: Anchor = current): number[] {
  return [1 / EARTH_C, 0, 0, 0, 0, 1 / EARTH_C, 0, 0, 0, 0, 1, 0, a.merc[0], a.merc[1], 0, 1];
}

/** The isometric latitude at the anchor, rad: k at local y is cosh(this - y * PSI_PER_UNIT). */
export function anchorPsi(a: Anchor = current): number {
  return 2 * Math.PI * (0.5 - a.merc[1]);
}
export const PSI_PER_UNIT = (2 * Math.PI) / EARTH_C;

/** Local units per metre of ground at local y (mercator's scale, 1 / cos(lat) there). */
export function kAtY(y: number, a: Anchor = current): number {
  return Math.cosh(anchorPsi(a) - y * PSI_PER_UNIT);
}
/** Local units of anchor `to` that a point at (0, 0) of anchor `from` is at: add it to positions in
 * `from`'s units to get `to`'s. */
export function anchorShift(from: Anchor, to: Anchor): [number, number] {
  return [(from.merc[0] - to.merc[0]) * EARTH_C, (from.merc[1] - to.merc[1]) * EARTH_C];
}
/** Local units per metre of ground at a latitude. */
export function kAtLat(lat: number): number {
  return 1 / Math.cos(lat * RAD);
}

/** out = a * b, column-major 4x4, in float64; result as float32 for the GPU. */
export function mul4(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
  return out;
}
