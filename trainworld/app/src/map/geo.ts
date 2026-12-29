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
  /** For a view over 180: places are held the short way round from the anchor, where any other holds them at their
   * longitude from -180 to 180. Where the network is cut elsewhere, for every view. */
  round: boolean;
  /** The longitude the network is cut at, the track model's seam (docs/world.md "The seam"): -180 but for one with track over
   * 180, which `WORLD_ANCHOR` holds from there eastward. */
  cut: number;
}

function mercY(lat: number) {
  const s = Math.sin(lat * RAD);
  return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
}

export function makeAnchor(lng: number, lat: number, version: number, round = false, cut = -180): Anchor {
  return { lng, lat, merc: [(lng + 180) / 360, mercY(lat)], version, round, cut };
}

/** Local units from a place `x` east of anchor `a` to where `a` holds it. */
const toHeld = (x: number, a: Anchor) =>
  a.round ? -EARTH_C * Math.round(x / EARTH_C) : a.cut === -180 ? 0 : -EARTH_C * Math.floor(a.merc[0] + x / EARTH_C - (a.cut + 180) / 360);

/** Layout measures from the equator so its distances and cache keys survive a camera move. World units: the clock worker keeps
 * the network in them, cut where the track model has it cut, so that every piece is whole in them (`cutWorld`). */
export let WORLD_ANCHOR = makeAnchor(0, 0, 0);
/** The world units from now on are of a network cut at `cut`. */
export function cutWorld(cut: number) {
  WORLD_ANCHOR = makeAnchor(0, 0, 0, false, cut);
}
/** In the clock worker: a draw anchor for the network in hand. One cut elsewhere than at 180 is always held round it. */
export const netAnchor = (lng: number, lat: number, version: number, round = false): Anchor =>
  makeAnchor(lng, lat, version, round || WORLD_ANCHOR.cut !== -180, WORLD_ANCHOR.cut);

/** What a map shows, as degrees west, south, east, north, `pad` more each way. Over 180 a side runs on past it: compare
 * with `boxHolds` and `boxesMeet` (game/frame.ts). */
export function viewBox(map: Pick<MlMap, "getBounds">, pad = 0): [number, number, number, number] {
  const b = map.getBounds();
  return [b.getWest() - pad, b.getSouth() - pad, b.getEast() + pad, b.getNorth() + pad];
}

/** The middle, mercator x, of a flat view from `x0` to `x1` that is over 180 and narrower than the world; null for any
 * other (docs/world.md "Over 180"). */
export const middleOver180 = (x0: number, x1: number): number | null => (x1 - x0 < 1 && (x0 < 0 || x1 > 1) ? (x0 + x1) / 2 : null);
/** How many worlds east of itself such a view shows a place at mercator x: nearest its middle. Any other view leaves it
 * where it is, so a line right round the world from the view isn't torn there. */
export const worldsEast = (mid: number | null, mx: number): number => (mid === null ? 0 : Math.round(mid - mx));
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

/** World units to local ones. Every `each` numbers of `w` are held together (`Anchor.round`), so that nothing drawn in one
 * piece is torn. */
export function writeLocal(d: Float32Array, offset: number, w: ArrayLike<number>, stride: number, at = anchor(), width = stride, each = Infinity) {
  const [ax, dy] = anchorShift(WORLD_ANCHOR, at);
  let dx = ax, next = 0;
  for (let k = 0; k < w.length; k += stride, offset += width) {
    if (k === next) dx = ax + toHeld(w[k] + ax, at), next += each;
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

export function worldToLocal(w: Float64Array, at = anchor(), stride = 3, each = Infinity): Float32Array {
  const d = new Float32Array(w.length);
  writeLocal(d, 0, w, stride, at, stride, each);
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

/** A view narrower than this, degrees, is taken to reach half its width past its sides, so that the network is held round
 * 180 by the time a drag gets there. A wider one would post the network again and again while it is zoomed or dragged. */
const AHEAD_DEG = 40;

/** Where the anchor should go for a view centred at (lng, lat) at `zoom`, `width` degrees wide, or null to stay at `a`.
 * `moving`: only where a narrow view comes to 180. A network cut elsewhere (`Anchor.cut`) is held round every anchor, and for
 * a view as wide as the world round longitude 0, so at -180 to 180 as any other. */
export function anchorWanted(lng: number, lat: number, zoom: number, a: Anchor, width = 0, moving = false): Pick<Anchor, "lng" | "lat" | "round"> | null {
  const grid = anchorGrid(lng, lat);
  if (!grid) return null;
  const turnTo = (d: number) => Math.abs(d - 360 * Math.round(d / 360)), ahead = width < AHEAD_DEG;
  const cut = a.cut !== -180;
  if (cut && width >= 360) return moving || (a.round && a.lng === 0) ? null : { lng: 0, lat: grid[1], round: true };
  const round = cut || (width < 360 && turnTo(lng - 180) < (ahead ? width : width / 2));
  const holds = a.round ? width < 360 && turnTo(lng - a.lng) + width / 2 <= 180 : !round;
  const to = { lng: grid[0], lat: grid[1], round };
  if (to.lng === a.lng && to.lat === a.lat && round === a.round) return null;
  if (!holds) return moving && (a.round || !ahead) ? null : to;
  if (moving) return null;
  if (Math.hypot(...toLocal(lng, lat, a)) * pxPerUnitAt(zoom) <= ANCHOR_REACH_PX) return null;
  if (greatCircleM(lng, lat, a.lng, a.lat) <= ANCHOR_REACH_M) return null;
  return to;
}

/** Longitudes for a box round places of the drawn network, held from where it is cut open eastward (docs/world.md "The seam"). */
export const fromCut = (lng: number[], a: Anchor = current): number[] => (a.cut === -180 ? lng : lng.map((l) => (l < a.cut ? l + 360 : l)));
/** An anchor the page asked for, as the clock worker takes it: null for one overtaken by an anchor of the worker's own. `ahead`:
 * how many versions `held` is past the last the page can have known, one for each time the cut moved since; what it asks for
 * then is still where the view is. */
export function askedAnchor(to: Pick<Anchor, "lng" | "lat" | "version" | "round">, held: Anchor, ahead: number): Anchor | null {
  return to.version > held.version - ahead ? netAnchor(to.lng, to.lat, Math.max(to.version, held.version + 1), to.round) : null;
}
/** Longitudes of places one after the other along a line, each the short way from the last, so past 180 where the line is. */
export const alongLine = (lng: readonly number[]): number[] => lng.reduce<number[]>((out, l) => (out.push(out.length ? lonOn(l, out[out.length - 1]) : l), out), []);
const lonOn = (l: number, by: number) => l + 360 * Math.round((by - l) / 360);
/** A step east in world or local units, the short way round. */
export const eastStep = (dx: number): number => dx - EARTH_C * Math.round(dx / EARTH_C);
/** The local x of the west edge of the world as anchor `a` holds it; the east one is EARTH_C on. */
export const westEdge = (a: Anchor = current): number => (a.round ? -EARTH_C / 2 : ((a.cut + 180) / 360 - a.merc[0]) * EARTH_C);
/** Where a leg from local (x0, y0) to (x1, y1) leaves the world as anchor `a` holds it and where it comes back in, or null
 * for one that stays inside. A ferry's points are held one by one, so a leg over that edge is drawn in two pieces. */
export function tornAt(x0: number, y0: number, x1: number, y1: number, a: Anchor = current): { out: number; back: number; y: number } | null {
  const dx = x1 - x0;
  if (Math.abs(dx) <= EARTH_C / 2) return null;
  const west = westEdge(a), east = west + EARTH_C;
  const [out, back] = dx < 0 ? [east, west] : [west, east], step = eastStep(dx);
  return { out, back, y: step ? y0 + ((out - x0) / step) * (y1 - y0) : y0 };
}

/** lng/lat -> local units */
export function toLocal(lng: number, lat: number, a: Anchor = current): [number, number] {
  return mercToLocal((lng + 180) / 360, mercY(lat), a);
}
export function mercToLocal(mx: number, my: number, a: Anchor = current): [number, number] {
  const x = (mx - a.merc[0]) * EARTH_C;
  return [x + toHeld(x, a), (my - a.merc[1]) * EARTH_C];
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
  return [(a.round || a.cut !== -180 ? mx - Math.floor(mx) : mx) * 360 - 180, lat];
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
 * `from`'s units, near `x` there, to get `to`'s. */
export function anchorShift(from: Anchor, to: Anchor, x = 0): [number, number] {
  const dx = (from.merc[0] - to.merc[0]) * EARTH_C;
  const held = to.round || to.cut !== -180 ? toHeld(x + dx, to) : from.round || from.cut !== -180 ? -EARTH_C * Math.floor(from.merc[0] + x / EARTH_C) : 0;
  return [dx + held, (from.merc[1] - to.merc[1]) * EARTH_C];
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
