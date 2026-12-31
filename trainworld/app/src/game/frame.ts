// Demand packs and the market use equirectangular frames at their own origins.
// World Mercator ignores the home origin. Plane metres per ground metre are cosh(y / R).
// Track lengths already account for this scale.
export const MERC_FRAME_KIND = 2;
export type FrameKind = "equirect" | "merc";
export interface FrameSpec { kind: FrameKind; lon: number; lat: number }
export interface Frame extends FrameSpec {
  /** plane metres to [lon, lat] in degrees */
  toLonLat(x: number, y: number): [number, number];
  /** [lon, lat] in degrees to plane metres */
  fromLonLat(lon: number, lat: number): [number, number];
  /** How much longer a metre on the ground is drawn at a latitude (east-west, north-south). */
  scaleAt(lat: number): [number, number];
}

export const EARTH_R = 6371008.8;
/** Metres a degree of longitude spans at the equator (times cos(lat) elsewhere), and a degree of
 * latitude near mid latitudes: the flat approximation over a few km, where a haversine is too dear. */
export const M_PER_DEG = 111_320;
export const M_PER_DEG_LAT = 110_540;
const RAD = Math.PI / 180;

/** Degrees east from one longitude to another, the short way round. */
export function lonGap(from: number, to: number): number {
  const d = to - from;
  return d > 180 ? d - 360 : d < -180 ? d + 360 : d;
}
export const lonHome = (lon: number): number => lon - 360 * Math.round(lon / 360);
/** The copy of `lon` on `near`'s side of the world. */
export function lonNear(lon: number, near: number): number {
  const d = lon - near;
  return d > 180 ? lon - 360 : d < -180 ? lon + 360 : lon;
}
/** The middle of the narrowest stretch of longitude that holds all of `lons`. */
export function lonMiddle(lons: ArrayLike<number>): number {
  let w = Infinity, e = -Infinity;
  for (let i = 0; i < lons.length; i++) (w = Math.min(w, lons[i])), (e = Math.max(e, lons[i]));
  if (!(e - w > 180)) return (w + e) / 2;
  const v = Float64Array.from(lons).sort();
  let gap = w + 360 - e, from = w;
  for (let i = 1; i < v.length; i++) if (v[i] - v[i - 1] > gap) (gap = v[i] - v[i - 1]), (from = v[i]);
  return lonHome(from + (360 - gap) / 2);
}
/** A box in degrees, west, south, east, north; its east side may run on past 180. */
type LonLatBox = readonly [number, number, number, number] | readonly number[];
/** The copy of `lon` a box may hold. */
export const lonBy = (lon: number, box: LonLatBox): number => lonNear(lon, (box[0] + box[2]) / 2);
/** Whether two stretches of longitude, west to east, share some on any copy of the world. */
export const lonsMeet = (w: number, e: number, w2: number, e2: number): boolean =>
  (w <= e2 && e >= w2) || (w + 360 <= e2 && e + 360 >= w2) || (w - 360 <= e2 && e - 360 >= w2);
/** Whether a box holds a place. */
export const boxHolds = (box: LonLatBox, lon: number, lat: number): boolean => lat >= box[1] && lat <= box[3] && lonsMeet(lon, lon, box[0], box[2]);
/** Metres from a place to a box, 0 inside it: flat, at the place's latitude. */
export function metresToBox(box: LonLatBox, lon: number, lat: number): number {
  const [w, s, e, n] = box, x = lonBy(lon, box);
  return Math.hypot(Math.max(0, w - x, x - e) * (M_PER_DEG * Math.cos((lat * Math.PI) / 180)), Math.max(0, s - lat, lat - n) * M_PER_DEG);
}

/** Whether two boxes meet. */
export const boxesMeet = (a: LonLatBox, b: LonLatBox): boolean => a[1] <= b[3] && a[3] >= b[1] && lonsMeet(a[0], a[2], b[0], b[2]);
/** A step east in world metres (the Mercator frame), the short way round. */
export const worldStep = (dx: number): number => dx - WORLD_M * Math.round(dx / WORLD_M);
const WORLD_M = 2 * Math.PI * EARTH_R;


/** Ground metres, flat approximation (equirectangular at the mid latitude). */
export function metresBetween(lng0: number, lat0: number, lng1: number, lat1: number): number {
  const dy = (lat1 - lat0) * RAD, dx = lonGap(lng0, lng1) * RAD * Math.cos((lat0 + lat1) * RAD / 2);
  return EARTH_R * Math.hypot(dx, dy);
}

/** Great-circle distance, metres. */
export function greatCircleM(lng1: number, lat1: number, lng2: number, lat2: number): number {
  const p1 = lat1 * RAD, p2 = lat2 * RAD;
  const h = Math.sin((p2 - p1) / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(((lng2 - lng1) * RAD) / 2) ** 2;
  return 2 * EARTH_R * Math.asin(Math.min(1, Math.sqrt(h)));
}

const cache = new Map<string, Frame>();

export function makeFrame(spec: FrameSpec): Frame {
  // Mercator has no origin: every "merc" spec is the one frame (callers compare frames by identity).
  const key = spec.kind === "merc" ? "merc" : `${spec.kind}:${spec.lon}:${spec.lat}`;
  let f = cache.get(key);
  if (!f) cache.set(key, (f = spec.kind === "merc" ? merc(spec) : equirect(spec)));
  return f;
}

/** Mercator scale at plane y: plane metres per ground metre. */
export function mercK(y: number): number {
  return Math.cosh(y / EARTH_R);
}

function merc({ lon, lat }: FrameSpec): Frame {
  return {
    kind: "merc", lon, lat,
    toLonLat: (x, y) => [x / (EARTH_R * RAD), Math.atan(Math.sinh(y / EARTH_R)) / RAD],
    fromLonLat: (lon, lat) => {
      let d = lon % 360;
      d = d > 180 ? d - 360 : d < -180 ? d + 360 : d;
      return [EARTH_R * d * RAD, EARTH_R * Math.atanh(Math.sin(lat * RAD))];
    },
    scaleAt: (lat) => { const k = 1 / Math.cos(lat * RAD); return [k, k]; },
  };
}

function equirect({ lon: lon0, lat: lat0 }: FrameSpec): Frame {
  const cos0 = Math.cos(lat0 * RAD);
  return {
    kind: "equirect", lon: lon0, lat: lat0,
    toLonLat: (x, y) => [lon0 + x / (EARTH_R * cos0 * RAD), lat0 + y / (EARTH_R * RAD)],
    fromLonLat: (lon, lat) => [EARTH_R * (lon - lon0) * RAD * cos0, EARTH_R * (lat - lat0) * RAD],
    scaleAt: (lat) => [cos0 / Math.cos(lat * RAD), 1],
  };
}
