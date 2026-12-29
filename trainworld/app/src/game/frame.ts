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
  /** `fromLonLat` for what lies round the origin, a pack's cells and what is near them: also over 180 from it (sim
   * `Frame::from_lonlat_near`). A place farther off stays where `fromLonLat` has it. */
  fromLonLatNear(lon: number, lat: number): [number, number];
  /** How much longer a metre on the ground is drawn at a latitude (east-west, north-south). */
  scaleAt(lat: number): [number, number];
}

export const EARTH_R = 6371008.8;
/** Metres a degree of longitude spans at the equator (times cos(lat) elsewhere), and a degree of
 * latitude near mid latitudes: the flat approximation over a few km, where a haversine is too dear. */
export const M_PER_DEG = 111_320;
export const M_PER_DEG_LAT = 110_540;
const RAD = Math.PI / 180;

// Longitudes come as -180 to 180 (docs/world.md "Demand packs and the market"); what a zone holds over 180 runs on past it.
/** Degrees east from one longitude to another, the short way round. */
export function lonGap(from: number, to: number): number {
  const d = to - from;
  return d > 180 ? d - 360 : d < -180 ? d + 360 : d;
}
/** The copy of `lon` on `near`'s side of the world. */
export function lonNear(lon: number, near: number): number {
  const d = lon - near;
  return d > 180 ? lon - 360 : d < -180 ? lon + 360 : lon;
}
/** A longitude in -180 to 180, from one that may run on past it any number of times (a ferry's points do, in the sim). */
export const lonHome = (lon: number): number => (Math.abs(lon) <= 180 ? lon : lon - 360 * Math.round(lon / 360));
/** A box in degrees, west, south, east, north; its east side may run on past 180. */
type LonLatBox = readonly [number, number, number, number] | readonly number[];
/** The copy of `lon` a box may hold. */
export const lonBy = (lon: number, box: LonLatBox): number => lonNear(lon, (box[0] + box[2]) / 2);
/** Whether two stretches of longitude, west to east, share some on any copy of the world. */
export const lonsMeet = (w: number, e: number, w2: number, e2: number): boolean =>
  (w <= e2 && e >= w2) || (w + 360 <= e2 && e + 360 >= w2) || (w - 360 <= e2 && e - 360 >= w2);
/** Whether two boxes meet. */
export const boxesMeet = (a: LonLatBox, b: LonLatBox): boolean => a[1] <= b[3] && a[3] >= b[1] && lonsMeet(a[0], a[2], b[0], b[2]);
/** Whether a box holds a place. */
export const boxHolds = (box: LonLatBox, lon: number, lat: number): boolean => lat >= box[1] && lat <= box[3] && lonsMeet(lon, lon, box[0], box[2]);
/** Metres from a place to a box, 0 inside it: flat, at the place's latitude. */
export function metresToBox(box: LonLatBox, lon: number, lat: number): number {
  const [w, s, e, n] = box, x = lonBy(lon, box);
  return Math.hypot(Math.max(0, w - x, x - e) * (M_PER_DEG * Math.cos((lat * Math.PI) / 180)), Math.max(0, s - lat, lat - n) * M_PER_DEG);
}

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

/** A step east in world metres (the Mercator frame), the short way round. */
export const worldStep = (dx: number): number => dx - WORLD_M * Math.round(dx / WORLD_M);
/** The copy of plane x nearest `by`, x itself where that is the nearest. */
export const nearX = (x: number, by: number): number => x - WORLD_M * Math.round((x - by) / WORLD_M);
const WORLD_M = 2 * Math.PI * EARTH_R;

// The track model may cut the world elsewhere than at 180 (docs/world.md "The seam", sim `frame::seam_open`): its x then runs
// on past 180. The clock worker makes map positions of that as it comes, so that no piece is torn, and folds every x it posts
// in metres, so the page never knows of it.
/** sim `frame::WORLD_W` */
const PLANE_W = 40_030_228.884;
/** A stored world x in -180 to 180 (sim `frame::fold`): itself, to the bit, when it is. */
export const foldX = (x: number): number =>
  x >= -PLANE_W / 2 && x <= PLANE_W / 2 ? x : Math.round((x - Math.floor((x + PLANE_W / 2) / PLANE_W) * PLANE_W) * 1000) * 0.001;
/** The points of one thing, x every `stride` numbers of `rows` from `from`, moved whole in place so that the first is folded:
 * one over 180 runs on past it. `stored`: on the model's millimetres, not worked out along a curve. */
export function foldRows<T extends Float64Array | number[]>(rows: T, stride: number, from = 0, to = rows.length, stored = false): T {
  const worlds = from < to ? Math.floor((rows[from] + PLANE_W / 2) / PLANE_W) : 0;
  if (worlds) for (let k = from; k < to; k += stride) {
    const x = rows[k] - worlds * PLANE_W;
    rows[k] = stored ? Math.round(x * 1000) * 0.001 : x;
  }
  return rows;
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
  const fromLonLat = (lon: number, lat: number): [number, number] => {
    let d = lon % 360;
    d = d > 180 ? d - 360 : d < -180 ? d + 360 : d;
    return [EARTH_R * d * RAD, EARTH_R * Math.atanh(Math.sin(lat * RAD))];
  };
  return {
    kind: "merc", lon, lat, fromLonLat, fromLonLatNear: fromLonLat,
    toLonLat: (x, y) => [foldX(x) / (EARTH_R * RAD), Math.atan(Math.sinh(y / EARTH_R)) / RAD],
    scaleAt: (lat) => { const k = 1 / Math.cos(lat * RAD); return [k, k]; },
  };
}

/** How far round from its origin `fromLonLatNear` looks over 180, degrees: more than any pack reaches. */
const NEAR_LON = 45;

function equirect({ lon: lon0, lat: lat0 }: FrameSpec): Frame {
  const cos0 = Math.cos(lat0 * RAD);
  const fromLonLat = (lon: number, lat: number): [number, number] => [EARTH_R * (lon - lon0) * RAD * cos0, EARTH_R * (lat - lat0) * RAD];
  return {
    kind: "equirect", lon: lon0, lat: lat0,
    toLonLat: (x, y) => [lon0 + x / (EARTH_R * cos0 * RAD), lat0 + y / (EARTH_R * RAD)],
    fromLonLat,
    fromLonLatNear: (lon, lat) => fromLonLat(Math.abs(lon - lon0) > 360 - NEAR_LON ? lonNear(lon, lon0) : lon, lat),
    scaleAt: (lat) => [cos0 / Math.cos(lat * RAD), 1],
  };
}
