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

/** Ground metres, flat approximation (equirectangular at the mid latitude). */
export function metresBetween(lng0: number, lat0: number, lng1: number, lat1: number): number {
  const dy = (lat1 - lat0) * RAD, dx = (lng1 - lng0) * RAD * Math.cos((lat0 + lat1) * RAD / 2);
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
