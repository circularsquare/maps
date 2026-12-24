// T-5907: a clear shape as triangles for the shade's stencil (shadeLayer.ts). Two triangles that share an
// edge share its two corners, and an edge halved for the globe has one middle corner that both sides use,
// so no line can open between them.
import earcut from "earcut";
import type { MultiPolygon } from "geojson";

/** A polygon's rings, the outer one first, as flat lon, lat pairs, open or closed. */
export type Poly = Float64Array[];

export interface ShadeMesh {
  /** the shape's own corner, Mercator 0-1, which `xy` is measured from: floats then hold its edges still at
   * street zooms */
  x: number;
  y: number;
  w: number;
  h: number;
  xy: Float32Array<ArrayBuffer>;
  index: Uint32Array<ArrayBuffer>;
}

/** On the globe no triangle edge is longer than this, Mercator units (about 5.6 degrees of longitude):
 * its chord then stays within a third of a pixel of the sphere at world zoom. */
export const GLOBE_EDGE = 1 / 64;
/** more vertices than a mesh can have, for an edge's key */
const VERTICES = 2 ** 26;

export const polysOf = (g: MultiPolygon): Poly[] => g.coordinates.map((p) => p.map((r) => Float64Array.from(r.flat())));

export function mercator(lon: number, lat: number): [number, number] {
  const s = Math.sin((Math.max(-85.051129, Math.min(85.051129, lat)) * Math.PI) / 180);
  return [(lon + 180) / 360, 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)];
}

/** Adds a ring to `out`, open and in Mercator; false (nothing added) for one that encloses nothing. */
function addRing(ring: Float64Array, out: number[]): boolean {
  const at = out.length;
  for (let i = 0; i < ring.length; i += 2) {
    const [x, y] = mercator(ring[i], ring[i + 1]), n = out.length;
    if (n === at || out[n - 2] !== x || out[n - 1] !== y) out.push(x, y);
  }
  if (out.length - at > 2 && out[at] === out[out.length - 2] && out[at + 1] === out[out.length - 1]) out.length -= 2;
  let area = 0;
  for (let i = at, j = out.length - 2; i < out.length; j = i, i += 2) area += (out[j] - out[at]) * (out[i + 1] - out[at + 1]) - (out[i] - out[at]) * (out[j + 1] - out[at + 1]);
  if (area) return true;
  out.length = at;
  return false;
}

export function shadeMesh(polys: Poly[]): ShadeMesh {
  const at: number[] = [], tris: number[] = [];
  for (const [outer, ...inner] of polys) {
    const ring: number[] = [], holes: number[] = [];
    if (!addRing(outer, ring)) continue;
    for (const r of inner) {
      const start = ring.length / 2;
      if (addRing(r, ring)) holes.push(start);
    }
    const base = at.length / 2;
    for (const t of earcut(ring, holes)) tris.push(base + t);
    for (const v of ring) at.push(v);
  }

  const middles = new Map<number, number>();
  const middle = (a: number, b: number) => {
    const key = Math.min(a, b) * VERTICES + Math.max(a, b);
    let m = middles.get(key);
    if (m === undefined) {
      middles.set(key, (m = at.length / 2));
      at.push((at[2 * a] + at[2 * b]) / 2, (at[2 * a + 1] + at[2 * b + 1]) / 2);
    }
    return m;
  };
  const length2 = (a: number, b: number) => (at[2 * a] - at[2 * b]) ** 2 + (at[2 * a + 1] - at[2 * b + 1]) ** 2;
  const index: number[] = [];
  // a triangle is halved across its longest edge until none is too long, so an edge is split, or not, by its
  // own length alone and both of its triangles agree
  const add = (a: number, b: number, c: number): void => {
    const ab = length2(a, b), bc = length2(b, c), ca = length2(c, a), most = Math.max(ab, bc, ca);
    if (most <= GLOBE_EDGE * GLOBE_EDGE) return void index.push(a, b, c);
    if (most !== ab) return most === bc ? add(b, c, a) : add(c, a, b);
    const m = middle(a, b);
    add(a, m, c);
    add(m, b, c);
  };
  for (let i = 0; i < tris.length; i += 3) add(tris[i], tris[i + 1], tris[i + 2]);

  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < at.length; i += 2) {
    x0 = Math.min(x0, at[i]); x1 = Math.max(x1, at[i]);
    y0 = Math.min(y0, at[i + 1]); y1 = Math.max(y1, at[i + 1]);
  }
  const xy = new Float32Array(at.length);
  for (let i = 0; i < at.length; i += 2) {
    xy[i] = at[i] - x0;
    xy[i + 1] = at[i + 1] - y0;
  }
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0, xy, index: Uint32Array.from(index) };
}
