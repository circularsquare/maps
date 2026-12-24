// Exact metropolitan footprints, including islands and excluded enclaves, with GeoJSON winding
// (`cityGeometry`), and the zones' outlines with each shared border drawn once (`OutlineEdges`).
import type { Feature, FeatureCollection, MultiLineString, MultiPolygon, Polygon, Position } from "geojson";

function ring(points: Position[], ccw: boolean): Position[] {
  const area = points.slice(1).reduce((sum, p, i) => sum + points[i][0] * p[1] - p[0] * points[i][1], 0);
  return (area > 0) === ccw ? points : [...points].reverse();
}

export function cityGeometry(boundary: FeatureCollection<Polygon | MultiPolygon>): MultiPolygon {
  return {
    type: "MultiPolygon",
    coordinates: boundary.features.flatMap(({ geometry }) =>
      geometry.type === "Polygon" ? [geometry.coordinates] : geometry.coordinates
    ).map(p => p.map((r, i) => ring(r, i === 0))),
  };
}

/** A vertex as one number, on a grid of about a metre: neighbouring zones' shared borders repeat
 * the same vertices (T-799). */
const vertex = (p: Position) => Math.round((p[0] + 180) * 1e5) * 33554432 + Math.round((p[1] + 90) * 1e5);
const PAIR_SPAN = 2 ** 26;

/** The zones' outlines with each shared border drawn once (T-799): a border two zones both hold
 * belongs to the first zone added, so it is one line at one weight, like an outer edge. A border the
 * focused zone holds is left out entirely, since the focus layers draw it. */
export class OutlineEdges {
  /** each segment's holders, by its code: the first zone to hold it, or every zone, in the order
   * they were added */
  private holders = new Map<number | string, string | string[]>();
  /** each vertex's number in the pair codes, while a zone held uses it: a small device adds and
   * removes zones as the view moves (T-2794), so the numbers of vertices no zone uses are given back */
  private vertexIds = new Map<number, number>();
  private vertexOf = new Float64Array(1024);
  /** per number, the segment ends of the zones held that use it */
  private uses = new Int32Array(1024);
  private nIds = 0;
  private freeIds: number[] = [];
  private zones = new Map<string, { ring: Position[]; keys: (number | string)[] }[]>();
  /** T-1026: each zone's feature as last drawn (null: none), kept while its borders' holders and the
   * focus stay, so a redraw rebuilds only what changed and the source gets the same objects back */
  private drawn = new Map<string, Feature<MultiLineString> | null>();
  private drawnFocus = "";

  get size() { return this.zones.size; }

  has(id: string) { return this.zones.has(id); }

  private vid(v: number) {
    let id = this.vertexIds.get(v);
    if (id !== undefined) return id;
    id = this.freeIds.pop();
    if (id === undefined) {
      if (this.nIds >= PAIR_SPAN) return undefined;
      if (this.nIds === this.uses.length) {
        const uses = new Int32Array(this.nIds * 2), of = new Float64Array(this.nIds * 2);
        uses.set(this.uses);
        of.set(this.vertexOf);
        this.uses = uses;
        this.vertexOf = of;
      }
      id = this.nIds++;
    }
    this.vertexIds.set(v, id);
    this.vertexOf[id] = v;
    return id;
  }

  /** a segment of a zone taken out: its vertices' numbers go back once no segment uses them */
  private release(key: number | string) {
    if (typeof key === "string") return;
    for (const id of [Math.floor(key / PAIR_SPAN), key % PAIR_SPAN]) {
      if (--this.uses[id] === 0) {
        this.vertexIds.delete(this.vertexOf[id]);
        this.freeIds.push(id);
      }
    }
  }

  /** the zones sharing a border with these keys redraw */
  private touch(keys: (number | string)[]) {
    for (const key of keys) {
      const held = this.holders.get(key);
      if (Array.isArray(held)) for (const h of held) this.drawn.delete(h);
      else if (held !== undefined) this.drawn.delete(held);
    }
  }

  add(id: string, city: MultiPolygon) {
    if (this.zones.has(id)) return;
    const rings = city.coordinates.flat().map((ring) => {
      const keys: (number | string)[] = new Array(Math.max(0, ring.length - 1));
      for (let i = 1; i < ring.length; i++) {
        const a = vertex(ring[i - 1]), b = vertex(ring[i]);
        const ia = this.vid(a), ib = this.vid(b);
        let key: number | string;
        if (ia === undefined || ib === undefined) key = a < b ? `${a}:${b}` : `${b}:${a}`;
        else {
          key = ia < ib ? ia * PAIR_SPAN + ib : ib * PAIR_SPAN + ia;
          this.uses[ia]++;
          this.uses[ib]++;
        }
        keys[i - 1] = key;
        const held = this.holders.get(key);
        if (held === undefined) this.holders.set(key, id);
        else if (Array.isArray(held)) {
          for (const h of held) this.drawn.delete(h);
          held.push(id);
        } else {
          this.drawn.delete(held);
          this.holders.set(key, [held, id]);
        }
      }
      return { ring, keys };
    });
    this.zones.set(id, rings);
    this.drawn.delete(id);
  }

  /** Takes a zone's outline back out (T-800: its coarse one, when its own arrives). */
  remove(id: string) {
    const rings = this.zones.get(id);
    if (!rings) return;
    for (const { keys } of rings) this.touch(keys);
    for (const { keys } of rings) {
      for (const key of keys) {
        this.release(key);
        const held = this.holders.get(key);
        if (held === id) this.holders.delete(key);
        else if (Array.isArray(held)) {
          const rest = held.filter((h) => h !== id);
          if (rest.length > 1) this.holders.set(key, rest);
          else if (rest.length) this.holders.set(key, rest[0]);
          else this.holders.delete(key);
        }
      }
    }
    this.zones.delete(id);
  }

  /** One feature per zone in `only` (T-871: those near the view) with the lines it draws (property `id`),
   * none for `focused`. */
  lines(focused: string, only: Set<string>): FeatureCollection<MultiLineString> {
    if (focused !== this.drawnFocus) {
      // the borders the focus leaves out are those it holds
      for (const id of [this.drawnFocus, focused]) for (const { keys } of this.zones.get(id) ?? []) this.touch(keys);
      this.drawnFocus = focused;
    }
    const features: Feature<MultiLineString>[] = [];
    for (const [id, rings] of this.zones) {
      if (id === focused || !only.has(id)) continue;
      let f = this.drawn.get(id);
      if (f === undefined) this.drawn.set(id, (f = this.zoneLines(id, rings, focused)));
      if (f) features.push(f);
    }
    return { type: "FeatureCollection", features };
  }

  private zoneLines(id: string, rings: { ring: Position[]; keys: (number | string)[] }[], focused: string): Feature<MultiLineString> | null {
    const coordinates: Position[][] = [];
    for (const { ring, keys } of rings) {
      const drawn = keys.map((key) => {
        const held = this.holders.get(key);
        return typeof held === "string" ? held === id : held![0] === id && !held!.includes(focused);
      });
      const start = drawn.indexOf(false);
      if (start < 0) { coordinates.push(ring); continue; }
      // begin just after a gap, so a run that crosses the ring's seam stays one line
      const n = keys.length;
      let line: Position[] = [];
      for (let k = 1; k <= n; k++) {
        const i = (start + k) % n;
        if (drawn[i]) {
          if (!line.length) line.push(ring[i]);
          line.push(ring[i + 1]);
        } else if (line.length) {
          coordinates.push(line);
          line = [];
        }
      }
      if (line.length) coordinates.push(line);
    }
    return coordinates.length ? { type: "Feature", properties: { id }, geometry: { type: "MultiLineString", coordinates } } : null;
  }
}
