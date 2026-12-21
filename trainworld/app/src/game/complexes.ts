// The simulation assigns group numbers. Removing a join still needs pair distances.
import type { StationId, StationInput } from "./types";

/** Platforms (centre lines) closer than this are one complex, m. DECISIONS 2026-10-12. */
export const PLATFORM_GAP_M = 50;
/** Kept equal to the demand kernel's `station_merge_m`. */
export const DEMAND_MERGE_M = 100;
/** The player can link stations whose centres are at most this far apart, m (T-197). */
export const LINK_MAX_M = 1000;
/** Platforms (centre lines) this close have boxes that touch or overlap, m: a box is about 16 m
 * wide on the ground (stationGeometry.ts BOX_WIDTH_ZOOM). Members of a complex further apart are
 * drawn joined by a passage (T-1859). */
export const BOX_TOUCH_M = 16;

type Geo = Pick<StationInput, "id" | "x" | "y" | "heading" | "length" | "line">;

/** A station's platform as offsets from its node (x, y pairs, world units): its `line`, or the
 * straight segment of its length along its heading. */
export function platformOffsets(s: Geo, k: number): ArrayLike<number> {
  if (s.line && s.line.length >= 4) return s.line;
  const h = Math.max(0, s.length) / 2 * k, dx = Math.cos(s.heading) * h, dy = Math.sin(s.heading) * h;
  return [-dx, -dy, dx, dy];
}

/** Whether two stations are linked by distance: centres within DEMAND_MERGE_M, or platforms within
 * PLATFORM_GAP_M along their drawn lines. `kk` is world units per ground metre. */
export function nearEnough(a: { x: number; y: number }, pa: ArrayLike<number>, b: { x: number; y: number }, pb: ArrayLike<number>, kk: number): boolean {
  return Math.hypot(a.x - b.x, a.y - b.y) <= DEMAND_MERGE_M * kk ||
    polylineGap(a.x, a.y, pa, b.x, b.y, pb) <= PLATFORM_GAP_M * kk;
}

/** The farthest a platform's offsets reach from its node. */
export function offsetsReach(p: ArrayLike<number>): number {
  let r = 0;
  for (let i = 0; i + 1 < p.length; i += 2) r = Math.max(r, Math.hypot(p[i], p[i + 1]));
  return r;
}

/** Shortest distance between two polylines given as offsets (x, y pairs) from (ax, ay) and (bx, by). */
export function polylineGap(ax: number, ay: number, a: ArrayLike<number>, bx: number, by: number, b: ArrayLike<number>): number {
  const na = Math.max(1, a.length / 2 - 1), nb = Math.max(1, b.length / 2 - 1);
  let best = Infinity;
  for (let i = 0; i < na; i++) {
    const i1 = a.length > 2 ? i + 1 : i;
    const p0x = ax + a[i * 2], p0y = ay + a[i * 2 + 1], p1x = ax + a[i1 * 2], p1y = ay + a[i1 * 2 + 1];
    for (let j = 0; j < nb; j++) {
      const j1 = b.length > 2 ? j + 1 : j;
      const d = segmentGap(p0x, p0y, p1x, p1y, bx + b[j * 2], by + b[j * 2 + 1], bx + b[j1 * 2], by + b[j1 * 2 + 1]);
      if (d < best) best = d;
    }
  }
  return best;
}

export interface Complexes {
  /** Both maps of a `GroupIndex`'s handle are the builder's own, changed in place by its later patches: an old handle
   * reads the newest answers, so compare handles by identity or use `complexChanges`, never read old values from one. */
  /** station id -> its complex's number: the node number of its first station */
  of: ReadonlyMap<StationId, number>;
  /** per complex number, its stations' ids in node order (never changed once handed out) */
  members: ReadonlyMap<number, StationId[]>;
}

/** Shortest distance between segments p0-p1 and q0-q1. */
export function segmentGap(p0x: number, p0y: number, p1x: number, p1y: number, q0x: number, q0y: number, q1x: number, q1y: number): number {
  const ux = p1x - p0x, uy = p1y - p0y, vx = q1x - q0x, vy = q1y - q0y, wx = p0x - q0x, wy = p0y - q0y;
  const a = ux * ux + uy * uy, b = ux * vx + uy * vy, c = vx * vx + vy * vy, d = ux * wx + uy * wy, e = vx * wx + vy * wy;
  const den = a * c - b * b;
  let s = 0, t = 0;
  if (a < 1e-12 && c < 1e-12) return Math.hypot(wx, wy);
  if (a < 1e-12) t = Math.max(0, Math.min(1, e / c));
  else if (c < 1e-12) s = Math.max(0, Math.min(1, -d / a));
  else {
    s = den > 1e-9 * a * c ? Math.max(0, Math.min(1, (b * e - c * d) / den)) : 0;
    t = (b * s + e) / c;
    if (t < 0) { t = 0; s = Math.max(0, Math.min(1, -d / a)); }
    else if (t > 1) { t = 1; s = Math.max(0, Math.min(1, (b - d) / a)); }
  }
  return Math.hypot(wx + s * ux - t * vx, wy + s * uy - t * vy);
}

/** T-4048: a station pair's key in a set of pairs, whichever way round. */
export const pairKey = (a: StationId, b: StationId): string => (a < b ? `${a}|${b}` : `${b}|${a}`);

/** what each handle's update changed: the stations worked out again and those gone, by handle number */
interface Book { next: number; ids: Map<number, ReadonlySet<StationId>> }
/** how many updates back `complexChanges` can say what changed */
const LOG_MAX = 64;
const meta = new WeakMap<Complexes, { book: Book; seq: number }>();
const NONE: ReadonlySet<StationId> = new Set();

/** The stations whose complex (or its number, or its members) may differ from `from` to `to`, when both are handles of
 * one builder at most LOG_MAX updates apart (else null: compare whole). */
export function complexChanges(from: Complexes | null, to: Complexes): ReadonlySet<StationId> | null {
  if (from === to) return NONE;
  const a = from ? meta.get(from) : undefined, b = meta.get(to);
  if (!a || !b || a.book !== b.book || a.seq > b.seq) return null;
  if (b.seq === a.seq + 1) return b.book.ids.get(b.seq) ?? null;
  const out = new Set<StationId>();
  for (let s = a.seq + 1; s <= b.seq; s++) {
    const ids = b.book.ids.get(s);
    if (!ids) return null;
    for (const id of ids) out.add(id);
  }
  return out;
}

type GroupRow = Pick<StationInput, "id" | "complex" | "dots">;

export class GroupIndex {
  private of = new Map<StationId, number>();
  private members = new Map<number, StationId[]>();
  private book: Book = { next: 0, ids: new Map() };
  private out = this.hand(NONE);

  constructor(private field: "complex" | "dots") {}

  update(stations: readonly GroupRow[]): Complexes {
    const changes = new Map<StationId, GroupRow | undefined>(stations.map(r => [r.id, r] as const));
    for (const id of this.of.keys()) if (!changes.has(id)) changes.set(id, undefined);
    return this.patch(changes);
  }

  patch(changes: Iterable<readonly [StationId, GroupRow | null | undefined]>): Complexes {
    const touched = new Map<number, Set<StationId>>(), ids = new Set<StationId>();
    const group = (c: number) => {
      let m = touched.get(c);
      if (!m) touched.set(c, m = new Set(this.members.get(c)));
      return m;
    };
    for (const [id, row] of changes) {
      const prev = this.of.get(id), next = row ? row[this.field] ?? Number(id) : undefined;
      if (prev === next) continue;
      if (prev !== undefined) group(prev).delete(id);
      if (next === undefined) this.of.delete(id);
      else { group(next).add(id); this.of.set(id, next); }
      ids.add(id);
    }
    if (!ids.size) return this.out;
    for (const [c, m] of touched) {
      for (const id of m) ids.add(id);
      if (m.size) this.members.set(c, [...m].sort((a, b) => Number(a) - Number(b)));
      else this.members.delete(c);
    }
    return (this.out = this.hand(ids));
  }

  /** A new handle on the maps, with what this update changed for `complexChanges`. */
  private hand(ids: ReadonlySet<StationId>): Complexes {
    const out: Complexes = { of: this.of, members: this.members }, book = this.book, seq = book.next++;
    if (seq > 0) {
      book.ids.set(seq, ids);
      book.ids.delete(seq - LOG_MAX);
    }
    meta.set(out, { book, seq });
    return out;
  }
}

/** The stations in `id`'s complex, itself included (just [id] for a station on its own). */
export function membersOf(c: Complexes, id: StationId): StationId[] {
  const k = c.of.get(id);
  return (k === undefined ? undefined : c.members.get(k)) ?? [id];
}
