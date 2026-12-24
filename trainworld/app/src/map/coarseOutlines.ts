// T-800, T-984: each registered zone's coarse outline, split by realm in `packs/outlines/<realm>.json`
// (pipeline/zone_outlines.py, with `packs/outlines.json` as fallback or when every realm is wanted),
// so the map fetches only the shown realms' outlines on startup and adds more as realms open. The
// outlines, the realms' clear shapes (T-1006) and the clock worker's place names (T-1265) share the loaded
// set, the workers as `PackedOutlines` (T-2802).
import type { MultiPolygon } from "geojson";
import { dataUrl } from "../game/dataBase";
import { setOutlineLookup, zonesTouching, ZONE_REACH_M, type CityId } from "../game/cities";
import { M_PER_DEG } from "../game/frame";
import { atZero, cellSays, cellsSayInside, distanceTo, type Footprint } from "../workers/cityReach";
import { patientFetch } from "../workers/patientFetch";

/** `water` (T-1145): each coastal zone's sea, a little into its own land, for the focused zone's shade. `shapes`
 * (T-5907): what the realms' shade leaves clear, by the realms that must all be shown, joined by "+" */
export type OutlineFile = { q: number; zones: Record<string, number[][]>; water?: Record<string, number[][]>; shapes: Record<string, number[][]> };

export type Outlines = ReadonlyMap<string, MultiPolygon>;

/** T-2802, T-4184, T-3160: the file's zones as zigzag varints (one byte for a third of the deltas, two for nearly all
 * the rest: about 4.7 MB where Int32 took 11.8 MB), shared with the workers as a copy: zone `k` (`ids[k]`) has rings
 * `zoneRing[k]` to `zoneRing[k + 1]`, and ring `r` has `ringAt[r + 1] - ringAt[r]` deltas encoded in
 * `bytes[byteAt[r]]` to `bytes[byteAt[r + 1]]`. */
export type PackedOutlines = { q: number; ids: string[]; zoneRing: Uint32Array; ringAt: Uint32Array; byteAt: Uint32Array; bytes: Uint8Array };

function pack(from: Record<string, number[][]> | undefined, q: number): PackedOutlines {
  const ids = Object.keys(from ?? {});
  let rings = 0, size = 0;
  for (const id of ids) for (const r of from![id]) {
    rings++;
    for (let i = 0; i < r.length; i++) {
      // zigzag: 0, -1, 1, -2 ... as 0, 1, 2, 3 ..., every Int32 an unsigned 32-bit number
      const v = r[i] | 0, z = ((v << 1) ^ (v >> 31)) >>> 0;
      size += z < 0x80 ? 1 : z < 0x4000 ? 2 : z < 0x200000 ? 3 : z < 0x10000000 ? 4 : 5;
    }
  }
  const zoneRing = new Uint32Array(ids.length + 1), ringAt = new Uint32Array(rings + 1);
  const byteAt = new Uint32Array(rings + 1), bytes = new Uint8Array(size);
  let ri = 0, at = 0, o = 0;
  ids.forEach((id, k) => {
    zoneRing[k] = ri;
    for (const r of from![id]) {
      ringAt[ri] = at;
      byteAt[ri] = o;
      for (let i = 0; i < r.length; i++) {
        const v = r[i] | 0;
        let z = ((v << 1) ^ (v >> 31)) >>> 0;
        while (z >= 0x80) (bytes[o++] = (z & 0x7f) | 0x80), (z >>>= 7);
        bytes[o++] = z;
      }
      at += r.length;
      ri++;
    }
  });
  zoneRing[ids.length] = ri;
  ringAt[rings] = at;
  byteAt[rings] = o;
  return { q, ids, zoneRing, ringAt, byteAt, bytes };
}

/** Merge newly fetched realm outlines into the loaded `PackedOutlines`, skipping any zone already present. */
function mergePacked(base: PackedOutlines | null, add: PackedOutlines): PackedOutlines {
  if (!base || !base.ids.length) return add;
  if (!add.ids.length) return base;
  const have = new Set(base.ids);
  const keep: number[] = [];
  let addRings = 0, addBytes = 0;
  for (let k = 0; k < add.ids.length; k++) {
    if (have.has(add.ids[k])) continue;
    keep.push(k);
    const r0 = add.zoneRing[k], r1 = add.zoneRing[k + 1];
    addRings += r1 - r0;
    addBytes += add.byteAt[r1] - add.byteAt[r0];
  }
  if (!keep.length) return base;
  const baseZones = base.ids.length, baseRings = base.zoneRing[baseZones];
  const ids = [...base.ids, ...keep.map((k) => add.ids[k])];
  const zoneRing = new Uint32Array(ids.length + 1);
  zoneRing.set(base.zoneRing);
  const ringAt = new Uint32Array(baseRings + addRings + 1);
  ringAt.set(base.ringAt);
  const byteAt = new Uint32Array(baseRings + addRings + 1);
  byteAt.set(base.byteAt);
  const bytes = new Uint8Array(base.bytes.length + addBytes);
  bytes.set(base.bytes);
  let ri = baseRings, at = base.ringAt[baseRings], o = base.byteAt[baseRings];
  for (let i = 0; i < keep.length; i++) {
    const k = keep[i];
    zoneRing[baseZones + i] = ri;
    for (let r = add.zoneRing[k]; r < add.zoneRing[k + 1]; r++) {
      ringAt[ri] = at;
      byteAt[ri] = o;
      const b0 = add.byteAt[r], b1 = add.byteAt[r + 1];
      bytes.set(add.bytes.subarray(b0, b1), o);
      at += add.ringAt[r + 1] - add.ringAt[r];
      o += b1 - b0;
      ri++;
    }
  }
  zoneRing[ids.length] = ri;
  ringAt[ri] = at;
  byteAt[ri] = o;
  return { q: base.q, ids, zoneRing, ringAt, byteAt, bytes };
}

/** One zone's rings of `p` as a MultiPolygon, each ring closed. */
function polygons(p: PackedOutlines, k: number): MultiPolygon {
  const coordinates: number[][][][] = [];
  for (let r = p.zoneRing[k]; r < p.zoneRing[k + 1]; r++) {
    const d = decodeRing(p, r), ring: number[][] = [];
    for (let i = 0; i < d.length; i += 2) ring.push([d[i], d[i + 1]]);
    ring.push([...ring[0]]);
    coordinates.push([ring]);
  }
  return { type: "MultiPolygon", coordinates };
}

/** One zone's (or one clear shape's) rings in `p`, by its id, as flat lon, lat pairs. */
export function ringsOf(p: PackedOutlines, id: string): Float64Array[] {
  const k = p.ids.indexOf(id), out: Float64Array[] = [];
  if (k >= 0) for (let r = p.zoneRing[k]; r < p.zoneRing[k + 1]; r++) out.push(decodeRing(p, r));
  return out;
}

/** T-2794, T-3491, T-3160: the outlines. Every zone's rings stay as zigzag varints (about 4.8 MB for the whole world,
 * much less with per-realm loading) and become a MultiPolygon when asked for, the last few kept. */
class CompactOutlines implements Outlines {
  private index = new Map<string, number>();
  private recent = new Map<string, MultiPolygon>();
  constructor(private p: PackedOutlines | null) { this.update(p); }
  update(p: PackedOutlines | null) {
    this.p = p;
    this.index.clear();
    this.recent.clear();
    if (p) p.ids.forEach((id, k) => this.index.set(id, k));
  }
  get size() { return this.index.size; }
  has(id: string) { return this.index.has(id); }
  get(id: string) {
    let g = this.recent.get(id);
    if (g) {
      this.recent.delete(id);
      this.recent.set(id, g);
      return g;
    }
    if (!this.p) return undefined;
    const k = this.index.get(id);
    if (k === undefined) return undefined;
    g = polygons(this.p, k);
    this.recent.set(id, g);
    if (this.recent.size > 64) this.recent.delete(this.recent.keys().next().value as string);
    return g;
  }
  keys() { return this.index.keys(); }
  *values(): MapIterator<MultiPolygon> { if (this.p) for (let k = 0; k < this.p.ids.length; k++) yield polygons(this.p, k); }
  *entries(): MapIterator<[string, MultiPolygon]> { if (this.p) for (let k = 0; k < this.p.ids.length; k++) yield [this.p.ids[k], polygons(this.p, k)]; }
  [Symbol.iterator]() { return this.entries(); }
  forEach(f: (g: MultiPolygon, id: string, m: Outlines) => void) { for (const [id, g] of this.entries()) f(g, id, this); }
}

let packedZones: PackedOutlines | null = null;
let packedWater: PackedOutlines | null = null;
let packedShapes: PackedOutlines | null = null;
const zonesView = new CompactOutlines(null);
const loadedRealms = new Set<string>();
const inflight = new Map<string, Promise<void>>();
let allLoaded = false;
let wholeRead: Promise<void> | null = null;
let perRealmFailed = false;
let unavailable = false;
const listeners = new Set<() => void>();

/** Above this many unloaded realms asked for at once (e.g. a world-map start), fetch `outlines.json` in one request. */
const WHOLE_FILE_THRESHOLD = 16;

function notify() {
  for (const fn of [...listeners]) fn();
}

function applyData(doc: OutlineFile, replace: boolean) {
  const z = pack(doc.zones, doc.q);
  const w = pack(doc.water, doc.q);
  const s = pack(doc.shapes, doc.q);
  packedZones = replace ? z : mergePacked(packedZones, z);
  packedWater = replace ? w : mergePacked(packedWater, w);
  packedShapes = replace ? s : mergePacked(packedShapes, s);
  zonesView.update(packedZones);
  placeBy((id) => zonesView.get(id)?.coordinates.flatMap((p) => p.map((r) => Float64Array.from(r.flat()))), replace ? undefined : z.ids);
  notify();
}

/** Subscribe to outline updates (each realm that arrives, the whole file, or unavailability). */
export function onOutlinesUpdate(fn: () => void): () => void {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

/** The zones' outlines loaded so far, or null before any have arrived. */
export const packedOutlinesNow = (): PackedOutlines | null => packedZones;
/** Live map of loaded zones' coarse footprints. */
export const coarseOutlinesNow = (): Outlines => zonesView;
/** The loaded coastal zones' sea (T-1145), and the clear shapes by the realms each needs shown (`OutlineFile.shapes`):
 * only the shade reads them, a shape at a time (`ringsOf`). */
export const packedWaterNow = (): PackedOutlines | null => packedWater;
export const packedShapesNow = (): PackedOutlines | null => packedShapes;
/** True when neither per-realm outlines nor `outlines.json` could be loaded. */
export const outlinesUnavailable = (): boolean => unavailable;

/** T-984: ensure the coarse outlines for `realms` are loaded, fetching `packs/outlines/<realm>.json` for any missing
 * realm (or falling back to `packs/outlines.json` when many realms are wanted at once or split files are absent). */
export function ensureRealmOutlines(realms: Iterable<string>): Promise<void> {
  if (allLoaded || unavailable) return Promise.resolve();
  const missing: string[] = [];
  for (const r of realms) if (r && !loadedRealms.has(r) && !missing.includes(r)) missing.push(r);
  if (!missing.length) return Promise.resolve();
  if (perRealmFailed || missing.length > WHOLE_FILE_THRESHOLD) return loadAllOutlines();
  return Promise.all(missing.map(fetchRealm)).then(() => {});
}

function fetchRealm(realm: string): Promise<void> {
  if (allLoaded || unavailable || loadedRealms.has(realm)) return Promise.resolve();
  let p = inflight.get(realm);
  if (!p) {
    p = (async () => {
      try {
        const doc = await fetchOutlineJson(dataUrl(`outlines/${realm}.json`), true);
        if (doc === null) {
          perRealmFailed = true;
          await loadAllOutlines();
          return;
        }
        loadedRealms.add(realm);
        if (!allLoaded) applyData(doc, false);
      } catch (error) {
        console.warn(`Coarse outlines for realm ${realm} unavailable`, error);
      } finally {
        inflight.delete(realm);
      }
    })();
    inflight.set(realm, p);
  }
  return p;
}

/** Load the whole `packs/outlines.json` (world-map start, Country View, `?opened=all`, or fallback when split files are
 * missing). Safe to call repeatedly. */
export function loadAllOutlines(): Promise<void> {
  if (allLoaded || unavailable) return Promise.resolve();
  if (!wholeRead) {
    wholeRead = (async () => {
      try {
        const doc = await fetchOutlineJson(dataUrl("outlines.json"), false);
        if (!doc) throw new Error("Coarse outlines missing");
        allLoaded = true;
        applyData(doc, true);
      } catch (error) {
        unavailable = true;
        console.warn("Coarse zone outlines unavailable", error);
        notify();
      }
    })();
  }
  return wholeRead;
}

/** T-2802, T-984: every zone's packed outlines (loads `packs/outlines.json` on demand when not all realms are in). */
export function allPackedOutlines(): Promise<PackedOutlines | null> {
  return loadAllOutlines().then(() => packedZones);
}

/** Walk ring `r` of `p` as integer coordinates (x, y) before dividing by `p.q`, with each point's global index `pt`. */
export function forEachRingXY(p: PackedOutlines, r: number, f: (pt: number, x: number, y: number) => void): void {
  const b = p.bytes, end = p.ringAt[r + 1] >> 1;
  let o = p.byteAt[r], x = 0, y = 0;
  for (let pt = p.ringAt[r] >> 1; pt < end; pt++) {
    let z = 0, s = 0, c: number;
    do (c = b[o++]), (z |= (c & 127) << s), (s += 7); while (c & 128);
    x += (z >>> 1) ^ -(z & 1);
    z = 0; s = 0;
    do (c = b[o++]), (z |= (c & 127) << s), (s += 7); while (c & 128);
    y += (z >>> 1) ^ -(z & 1);
    f(pt, x, y);
  }
}

/** Ring `r` of `p` as lon, lat pairs, flat and open. */
export function decodeRing(p: PackedOutlines, r: number): Float64Array {
  const out = new Float64Array(p.ringAt[r + 1] - p.ringAt[r]), b = p.bytes, q = p.q;
  let o = p.byteAt[r], x = 0, y = 0;
  for (let i = 0; i < out.length; i += 2) {
    let z = 0, s = 0, c: number;
    do (c = b[o++]), (z |= (c & 127) << s), (s += 7); while (c & 128);
    x += (z >>> 1) ^ -(z & 1);
    z = 0; s = 0;
    do (c = b[o++]), (z |= (c & 127) << s), (s += 7); while (c & 128);
    y += (z >>> 1) ^ -(z & 1);
    out[i] = x / q;
    out[i + 1] = y / q;
  }
  return out;
}

/** T-2478: the waits before each new try of the file (a server mid-rebuild answers 404 for a minute or
 * two); after the last the page goes on without it */
const RETRY_MS = [1_000, 4_000, 10_000, 30_000, 60_000];

/** Fetch and parse an outline JSON file. When `allowMissing` is true (per-realm files), a 404 or non-JSON
 * response (e.g. a dev server's SPA fallback) returns null at once so the caller can fall back to `outlines.json`.
 * So does any file without zones or clear shapes: without the shapes the shade would cover the whole world, and
 * asking again brings the same file. */
async function fetchOutlineJson(url: string, allowMissing: boolean): Promise<OutlineFile | null> {
  for (let k = 0; ; k++) {
    try {
      const r = await patientFetch(url);
      if (!r.ok) {
        if (allowMissing && r.status === 404) return null;
        throw new Error(`${r.status} ${r.url}`);
      }
      const text = await r.text();
      let parsed: unknown;
      try {
        parsed = JSON.parse(text);
      } catch (e) {
        if (allowMissing) return null;
        throw e;
      }
      if (!parsed || typeof parsed !== "object" || !("zones" in parsed) || !("shapes" in parsed)) return null;
      return parsed as OutlineFile;
    } catch (error) {
      if (k >= RETRY_MS.length) throw error;
      await new Promise((r) => setTimeout(r, RETRY_MS[k]));
    }
  }
}

/** T-1265: name places by the outlines (game/cities.ts `cityWithin`): the zone whose outline holds the
 * place, else the one whose outline is nearest within `ZONE_REACH_M`, else null. `rings` gives a
 * zone's rings as flat lon, lat pairs; each becomes a footprint when a place near it is first asked. */
function placeBy(rings: (id: string) => Float64Array[] | undefined, ids?: readonly string[]) {
  const fps = new Map<string, Footprint | null>();
  const fp = (id: CityId): Footprint | null => {
    let f = fps.get(id);
    if (f !== undefined) return f;
    const rs = rings(id);
    f = null;
    if (rs?.length) {
      const bbox: Footprint["bbox"] = [Infinity, Infinity, -Infinity, -Infinity];
      for (const r of rs) for (let k = 0; k < r.length; k += 2) {
        bbox[0] = Math.min(bbox[0], r[k]); bbox[1] = Math.min(bbox[1], r[k + 1]);
        bbox[2] = Math.max(bbox[2], r[k]); bbox[3] = Math.max(bbox[3], r[k + 1]);
      }
      f = { id, rings: rs, bbox };
    }
    fps.set(id, f);
    return f;
  };
  setOutlineLookup((lon, lat) => {
    let best: CityId | null = null, bd = ZONE_REACH_M;
    const kx = M_PER_DEG * Math.cos((lat * Math.PI) / 180);
    const near = zonesTouching(lon, lat, lon, lat, ZONE_REACH_M);
    // T-1348: the first zone at distance 0 wins, so look for it before measuring any distance
    for (const c of near) {
      const f = fp(c.id);
      if (f && atZero(f, lon, lat)) return c.id;
    }
    for (const c of near) {
      const f = fp(c.id);
      if (!f) continue;
      const [w, s, e, n] = f.bbox;
      if (Math.hypot(Math.max(0, w - lon, lon - e) * kx, Math.max(0, s - lat, lat - n) * M_PER_DEG) > bd) continue;
      const d = distanceTo(f, lon, lat);
      if (d === 0) return c.id;
      if (d <= bd) (bd = d), (best = c.id);
    }
    return best;
  }, ids);
}

/** The clock worker's outlines (T-1265, T-2802), each zone decoded when a place near it is first asked about. */
export function readOutlinesForPlaces(v: PackedOutlines): void {
  const zone = new Map(v.ids.map((id, k) => [id, k]));
  placeBy((id) => {
    const k = zone.get(id);
    if (k === undefined) return undefined;
    const out: Float64Array[] = [];
    for (let r = v.zoneRing[k]; r < v.zoneRing[k + 1]; r++) out.push(decodeRing(v, r));
    return out;
  });
}

/** An outline's edges by band of latitude (x0, y0, x1, y1 each), so the crossing test reads only the
 * edges of the point's band: a whole network's points against prefecture outlines took 0.6 s. */
interface Bands { s: number; h: number; nb: number; start: Uint32Array; seg: Float64Array }
const bands = new Map<string, Bands>();

function bandsOf(id: string, g: MultiPolygon): Bands {
  let b = bands.get(id);
  if (b) return b;
  let s = Infinity, n = -Infinity, edges = 0;
  for (const poly of g.coordinates) for (const r of poly) { edges += r.length; for (const [, y] of r) { s = Math.min(s, y); n = Math.max(n, y); } }
  // about four edges a band (T-1348), at least 64
  const BANDS = Math.max(64, Math.min(4096, Math.ceil(edges / 4)));
  const h = (n - s) / BANDS || 1;
  const band = (y: number) => Math.min(BANDS - 1, Math.max(0, Math.floor((y - s) / h)));
  const lists: number[][] = Array.from({ length: BANDS }, () => []);
  for (const poly of g.coordinates) for (const r of poly) {
    for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
      const [xi, yi] = r[i], [xj, yj] = r[j];
      for (let q = band(Math.min(yi, yj)); q <= band(Math.max(yi, yj)); q++) lists[q].push(xi, yi, xj, yj);
    }
  }
  const start = new Uint32Array(BANDS + 1);
  lists.forEach((l, q) => { start[q + 1] = start[q] + l.length; });
  const seg = new Float64Array(start[BANDS]);
  lists.forEach((l, q) => seg.set(l, start[q]));
  bands.set(id, (b = { s, h, nb: BANDS, start, seg }));
  return b;
}

const cellFootprints = new Map<string, Footprint>();
function cellFootprint(id: string, g: MultiPolygon): Footprint {
  let f = cellFootprints.get(id);
  if (f) return f;
  const bbox: Footprint["bbox"] = [Infinity, Infinity, -Infinity, -Infinity];
  const rings = g.coordinates.flatMap((p) => p.map((r) => {
    for (const [x, y] of r) { bbox[0] = Math.min(bbox[0], x); bbox[1] = Math.min(bbox[1], y); bbox[2] = Math.max(bbox[2], x); bbox[3] = Math.max(bbox[3], y); }
    return Float64Array.from(r.flat());
  }));
  cellFootprints.set(id, (f = { id, rings, bbox }));
  return f;
}

/** Whether (lon, lat) is inside zone `id`'s coarse outline `g` (even-odd), reading only the edges of
 * its band of latitude. */
export function inOutline(id: string, g: MultiPolygon, lon: number, lat: number): boolean {
  // T-1348: most places are in a cell of the outline's grid that no edge meets
  const said = cellSays(cellFootprint(id, g), lon, lat);
  if (said !== null) return said;
  const b = bandsOf(id, g), q = Math.floor((lat - b.s) / b.h);
  if (q < 0 || q >= b.nb) return false;
  let inside = false;
  for (let k = b.start[q], end = b.start[q + 1]; k < end; k += 4) {
    const xi = b.seg[k], yi = b.seg[k + 1], xj = b.seg[k + 2], yj = b.seg[k + 3];
    if (yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** True when `inOutline` is surely true at every place in the box [w, s, e, n]: the box lies in
 * cells of the outline's grid wholly inside it (false says nothing). */
export function inOutlineBox(id: string, g: MultiPolygon, w: number, s: number, e: number, n: number): boolean {
  return cellsSayInside(cellFootprint(id, g), w, s, e, n);
}
