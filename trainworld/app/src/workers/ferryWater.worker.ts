// The ferry tool's water (T-2192, notes/T-2177.md 3.3): fetches the basemap's zoom 12 tiles itself, as
// `map/busRoads.ts` fetches roads, keeps them decoded, and answers port snaps and line routes with
// `ferry/route.ts`. A line request names its legs' ends; each leg's search is kept, so moving one point
// searches only the legs it touches. Requests are taken in order; a line request with the `key` of a newer
// one still waiting is dropped unanswered but for `dropped`, also partway once the newer one lacks the leg being searched.

import { EMPTY_TILE, decodeWater, type WaterTile } from "../ferry/waterTiles";
import {
  KIND_WAYPOINT, assembleLine, buildRaster, probe, routeLeg, snapPort, tilesOf,
  type Box, type LegPart, type LegRoute, type LegStats, type LineRoute, type LinePoint, type LonLat, type PortSnap, type Raster, type Refusal, type TileLoad,
} from "../ferry/route";

export type FerryIn =
  | { kind: "template"; url: string }
  | { kind: "port"; id: number; at: LonLat; reach?: number }
  | { kind: "probe"; id: number; at: LonLat }
  | { kind: "line"; id: number; points: LinePoint[]; key?: string };

export type FerryOut =
  | { kind: "port"; id: number; snap: PortSnap }
  | { kind: "probe"; id: number; probe: { water: boolean; shore: boolean } | null }
  /** `stats`: each leg searched for this answer (cached legs have none); `ms` in all, tiles' fetch included */
  | { kind: "line"; id: number; route: LineRoute; stats: (LegStats | null)[]; ms: number }
  | { kind: "dropped"; id: number };

const PARALLEL = 8;
const KEEP_TILES = 160;
const KEEP_LEGS = 200;
/** rasters kept for rounding lines again (a long leg's is about 7 MB, its ends' 3 MB each) */
const KEEP_RASTERS = 12;
const RETRY_MS = 15000;

let template: string | null = null;
let waitTemplate: (() => void)[] = [];
const tiles = new Map<string, { tile: WaterTile | null; at: number } | Promise<WaterTile | null>>();

async function fetchTile(x: number, y: number, z: number): Promise<WaterTile | null> {
  if (!template) await new Promise<void>((res) => waitTemplate.push(res));
  try {
    // a timeout, so a tile that never answers does not hold every hover and click behind it (T-3127)
    const r = await fetch(template!.replace("{z}", String(z)).replace("{x}", String(x)).replace("{y}", String(y)), { signal: AbortSignal.timeout(12000) });
    if (r.status === 200) return decodeWater(await r.arrayBuffer());
    if (r.status === 204 || r.status === 404) return EMPTY_TILE;
  } catch {
    /* counts as failed */
  }
  return null;
}

const load: TileLoad = async (want) => {
  const got = new Map<string, WaterTile>();
  let i = 0, failed = false;
  const one = async (): Promise<void> => {
    while (i < want.length) {
      const [x, y, z] = want[i++];
      const key = `${z}/${x}/${y}`;
      let t = tiles.get(key);
      if (t && !(t instanceof Promise) && !t.tile && Date.now() - t.at > RETRY_MS) t = undefined;
      if (!t) {
        const p = fetchTile(x, y, z);
        tiles.set(key, p);
        const tile = await p;
        tiles.set(key, { tile, at: Date.now() });
        t = tiles.get(key);
      } else if (t instanceof Promise) {
        await t;
        t = tiles.get(key);
      } else {
        // used again: newest in the map's order
        tiles.delete(key);
        tiles.set(key, t);
      }
      const tile = t && !(t instanceof Promise) ? t.tile : null;
      if (tile) got.set(key, tile);
      else failed = true;
    }
  };
  await Promise.all(Array.from({ length: Math.min(PARALLEL, want.length) }, one));
  for (const k of tiles.keys()) {
    if (tiles.size <= KEEP_TILES) break;
    if (!(tiles.get(k) instanceof Promise) && !got.has(k)) tiles.delete(k);
  }
  if (failed) return null;
  return (x, y, z) => got.get(`${z}/${x}/${y}`) ?? EMPTY_TILE;
};

type Leg = Exclude<LegRoute, { ok: true }> | { ok: true; pieces: { ll: number[]; box: Box | null }[] };
type AssembledLeg = { ll: number[]; kinds: number[]; speeds: number[]; m: number; reason?: Refusal };
const legs = new Map<string, Leg>();
const rasters = new Map<string, Raster>();
/** T-4808: each assembled leg keyed by its own ends and any waypoint-adjacent neighbour leg, so adding a
 * waypoint never rebuilds rasters or re-assembles earlier legs */
const assembled = new Map<string, AssembledLeg>();
const legKey = (a: LonLat, b: LonLat) => `${a[0]},${a[1]}|${b[0]},${b[1]}`;
const ptKey = (p: LinePoint) => `${p.kind}:${p.at[0]},${p.at[1]}`;

function keepRaster(key: string, r: Raster) {
  rasters.delete(key);
  rasters.set(key, r);
  while (rasters.size > KEEP_RASTERS) rasters.delete(rasters.keys().next().value!);
}

function keepAssembled(key: string, a: AssembledLeg) {
  assembled.delete(key);
  assembled.set(key, a);
  while (assembled.size > KEEP_LEGS) assembled.delete(assembled.keys().next().value!);
}

/** Load or rebuild rasters for leg `k` (only called for legs in an uncached assembly window). */
async function legPart(key: string, leg: Leg): Promise<LegPart> {
  if (!leg.ok) return { ok: false, reason: leg.reason };
  const pieces: { ll: number[]; raster: Raster | null }[] = [];
  for (const [j, p] of leg.pieces.entries()) {
    if (!p.box) {
      pieces.push({ ll: p.ll, raster: null });
      continue;
    }
    let raster = rasters.get(`${key}#${j}`);
    if (!raster) {
      const get = await load(tilesOf(p.box));
      if (!get) break;
      raster = buildRaster(get, p.box);
    }
    keepRaster(`${key}#${j}`, raster);
    pieces.push({ ll: p.ll, raster });
  }
  return pieces.length === leg.pieces.length ? { ok: true, pieces } : { ok: false, reason: "tiles" };
}

class Superseded extends Error {}

/** The tiles for a leg's search, which stops once a newer request with the line's `key` waits that has no such leg. */
const loadFor = (leg: string, key?: string): TileLoad => async (want) => {
  // lets messages sent meanwhile arrive; tiles in hand alone would not
  await new Promise((res) => setTimeout(res, 0));
  const newer = key && queue.filter((q) => q.kind === "line" && q.key === key).pop();
  if (newer && newer.kind === "line" && !newer.points.some((p, i) => i > 0 && legKey(newer.points[i - 1].at, p.at) === leg)) throw new Superseded();
  return load(want);
};

async function line(points: LinePoint[], lineKey?: string): Promise<{ route: LineRoute; stats: (LegStats | null)[] }> {
  const M = points.length - 1;
  const legKeys: string[] = [];
  const legData: Leg[] = [];
  const stats: (LegStats | null)[] = [];
  /** legs searched for this request, with every raster: a long leg has more than `rasters` keeps */
  const fresh = new Map<string, LegPart>();
  // 1. Ensure each leg has its searched route (without touching rasters of cached legs)
  for (let k = 0; k < M; k++) {
    const a = points[k].at, b = points[k + 1].at, key = legKey(a, b);
    legKeys.push(key);
    let leg = legs.get(key);
    let st: LegStats | null = null;
    if (!leg) {
      const r = await routeLeg(loadFor(key, lineKey), a, b);
      st = r.stats ?? null;
      if (r.ok) {
        fresh.set(key, r);
        leg = { ok: true, pieces: r.pieces.map((p) => ({ ll: p.ll, box: p.box })) };
        r.pieces.forEach((p, j) => { if (p.raster) keepRaster(`${key}#${j}`, p.raster); });
      } else leg = r;
      // a leg whose tiles failed is searched again next time
      if (leg.ok || leg.reason !== "tiles") {
        legs.set(key, leg);
        if (legs.size > KEEP_LEGS) legs.delete(legs.keys().next().value!);
      }
    }
    stats.push(st);
    legData.push(leg);
  }
  // 2. Look up assembled legs; only assemble contiguous runs that missed the cache
  const asmKeys: string[] = [];
  const outLegs: (AssembledLeg | null)[] = [];
  for (let k = 0; k < M; k++) {
    const left = k > 0 && points[k].kind === KIND_WAYPOINT ? legKeys[k - 1] : "";
    const right = k + 1 < M && points[k + 1].kind === KIND_WAYPOINT ? legKeys[k + 1] : "";
    const ak = `${left}|${ptKey(points[k])}|${ptKey(points[k + 1])}|${right}`;
    asmKeys.push(ak);
    const hit = assembled.get(ak);
    if (hit) {
      keepAssembled(ak, hit);
      outLegs.push(hit);
    } else outLegs.push(null);
  }
  for (let k = 0; k < M; ) {
    if (outLegs[k]) {
      k++;
      continue;
    }
    let end = k;
    while (end + 1 < M && !outLegs[end + 1]) end++;
    const lo = k > 0 && points[k].kind === KIND_WAYPOINT ? k - 1 : k;
    const hi = end + 1 < M && points[end + 1].kind === KIND_WAYPOINT ? end + 1 : end;
    const parts: LegPart[] = [];
    let anyTileFail = false;
    for (let j = lo; j <= hi; j++) {
      const part = fresh.get(legKeys[j]) ?? (await legPart(legKeys[j], legData[j]));
      if (!part.ok && part.reason === "tiles") anyTileFail = true;
      parts.push(part);
    }
    const sub = assembleLine(points.slice(lo, hi + 2), parts);
    for (let j = k; j <= end; j++) {
      const lg = sub.legs[j - lo];
      const al: AssembledLeg = {
        ll: sub.ll.slice(2 * lg.from, 2 * (lg.to + 1)),
        kinds: sub.kinds.slice(lg.from, lg.to + 1),
        speeds: sub.speeds.slice(lg.from, lg.to + 1),
        m: lg.m,
        reason: lg.reason,
      };
      outLegs[j] = al;
      if (!anyTileFail && al.reason !== "tiles") keepAssembled(asmKeys[j], al);
    }
    k = end + 1;
  }
  // 3. Stitch assembled legs into one LineRoute
  const ll: number[] = [], kinds: number[] = [], speeds: number[] = [];
  const legsOut: LineRoute["legs"] = [];
  let totalM = 0;
  for (let k = 0; k < M; k++) {
    const al = outLegs[k]!;
    const from = k === 0 ? 0 : kinds.length - 1;
    const start = k === 0 ? 0 : 1;
    for (let i = start; i < al.kinds.length; i++) {
      ll.push(al.ll[2 * i], al.ll[2 * i + 1]);
      kinds.push(al.kinds[i]);
      speeds.push(al.speeds[i]);
    }
    const to = kinds.length - 1;
    totalM += al.m;
    legsOut.push({ from, to, m: al.m, reason: al.reason });
  }
  return {
    route: { ok: legsOut.every((l) => !l.reason), ll, kinds, speeds, m: totalM, legs: legsOut },
    stats,
  };
}

const queue: FerryIn[] = [];
let running = false;
const post = (m: FerryOut) => (self as unknown as Worker).postMessage(m);

async function run() {
  if (running) return;
  running = true;
  // let every message already sent arrive first, so superseded ones can be dropped
  await new Promise((res) => setTimeout(res, 0));
  while (queue.length) {
    const m = queue.shift()!;
    if (m.kind === "template") continue;
    try {
      if (m.kind === "line") {
        if (m.key && queue.some((q) => q.kind === "line" && q.key === m.key)) {
          post({ kind: "dropped", id: m.id });
          continue;
        }
        const t0 = performance.now();
        const { route, stats } = await line(m.points, m.key);
        post({ kind: "line", id: m.id, route, stats, ms: performance.now() - t0 });
      } else if (m.kind === "port") post({ kind: "port", id: m.id, snap: await snapPort(load, m.at, m.reach) });
      else if (m.kind === "probe") post({ kind: "probe", id: m.id, probe: await probe(load, m.at) });
    } catch (e) {
      if (!(e instanceof Superseded)) console.error("ferry water", e);
      post({ kind: "dropped", id: m.id });
    }
  }
  running = false;
}

self.onmessage = (e: MessageEvent<FerryIn>) => {
  const m = e.data;
  if (m.kind === "template") {
    template = m.url;
    for (const w of waitTemplate) w();
    waitTemplate = [];
    return;
  }
  queue.push(m);
  void run();
};
