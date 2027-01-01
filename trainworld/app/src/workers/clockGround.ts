// The ground the model needs, fetched on demand: water masks, terrain classes, street speeds, the world's water, road crossings, and the masks an edit or a load waits for (T-2374).

import { TrackApi } from "../wasm/track/sim"; // the track model only (T-051)
import { zoneBox, zonesTouching } from "../game/cities";
import { blockFile, indexHas, parseBlockIndex, type BlockIndex } from "../game/terrainBlocks";
import { M_PER_DEG } from "../game/frame";
import { fetchRange, packHeader } from "./rangeFetch";
import { groundFetch } from "./patientFetch";
import { isMercTrack, SAVE_DAMAGED, type RealNames } from "./saveFile";
import { RoadFeed } from "./roadFeed";
import { scheduleSnapshot } from "./clockDemand";
import { sendStateOutside, stale } from "./clockFollowUp";
import { patchOutside } from "./clockPatch";
import { cs, send } from "./clockState";
import { EDGE_INFO_STRIDE, NODE_COL, NODE_INFO_STRIDE } from "./infoRows";
import { rebuildArgs } from "./clockEdits";
import type { EditOp } from "./protocol";
import type { WaterDepth } from "./lineProfile";
import { saves } from "./slots";

// ---------------------------------------------------------------- water masks on demand (T-302)
//
// A zone's mask is fetched only when the view comes near its box or track is drawn or loaded within
// it (docs/zones.md 6). The rule that keeps building exact: every zone whose box meets existing track
// has its mask installed. An edit or preview that would make new track is first worked out, and
// if its geometry meets a zone whose mask is not in yet, it waits for the mask and is worked out
// again, so ground over water is never accepted because a mask was late.

/** owned ground-fetch state: pack/terrain URLs, model-loaded flags, view sets, and load mask timeout */
export const groundState = {
  packBase: "",
  terrainBase: "",
  terrainIndexIn: false,
  viewBlocks: new Set<number>(),
  worldWaterIn: false,
  loadMaskWaitMs: 20_000,
  viewZones: [] as string[],
};
export interface WaterRaster { cell: number; x0: number; y0: number; w: number; h: number; rows: Uint32Array; runs: Uint16Array; lon: number; lat: number }
/** Insertion order is recency. Settled rasters beyond WATER_KEPT are dropped (T-5382): `ensureMasks` copies their rows into
 * the track model and a later asker just fetches again. In-flight ones are never dropped, so they still coalesce. */
const waterFetches = new Map<string, Promise<WaterRaster | null>>();
const waterSettled = new Set<string>();
const WATER_KEPT = 16;
/** zones whose masks are in the track model (a zone with no mask counts once its head said so) */
export const masksIn = new Set<string>();
/** a point of track this near a zone's box needs its mask: the sampled geometry's spacing to spare */
const TRACK_MARGIN_M = 2_000;
/** the view this near a zone's box fetches its mask ahead, when the view is under VIEW_SPAN_M wide */
export const VIEW_MARGIN_M = 20_000;
export const VIEW_SPAN_M = 400_000;

/** masks fetched at once at most: a game over a continent meets hundreds of zones, and that many fetches at once fail
 * in the browser (ERR_INSUFFICIENT_RESOURCES, T-3463, as the diagram's masks did in T-3448) */
const WATER_FETCHES = 32;
let waterBusy = 0;
const waterQueue: (() => void)[] = [];
async function inWaterSlot<T>(run: () => Promise<T>): Promise<T> {
  if (waterBusy >= WATER_FETCHES) await new Promise<void>((r) => waterQueue.push(r)); // a finished fetch hands its slot over
  else waterBusy++;
  try {
    return await run();
  } finally {
    const next = waterQueue.shift();
    if (next) next(); else waterBusy--;
  }
}

export function fetchWater(id: string): Promise<WaterRaster | null> {
  let p = waterFetches.get(id);
  if (p) {
    waterFetches.delete(id);
    waterFetches.set(id, p);
  } else {
    const url = new URL(id, groundState.packBase).href;
    const once = async (): Promise<WaterRaster | null> => {
      const head = await packHeader(url);
      if (!head) return null;
      const row = head.arrays.find((a: any) => a.name === "water_row");
      const xs = head.arrays.find((a: any) => a.name === "water_x");
      if (!head.water || !row || !xs) return null;
      const base = row.offset;
      const buf = await fetchRange(url + ".bin", base, xs.offset + xs.count * 2);
      const w = head.water;
      return {
        cell: w.cell_m, x0: w.origin_m[0], y0: w.origin_m[1], w: w.size[0], h: w.size[1],
        rows: new Uint32Array(buf, row.offset - base, row.count), runs: new Uint16Array(buf, xs.offset - base, xs.count),
        lon: head.origin.lon, lat: head.origin.lat,
      };
    };
    // one more try a second later, in the same slot
    p = inWaterSlot(() => once().catch(() => new Promise<void>((r) => setTimeout(r, 1000)).then(once)));
    waterFetches.set(id, p);
    const mine = p;
    void p.then(() => {
      if (waterFetches.get(id) !== mine) return;
      waterSettled.add(id);
      for (const k of waterFetches.keys()) {
        if (waterFetches.size <= WATER_KEPT) break;
        if (waterSettled.delete(k)) waterFetches.delete(k);
      }
    }, () => {});
    watchGround("w:" + id, p);
    // a failed fetch is tried again by the next edit or view that needs it, or by `retryGround`
    p.catch((err) => {
      if (waterFetches.get(id) === p) waterFetches.delete(id), waterSettled.delete(id);
      send({ kind: "error", message: `water mask for ${id} not loaded: ${err}` }); // i18n-ignore
    });
  }
  return p;
}

/** zones' water depth (header `water_depth`, array `water_depth`), for the cross section only, so fetched apart from
 * the mask and only when a pack has it; null for a pack without one */
const depthFetches = new Map<string, Promise<WaterDepth | null>>();
const DEPTH_KEPT = 16;
export function fetchWaterDepth(id: string): Promise<WaterDepth | null> {
  let p = depthFetches.get(id);
  if (p) {
    depthFetches.delete(id);
    depthFetches.set(id, p);
    return p;
  }
  const url = new URL(id, groundState.packBase).href;
  p = (async (): Promise<WaterDepth | null> => {
    const head = await packHeader(url);
    const d = head?.water_depth, a = head?.arrays.find((x: any) => x.name === "water_depth");
    if (!d || !a) return null;
    const buf = await fetchRange(url + ".bin", a.offset, a.offset + a.count);
    return { cell: d.cell_m, x0: d.origin_m[0], y0: d.origin_m[1], w: d.size[0], h: d.size[1], m: new Uint8Array(buf) };
  })();
  depthFetches.set(id, p);
  const mine = p;
  p.catch(() => depthFetches.get(id) === mine && depthFetches.delete(id));
  while (depthFetches.size > DEPTH_KEPT) depthFetches.delete(depthFetches.keys().next().value!);
  return p;
}

/** Install the masks of `ids` (fetching those not fetched); resolves once each is in or failed. The
 * raster is laid out in the pack's own frame; the track model puts it in the game's (T-125). `streets`: the zones'
 * street speeds come too (T-3686: not for a load's masks, which are every zone the track meets, hundreds on a
 * continent at 8 fetches each beside the packs; the loaded network's buses take theirs in `masksForLoaded`). */
export async function ensureMasks(ids: Iterable<string>, streets = true): Promise<number> {
  const all = [...new Set(ids)];
  if (streets) void ensureStreets(all);
  const todo = all.filter((id) => !masksIn.has(id));
  if (!todo.length) return 0;
  const got = await Promise.all(todo.map((id) => fetchWater(id).then((r) => ({ r }), () => null)));
  if (!cs.api) return 0;
  let added = 0;
  todo.forEach((id, k) => {
    const g = got[k];
    if (!g || masksIn.has(id)) return;
    masksIn.add(id);
    const r = g.r;
    if (r) { cs.api!.add_pack_water(r.cell, r.x0, r.y0, r.w, r.h, r.rows, r.runs, r.lon, r.lat); added++; }
  });
  if (added && cs.api) patchOutside(cs.api);
  return added;
}

// ---------------------------------------------------------------- terrain classes (T-1270, T-2901)
//
// One file per degree block of land (`terrain-world/<la>_<lo>.terrain`, pipeline/world_terrain.py), listed
// in the folder's `index.bin`: a block not listed is sea, known flat, with nothing to fetch. A listed block
// that cannot be had is a failure (retried, the status tag says so), never flat ground. Blocks are fetched
// under what the track model prices (the blocks it asks for, `take_terrain_wanted`) and what the camera
// reaches. Terrain only prices track, so no preview or edit waits for it: track drawn before a block
// lands is priced on flat ground and priced again when it does. Construct waits for the blocks under what
// it builds, and is refused while one of them could not be had (T-2613), so nothing is paid on a guess.

/** the tint's copies live on the page; it keeps at most this many blocks, the camera's newest */
const TINT_BLOCKS = 200;
/** the blocks kept in the track model beyond those an edge stands on or the view has (230 KB each) */
const MODEL_BLOCKS = 300;
/** a game opens without waiting longer than this for its terrain; what is late reprices when it lands */
const LOAD_TERRAIN_WAIT_MS = 15_000;

let terrainIndexFetch: Promise<ArrayBuffer> | null = null;
let terrainIndex: BlockIndex | null = null;
const blockFetches = new Map<number, Promise<ArrayBuffer>>();
/** blocks in the track model, oldest wanted first */
export const blocksIn = new Set<number>();
/** blocks `drop_terrain` refused, since track stands on them: each try walks the edges, so they stay until the next game
 * opens, even when that track goes */
const blocksHeld = new Set<number>();
/** blocks the page has for the tint, oldest wanted first */
export const tintSent = new Set<number>();

const blockListed = (key: number) => !!terrainIndex && indexHas(terrainIndex, key);

export function terrainIndexIntoModel(): Promise<void> {
  if (groundState.terrainIndexIn) return Promise.resolve();
  if (!terrainIndexFetch) {
    const p = (async () => {
      const res = await groundFetch(new URL("index.bin", groundState.terrainBase).href);
      if (!res.ok) throw new Error(`${res.status}`);
      return await res.arrayBuffer();
    })();
    terrainIndexFetch = p;
    watchGround("index", p);
    // tried again by the next need for it or by `retryGround`; Construct waits for it
    p.catch(() => {
      if (terrainIndexFetch === p) terrainIndexFetch = null;
    });
  }
  return terrainIndexFetch.then((b) => {
    if (groundState.terrainIndexIn || !cs.api) return;
    const bytes = new Uint8Array(b);
    if (!cs.api.set_terrain_index(bytes)) return;
    terrainIndex = parseBlockIndex(bytes);
    groundState.terrainIndexIn = true;
    send({ kind: "terrainIndex", bytes: b.slice(0) });
    void ensureBlocks(groundState.viewBlocks);
    pumpBlocks();
  }, () => {});
}

function fetchBlock(key: number): Promise<ArrayBuffer> {
  let p = blockFetches.get(key);
  if (!p) {
    p = (async () => {
      const res = await groundFetch(new URL(blockFile(key), groundState.terrainBase).href);
      // only listed blocks are asked for, so a missing file is a fault, never flat ground
      if (!res.ok) throw new Error(`${res.status}`);
      const b = await res.arrayBuffer();
      // T-1854: the files are gzip (a server may already have unzipped them on the way)
      const gz = new Uint8Array(b, 0, Math.min(2, b.byteLength));
      if (gz[0] !== 0x1f || gz[1] !== 0x8b) return b;
      return await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    })();
    blockFetches.set(key, p);
    watchGround("t:" + key, p);
    // the bytes are not kept; a failed fetch is tried again by what needs it, or by `retryGround`
    const done = () => { if (blockFetches.get(key) === p) blockFetches.delete(key); };
    p.then(done, done);
  }
  return p;
}

/** Install these blocks (fetching those not fetched) and give the tint the ones the view reaches;
 * resolves once each is in or failed. A block that reprices the blueprint sends the new state, so the
 * quote follows. */
export async function ensureBlocks(keys: Iterable<number>): Promise<void> {
  if (!cs.api || !terrainIndex) return;
  const todo = [...new Set(keys)].filter((k) => blockListed(k) && (!blocksIn.has(k) || (groundState.viewBlocks.has(k) && !tintSent.has(k))));
  if (!todo.length) return;
  const got = await Promise.all(todo.map((k) => fetchBlock(k).then((b) => ({ b }), () => null)));
  const a = cs.api;
  if (!a) return;
  let before: number | null = null;
  let laid = 0;
  todo.forEach((k, n) => {
    const g = got[n];
    if (!g) return;
    if (!blocksIn.has(k)) {
      if (!laid) before = unbuiltCost(a);
      // a file that is not a block (a server's page, a damaged upload) is a failure as well
      if (!a.add_terrain(new Uint8Array(g.b))) {
        groundFailed.add("t:" + k);
        retryGroundLater();
        sendGround();
        return;
      }
      blocksIn.add(k);
      laid++;
    }
    if (groundState.viewBlocks.has(k) && !tintSent.has(k)) {
      tintSent.add(k);
      send({ kind: "terrain", key: k, bytes: g.b }, [g.b]);
    }
  });
  trimBlocks();
  if (!laid) return;
  patchOutside(a);
  stateIfRepriced(a, before);
}

/** The unbuilt cost as the state posts it (US$M). Null while a load or a rebuild is under way: it posts its own state, and
 * a read before all its ground is in would build the kept money only to refresh nearly every record. */
export function unbuiltCost(a: TrackApi): number | null {
  if (cs.midLoad || saves.rebuilding) return null;
  const [total, built] = a.costs();
  return Math.max(total - built, 0);
}

/** After ground landed: the new state, when the unbuilt cost is no longer `before`. */
function stateIfRepriced(a: TrackApi, before: number | null) {
  if (before === null) return;
  const now = unbuiltCost(a);
  if (now !== null && Math.abs(now - before) > 1e-9) sendStateOutside();
}

/** Keep the blocks in memory in hand: a roaming player would otherwise fill WASM's memory block by block. */
function trimBlocks() {
  for (const k of blocksIn) {
    if (blocksIn.size <= MODEL_BLOCKS) break;
    if (groundState.viewBlocks.has(k) || blocksHeld.has(k)) continue;
    if (cs.api!.drop_terrain(k)) blocksIn.delete(k);
    else blocksHeld.add(k);
  }
  if (tintSent.size > TINT_BLOCKS) {
    const keys: number[] = [];
    for (const k of tintSent) {
      if (tintSent.size - keys.length <= TINT_BLOCKS) break;
      if (!groundState.viewBlocks.has(k)) keys.push(k);
    }
    for (const k of keys) tintSent.delete(k);
    if (keys.length) send({ kind: "terrainDrop", keys });
  }
}

/** The blocks the track model has asked for since last time, on their way. */
export function pumpBlocks() {
  if (!cs.api || !groundState.terrainIndexIn) return;
  const w = cs.api.take_terrain_wanted();
  if (w.length) void ensureBlocks(w);
}

/** After a network is opened: the blocks it stands on, waited for (within a limit) so its Built figure
 * is right from the first state. */
async function terrainForLoaded() {
  if (!cs.api || !groundState.terrainIndexIn) return;
  const w = cs.api.take_terrain_wanted();
  if (w.length) await Promise.race([ensureBlocks(w), new Promise((r) => setTimeout(r, LOAD_TERRAIN_WAIT_MS))]);
}

// ---------------------------------------------------------------- ground downloads (T-2613)
//
// The terrain blocks, the zones' water masks and the world's water price track and say where it may
// go. The page is told how many are on their way and how many failed (the status tag), and a failed
// one still needed by the view or the blueprint is fetched again, 2 s after the failure doubling to 30 s.
// T-5641: each is given up after 45 s with no byte, or 10 minutes in all (groundFetch): a 60 s limit on the whole
// download failed every try of the 0.6 MB world water on a slow line, and each edit waited out the limit again.
const GROUND_RETRY_MS = [2_000, 30_000];
/** keys ("t:<block>", "index", "w:<zone>", "world") on their way, and those whose last fetch failed */
const groundPending = new Set<string>(), groundFailed = new Set<string>();
let groundSent = "";
let groundTimer: ReturnType<typeof setTimeout> | 0 = 0;
let groundWait = 0;

function watchGround(key: string, p: Promise<unknown>) {
  groundPending.add(key);
  sendGround();
  void p.then(() => { groundFailed.delete(key); groundWhy.delete(key); }, (err) => { groundFailed.add(key); groundWhy.set(key, String(err)); }).then(() => {
    groundPending.delete(key);
    if (groundFailed.size) retryGroundLater();
    else groundWait = 0;
    sendGround();
  });
}

/** the error text of each failed key, for a feedback report */
const groundWhy = new Map<string, string>();

function sendGround() {
  const why = [...groundFailed].slice(0, 5).map((k) => `${k} ${(groundWhy.get(k) ?? "bad file").slice(0, 80)}`); // i18n-ignore: diagnostics, not shown to players
  const k = `${groundPending.size} ${groundFailed.size} ${why.join("|")}`;
  if (k === groundSent) return;
  groundSent = k;
  send({ kind: "ground", pending: groundPending.size, failed: groundFailed.size, why });
}

/** T-3479: the status tag clicked: what failed is fetched again now, and the wait before the next try starts over */
export function retryGroundNow() {
  if (groundTimer) clearTimeout(groundTimer);
  groundTimer = 0;
  groundWait = 0;
  retryGround();
}

function retryGroundLater() {
  if (groundTimer) return;
  groundWait = Math.min(GROUND_RETRY_MS[1], groundWait ? groundWait * 2 : GROUND_RETRY_MS[0]);
  groundTimer = setTimeout(() => { groundTimer = 0; retryGround(); }, groundWait);
}

/** Fetch again what failed and is still needed; the rest is forgotten until something needs it. */
function retryGround() {
  if (!cs.api) return;
  // (T-4072: and the loaded track's, whose masks a load no longer waits on for long)
  const need = blueprintGroundNeed();
  const blueprintZones = need?.zones ?? [];
  const wantedZones = new Set([...groundState.viewZones, ...loadZones, ...blueprintZones]);
  // a block under any live edge is still needed, not just the blueprint's: its Built figure waits for it
  const wantedBlocks = new Set<number>([...groundState.viewBlocks, ...cs.api.terrain_blocks_under()]);
  const needed = (k: string) => (k[0] === "t" ? wantedBlocks.has(Number(k.slice(2))) : k[0] === "w" && k[1] === ":" ? wantedZones.has(k.slice(2)) : true);
  for (const k of [...groundFailed]) if (!needed(k)) groundFailed.delete(k);
  sendGround();
  if (!groundFailed.size) groundWait = 0;
  else retryFailedGround();
  if (estimateOwed) watchBlueprintGround(need);
}

function retryFailedGround() {
  if (groundFailed.has("world")) void worldWaterIntoModel();
  if (groundFailed.has("index")) void terrainIndexIntoModel();
  const failedBlocks = [...groundFailed].filter((k) => k[0] === "t").map((k) => Number(k.slice(2)));
  if (failedBlocks.length) void ensureBlocks(failedBlocks);
  const zones = [...new Set([...groundFailed].filter((k) => k[0] === "w" && k[1] === ":").map((k) => k.slice(2)))];
  // (a mask under loaded track reprices it: the state follows)
  if (zones.length) void ensureMasks(zones).then((added) => { if (added && cs.api && !cs.midLoad && zones.some((id) => loadZones.has(id))) sendStateOutside(); });
}

// ---------------------------------------------------------------- street speeds (T-1577)
//
// A bus runs at its share of the car's street speed where it is, so it is slower in a dense centre
// (sim track/streets.rs). The speed comes from a zone's pack: its cells' people and jobs, the cell's
// zone and the zones' squares and land, fetched as ranges of the pack's .bin with the mask. Like
// terrain, nothing waits for it: a route in a zone whose speeds are not in yet runs at the top speed
// and is timed again when they land. A pack without the arrays leaves its zone at the top speed.

interface StreetData { zoneM: number; x0: number; y0: number; w: number; h: number; pop: Float32Array; jobs: Float32Array; zone: Uint32Array; gx: Uint16Array; gy: Uint16Array; size: Uint8Array; cells9: Uint32Array; lon: number; lat: number }
const streetFetches = new Map<string, Promise<StreetData | null>>();
/** zones whose street speeds are in the track model (or that have none) */
export const streetsIn = new Set<string>();
const DTYPE_BYTES: Record<string, number> = { f32: 4, u32: 4, u16: 2, u8: 1 };

function fetchStreets(id: string): Promise<StreetData | null> {
  let p = streetFetches.get(id);
  if (!p) {
    const url = new URL(id, groundState.packBase).href;
    p = (async () => {
      const head = await packHeader(url);
      const g = head.gravity;
      const arr = (name: string) => head.arrays.find((a: any) => a.name === name);
      const need = ["pop", "jobs", "zone", "zone_gx", "zone_gy", "zone_cells9"].map(arr);
      if (!g?.grid_origin_m || !g.grid || !g.zone_m || need.some((a) => !a)) return null;
      const get = (a: any): Promise<ArrayBuffer> => fetchRange(url + ".bin", a.offset, a.offset + a.count * DTYPE_BYTES[a.dtype]);
      const size = arr("zone_size");
      const [pop, jobs, zone, gx, gy, cells9, sz] = await Promise.all([...need.map(get), size ? get(size) : Promise.resolve(new ArrayBuffer(0))]);
      return {
        zoneM: g.zone_m, x0: g.grid_origin_m[0], y0: g.grid_origin_m[1], w: g.grid[0], h: g.grid[1],
        pop: new Float32Array(pop), jobs: new Float32Array(jobs), zone: new Uint32Array(zone), gx: new Uint16Array(gx), gy: new Uint16Array(gy),
        size: new Uint8Array(sz), cells9: new Uint32Array(cells9), lon: head.origin.lon, lat: head.origin.lat,
      };
    })();
    streetFetches.set(id, p);
    // a failed fetch is tried again by the next view or edit that needs it
    p.catch(() => {
      if (streetFetches.get(id) === p) streetFetches.delete(id);
    });
  }
  return p;
}

/** Install the street speeds of `ids` (fetching those not fetched); resolves once each is in or failed.
 * The bus lines whose route meets them are timed again, and only then do the state and the snapshot follow. */
export async function ensureStreets(ids: Iterable<string>): Promise<void> {
  const todo = [...new Set(ids)].filter((id) => !streetsIn.has(id));
  if (!todo.length || !cs.api) return;
  const got = await Promise.all(todo.map((id) => fetchStreets(id).then((d) => ({ d }), () => null)));
  const a = cs.api;
  if (!a) return;
  const retimed: string[] = [];
  let lines = 0;
  todo.forEach((id, k) => {
    const g = got[k];
    if (!g || streetsIn.has(id)) return;
    streetsIn.add(id);
    const d = g.d;
    const n = d ? a.add_pack_streets(d.zoneM, d.x0, d.y0, d.w, d.h, d.pop, d.jobs, d.zone, d.gx, d.gy, d.size, d.cells9, d.lon, d.lat) : -1;
    if (n >= 0) {
      // T-4155: a state only when a bus line was timed again; speeds where no bus's pace moves change nothing drawn or
      // counted (T-4585)
      if (n > 0) { retimed.push(id); lines += n; }
      // T-3913: where BRT runs faster, for the bus tool's road hint
      const outline = a.last_town_outline();
      if (outline.length > 1) send({ kind: "town", id, outline }, [outline.buffer]);
    }
  });
  if (retimed.length) {
    sendStateOutside(true);
    scheduleSnapshot(`streets ${retimed.join(" ")} (${lines} bus lines)`); // i18n-ignore: diagnostics, not shown to players
  }
}

// ---------------------------------------------------------------- the world's coarse water (T-1285)
//
// One file for the whole world (`world.water` among the packs, pipeline/world_water.py, about 1 MB),
// deciding water wherever no zone's mask does: the open sea between zones. Fetched once at start;
// previews, edits and loads wait for it as for a zone's mask. A server without it (a 404) leaves the
// sea outside the zones as land.

let worldWaterFetch: Promise<ArrayBuffer | null> | null = null;
/** T-5641: a network was opened without the world water: its landing reprices that track, and the state follows once */
let worldWaterOwed = false;

export function worldWaterIntoModel(): Promise<void> {
  if (groundState.worldWaterIn) return Promise.resolve();
  if (!worldWaterFetch) {
    const p = (async () => {
      const res = await groundFetch(new URL("world.water", groundState.packBase).href);
      if (res.status === 404) return null;
      if (!res.ok) throw new Error(`${res.status}`);
      return await res.arrayBuffer();
    })();
    worldWaterFetch = p;
    watchGround("world", p);
    // a failed fetch is tried again by the next edit or `retryGround`; the sea outside the zones is
    // land until then (Construct waits for it)
    p.catch((err) => {
      if (worldWaterFetch === p) worldWaterFetch = null;
      send({ kind: "error", message: `world water mask not loaded: ${err}` }); // i18n-ignore
    });
  }
  return worldWaterFetch.then((b) => {
    if (groundState.worldWaterIn || !cs.api) return;
    // a server that answers a missing file with a page gives no mask either
    if (b) { cs.api.add_world_water(new Uint8Array(b)); patchOutside(cs.api); }
    groundState.worldWaterIn = true;
    // (a load still under way sends its own state)
    if (worldWaterOwed && b && !cs.midLoad) sendStateOutside();
    worldWaterOwed = false;
  }, () => {});
}

export function blueprintPolylines(): number[][] {
  const a = cs.api!;
  const out: number[][] = [];
  for (const id of a.ground_edges()) {
    const r = a.edge_render(id);
    const xy: number[] = [];
    for (let k = 0; k + 2 < r.length; k += 3) xy.push(r[k], r[k + 1]);
    out.push(xy);
  }
  return out;
}

/** T-3196, T-7122: Construct is refused once the ground still missing under the blueprint has not changed for this long, ms (the downloads go on for the next try). Every other message waits behind it. */
const GROUND_WAIT_MS = 20_000;
const GROUND_CHECK_MS = 1_000;
/** `p` settled, or `until` (performance.now() ms) passed */
const within = (p: Promise<unknown>, until: number) =>
  Promise.race([p.then(() => {}), new Promise<void>((r) => setTimeout(r, Math.max(0, until - performance.now())))]);

interface BlueprintGround { zones: string[]; roads: number[]; blocks: Float64Array }

function blueprintGroundNeed(data = cs.api!.blueprint_ground()): BlueprintGround | null {
  const blocks = data.subarray(1, 1 + data[0]);
  let at = 1 + blocks.length;
  const points = () => {
    const n = data[at++];
    const xy = data.subarray(at, at + 2 * n);
    at += xy.length;
    return xy;
  };
  const water = Array.from(points());
  const lines: Float64Array[] = [];
  while (at < data.length) {
    const line = points();
    lines.push(line);
    for (const x of line) water.push(x);
  }
  return water.length ? { zones: zonesOfPoints(water), roads: roadKeys(lines), blocks } : null;
}

async function fetchBlueprintGround({ zones, roads, blocks }: BlueprintGround) {
  const masks = zones.filter((id) => !masksIn.has(id));
  await Promise.all([worldWaterIntoModel(), blocks.length ? terrainIndexIntoModel() : null, masks.length ? ensureMasks(masks) : null, roadFeed.ensure(roads)]);
  if (blocks.length) await ensureBlocks(blocks);
}

function missingTerrain({ zones, blocks }: BlueprintGround): number {
  let n = groundState.worldWaterIn ? 0 : 1;
  for (const id of zones) if (!masksIn.has(id)) n++;
  if (blocks.length && !groundState.terrainIndexIn) return n + 1;
  for (const k of blocks) if (blockListed(k) && !blocksIn.has(k)) n++;
  return n;
}

function blueprintGroundMissing(need: BlueprintGround): string | null {
  if (missingTerrain(need)) return "TerrainMissing";
  return roadFeed.missing(need.roads) ? "RoadsMissing" : null;
}

function blueprintGroundLeft(need: BlueprintGround): number {
  return missingTerrain(need) + roadFeed.missing(need.roads);
}

/** `gone`: the edit was let go, so the wait ends (the downloads go on). */
export function groundForBlueprint(op: EditOp, gone: () => boolean): Promise<string | null> | undefined {
  const a = cs.api!;
  switch (op.op) {
    case "constructAll": return waitForGround(a.blueprint_ground(), gone);
    case "construct": return waitForGround(a.selection_ground(Uint32Array.from(op.edges), Uint32Array.from(op.stations)), gone);
    case "constructLine": return waitForGround(a.line_ground(op.line), gone);
    case "constructMoveGroup": return waitForGround(a.move_group_ground(op.root), gone);
    case "rebuild": return waitForGround(a.rebuild_ground(...rebuildArgs(op)), gone);
    default: return undefined;
  }
}

async function waitForGround(data: Float64Array, gone: () => boolean): Promise<string | null> {
  const need = blueprintGroundNeed(data);
  if (!need) return null;
  let left = blueprintGroundLeft(need);
  if (!left) return null;
  const key = () => `${+groundState.worldWaterIn},${+groundState.terrainIndexIn},${left}`;
  const done = fetchBlueprintGround(need);
  let settled = false;
  // Side branch marks completion and handles late rejections after an early exit, while `within(done, ...)` still throws on a model crash during the wait.
  void done.then(() => { settled = true; }, () => { settled = true; });
  let seen = key();
  let idleSince = performance.now();
  while (!settled && left > 0 && !gone()) {
    const waitLeft = GROUND_WAIT_MS - (performance.now() - idleSince);
    if (waitLeft <= 0) break;
    await within(done, performance.now() + Math.min(GROUND_CHECK_MS, waitLeft));
    left = blueprintGroundLeft(need);
    const next = key();
    if (next !== seen) {
      seen = next;
      idleSince = performance.now();
    }
  }
  return blueprintGroundMissing(need);
}

// A failed download can succeed on retry without changing the price or sending state.
let estimateOwed = false;
function finishEstimate(need: BlueprintGround | null) {
  if (need && blueprintGroundMissing(need)) return;
  estimateOwed = false;
  send({ kind: "blueprintGround" });
}

function watchBlueprintGround(need: BlueprintGround | null) {
  if (!need) return finishEstimate(null);
  // Any completed selection invalidates the estimated quotes. Another one may still be downloading.
  void fetchBlueprintGround(need).catch(() => {}).then(() => {
    if (estimateOwed && cs.api) finishEstimate(need);
  });
}

export function quoteGroundIn(data?: Float64Array): boolean {
  const need = blueprintGroundNeed(data);
  if (!need || !blueprintGroundMissing(need)) return true;
  estimateOwed = true;
  watchBlueprintGround(need);
  return false;
}

// ---------------------------------------------------------------- road crossings (T-1929)

/** the blueprint's price before the road tiles landing now (`roadFeed`'s burst) */
let roadsBefore: number | null = null;
export const roadsLanding = () => roadsBefore !== null;
export const roadFeed = new RoadFeed(() => {
  const a = cs.api;
  if (!a) return null;
  return (tx, ty, extent, pts, starts, weights) => {
    roadsBefore ??= unbuiltCost(a);
    return a.add_road_tile(tx, ty, extent, pts, starts, weights);
  };
}, () => {
  const before = roadsBefore;
  roadsBefore = null;
  if (cs.api) {
    patchOutside(cs.api);
    stateIfRepriced(cs.api, before);
  }
  // the ghost asks again
  send({ kind: "roads" });
});

/** The last game's track is gone (a game opened, a new one, a new model): what was kept about the ground under it goes too. */
export function forgetTrackGround() {
  blocksHeld.clear();
  roadsBefore = null;
}

/** Fetch the road tiles under these polylines of world x, y (not waited for by previews). */
export function roadsUnder(...lines: ArrayLike<number>[]): Promise<void> {
  const keys = roadKeys(lines);
  return keys.length ? roadFeed.ensure(keys) : Promise.resolve();
}
/** the road tiles under these polylines, by key */
function roadKeys(lines: ArrayLike<number>[]): number[] {
  const keys = new Set<number>();
  for (const xy of lines) {
    const ll: number[] = [];
    for (let k = 0; k + 1 < xy.length; k += 2) ll.push(...cs.frame.toLonLat(xy[k], xy[k + 1]));
    for (const key of RoadFeed.tilesOf(ll)) keys.add(key);
  }
  return [...keys];
}

/** The zones within TRACK_MARGIN_M of any of these world-metre points (x, y every `stride`). */
export function zonesOfPoints(xy: ArrayLike<number>, stride = 2): string[] {
  let w = Infinity, s = Infinity, e = -Infinity, n = -Infinity;
  for (let k = 0; k + 1 < xy.length; k += stride) {
    const [lon, lat] = cs.frame.toLonLat(xy[k], xy[k + 1]);
    if (lon < w) w = lon; if (lon > e) e = lon;
    if (lat < s) s = lat; if (lat > n) n = lat;
  }
  if (!(e >= w)) return [];
  const near = zonesTouching(w, s, e, n, TRACK_MARGIN_M);
  // one box over points far apart (a long route, a whole save) meets zones none of them is near:
  // test those point by point
  if (near.length <= 1) return near.map((c) => c.id);
  const boxes = near.map((c) => {
    const [bw, bs, be, bn] = zoneBox(c);
    const dy = TRACK_MARGIN_M / M_PER_DEG, dx = dy / Math.cos(Math.min(85, Math.max(Math.abs(bs), Math.abs(bn))) * Math.PI / 180);
    return { id: c.id, w: bw - dx, s: bs - dy, e: be + dx, n: bn + dy };
  });
  const hit = new Set<string>();
  for (let k = 0; k + 1 < xy.length; k += stride) {
    const [lon, lat] = cs.frame.toLonLat(xy[k], xy[k + 1]);
    for (const b of boxes) if (lon >= b.w && lon <= b.e && lat >= b.s && lat <= b.n) hit.add(b.id);
  }
  return [...hit];
}

export let wakeStale: (() => void) | null = null;

/** whether the last `withMasks` ended with every mask its geometry meets in */
export let masksComplete = false;

/** Work out a preview; while its geometry meets zones whose masks are not in, install them and work it
 * out again. Returns the last result, or null once preview `seq`, or the edit it is for (`gone`), is no longer wanted
 * (the masks still come in). */
export async function withMasks(run: () => Float64Array, points: (out: Float64Array) => number[], seq?: number, gone = () => false): Promise<Float64Array | null> {
  masksComplete = false;
  const model = cs.api;
  await worldWaterIntoModel();
  while (model && cs.api === model && !gone()) {
    const out = run();
    const need = zonesOfPoints(points(out)).filter((id) => !masksIn.has(id));
    if (!need.length) {
      masksComplete = true;
      return out;
    }
    if (seq === undefined) await ensureMasks(need);
    else {
      const off = await Promise.race([ensureMasks(need).then(() => false), new Promise<boolean>((r) => (wakeStale = () => stale(seq) && r(true)))]);
      wakeStale = null;
      if (off) return null;
    }
    if (gone()) return null;
    // a mask that could not be fetched (reported) leaves the edit as it was without it
    if (cs.api === model && need.every((id) => !masksIn.has(id))) return run();
  }
  return null;
}

/** world x, y of a route or edge preview's polyline (`preview_route`'s layout) */
export function routePoints(out: Float64Array): number[] {
  const nv = out[3], p0 = 5 + nv * 4, xy: number[] = [];
  for (let k = p0; k + 2 < out.length; k += 3) xy.push(out[k], out[k + 1]);
  return xy;
}
/** the same for a node drag's preview (`preview_move_node`) */
export function nodePoints(out: Float64Array): number[] {
  const n = out[2], xy: number[] = [];
  let i = 3;
  for (let e = 0; e < n; e++) {
    i += out[i] * 4 + 1;
    const np = out[i++];
    for (let k = 0; k < np; k++, i += 3) xy.push(out[i], out[i + 1]);
  }
  return xy;
}

/** T-4072: the zones the loaded network's track meets; a failed mask among them is fetched again (`retryGround`) */
let loadZones = new Set<string>();
/** T-4072: the zones whose masks this load has asked for already: `masksForLoaded` does not wait on them twice */
let askedAtLoad = new Set<string>();

/** T-4072: the load's step, for a report on a load that never ends */
const loadStep = (step: string, unit = "", done = 0, of = 0) =>
  send({ kind: "loadStep", step, ...(of > 0 ? { count: { unit: unit as "stations" | "lines", done, of } } : {}) });
/** T-6179: the track model's own steps inside its one long `load` call (sim/src/progress.rs); T-6244: a counted one says
 * its unit and count */
(globalThis as { twLoadStep?: typeof loadStep }).twLoadStep = loadStep;

/** T-4072, T-5641: a load waits for a ground download at most loadMaskWaitMs (a slow line's download goes on, and is
 * installed when it lands); true when it came in time */
async function inTimeForLoad(p: Promise<unknown>): Promise<boolean> {
  let done = false;
  await within(p.then(() => { done = true; }), performance.now() + groundState.loadMaskWaitMs);
  return done;
}

/** T-5641: the world's water, waited for as a zone's mask is; late or failed, installed when it lands, its state then */
async function worldWaterBeforeLoad() {
  await inTimeForLoad(worldWaterIntoModel());
  if (groundState.worldWaterIn) return;
  worldWaterOwed = true;
  loadStep("world water late, the load goes on"); // i18n-ignore
  send({ kind: "error", message: `world water not in after ${groundState.loadMaskWaitMs / 1000} s; the game opens without it` }); // i18n-ignore
}

/** The masks of `ids`, waited for at most loadMaskWaitMs; those later are installed when they land. */
async function loadMasks(ids: string[]) {
  loadStep(`water masks for ${ids.length} zones`); // i18n-ignore
  const p = ensureMasks(ids, false);
  if (await inTimeForLoad(p)) return;
  const late = ids.filter((id) => !masksIn.has(id)).length;
  loadStep(`water masks: ${late} of ${ids.length} late, the load goes on`); // i18n-ignore
  send({ kind: "error", message: `water masks: ${late} of ${ids.length} not in after ${groundState.loadMaskWaitMs / 1000} s; the game opens without them` }); // i18n-ignore
  // installed on the loaded network when they land (a load still under way sends its own state)
  void p.then((added) => { if (added && cs.api && !cs.midLoad) sendStateOutside(); });
}

/** Before a load (T-737): the masks of the zones the save's nodes and curve points fall in, so the
 * network is derived once (a load is about 3 s in WASM for Japan's 709 lines), and (T-4193) the street speeds of
 * the zones its bus routes meet, so the load times its buses on them and settles once (each zone's speeds landing
 * after it settle the whole network again: 13 minutes on a save with 92 bus lines in 19 zones, T-4188).
 * `masksForLoaded` still catches a zone only the drawn curves reach. */
async function masksBeforeLoad(net: Uint8Array) {
  askedAtLoad = new Set();
  if (!isMercTrack(net)) return;
  const pts = TrackApi.save_points(net), busPts = TrackApi.save_bus_points(net);
  if (!pts.length && !busPts.length) return; // undecodable: the load says so (T-4260: a save of bus lines alone has no rail points)
  const missing = zonesOfPoints(pts).filter((id) => !masksIn.has(id));
  const streets = zonesOfPoints(busPts).filter((id) => !streetsIn.has(id));
  if (!missing.length && !streets.length) return;
  for (const id of missing) askedAtLoad.add(id);
  const speeds = ensureStreets(streets);
  if (missing.length) await loadMasks(missing);
  if (streets.length) {
    loadStep(`street speeds for ${streets.length} zones`); // i18n-ignore
    await speeds;
  }
}

/** T-1447: before a clip is pasted, the masks of the zones its track meets, as any edit's (a clip in another frame is
 * converted to Mercator before pasting). */
export async function masksForClip(net: Uint8Array) {
  if (!isMercTrack(net)) return;
  const missing = zonesOfPoints(TrackApi.save_points(net)).filter((id) => !masksIn.has(id));
  if (missing.length) await loadMasks(missing);
}

/** Put a network (in the world frame) in the track model, with the masks of the zones it meets. `level`: the
 * save level a player's game was written at (T-3647, `TrackApi.set_load_level`), absent for this build's. `drop`: the
 * stations left out (`RealPart.drop`). */
export async function openNetwork(net: Uint8Array, level?: number, names?: RealNames, drop?: number[]) {
  // installed in the last game's network, the world's water and the masks would rework its track and time its buses again
  cs.api!.load(cs.emptyTrack!);
  forgetTrackGround();
  loadStep("world water, terrain index and water masks"); // i18n-ignore
  // T-5453: none waits on another; T-3478: a stalled index holds the open no longer than its blocks may; the blocks
  // follow when it lands
  await Promise.all([worldWaterBeforeLoad(), Promise.race([terrainIndexIntoModel(), new Promise((r) => setTimeout(r, LOAD_TERRAIN_WAIT_MS))]), masksBeforeLoad(net)]);
  loadStep("network into the track model"); // i18n-ignore
  if (level !== undefined) cs.api!.set_load_level(level);
  if (names) cs.api!.set_load_names(
    Float64Array.from(names.stations.flatMap(([, x, y]) => [x, y])),
    names.stations.flatMap(([old, , , name]) => [old, name]),
    Uint32Array.from(names.lines, ([id]) => id),
    names.lines.flatMap(([, old, name, bullet]) => [old, name, bullet]),
  );
  if (drop?.length) cs.api!.set_load_drop(Float64Array.from(drop));
  if (!cs.api!.load(net)) throw new Error(SAVE_DAMAGED);
  await masksForLoaded();
  loadStep("terrain under the network"); // i18n-ignore
  await terrainForLoaded();
  // T-1929: the roads under the blueprint, so its quote has them before Construct waits for them
  void roadsUnder(...blueprintPolylines());
  loadStep("network open"); // i18n-ignore
}

/** After a network is loaded: the masks of every zone its track meets that the load had not asked for yet, each
 * reworking only the track in its box (`add_water`, T-1039: the same water and prices as opening it again over them).
 * T-4072: a mask asked before the load and still on its way, or failed, is not waited for again: it is installed when
 * it lands, or fetched again by `retryGround`. */
async function masksForLoaded() {
  const a = cs.api!;
  const xy: number[] = [];
  const ni = a.nodes_info();
  for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) xy.push(ni[i + NODE_COL.x], ni[i + NODE_COL.y]);
  const ei = a.edges_info();
  for (let i = 0; i < ei.length; i += EDGE_INFO_STRIDE) {
    const r = a.edge_render(ei[i]);
    for (let k = 0; k + 2 < r.length; k += 3) xy.push(r[k], r[k + 1]);
  }
  // T-1577: the street speeds under the bus routes (their points are no track), in before the load unless a fetch
  // failed; T-2499: waited for, so the load's network is the save's alone (its
  // buses timed on them), not whichever fetch won
  const bus: number[] = [];
  for (const id of a.bus_lines()) {
    const r = a.bus_route(id);
    for (let k = 1; k + 2 < r.length; k += 3) bus.push(r[k], r[k + 1]);
  }
  const busZones = bus.length ? zonesOfPoints(bus).filter((id) => !streetsIn.has(id)) : [];
  if (busZones.length) {
    loadStep(`street speeds for ${busZones.length} zones`); // i18n-ignore
    await ensureStreets(busZones);
  }
  const zones = zonesOfPoints(xy);
  loadZones = new Set(zones);
  const missing = zones.filter((id) => !masksIn.has(id) && !askedAtLoad.has(id));
  if (missing.length) await loadMasks(missing);
}
