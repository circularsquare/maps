// T-1881: the hillshade drawn flat where the track is priced flat. The public Terrain Tiles are a
// surface model in much of the world (towers, raised roads and SRTM's speckle read as hills in dense
// centres); the terrain classes (game/terrain.ts) are the ground the price reads. A height tile from
// zoom FLAT_MIN_Z up, where it meets loaded terrain blocks, goes to workers/demFlat.worker.ts with how
// flat each pixel's ground is, and comes back with the relief over flat ground taken out. Where no
// block is loaded the tile is drawn as it comes.

import type { DemFlatIn, DemFlatOut } from "../workers/demFlat.worker";
import { tileCacheSize } from "./tileCache";
import { terrainGrids, terrainVersion, mercLat, shadeDownloads, blockListed, blocksTouching, type ClassGrid } from "../game/terrain";

/** below this tile zoom (pixels 150 m and more) a tower block is a pixel or two and the classes are not
 * loaded for the whole view */
export const FLAT_MIN_Z = 10;
/** how long a tile waits for the terrain blocks under it (ms); one that comes later has the tile drawn
 * again (`onRedraw`) */
const GRID_WAIT_MS = 1500;
/** a tile reads its blocks this far beyond its edge: the cells round a pixel (the worker's MASK_REACH) */
const BLOCK_MARGIN_M = 500;
/** terrain PNGs kept per tile the map keeps (Settings' Map tile cache; each is wanted by its 8 neighbours) */
const BYTES_PER_TILE = 5;
/** `?rawdem=1`: the tiles as they come, for comparing */
const RAW = new URLSearchParams(location.search).has("rawdem");
/** tiles drawn flattened, and as they came (by reason), for checks */
export const demFlatStats = { flattened: 0, lowZoom: 0, noZone: 0, noGrid: 0, noFlat: 0, failed: 0 };
(globalThis as { twDemFlat?: typeof demFlatStats }).twDemFlat = demFlatStats;

const tileBytes = new Map<string, Promise<ArrayBuffer | null>>();

/** A Terrain Tiles PNG by key "z/x/y", cached (each is wanted again as a neighbour); null for none. */
export function demBytes(url: (z: number, x: number, y: number) => string, z: number, x: number, y: number): Promise<ArrayBuffer | null> {
  const n = 2 ** z;
  if (y < 0 || y >= n) return Promise.resolve(null);
  x = ((x % n) + n) % n;
  const key = `${z}/${x}/${y}`;
  let p = tileBytes.get(key);
  if (p) {
    tileBytes.delete(key);
    tileBytes.set(key, p);
    return p;
  }
  p = fetch(url(z, x, y)).then((r) => {
    if (!r.ok) throw new Error(`terrain tile ${r.status}`);
    return r.arrayBuffer();
  });
  shadeDownloads.value++; // T-2613: the status tag's "Downloading terrain…"
  p.catch(() => tileBytes.delete(key)).finally(() => shadeDownloads.value--);
  tileBytes.set(key, p);
  const cap = tileCacheSize() * BYTES_PER_TILE;
  while (tileBytes.size > cap) tileBytes.delete(tileBytes.keys().next().value!);
  return p;
}

function tileBox(z: number, x: number, y: number): [number, number, number, number] {
  const n = 2 ** z;
  return [x / n * 360 - 180, mercLat((y + 1) / n), (x + 1) / n * 360 - 180, mercLat(y / n)];
}

/** Resolves once every block in `keys` has a grid, or after GRID_WAIT_MS, or on abort. */
function gridsFor(keys: number[], signal: AbortSignal): Promise<void> {
  const ready = () => keys.every((k) => terrainGrids.has(k));
  if (ready()) return Promise.resolve();
  return new Promise((resolve) => {
    let stop = () => {};
    const done = () => { stop(); clearTimeout(timer); signal.removeEventListener("abort", done); resolve(); };
    const timer = setTimeout(done, GRID_WAIT_MS);
    signal.addEventListener("abort", done);
    stop = terrainVersion.subscribe(() => { if (ready()) done(); });
  });
}

/** tiles drawn before every block under them had come: "z/x/y" to the blocks missing */
const provisional = new Map<string, number[]>();
let redraw: ((tiles: { z: number; x: number; y: number }[]) => void) | null = null;
let redrawSoon = 0;

/** `f` is called with the tiles to load again once a grid they waited for has come. */
export function onRedraw(f: (tiles: { z: number; x: number; y: number }[]) => void) {
  redraw = f;
}

terrainVersion.subscribe(() => {
  if (!provisional.size) return;
  window.clearTimeout(redrawSoon);
  redrawSoon = window.setTimeout(() => {
    const again: { z: number; x: number; y: number }[] = [];
    for (const [key, missing] of provisional)
      if (missing.some((k) => terrainGrids.has(k))) {
        provisional.delete(key);
        const [z, x, y] = key.split("/").map(Number);
        again.push({ z, x, y });
      }
    if (again.length) redraw?.(again);
  }, 200);
});

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, (r: DemFlatOut) => void>();

function post(m: DemFlatIn): Promise<DemFlatOut> {
  if (!worker) {
    worker = new Worker(new URL("../workers/demFlat.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<DemFlatOut>) => {
      const f = pending.get(e.data.id);
      pending.delete(e.data.id);
      f?.(e.data);
    };
  }
  return new Promise((resolve) => {
    pending.set(m.id, resolve);
    worker!.postMessage(m);
  });
}

/** The tile's PNG bytes as they come, or an ImageBitmap of its heights with the relief over flat ground
 * taken out. `view`: whether the clock worker is loading the terrain blocks in view. */
export async function flattenDem(url: (z: number, x: number, y: number) => string, z: number, x: number, y: number,
  own: ArrayBuffer, signal: AbortSignal, view: boolean): Promise<ArrayBuffer | ImageBitmap> {
  if (z < FLAT_MIN_Z || RAW) return demFlatStats.lowZoom++, own;
  const [w, s, e, nn] = tileBox(z, x, y);
  // a block with no file is open sea, with no flat ground to draw and nothing to wait for
  const keys = blocksTouching(w, s, e, nn, BLOCK_MARGIN_M).filter(blockListed);
  if (!keys.length) return demFlatStats.noZone++, own;
  if (view) await gridsFor(keys, signal);
  const missing = keys.filter((k) => !terrainGrids.has(k));
  if (missing.length && view) {
    provisional.set(`${z}/${x}/${y}`, missing);
    if (provisional.size > 2000) provisional.delete(provisional.keys().next().value!);
  } else provisional.delete(`${z}/${x}/${y}`);
  if (missing.length === keys.length || signal.aborted) return demFlatStats.noGrid++, own;
  const grids = new Map<number, ClassGrid>();
  for (const k of keys) { const g = terrainGrids.get(k); if (g) grids.set(k, g); }
  const m = await post({ kind: "mask", id: nextId++, z, x, y, grids });
  if (signal.aborted) return own;
  if (m.error) return demFlatStats.failed++, console.warn(`terrain tile ${z}/${x}/${y} mask failed: ${m.error}`), own;
  const mask = m.mask;
  if (!mask) return demFlatStats.noFlat++, own;
  const tileKeys: string[] = [], bytes: (ArrayBuffer | null)[] = [];
  const n = 2 ** z;
  const got = await Promise.all([-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => (dx || dy ? demBytes(url, z, x + dx, y + dy).catch(() => null) : Promise.resolve(own)))));
  for (let k = 0; k < 9; k++) {
    const dx = (k % 3) - 1, dy = Math.floor(k / 3) - 1;
    tileKeys.push(`${z}/${(((x + dx) % n) + n) % n}/${y + dy}`);
    bytes.push(got[k]);
  }
  if (signal.aborted) return own;
  const lat = (s + nn) / 2;
  const pxM = 40075016.686 / n / 256 * Math.cos((lat * Math.PI) / 180);
  const r = await post({ kind: "flatten", id: nextId++, keys: tileKeys, bytes, mask, pxM });
  if (signal.aborted) return r.bitmap?.close(), own; // nobody takes the bitmap of a cancelled tile
  if (r.bitmap) demFlatStats.flattened++;
  else demFlatStats.failed++, console.warn(`terrain tile ${z}/${x}/${y} not flattened: ${r.error}`);
  return r.bitmap ?? own;
}
