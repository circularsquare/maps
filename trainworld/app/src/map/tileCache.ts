// T-5382 Stage 2: how many tiles each map source keeps once they are off screen (Settings' Map tile cache).
// MapLibre's own cap follows the viewport (60 vector and 150 terrain tiles a source on a big screen) and
// a six-city pan grew the GPU process 220-335 MB (docs/memory-breakdown.md).

import type * as maplibregl from "maplibre-gl";
import { display } from "../game/ui";
import { smallDevice } from "../workers/deviceMemory";

export const TILE_CACHE_MIN = 8;
export const TILE_CACHE_MAX = 60;
export const TILE_CACHE_STEP = 4;

/** what Auto keeps per source: little on a phone or a tight device, a moderate amount elsewhere */
export const tileCacheAuto = (): number => (smallDevice() ? 12 : 28);

/** tiles kept per source, the player's pick or Auto's */
export function tileCacheSize(picked: number | null = display.peek().tileCache): number {
  return typeof picked === "number" && Number.isFinite(picked)
    ? Math.max(TILE_CACHE_MIN, Math.min(TILE_CACHE_MAX, Math.round(picked)))
    : tileCacheAuto();
}

type Managers = Record<string, { _maxTileCacheSize: number | null }>;
type Internal = { _maxTileCacheSize: number | null; style?: { tileManagers?: Managers } };

/** the video recorder keeps every tile its camera passes (video.tsx), so the count no longer caps it */
let unbounded = false;

/** MapLibre reads its cap at creation (`maxTileCacheSize`) and gives each source's cache a copy when the
 * source is added, so a change is written to the map (for sources added later) and to each one already
 * there; they resize on the next map update. */
export function applyTileCache(map: maplibregl.Map, n: number | null = unbounded ? null : tileCacheSize()) {
  const m = map as unknown as Internal;
  m._maxTileCacheSize = n;
  for (const c of Object.values(m.style?.tileManagers ?? {})) c._maxTileCacheSize = n;
  map.triggerRepaint();
}

export function unboundTileCache(map: maplibregl.Map) {
  unbounded = true;
  applyTileCache(map);
}
