// T-1197: before a game loads, the memory it will take against what the device can spare. Demand's
// solving workers each hold every zone the game reaches, so the estimate is per worker from the zones'
// local trips, a stand-in for their packs' size known before anything downloads. A game is refused
// when a worker would pass what one browser worker can hold, or, on a device that reports less than
// 8 GB, when the whole game would take most of it. Thresholds: DECISIONS.md 2026-10-24 (T-1197).
// T-1223: zones not looked at are held coarse (workers/demandLod.ts), so a game is judged at the least
// it can take: its biggest zone fine and the rest coarse (every zone coarse with the setting, T-4117).
// T-4744: before loading, a saved game is judged on the zones its stations are in, the least its workers
// will hold; its `opened` list also keeps every zone track crosses or a station once reached, which no worker
// holds (551 against 336 on a player's East Asia save). The zones the network reaches are judged again once
// it is in (demandClient's `stationsAhead`).

import { t } from "../i18n";
import { cityById, isCity } from "./cities";
import { decodeSave, readStored, type SaveHeader } from "../workers/saveFile";
import { poolBytes, workersFor } from "../workers/demandClient";
import { Holding, MARKET_UNIT } from "../workers/demandPlan";
import { deviceGB } from "../workers/deviceMemory";
import { COARSE_SHARE, GB_PER_MTRIPS } from "../workers/demandLod";
import { SPLIT } from "../workers/exactSum";
import { coarseDemand } from "./ui";


/** GB a solving worker takes outside its WebAssembly memory: its JS heap (0.1) and the allocator and
 * peak slack that come with each extra worker. Fitted to the peaks of T-3071's runs (notes/T-3071.md) */
const WORKER_BASE_GB = 0.2;
/** GB of a solving worker's WebAssembly memory that no zone adds (the market and the network's set-up),
 * then `GB_PER_MTRIPS` per million local trips a day held fine: 0.38 on New York, 1.29 on all of China */
const WASM_BASE_GB = 0.29;
/** GB of WebAssembly memory a solving worker without the market starts at under `?split=1` (33 MB WASM floor) */
const SPLIT_WASM_FLOOR_GB = 0.033;
/** GB the page takes besides the solving workers (map, network, the clock worker, the aux worker),
 * and per zone (T-3071: New York's real save peaks 2.4 GB at one worker, all of China 4.5) */
const PAGE_GB = 1.8, PAGE_GB_PER_ZONE = 0.005;
/** T-4263, T-5382 Stage 1: GB of the aux worker's WebAssembly memory, which holds commute copies of only the zones on
 * or near screen fine (its floor, then per million local trips a day of the largest zone) */
const AUX_BASE_GB = 0.03, AUX_GB_PER_MTRIPS = 0.00015;
/** a browser worker's memory cannot pass 4 GB; past this a solve stops partway */
const WORKER_CAP_GB = 3.5;
/** of a device reporting under 8 GB (`navigator.deviceMemory`, which never reports more than 8), the
 * share a game may take */
const DEVICE_SHARE = 0.75;

/** `wasmGB`: one solving worker's WebAssembly memory holding everything; `maxWasmGB`: the largest solving
 * worker's WebAssembly memory under the plan (`wasmGB` when unsplit or on one worker); `workerGB` with its JS
 * heap; `auxGB`: the aux worker's WebAssembly memory */
export interface MemoryNeed { zones: number; wasmGB: number; maxWasmGB: number; workerGB: number; auxGB: number; workers: number; totalGB: number }

/** The memory a game reaching `zones` will take, its biggest zone fine (coarse with the setting) and the others coarse. */
export function memoryNeed(zones: readonly string[]): MemoryNeed {
  const fine = !coarseDemand();
  let trips = 0, most = 0, mostId = "";
  for (const id of zones) if (isCity(id)) {
    const t = cityById(id).localTrips ?? 0;
    trips += t;
    if (t > most) { most = t; mostId = id; }
  }
  const wasmGB = WASM_BASE_GB + GB_PER_MTRIPS * ((fine ? 1 : COARSE_SHARE) * most + COARSE_SHARE * (trips - most)) / 1e6;
  const workerGB = WORKER_BASE_GB + wasmGB;
  const workers = workersFor(workerGB * 2 ** 30);
  let maxWasmGB = wasmGB;
  if (SPLIT === "plan" && workers > 1) {
    const h = new Holding(workers);
    const per = new Array<number>(workers).fill(SPLIT_WASM_FLOOR_GB);
    per[h.holder(MARKET_UNIT)] = WASM_BASE_GB;
    for (const id of zones) if (isCity(id)) {
      const t = cityById(id).localTrips ?? 0;
      const w = h.holder(id, t);
      per[w] += (GB_PER_MTRIPS * t / 1e6) * (fine && id === mostId ? 1 : COARSE_SHARE);
    }
    maxWasmGB = Math.max(...per);
  }
  return { zones: zones.length, wasmGB, maxWasmGB, workerGB, auxGB: AUX_BASE_GB + AUX_GB_PER_MTRIPS * most / 1e6, workers, totalGB: PAGE_GB + PAGE_GB_PER_ZONE * zones.length + poolBytes(workerGB * 2 ** 30, workers) / 2 ** 30 };
}

const gb = (n: number) => (n < 10 ? n.toFixed(1) : n.toFixed(0));
/** `soft`: a warning the player may load past. The browser rounds a device's memory down and stops at 8,
 * so the device check is a guess; the worker cap is not (T-3061). */
export interface Refusal { text: string; soft: boolean }
/** Why a game reaching `zones` will not fit here; null if it will. The device's guess is judged only when
 * `soft` (a caller that can offer to load anyway). */
export function memoryRefusal(zones: readonly string[], soft = false): Refusal | null {
  const need = memoryNeed(zones);
  if (need.maxWasmGB > WORKER_CAP_GB) return { text: t("memoryCheck.zones", { zones: need.zones, gb: gb(need.maxWasmGB) }), soft: false };
  const device = deviceGB();
  if (soft && device !== undefined && device < 8 && need.totalGB > DEVICE_SHARE * device) return { text: t("memoryCheck.device", { need: gb(need.totalGB) }), soft: true };
  return null;
}

/** The zones a saved game's demand will hold at least: those its slot's stations are in; a file, which has no
 * slot, by the zones its save lists as opened. None that are inactive (T-7505). */
export function zonesOf(header: SaveHeader | null, slot?: { cities?: string[]; inactive?: string[] }): string[] {
  const own = !!slot?.cities?.length, off = new Set((own ? slot : header)?.inactive);
  return (own ? slot!.cities! : header?.opened ?? []).filter((id) => !off.has(id));
}

/** T-1197: why the save in `bytes` (a file) or slot `key` will not fit here; null if it will or cannot be read. */
export async function saveRefusal(src: { bytes: Uint8Array; cities?: string[]; inactive?: string[] } | { key: string }, soft = false): Promise<Refusal | null> {
  try {
    const slot = "bytes" in src ? src : await readStored(src.key);
    if (!slot?.bytes) return null;
    const header = slot.cities?.length ? null : (await decodeSave(slot.bytes)).header;
    return memoryRefusal(zonesOf(header, slot), soft);
  } catch { return null; }
}
