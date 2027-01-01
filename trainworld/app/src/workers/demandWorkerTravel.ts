import { travel_walkable, type DemandApi } from "../wasm/demand/sim";
import { cityToLonLat, cityToWorld, worldToCity, type CityId } from "../game/cities";
import { cellGroups } from "./commutersProtocol";
import { travelKey, type TravelArea, type TravelPoint, type TravelPin } from "./demandProtocol";
import type { JobCluster } from "./demandWorkerState";
import { cityNetwork, fareIn } from "./demandWorkerTools";
import { popFares } from "./popFares";

export function destination(a: DemandApi, c: JobCluster | undefined, point: TravelPoint): TravelPin | "noCell" | null {
  const { city } = point, p = worldToCity(point.x, point.y, city);
  const raw = a.travel_pin(p.x, p.y);
  if (!raw.length) return "noCell";
  const pin = { city, cell: raw[0], park: a.travel_park(raw[0]), ...cityToWorld(raw[1], raw[2], city) };
  if (!c || raw.length === 3) return { ...pin, times: new Float32Array() };
  const view = c.views.get(a);
  if (!view) return null;
  // Both stLocal arrays start at whole-network indices. Each snapshot merges independently.
  const remap = new Int32Array(view.net.stXY.length / 2).fill(-1);
  view.stLocal.forEach((local, i) => { if (local >= 0) remap[local] = c.stLocal[i]; });
  const entries = raw.subarray(3);
  for (let i = 0; i < entries.length; i += 2) {
    entries[i] = remap[entries[i]];
    if (!(entries[i] >= 0)) return null;
  }
  const m = c.net;
  const { xy, net } = cityNetwork(m, city);
  const result = a.travel_stations(entries, xy, m.lineN, m.stops, m.times, m.tph, m.cars, net, fareIn(popFares(m, city), m.hopKm));
  if (result.length !== xy.length / 2) return null;
  return { ...pin, times: Float32Array.from(c.stLocal, i => i < 0 ? Infinity : result[i]) };
}

interface CityGeometry {
  h3: BigUint64Array;
  xy: Float32Array;
  cells: Uint32Array;
  levels: Map<number, ReturnType<typeof groups>>;
  times?: { city: CityId; cell: number; version: number; minutes: Float32Array };
}

let cache = new WeakMap<DemandApi, CityGeometry>();
export function clearTravel() { cache = new WeakMap(); }

function project(a: DemandApi, c: JobCluster | undefined, city: CityId, q: TravelArea, cells: Uint32Array) {
  const { pin } = q, view = c?.views.get(a);
  const local = new Float32Array(view && pin.times.length ? view.net.stXY.length / 2 : 0).fill(Infinity);
  if (view && local.length) {
    if (pin.times.length !== view.stLocal.length) return null;
    view.stLocal.forEach((s, i) => { if (s >= 0) local[s] = pin.times[i]; });
  }
  const own = city === pin.city, p = worldToCity(pin.x, pin.y, city);
  const walk = own ? new Uint8Array() : new Uint8Array(cells.length).fill(travel_walkable(Float64Array.of(q.road), q.pinRoad)[0] ?? 0);
  const minutes = a.travel_cells(cells, local, own ? pin.cell : undefined, p.x, p.y, walk);
  return minutes.length === cells.length ? minutes : null;
}

function groups(city: CityId, { h3, xy }: Pick<CityGeometry, "h3" | "xy">, res: number) {
  const { count, groupOf, indices } = cellGroups(h3, res);
  const values = new Float64Array(4 * count);
  const n = new Uint32Array(count);
  for (let i = 0; i < groupOf.length; i++) {
    const g = groupOf[i], k = 4 * g;
    values[k] += xy[2 * i];
    values[k + 1] += xy[2 * i + 1];
    n[g]++;
  }
  for (let g = 0; g < count; g++) {
    const k = g * 4;
    [values[k], values[k + 1]] = cityToLonLat(values[k] / n[g], values[k + 1] / n[g], city);
  }
  let k = 3;
  for (const id of indices) {
    values[k] = travelKey(id);
    k += 4;
  }
  return { values, groupOf, ready: false };
}

/** Puts each group's quickest time in `rows`. */
function merge(rows: Float64Array, groupOf: ArrayLike<number>, minutes: Float32Array) {
  for (let i = 2; i < rows.length; i += 4) rows[i] = Infinity;
  for (let i = 0; i < groupOf.length; i++) {
    const k = groupOf[i] * 4 + 2;
    rows[k] = Math.min(rows[k], minutes[i]);
  }
  return rows;
}

/** In a copy of the rows, since the level keeps the network's times. */
function byCar(a: DemandApi, { cells }: CityGeometry, { values, groupOf }: ReturnType<typeof groups>, pin: TravelPin) {
  const minutes = a.travel_drives(cells, pin.cell);
  return minutes.length === cells.length ? merge(values.slice(), groupOf, minutes) : null;
}

export function travelArea(a: DemandApi, c: JobCluster | undefined, city: CityId, version: number, q: TravelArea) {
  let data = cache.get(a);
  if (!data) {
    // (the pack's own cells: an attraction's would fill the hexagon of its nearest cell twice)
    const real = a.real_cells(), h3 = a.cell_h3().slice(0, real);
    data = { h3, xy: a.cell_xy().slice(0, 2 * real), cells: Uint32Array.from(h3, (_, i) => i), levels: new Map() };
    cache.set(a, data);
  }
  const level = data.levels.get(q.res) ?? groups(city, data, q.res);
  data.levels.set(q.res, level);
  const v = q.byCar ? byCar(a, data, level, q.pin) : byNetwork(a, c, city, version, q, data, level);
  if (!v) return null;
  const out: number[] = [];
  // the box can run past 180 degrees: each cell is taken in the turn of the world nearest the box's middle
  const mid = (q.west + q.east) / 2;
  for (let i = 0; i < v.length; i += 4) {
    const x = v[i] + 360 * Math.round((mid - v[i]) / 360), y = v[i + 1];
    if (x >= q.west && x <= q.east && y >= q.south && y <= q.north) out.push(x, y, v[i + 2], v[i + 3]);
  }
  return Float64Array.from(out);
}

function byNetwork(a: DemandApi, c: JobCluster | undefined, city: CityId, version: number, q: TravelArea, data: CityGeometry, level: ReturnType<typeof groups>) {
  const { pin } = q, old = data.times;
  if (!old || old.city !== pin.city || old.cell !== pin.cell || old.version !== version) {
    const minutes = project(a, c, city, q, data.cells);
    if (!minutes) return null;
    for (const level of data.levels.values()) level.ready = false;
    data.times = { city: pin.city, cell: pin.cell, version, minutes };
  }
  if (!level.ready) merge(level.values, level.groupOf, data.times!.minutes);
  level.ready = true;
  return level.values;
}
