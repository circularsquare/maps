import { TravelFares, travel_walkable, type DemandApi } from "../wasm/demand/sim";
import { cityToLonLat, cityToWorld, worldToCity, type CityId } from "../game/cities";
import { BUBBLE_RES, cellGroups, cellWidthM } from "./commutersProtocol";
import type { TravelArea, TravelPoint, TravelPin } from "./demandProtocol";
import type { JobCluster } from "./demandWorkerState";
import { cityNetwork } from "./demandWorkerTools";
import { popFares } from "./popFares";

export function destination(a: DemandApi, c: JobCluster | undefined, point: TravelPoint): TravelPin | "noCell" | null {
  const { city } = point, p = worldToCity(point.x, point.y, city);
  const raw = a.travel_pin(p.x, p.y);
  if (!raw.length) return "noCell";
  const pin = { city, cell: raw[0], ...cityToWorld(raw[1], raw[2], city) };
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
  const m = c.net, f = popFares(m, city), z = f.zones;
  const prices = new TravelFares();
  prices.weight = f.weight;
  prices.base = f.base;
  prices.per_km = f.perKm;
  prices.transfer = f.transfer;
  prices.per_stop = f.perStop ?? 0;
  prices.limit = Float32Array.from(f.limit);
  prices.mul = f.mul;
  prices.base_mul = f.baseMul;
  prices.base_at = f.baseAt;
  prices.stop_at = f.stopAt ?? new Float32Array();
  prices.curve = f.curve;
  prices.st = z.st;
  prices.off = z.off;
  prices.usd = z.usd;
  prices.dist = z.dist;
  prices.pass_off = z.passOff;
  prices.pass = z.pass;
  const { xy, net } = cityNetwork(m, city);
  const result = a.travel_stations(entries, xy, m.lineN, m.stops, m.times, m.tph, m.cars, net, m.hopKm, prices);
  if (result.length !== xy.length / 2) return null;
  return { ...pin, times: Float32Array.from(c.stLocal, i => i < 0 ? Infinity : result[i]) };
}

interface CityTimes {
  h3: BigUint64Array;
  xy: Float32Array;
  minutes: Float32Array;
  levels: Map<number, Float64Array>;
}

// One owner per holder. The page orders a clear before the next destination or network.
let cache = new WeakMap<DemandApi, CityTimes>();
export function clearTravel() { cache = new WeakMap(); }

function project(a: DemandApi, c: JobCluster | undefined, city: CityId, q: TravelArea): CityTimes | null {
  const { pin } = q, view = c?.views.get(a);
  const local = new Float32Array(view && pin.times.length ? view.net.stXY.length / 2 : 0).fill(Infinity);
  if (view && local.length) {
    if (pin.times.length !== view.stLocal.length) return null;
    view.stLocal.forEach((s, i) => { if (s >= 0) local[s] = pin.times[i]; });
  }
  const h3 = a.cell_h3(), cells = Uint32Array.from(h3, (_, i) => i);
  const own = city === pin.city, p = worldToCity(pin.x, pin.y, city);
  const walk = own ? new Uint8Array() : new Uint8Array(cells.length).fill(travel_walkable(Float64Array.of(q.road), q.pinRoad)[0] ?? 0);
  const minutes = a.travel_cells(cells, local, own ? pin.cell : undefined, p.x, p.y, walk);
  if (minutes.length !== cells.length) return null;
  return { h3, xy: a.cell_xy(), minutes, levels: new Map() };
}

function groups(city: CityId, data: CityTimes, res: number) {
  const { h3, xy, minutes } = data;
  const { count, groupOf } = cellGroups(h3, res);
  const values = new Float64Array(4 * count);
  const n = new Uint32Array(count);
  for (let i = 0; i < groupOf.length; i++) {
    const g = groupOf[i], k = 4 * g;
    values[k] += xy[2 * i];
    values[k + 1] += xy[2 * i + 1];
    values[k + 2] = n[g] ? Math.min(minutes[i], values[k + 2]) : minutes[i];
    n[g]++;
  }
  for (let g = 0; g < count; g++) {
    const k = g * 4;
    [values[k], values[k + 1]] = cityToLonLat(values[k] / n[g], values[k + 1] / n[g], city);
    // A merged cell keeps its larger footprint at the finest detail.
    const r = res === BUBBLE_RES[0] ? Number(h3[g] >> 52n & 15n) : res;
    values[k + 3] = cellWidthM(r) * 0.75;
  }
  return values;
}

export function travelArea(a: DemandApi, c: JobCluster | undefined, city: CityId, q: TravelArea) {
  const data = cache.get(a) ?? project(a, c, city, q);
  if (!data) return null;
  cache.set(a, data);
  const v = data.levels.get(q.res) ?? groups(city, data, q.res);
  data.levels.set(q.res, v);
  const out: number[] = [];
  for (let i = 0; i < v.length; i += 4) {
    const x = v[i], y = v[i + 1];
    if (x >= q.west && x <= q.east && y >= q.south && y <= q.north) out.push(x, y, v[i + 2], v[i + 3]);
  }
  return Float64Array.from(out);
}
