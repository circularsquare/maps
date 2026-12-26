// T-1148: the regional market's rule for a pair of places, read from the market rows
// (market-rows.json, docs/regional.md 5.1) on the main thread: the car's and the plane's costs part
// by part, the corridor's split between them, and the places' trips. A mirror of
// sim/src/demand/intercity.rs (`car_min`, `crossing_min`, `air_min`, the per-place-pair rule in
// `build_for`, `place_eachway`) and days.rs (`share_out` for longer trips), so the trip explorer
// answers between places with no station at once and names the parts of the sim's minutes.
// checks/t1148-market-rule.mjs holds it to the sim's figures on a few thousand pairs.

import { signal } from "@preact/signals";
import { CITIES, CLOSED_BORDERS, REGISTRY, cityById, isCity, widenBox, zoneBox, zoneCountry, ZONE_REACH_M } from "./cities";
import { borderRatios } from "./borderTable";
import { dataUrl } from "./dataBase";
import { EARTH_R } from "./frame";
import { invariants } from "./invariants";
import { carUsdPerKm, curveWeight, fareWeight, incomeGroups } from "./income";
import { AVERAGE_DAY, BACK_DAY, OUT_DAY } from "./days";
import { PERIODS } from "./periods";
import { LONG_LEGS } from "./purposes";
import { PURPOSE_DAYS } from "./purposeTable";
import type { marketKinds, MarketEnd, MarketPeriod } from "./trip";
import { patientFetch } from "../workers/patientFetch";
import { gunzip, isGzip } from "../workers/packZip";
import LONGHAUL from "../../../pipeline/longhaul.json";

/** A place's market row, the fields read here. */
export interface MarketRow {
  place: number;
  lon: number;
  lat: number;
  country: string;
  inc: number;
  road: number;
  g: number;
  t: number;
  a: number;
  ta: number;
  /** people and 6 km zones (T-1373's lean) */
  pop: number;
  zones: number;
  /** trips a day each way with each place under `near_km` */
  near: [number, number][];
  /** each airport: the drive to it (minutes, people weighted) and the places it flies to direct */
  air: [number, number[]][];
  /** perceived minutes to park, mean over the place's zones */
  park: number;
  /** T-3240: its pull excess (absent: 0) */
  px?: number;
  /** T-4617: commuters a weekday from it to each place they work in (absent: none) */
  commute?: [number, number][];
}

interface Rule {
  R: number; A: number; onset_km: [number, number]; d0_km: number; G: number; D1_km: number; eps: number; eps_t: number;
  tail_onset_km: [number, number]; border_eps: number; border: number; Rt: number; near_km: number;
  pull_gamma?: number; pull_gamma_x?: number; pull_off?: string[];
  domestic?: [number, number]; domestic_by_country?: Record<string, [number, number]>;
  open_area?: string[]; open_area_border?: number; border_floors?: Record<string, number>;
}
const RULE = REGISTRY.market.rule as Rule;
const DEFAULT_OPEN_AREA = new Set(LONGHAUL.open_area);
const DEFAULT_OPEN_AREA_BORDER = LONGHAUL.open_area_border;
const DEFAULT_BORDER_FLOORS = LONGHAUL.border_floors as Record<string, number>;

export const ROAD_DETOUR = 1.25;
export const CAR_KMH = 85;
/** the drive's fixed minutes, on top of the road at `CAR_KMH` */
export const DRIVE_FIXED_MIN = 15;
/** people sharing the car on a longer trip */
export const CAR_SHARED_BY = 2;
export const AIR_TERMINAL_MIN = 135;
/** T-1430: the wait for a flight, whose frequency is not modelled (rail's planned first wait at a
 * flight every 2 hours) */
export const AIR_WAIT_MIN = 25;
export const AIR_KMH = 750;
export const AIR_FIXED_MIN = 30;
export const AIR_NO_DIRECT_MIN = 60;
/** T-1521: published average economy fares at market rates, one world fare (notes/T-1521.md) */
export const AIR_FARE_USD = 100;
export const AIR_USD_PER_KM = 0.05;
const LONG_POWER = 8;
const HOKKAIDO_LAT = 41.4;

/** A car carried over water: the fare per car in dollars and the minutes beyond the straight drive
 * (a ferry's `km` of open water, T-279). */
export interface Crossing { kind: "channel" | "tsugaru" | "ferry"; usd: number; min: number; km?: number }
const CHANNEL: Crossing = { kind: "channel", usd: 150, min: 60 };
const TSUGARU: Crossing = { kind: "tsugaru", usd: 170, min: 240 };
/** T-279: a car ferry over open water the landmass has no road across, a base plus per km; the
 * sim's numbers (intercity/drives.rs, T-2424). */
export const FERRY_MIN = 90, FERRY_KMH = 30, FERRY_USD = 80, FERRY_USD_PER_KM = 0.5;
const ferry = (km: number, n: number): Crossing => ({ kind: "ferry", usd: n * FERRY_USD + FERRY_USD_PER_KM * km, min: n * FERRY_MIN + (km / FERRY_KMH) * 60, km });

/** T-279: a pair of places' routed drive against the rule (market-drives.bin, pipeline/market_drives.py):
 * minutes and road km as ratios, and the ferries over open water. */
export interface Drive { rt: number; rk: number; ferryKm: number; ferries: number }
export const RULE_DRIVE: Drive = { rt: 1, rk: 1, ferryKm: 0, ferries: 0 };
let drives: Map<number, Drive> | null = null;
const pairKey = (a: number, b: number) => Math.min(a, b) * 65536 + Math.max(a, b);

/** A drives table's zone ids, each one's pairs with later ones, and the byte its pairs start at; null for another file. */
function drivesHead(bytes: Uint8Array): { v: DataView; ids: string[]; counts: number[]; at: number } | null {
  if (bytes.byteLength < 8 || String.fromCharCode(...bytes.subarray(0, 4)) !== "TWD1") return null;
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), dec = new TextDecoder();
  const n = v.getUint32(4, true), ids: string[] = [], counts: number[] = [];
  let at = 8;
  for (let i = 0; i < n; i++) {
    const len = bytes[at++];
    ids.push(dec.decode(bytes.subarray(at, at + len)));
    at += len;
  }
  for (let i = 0; i < n; i++, at += 2) counts.push(v.getUint16(at, true));
  return { v, ids, counts, at };
}
/** T-7520: where each zone's detours are in market-zones.bin, [start, end), zones with none left out; null for a table
 * that holds every zone's detours itself. The table's tail (sim intercity/drives.rs `Drives::decode`). */
function detoursIn(bytes: Uint8Array): Map<string, [number, number]> | null {
  const h = drivesHead(bytes);
  if (!h) return null;
  const ferries = h.at + 4 * h.counts.reduce((a, b) => a + b, 0);
  let p = ferries + 4 + 7 * h.v.getUint32(ferries, true);
  if (bytes.byteLength <= p + 4 || h.v.getUint32(p, true) !== 0) return null;
  p += 4;
  const out = new Map<string, [number, number]>();
  for (const id of h.ids) {
    const start = h.v.getUint32(p, true), len = h.v.getUint32(p + 4, true);
    if (len) out.set(id, [start, start + len]);
    p += 8;
  }
  return out;
}

/** Use this drives table (the bytes of market-drives.bin; null: every drive the rule's), as the sim's
 * `MarketPacks::set_drives` reads it. */
export function setMarketDrives(bytes: Uint8Array | null) {
  drives = null;
  const head = bytes && drivesHead(bytes);
  if (!bytes || !head) return;
  const { v, counts } = head, n = counts.length;
  const placeOf = new Map(CITIES.map((c) => [c.id as string, c.place]));
  const ids = head.ids.map((id) => placeOf.get(id));
  let p = head.at;
  const out = new Map<number, Drive>(), keys: (number | null)[] = [];
  const ratio = (q: number) => Math.fround(Math.exp(Math.fround(q / 64)));
  for (let a = 0; a < n; a++)
    for (let k = 0; k < counts[a]; k++, p += 4) {
      const pa = ids[a], pb = ids[v.getUint16(p, true)];
      const key = pa !== undefined && pb !== undefined && pa !== pb ? pairKey(pa, pb) : null;
      keys.push(key);
      if (key !== null && !out.has(key)) out.set(key, { rt: ratio(v.getInt8(p + 2)), rk: ratio(v.getInt8(p + 3)), ferryKm: 0, ferries: 0 });
    }
  const nf = v.getUint32(p, true);
  p += 4;
  for (let i = 0; i < nf; i++, p += 7) {
    const key = keys[v.getUint32(p, true)];
    const d = key != null ? out.get(key) : undefined;
    if (d) { d.ferryKm = v.getUint16(p + 4, true); d.ferries = bytes[p + 6]; }
  }
  drives = out;
}
/** Places a and b's drive: the table's, else the rule's. */
export const driveOf = (a: number, b: number): Drive => (a === b ? undefined : drives?.get(pairKey(a, b))) ?? RULE_DRIVE;

/** Longer trips' period shares on a weekday, and a Saturday's and a Sunday's trips per weekday's
 * with their own shares. */
const { out: SHARES, dayRate: WEEKEND, dayOut: WEEKEND_SHARES } = PURPOSE_DAYS.longer;

/** Longer trips departing in period `q` on demand day `day` (game/days.ts `DemandDay`: a
 * superholiday's away day a Sunday's, T-264; its going-out day twice a weekday's at a weekday's
 * timing, its coming-back day twice a weekday's at a Sunday's, T-1373, before their lean), per
 * weekday trip. */
export function longerShare(day: number, q: number): number {
  const on = (d: number) => WEEKEND[d] * WEEKEND_SHARES[d][q];
  if (day === OUT_DAY) return RUSH_LONGER * SHARES[q];
  if (day === BACK_DAY) return RUSH_LONGER * WEEKEND_SHARES[1][q];
  return day === 0 ? SHARES[q] : day === AVERAGE_DAY ? (5 * SHARES[q] + on(0) + on(1)) / 7 : on(Math.min(day, 2) - 1);
}
/** days.rs `RUSH_LONGER` */
const RUSH_LONGER = 2;
/** days.rs `lean_sign` */
const leanSign = (day: number) => (day === OUT_DAY ? 1 : day === BACK_DAY ? -1 : 0);
/** intercity.rs `LEAN` and `Market::lean`: a going-out day's lean of trips from place `a` to `b`. */
export function placeLean(a: number, b: number): number {
  const size = (r: MarketRow | undefined) => (r && r.pop > 0 ? r.pop * Math.sqrt(r.pop / Math.max(1, r.zones)) : 0);
  const x = size(marketRow(a)), y = size(marketRow(b));
  return x + y > 0 ? (0.4 * (x - y)) / (x + y) : 0;
}

// ---------------------------------------------------------------- the rows

let rows: Map<number, MarketRow> | null = null;
let loading: Promise<boolean> | null = null;
/** True once the rows are in. */
export const marketRowsReady = signal(false);

/** Use these rows ({zone id: row}, as market-rows.json). */
export function setMarketRows(byZone: Record<string, MarketRow>) {
  rows = new Map();
  // in registry order, as the sim reads them
  for (const c of CITIES) {
    const r = byZone[c.id];
    // a row with no airports or near places leaves them out
    if (r) rows.set(r.place, { ...r, air: r.air ?? [], near: r.near ?? [] });
  }
  marketRowsReady.value = true;
}
/** T-279: the routed drives' bytes, one download for the callers waiting together; null where the file is missing (a 404: every drive
 * the rule's). The demand pool sends its workers the same. A failed download is tried again and
 * then rejects, never read as missing: a big load's hundreds of requests at once can fail one
 * (ERR_INSUFFICIENT_RESOURCES), and the rule's drives are another market (T-1605). */
let drivesLoading: Promise<Uint8Array | null> | null = null;
const DRIVES_RETRY_MS = [500, 1500, 4000, 10000];
/** `detoursIn` the table last downloaded (null with no table too); undefined before the first */
let detours: Map<string, [number, number]> | null | undefined;
/** T-7520: the bytes of market-zones.bin that hold zone `id`'s detours; null where it has none there */
export async function detoursAt(id: string): Promise<[number, number] | null> {
  if (detours === undefined) await loadDrives();
  return detours?.get(id) ?? null;
}
function loadDrives(): Promise<Uint8Array | null> {
  const once = async (attempt: number): Promise<Uint8Array | null> => {
    try {
      const r = await patientFetch(dataUrl("market-drives.bin"));
      if (r.status === 404) {
        invariants.event({ rule: "pack.unreachable", id: "pack market-drives.bin", cause: "404, so every drive is the rule's" });
        detours = null;
        return null;
      }
      if (!r.ok) throw new Error(`market drives: ${r.status}`);
      // T-2486: published gzipped (a raw table starts "TWD1")
      const b = new Uint8Array(await r.arrayBuffer()), table = isGzip(b) ? await gunzip(b) : b;
      detours = detoursIn(table);
      return table;
    } catch (err) {
      if (attempt >= DRIVES_RETRY_MS.length) throw err;
      await new Promise((res) => setTimeout(res, DRIVES_RETRY_MS[attempt]));
      return once(attempt + 1);
    }
  };
  const p = (drivesLoading ??= once(0).catch((err) => { drivesLoading = null; throw err; }));
  // T-2485: the bytes (12 MB) are not kept here once in: a caller after that downloads them again
  void p.then(() => { if (drivesLoading === p) drivesLoading = null; }, () => {});
  return p;
}
/** Each caller its own copy: callers in flight together share `loadDrives`, and one transferring the bytes to
 * a worker detached them for the rest (two replacement workers reopening at once, 2026-11-06) */
export const fetchMarketDrives = (): Promise<Uint8Array | null> => loadDrives().then((b) => b && b.slice());
/** Fetch the rows once (the same file the demand pool sends its workers), with the drives. */
export function loadMarketRows(): Promise<boolean> {
  return (loading ??= Promise.all([
    patientFetch(new URL("./market-rows.json", import.meta.url).href).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`market rows: ${r.status}`)))),
    fetchMarketDrives(),
  ]).then(([j, d]) => (setMarketDrives(d), setMarketRows(j), true), (err) => { console.error(err); loading = null; return false; }));
}
export const marketRow = (place: number): MarketRow | undefined => rows?.get(place);

// ---------------------------------------------------------------- the rule

const unit = (r: MarketRow) => {
  const lon = (r.lon * Math.PI) / 180, lat = (r.lat * Math.PI) / 180;
  return [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
};
/** The great circle between two places' centres, km. */
export function placeKm(a: MarketRow, b: MarketRow): number {
  const u = unit(a), v = unit(b);
  const c = Math.hypot(u[0] - v[0], u[1] - v[1], u[2] - v[2]);
  return ((2 * EARTH_R) / 1000) * Math.asin(Math.min(c / 2, 1));
}

/** The crossings a car between the two places is carried over. */
export function crossingsOf(a: MarketRow, b: MarketRow): Crossing[] {
  const hokkaido = (r: MarketRow) => r.country === "JP" && r.lat > HOKKAIDO_LAT;
  const out: Crossing[] = [];
  if ((a.country === "GB") !== (b.country === "GB")) out.push(CHANNEL);
  if (hokkaido(a) !== hokkaido(b)) out.push(TSUGARU);
  const d = driveOf(a.place, b.place);
  if (d.ferries) out.push(ferry(d.ferryKm, d.ferries));
  return out;
}

/** The car of a longer trip over `km` (centre to centre) to a place where parking counts `park`
 * perceived minutes: each part's real amount and its perceived minutes, the money at `w` perceived
 * minutes a dollar (T-1431: the rider's, as every mode's). Money is each person's, the car shared by
 * `CAR_SHARED_BY`. */
export interface CarCost {
  km: number;
  roadKm: number;
  /** the drive routed (T-279), not the rule's */
  routed: boolean;
  /** minutes on the road, the fixed minutes included */
  driveMin: number;
  /** T-1521: what the car costs to run a km of road, US$ (the two places' countries' mean) */
  cu: number;
  /** running the car, each person's dollars */
  runUsd: number;
  /** parking where the trip ends, each person's perceived minutes */
  parkMin: number;
  crossings: Crossing[];
  /** perceived minutes a dollar */
  w: number;
  /** perceived minutes in all */
  total: number;
}
/** T-1521: a car's running cost a km between two places' rows: the mean of their countries'. */
export const pairCarUsd = (p: { country?: string } | null | undefined, q: { country?: string } | null | undefined): number =>
  0.5 * (carUsdPerKm(p?.country) + carUsdPerKm((q ?? p)?.country));
export function carCost(km: number, park: number, crossings: Crossing[], drive: Drive, w: number, cu: number): CarCost {
  const roadKm = km * ROAD_DETOUR * drive.rk;
  const driveMin = (DRIVE_FIXED_MIN + ((km * ROAD_DETOUR) / CAR_KMH) * 60) * drive.rt;
  const runUsd = (roadKm * cu) / CAR_SHARED_BY;
  const parkMin = park / CAR_SHARED_BY;
  const total = driveMin + runUsd * w + parkMin + crossings.reduce((s, c) => s + crossingMin(c, w), 0);
  return { km, roadKm, routed: drive !== RULE_DRIVE, driveMin, cu, runUsd, parkMin, crossings, w, total };
}
/** The parts of a car cost the sim gave as `total` perceived minutes over a mean distance of `km`
 * (its 6 km area pairs trip weighted): the drive and its road km as the sim gave them (T-4742: each
 * area's own detour round water included; NaN: the places' `drive` by the rule), its running and the
 * crossings, and parking (the far areas' mean) the rest. */
export function carPartsOf(km: number, total: number, crossings: Crossing[], drive: Drive, w: number, cu: number, driveMin = NaN, roadKm = NaN): CarCost {
  const c = carCost(km, 0, crossings, drive, w, cu);
  if (Number.isFinite(driveMin) && Number.isFinite(roadKm)) {
    c.driveMin = driveMin;
    c.roadKm = roadKm;
    c.runUsd = (roadKm * cu) / CAR_SHARED_BY;
    c.total = driveMin + c.runUsd * w + crossings.reduce((s, x) => s + crossingMin(x, w), 0);
  }
  return { ...c, parkMin: Math.max(0, total - c.total), total };
}
/** A crossing's perceived minutes: its minutes and each person's share of the fare at `w` a dollar. */
export const crossingMin = (c: Crossing, w: number) => c.min + (c.usd / CAR_SHARED_BY) * w;

/** A flight between two places by their best pair of airports. */
export interface FlightCost {
  /** the drives to the airport at the start and from the one at the end */
  accessFrom: number;
  accessTo: number;
  direct: boolean;
  /** minutes in the air, the flight's fixed minutes and any change included */
  flightMin: number;
  fareUsd: number;
  /** perceived minutes a dollar of it for a rider of average income, the departing country's (T-1277) */
  fw: number;
  /** every minute but the fare's */
  min: number;
  total: number;
}
function flightOf(a: MarketRow, b: MarketRow, km: number): FlightCost | null {
  let best: FlightCost | null = null;
  const ok = (x: [number, number[]]) => Number.isFinite(x[0]) && x[0] >= 0;
  const fw = fareWeight(a.country);
  // the fare is the same for every pair of airports: the least minutes
  for (const x of a.air) {
    if (!ok(x)) continue;
    for (const y of b.air) {
      if (!ok(y)) continue;
      const direct = x[1].includes(b.place) || y[1].includes(a.place);
      const flightMin = (km / AIR_KMH) * 60 + AIR_FIXED_MIN + (direct ? 0 : AIR_NO_DIRECT_MIN);
      const fareUsd = AIR_FARE_USD + AIR_USD_PER_KM * km;
      const min = Math.fround(x[0] + y[0] + AIR_TERMINAL_MIN + AIR_WAIT_MIN + flightMin);
      if (!best || min < best.min) best = { accessFrom: x[0], accessTo: y[0], direct, flightMin, fareUsd, fw, min, total: min + fareUsd * fw };
    }
  }
  return best;
}

/** T-5573: a mode costing `c` perceived minutes weighed against one costing `against` (weight 1),
 * the sim's `long_weight` (intercity.rs, with `LONG_POWER`). */
const longWeight = (c: number, against: number) => Math.exp(Math.max(-80, Math.min(80, Math.log(against / Math.max(c, 0.01)) * LONG_POWER)));

/** A pair of places as the market costs them, the same whoever builds what. */
export interface Corridor {
  km: number;
  /** under `near_km`: zone to zone pairs, and no plane */
  near: boolean;
  /** one landmass: a car can go */
  road: boolean;
  /** the car with the two places' mean parking: the cost the split is decided on */
  car: CarCost | null;
  flight: FlightCost | null;
  /** the trips not by rail: the plane's share and the car's */
  air: number;
  carShare: number;
  /** the reference mode's perceived minutes: the car's, the plane's where no car goes, or with
   * neither the car's as though a road crossed the water (the sim's `refm`) */
  refMin: number;
}
/** The corridor from place `a` to place `b`, null where either has no row. */
export function corridorOf(a: number, b: number): Corridor | null {
  const p = marketRow(a), q = marketRow(b);
  if (!p || !q || a === b) return null;
  const km = placeKm(p, q);
  const near = km < RULE.near_km;
  const road = p.road === q.road;
  const flight = near ? null : flightOf(p, q, km);
  const fw = fareWeight(p.country), cu = pairCarUsd(p, q);
  const park = 0.5 * (parkOf(p) + parkOf(q));
  const car = road ? carCost(km, park, crossingsOf(p, q), driveOf(a, b), fw, cu) : null;
  // T-1431: the share that flies over a's income groups by their trips, every mode's money at each
  // group's minutes a dollar
  let air = 0;
  if (car && flight) {
    for (const g of incomeGroups(p.country, RULE.eps)) {
      const w = fw * g.factor, c = carCost(km, park, car.crossings, driveOf(a, b), w, cu).total;
      const v = longWeight(flight.min + flight.fareUsd * w, c);
      air += g.share * (v / (1 + v));
    }
  } else if (flight) air = 1;
  const refMin = car ? car.total : flight ? flight.total : carCost(km, park, [], RULE_DRIVE, fw, cu).total;
  return { km, near, road, car, flight, air, carShare: car ? 1 - air : 0, refMin };
}
const parkOf = (r: MarketRow) => (Number.isFinite(r.park) ? Math.max(0, r.park) : 0);

/** The car from place `from` to place `to` centre to centre, paying `to`'s parking (the sim's
 * figure between two places' rows, `head_from_rows`), money at the travellers' weight
 * (`travelWeight`); null with no road between them. */
export function carBetween(from: number, to: number): CarCost | null {
  const p = marketRow(from), q = marketRow(to);
  if (!p || !q || from === to || p.road !== q.road) return null;
  return carCost(placeKm(p, q), parkOf(q), crossingsOf(p, q), driveOf(from, to), travelWeight(p.country), pairCarUsd(p, q));
}

/** T-1902: perceived minutes a dollar costs the longer trips' travellers from `country` on average:
 * the fare weight times their income groups' factors weighted by their trips (the sim's
 * `Place::trip_w`). The longer trips weigh money below a local trip's (`LONG_TRIP_MONEY`), so this
 * is what the explorer prices the car and the plane at. */
export function travelWeight(country: string | undefined): number {
  return fareWeight(country) * incomeGroups(country, RULE.eps).reduce((s, g) => s + g.share * g.factor, 0);
}

const tailOn = (d: number) => {
  const [t0, t1] = RULE.tail_onset_km;
  if (d <= t0) return 0;
  if (d >= t1) return 1;
  const x = Math.log(d / t0) / Math.log(t1 / t0);
  return x * x * (3 - 2 * x);
};
/** T-1603: the ground fades over the tail's onset window and is 0 from its end. */
const ground = (d: number) => {
  const on = Math.min(1, Math.max(0, (d - RULE.onset_km[0]) / (RULE.onset_km[1] - RULE.onset_km[0])));
  const keep = RULE.Rt === 0 ? 1 : 1 - tailOn(d);
  return on === 0 || keep === 0 ? 0 : (on * keep) / Math.max(d, RULE.d0_km) ** RULE.A;
};
const tail = (d: number) => {
  const on = tailOn(d);
  return on === 0 || RULE.Rt === 0 ? 0 : on / Math.max(d, RULE.D1_km) ** RULE.G;
};
const income = (r: MarketRow) => Math.min(r.inc, 1);
/** Per-country-pair long-trip border floor from `RULE`, falling back to `pipeline/longhaul.json`
 * when `registry.market.rule` predates these fields (intercity.rs `pair_floor`). */
function pairFloor(a: string, b: string): number {
  const floors = RULE.border_floors ?? DEFAULT_BORDER_FLOORS;
  const f = floors[a < b ? `${a}|${b}` : `${b}|${a}`];
  if (f !== undefined) return f;
  const area = RULE.open_area;
  const inArea = area ? area.includes(a) && area.includes(b) : DEFAULT_OPEN_AREA.has(a) && DEFAULT_OPEN_AREA.has(b);
  return inArea ? (RULE.open_area_border ?? DEFAULT_OPEN_AREA_BORDER) : 0;
}
/** The rule's border factor from place p to place q (intercity.rs `border_factor`). */
function ruleBorder(p: MarketRow, q: MarketRow): number {
  const general = RULE.border * income(p) ** RULE.border_eps;
  if (p.country === q.country) return 1;
  return Math.max(pairFloor(p.country, q.country), general);
}
const CLOSED = new Set(CLOSED_BORDERS);
/** T-4632, T-4634: what the long trips' border factor between two countries is multiplied by (intercity.rs `Borders`):
 * a sandbox's ratio where it has one, else 0 across a closed border, else 1. */
export function borderX(a: string, b: string): number {
  if (a === b) return 1;
  const key = a < b ? `${a}|${b}` : `${b}|${a}`;
  const r = borderRatios.value[key];
  return r ? r[0] : CLOSED.has(key) ? 0 : 1;
}
/** The border factor from place p to place q: the rule's times `borderX`, held at 1. */
function border(p: MarketRow, q: MarketRow): number {
  const b = ruleBorder(p, q), x = borderX(p.country, q.country);
  return x === 1 ? b : Math.min(1, b * x);
}
const domesticOf = (c: string): [number, number] => RULE.domestic_by_country?.[c] ?? RULE.domestic ?? [1, 1];
function pairFactors(p: MarketRow, q: MarketRow, ruleOnly = false): [number, number] {
  if (p.country === q.country) return domesticOf(p.country);
  const b = ruleOnly ? ruleBorder(p, q) : border(p, q);
  return [b, b];
}
/** T-6732: q's resort factor on far trips from p (intercity.rs `PairRule::pull`). */
function pullOf(p: MarketRow, q: MarketRow): number {
  const px = q.px ?? 0;
  if (!(px > 0) || RULE.pull_off?.includes(p.country)) return 1;
  const g = p.country === q.country ? (RULE.pull_gamma ?? 0) : (RULE.pull_gamma_x ?? 0);
  return g > 0 ? 1 + Math.expm1(g * px) : 1;
}
/** What a place brings to its longer trips with one other, `home`: both in one country (intercity.rs `PairRates::of`).
 * Every trip figure reads a row's `g`, `t`, `a` and `ta` here. */
const pairRates = (r: MarketRow, _home: boolean): Pick<MarketRow, "g" | "t" | "a" | "ta"> => r;
/** Trips a day from place p to q's attraction at `d` km (`Market::directed`), at ground/far factors `[bg, bt]`. */
function directed(p: MarketRow, q: MarketRow, d: number, [bg, bt]: [number, number] = pairFactors(p, q)): number {
  const home = p.country === q.country, from = pairRates(p, home), to = pairRates(q, home);
  const rel = income(p) > 0 ? Math.min(income(q) / income(p), 1) ** RULE.eps_t : 1;
  const gr = from.g > 0 ? bg * from.g * ground(d) * to.a : 0;
  const tl = from.t > 0 ? bt * pullOf(p, q) * from.t * tail(d) * to.ta * rel : 0;
  return gr + tl;
}
/** T-4632: what a near pair's trips from the rows (made with the rule's border factor) are multiplied by: both ways at
 * the centres, with the factor now against the rule's (`Market::near_scale`). */
function nearScale(p: MarketRow, q: MarketRow, km: number): number {
  const at = (d: number) => [directed(p, q, d) + directed(q, p, d), directed(p, q, d, pairFactors(p, q, true)) + directed(q, p, d, pairFactors(q, p, true))];
  let [now, was] = at(km);
  // (centres nearer than the ground's onset: the curve is common to both ways, so judged where it is on)
  if (!(was > 0)) [now, was] = at(Math.max(km, RULE.onset_km[1]));
  return was > 0 ? now / was : 1;
}
/** Two places' longer trips a weekday each way: near ones from the rows, far ones by the rule at
 * their centres (`place_eachway`). */
export function placeTrips(a: number, b: number): number {
  const p = marketRow(a), q = marketRow(b);
  if (!p || !q || a === b) return 0;
  const km = placeKm(p, q);
  if (km < RULE.near_km) {
    const t = (p.near.find((x) => x[0] === b) ?? q.near.find((x) => x[0] === a))?.[1] ?? 0;
    return t > 0 && borderX(p.country, q.country) !== 1 ? t * nearScale(p, q, km) : t;
  }
  return 0.5 * (directed(p, q, km) + directed(q, p, km));
}

// ---------------------------------------------------------------- T-4617: trips across a border

/** Two countries' long trips both ways a weekday, made of one entry per place on either side with trips across: its
 * trips there with no border at all (`free`: far pairs by the rule at the centres, near ones the rows' over the rule's
 * factor, split by direction at the centres as `nearScale` splits them) and the rule's factor from it (`b`, the border
 * as if open), so the rule's factors times k give sum(min(1, b k) free); and the commuters between the two a weekday,
 * both ways (the rows'), and (T-4683) those of them on a hand-listed pair of zones, by the factor it was made at. */
export interface BorderSums { b: Float64Array; free: Float64Array; commuters: number; named: [factor: number, commuters: number][] }

/** The hand-listed pairs of zones (pipeline/border_pairs.json, `market.national.named`) made at a factor above 0, each with
 * its zones' countries and places; ones naming a zone this world lacks are left out */
const NAMED = Object.entries(REGISTRY.market.national?.named ?? {}).flatMap(([key, f]) => {
  const [x, y] = key.split("|");
  return f > 0 && isCity(x) && isCity(y) ? [{ key, f, cx: zoneCountry(x), cy: zoneCountry(y), px: cityById(x).place, py: cityById(y).place }] : [];
});
/** The factor places `p` and `q` (market places) were made at as a hand-listed pair; 0 if they are not one */
const namedFactor = (p: number, q: number) => NAMED.find((n) => (n.px === p && n.py === q) || (n.px === q && n.py === p))?.f ?? 0;
/** The hand-listed pairs of zones with one in country `a` and one in `b`, by their factors, as the sim's table takes them */
export function namedAcross(a: string, b: string): Record<string, number> {
  return Object.fromEntries(NAMED.filter((n) => (n.cx === a && n.cy === b) || (n.cx === b && n.cy === a)).map((n) => [n.key, n.f]));
}

/** The pair's long trips a weekday both ways with the rule's factor times `k` (`borderX`), held at 1. */
export function borderLong(s: BorderSums, k: number): number {
  let t = 0;
  for (let i = 0; i < s.b.length; i++) t += (k === 1 ? s.b[i] : Math.min(1, s.b[i] * k)) * s.free[i];
  return t;
}
/** The share of the pair's long trips with no border that the rule's factors keep, weighed by trips: the border's own
 * long-trip factor, as if open; NaN with no trips. */
export function borderShare(s: BorderSums): number {
  let free = 0;
  for (const f of s.free) free += f;
  return free > 0 ? borderLong(s, 1) / free : NaN;
}

/** Per row, what every pair across a border reads (the rows in registry order) */
interface Across { all: MarketRow[]; u: Float64Array; inc: Float64Array; ie: Float64Array; gen: Float64Array; pullX: Float64Array; byPlace: Map<number, number>; near: (Map<number, number> | undefined)[] }
let across: { of: Map<number, MarketRow>; a: Across } | null = null;
function acrossOf(r: Map<number, MarketRow>): Across {
  if (across?.of === r) return across.a;
  const all = [...r.values()], n = all.length;
  const u = new Float64Array(3 * n), inc = new Float64Array(n), ie = new Float64Array(n), gen = new Float64Array(n), pullX = new Float64Array(n);
  all.forEach((p, i) => {
    u.set(unit(p), 3 * i);
    inc[i] = income(p);
    ie[i] = inc[i] ** RULE.eps_t;
    gen[i] = RULE.border * inc[i] ** RULE.border_eps;
    // (`pullOf` across a border: the resort factor's unfaded excess on the far part)
    const full = (p.px ?? 0) > 0 ? Math.expm1((RULE.pull_gamma_x ?? 0) * p.px!) : 0;
    pullX[i] = full > 0 ? full : 0;
  });
  const a: Across = { all, u, inc, ie, gen, pullX, byPlace: new Map(all.map((p, i) => [p.place, i])), near: new Array(n) };
  across = { of: r, a };
  return a;
}

const sumsOf = new Map<string, Promise<Map<string, BorderSums>>>();
/** Country `a`'s border sums with every other country with rows (none for a country with none), worked out once, in
 * slices so the page keeps drawing (India's 781 places against the world's take a few hundred ms in all). */
export function countrySums(a: string): Promise<Map<string, BorderSums>> {
  let p = sumsOf.get(a);
  if (!p) {
    sumsOf.set(a, (p = workSums(a)));
    p.catch(() => sumsOf.delete(a));
  }
  return p;
}
/** The border sums of two countries: from either's, else from the one with fewer places. */
export async function pairSums(a: string, b: string): Promise<BorderSums | null> {
  if (!(await loadMarketRows()) || !rows) return null;
  const own = sumsOf.has(a) ? a : sumsOf.has(b) ? b : countRows(a) <= countRows(b) ? a : b;
  return (await countrySums(own)).get(own === a ? b : a) ?? null;
}
const countRows = (c: string) => { let n = 0; for (const r of rows!.values()) if (r.country === c) n++; return n; };

async function workSums(a: string): Promise<Map<string, BorderSums>> {
  if (!(await loadMarketRows()) || !rows) throw new Error("market rows");
  const x = acrossOf(rows), { all, u, inc, ie, gen, pullX, byPlace } = x, n = all.length;
  const nearOf = (i: number) => (x.near[i] ??= new Map(all[i].near.map(([q, t]) => [q, t])));
  const codes = [...new Set(all.map((r) => r.country))], ci = new Map(codes.map((c, i) => [c, i]));
  const cOf = Int32Array.from(all, (r) => ci.get(r.country)!), me = ci.get(a) ?? -1;
  const floorWithMe = Float64Array.from(codes, (c) => (me >= 0 && c !== a ? pairFloor(a, c) : 0));
  const rb = (i: number, other: number) => Math.max(floorWithMe[other], gen[i]);
  const off = new Set(RULE.pull_off ?? []);
  const pullOff = Uint8Array.from(all, (r) => (off.has(r.country) ? 1 : 0));
  // trips a day from row i to row j's attraction at d km with no border (`directed` at b = 1)
  const free = (i: number, j: number, gr: number, tl: number) => {
    const p = pairRates(all[i], false), q = pairRates(all[j], false);
    const pull = pullOff[i] || !(pullX[j] > 0) ? 1 : 1 + pullX[j];
    const rel = inc[i] > 0 ? (inc[j] >= inc[i] ? 1 : ie[j] / ie[i]) : 1;
    return (p.g > 0 ? p.g * gr * q.a : 0) + (p.t > 0 ? pull * p.t * tl * q.ta * rel : 0);
  };
  const lists = codes.map(() => ({ b: [] as number[], free: [] as number[], commuters: 0, named: new Map<number, number>() }));
  const work = (l: (typeof lists)[number], from: number, to: number, k: number) => {
    l.commuters += k;
    const f = namedFactor(from, to);
    if (f > 0) l.named.set(f, (l.named.get(f) ?? 0) + k);
  };
  const fromHere = new Float64Array(codes.length), toHere = new Float64Array(n);
  let t0 = performance.now();
  for (let i = 0; i < n; i++) {
    if (cOf[i] !== me) continue;
    fromHere.fill(0);
    for (let j = 0; j < n; j++) {
      const cj = cOf[j];
      if (cj === me) continue;
      const c = Math.hypot(u[3 * i] - u[3 * j], u[3 * i + 1] - u[3 * j + 1], u[3 * i + 2] - u[3 * j + 2]);
      const km = ((2 * EARTH_R) / 1000) * Math.asin(Math.min(c / 2, 1));
      if (km < RULE.near_km) {
        const t = nearOf(i).get(all[j].place) ?? nearOf(j).get(all[i].place) ?? 0;
        if (!(t > 0)) continue;
        let d = km, dpq = free(i, j, ground(d), tail(d)), dqp = free(j, i, ground(d), tail(d));
        let w = rb(i, cj) * dpq + rb(j, cj) * dqp;
        if (!(w > 0)) (d = Math.max(km, RULE.onset_km[1])), (dpq = free(i, j, ground(d), tail(d))), (dqp = free(j, i, ground(d), tail(d))), (w = rb(i, cj) * dpq + rb(j, cj) * dqp);
        if (!(w > 0)) continue;
        fromHere[cj] += (2 * t * dpq) / w;
        toHere[j] += (2 * t * dqp) / w;
      } else {
        const gr = ground(km), tl = tail(km);
        fromHere[cj] += free(i, j, gr, tl);
        toHere[j] += free(j, i, gr, tl);
      }
    }
    for (let c = 0; c < codes.length; c++) if (fromHere[c] > 0) lists[c].b.push(rb(i, c)), lists[c].free.push(fromHere[c]);
    for (const [w, k] of all[i].commute ?? []) { const j = byPlace.get(w); if (j !== undefined && cOf[j] !== me) work(lists[cOf[j]], all[i].place, w, k); }
    if (performance.now() - t0 > 12) { await new Promise((r) => setTimeout(r, 0)); t0 = performance.now(); }
  }
  for (let j = 0; j < n; j++) {
    if (cOf[j] === me) continue;
    if (toHere[j] > 0) lists[cOf[j]].b.push(rb(j, cOf[j])), lists[cOf[j]].free.push(toHere[j]);
    for (const [w, k] of all[j].commute ?? []) { const i = byPlace.get(w); if (i !== undefined && cOf[i] === me) work(lists[cOf[j]], all[j].place, w, k); }
  }
  const out = new Map<string, BorderSums>();
  lists.forEach((l, c) => { if (c !== me && (l.b.length || l.commuters > 0)) out.set(codes[c], { b: Float64Array.from(l.b), free: Float64Array.from(l.free), commuters: l.commuters, named: [...l.named] }); });
  return out;
}

/** Whether any of `stations` (every stop: stations and bus stops, [lng, lat] each) is near place `place`:
 * inside its zone's box widened by `ZONE_REACH_M`, well past the market's reach to a stop (a drive of
 * 15 km from a 6 km area). With none, no transit serves the place. */
export function stationNear(place: number, stations: readonly { lng: number; lat: number }[]): boolean {
  const c = CITIES.find((x) => x.place === place);
  if (!c) return true;
  const [w, s, e, n] = widenBox(zoneBox(c), ZONE_REACH_M);
  return stations.some((p) => p.lng >= w && p.lng <= e && p.lat >= s && p.lat <= n);
}

/**
 * The trip explorer's answer between two whole places where the workers have none, each period on demand
 * day `day`: the trips as `kinds` counts them (the map's figures for the pair, `pairKindsNow`; without them the longer
 * trips from `from` to `to` by the rows), the plane's and the car's shares of the longer ones as the corridor splits
 * them, the car's minutes to `to` and the distance. No rail, since no ride is worked out. Null where either place has
 * no row.
 */
export function rowsAnswer(from: MarketEnd, to: MarketEnd, day: number, kinds?: ReturnType<typeof marketKinds> | null): (MarketPeriod | null)[] | null {
  const c = corridorOf(from.place, to.place);
  if (!c) return null;
  const trips = placeTrips(from.place, to.place) * (1 + leanSign(day) * placeLean(from.place, to.place));
  const car = carBetween(from.place, to.place);
  const wholeDay = PERIODS.reduce((s, _, q) => s + longerShare(day, q), 0);
  return PERIODS.map((_, q) => {
    // `kinds` are the day's legs; a period's longer trips are one way
    const part = longerShare(day, q) / wholeDay;
    const n = kinds ? (kinds.long / LONG_LEGS) * part : trips * longerShare(day, q);
    return {
      round: 0, trips: n, rail: 0, air: n * c.air, car: n * c.carShare,
      railPerceived: NaN, otherPerceived: NaN, carPerceived: car ? car.total : NaN, refPerceived: c.refMin, driveMin: car ? car.driveMin : NaN, roadKm: car ? car.roadKm : NaN,
      km: c.km, zonePairs: 0, served: 0, baseFarePerceived: 0, minPerUsd: curveWeight(), why: "noRail", pairs: [], routes: [], cut: 0, everyday: { legs: (kinds?.everyday ?? 0) * part, rail: 0, walk: (kinds?.walk ?? 0) * part, none: 0 }, commute: { legs: (kinds?.commute ?? 0) * part, rail: 0, none: 0 },
    };
  });
}
