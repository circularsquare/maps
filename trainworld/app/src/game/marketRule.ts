// T-1148: the regional market's rule for a pair of places, read from the market rows
// (market-rows.json, docs/demand-market.md "Fares and choices") on the main thread: the car's and the plane's costs part
// by part, the corridor's split between them, and the places' trips. A mirror of
// sim/src/demand/intercity.rs (`car_min`, `crossing_min`, `air_min`, the per-place-pair rule in
// `build_for`, `place_eachway`) and days.rs (`share_out` for longer trips), so the trip explorer
// answers between places with no station at once and names the parts of the sim's minutes.
// checks/t1148-market-rule.mjs holds it to the sim's figures on a few thousand pairs.

import { signal } from "@preact/signals";
import { CITIES, REGISTRY, cityById, isCity, widenBox, zoneBox, zoneCountry, ZONE_REACH_M } from "./cities";
import { borderRatios } from "./borderTable";
import { dataUrl } from "./dataBase";
import { EARTH_R } from "./frame";
import { invariants } from "./invariants";
import { carUsdPerKm, curveWeight, fareWeight, incomeGroups } from "./income";
import { AVERAGE_DAY, AWAY_DAY, BACK_DAY, OUT_DAY } from "./days";
import { PERIODS } from "./periods";
import { LONG_LEGS } from "./purposes";
import { HOLIDAY_B, LONGER_WEEK, PURPOSE_DAYS } from "./purposeTable";
import type { marketKinds, MarketEnd, MarketPeriod } from "./trip";
import { patientFetch } from "../workers/patientFetch";
import { gunzip, isGzip } from "../workers/packZip";

/** A place's market row, the fields read here. */
export interface MarketRow {
  place: number;
  lon: number;
  lat: number;
  country: string;
  inc: number;
  road: number;
  g: number;
  near_open: number;
  fx: number;
  tx: number;
  a: number;
  ta: number;
  /** T-7842: the holiday extra's part of `ta` for visitors from its country and from abroad (absent: none) */
  hh?: number;
  hx?: number;
  /** people and 6 km zones (T-1373's lean) */
  pop: number;
  fh?: number;
  th?: number;
  zones: number;
  /** trips a day each way with each place under `near_km` */
  near: [number, number][];
  /** each airport: the drive to it (minutes, people weighted) and the places it flies to direct */
  air: [number, number[]][];
  /** perceived minutes to park, mean over the place's zones */
  park: number;
  /** T-4617: commuters a weekday from it to each place they work in (absent: none) */
  commute?: [number, number][];
}

interface Rule {
  A: number; onset_km: [number, number]; d0_km: number; eps: number;
  tail_onset_km: [number, number]; near_km: number;
  domestic: number; domestic_fall: number;
  near_abroad: number; border_table: Record<string, string>;
}
const RULE = REGISTRY.market.rule as Rule;
/** Metres in a straight line from which the longer trips start. */
export const LONG_ONSET_M = RULE.onset_km[0] * 1000;
const columns = new Map(Object.keys(RULE.border_table).sort().map((c, i) => [c, i]));
const numbers = new Map(Object.entries(RULE.border_table).map(([c, row]) => [c, row.trim().split(/\s+/).map(Number)]));
const borderNumber = (a: string, b: string) => numbers.get(a)?.[columns.get(b)!] ?? 0;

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
/** Places at least this far apart have flights. */
export const AIR_FROM_KM = RULE.near_km;
export const LONG_POWER = 8;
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
/** The table in use: its own bytes, searched in place (millions of decoded pairs ran phones out of memory). */
interface DriveTable {
  bytes: Uint8Array;
  /** by place, its zone's number in the table; -1 where the table doesn't list it */
  zoneAt: Int32Array;
  /** by zone number, and one past the last: its first pair, counted from the byte `at`. A pair is 4 bytes: the
   * other zone's number (u16, above this one's, ascending), then `rt` and `rk` */
  first: Int32Array;
  at: number;
  /** [km, ferries] by `pairKey` of the two zones' numbers */
  ferries: Map<number, [number, number]>;
}
let drives: DriveTable | null = null;
/** a ratio by its byte in the table, a signed 64th of its natural log */
const RATIOS = Float32Array.from({ length: 256 }, (_, q) => Math.exp(Math.fround(((q << 24) >> 24) / 64)));
/** by place, the least `rt` of its drives, at most 1 */
let leastRt = new Float32Array();
/** No drive to or from a place takes less than this part of the rule's minutes. */
export const leastDriveRatio = (place: number) => leastRt[place] ?? 1;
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
/** T-7520: where each zone's detours are in market-zones.bin, [start, end), zones with none left out. The table's tail
 * (sim intercity/drives.rs `Drives::decode`). */
function detoursIn(bytes: Uint8Array): Map<string, [number, number]> {
  const out = new Map<string, [number, number]>();
  const h = drivesHead(bytes);
  if (!h) return out;
  const ferries = h.at + 4 * h.counts.reduce((a, b) => a + b, 0);
  let p = ferries + 4 + 7 * h.v.getUint32(ferries, true);
  if (bytes.byteLength !== p + 4 + 8 * h.ids.length + 36 || h.v.getUint32(p, true) !== 0) throw new Error("invalid market drives");
  p += 4;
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
  leastRt = new Float32Array(CITIES.reduce((n, c) => Math.max(n, c.place + 1), 0)).fill(1);
  const head = bytes && drivesHead(bytes);
  if (!bytes || !head) return;
  const { v, counts, at } = head, n = counts.length;
  const placeOf = new Map(CITIES.map((c) => [c.id as string, c.place]));
  const places = head.ids.map((id) => placeOf.get(id));
  const zoneAt = new Int32Array(leastRt.length).fill(-1);
  places.forEach((place, z) => { if (place !== undefined) zoneAt[place] = z; });
  const first = new Int32Array(n + 1);
  counts.forEach((c, z) => { first[z + 1] = first[z] + c; });

  // a ferry names its pair by that pair's number in the file, so these are read before any list is sorted
  const ferries: DriveTable["ferries"] = new Map();
  let p = at + 4 * first[n];
  const nf = v.getUint32(p, true);
  p += 4;
  for (let i = 0; i < nf; i++, p += 7) {
    const pair = v.getUint32(p, true);
    if (pair >= first[n]) continue;
    let z = 0, above = n;
    while (above - z > 1) {
      const mid = (z + above) >> 1;
      if (first[mid] <= pair) z = mid;
      else above = mid;
    }
    ferries.set(pairKey(z, v.getUint16(at + 4 * pair, true)), [v.getUint16(p + 4, true), bytes[p + 6]]);
  }

  // The search needs each list ascending, which the pipeline writes only because its rows come in order: a list
  // that isn't is sorted, in a copy that leaves the caller's bytes as the sim reads them.
  let own = bytes;
  for (let z = 0; z < n; z++) {
    const from = at + 4 * first[z], to = at + 4 * first[z + 1], pa = places[z];
    let last = z, sorted = true;
    for (let q = from; q < to; q += 4) {
      const other = own[q] | (own[q + 1] << 8);
      if (other <= z) throw new Error("invalid market drives");
      if (other <= last) sorted = false;
      last = other;
      const pb = places[other];
      if (pa === undefined || pb === undefined) continue;
      const rt = RATIOS[own[q + 2]];
      if (rt < leastRt[pa]) leastRt[pa] = rt;
      if (rt < leastRt[pb]) leastRt[pb] = rt;
    }
    if (sorted) continue;
    if (own === bytes) own = bytes.slice();
    const list = own.subarray(from, to);
    Array.from({ length: counts[z] }, (_, k) => list.slice(4 * k, 4 * k + 4))
      .sort((a, b) => a[0] + 256 * a[1] - b[0] - 256 * b[1])
      .forEach((pair, k) => list.set(pair, 4 * k));
  }
  drives = { bytes: own, zoneAt, first, at, ferries };
}
/** Places a and b's drive: the table's, else the rule's. */
export function driveOf(a: number, b: number): Drive {
  if (!drives || a === b) return RULE_DRIVE;
  const { bytes, zoneAt, first, at, ferries } = drives;
  const x = zoneAt[a] ?? -1, y = zoneAt[b] ?? -1;
  if (x < 0 || y < 0) return RULE_DRIVE;
  const zone = Math.min(x, y), other = Math.max(x, y);
  const otherAt = (pair: number) => bytes[at + 4 * pair] | (bytes[at + 4 * pair + 1] << 8);
  let lo = first[zone], hi = first[zone + 1];
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (otherAt(mid) < other) lo = mid + 1;
    else hi = mid;
  }
  if (lo === first[zone + 1] || otherAt(lo) !== other) return RULE_DRIVE;
  const [ferryKm, count] = ferries.get(pairKey(x, y)) ?? [0, 0];
  return { rt: RATIOS[bytes[at + 4 * lo + 2]], rk: RATIOS[bytes[at + 4 * lo + 3]], ferryKm, ferries: count };
}

/** A place's 6 km square. `road`: the landmass its roads are on, undefined on an island of its own. `detour`: what it makes of the
 * drive's minutes to another place. */
export interface Square { road?: number; detour: (place: number) => number }
interface SquarePack { zone_m: number; road: number; zones: [number, number][]; zone_parts?: [number, number][][];
  parts?: { people: number[]; open: number[]; landmass: number[] } }
/** The square of a place at `x`, `y` (its own metres), from its market pack and its block of market-zones.bin, as the sim reads them
 * (`part_lands` and `zone_lands` in intercity.rs, `Drives::zone`). */
export function squareAt(pack: Uint8Array, block: Uint8Array, x: number, y: number): Square {
  const { zone_m: m, road: main, zones, zone_parts, parts } = JSON.parse(new TextDecoder().decode(pack)) as SquarePack;
  const square = zones.findIndex(([a, b]) => a === Math.floor(x / m) && b === Math.floor(y / m));
  const part = zone_parts?.[square]?.[0]?.[0], most = parts ? parts.people.indexOf(Math.max(...parts.people)) : -1;
  const road = !parts || part === undefined || part === most ? main
    : parts.open[part] || parts.landmass[part] !== parts.landmass[most] ? parts.landmass[part] : undefined;
  const found = new Map<number, number>(), u16 = (i: number) => block[i] | block[i + 1] << 8;
  for (let at = 4; square >= 0 && at < block.length;) {
    const other = u16(at + 2), n = u16(at + 4) & 0x7fff, dense = u16(at + 4) > 0x7fff, first = at + 6;
    at = first + n * (dense ? 2 : 4);
    if (dense && square < n) found.set(other, RATIOS[block[first + 2 * square]]);
    if (!dense) for (let i = first; i < at; i += 4) if (u16(i) === square) found.set(other, RATIOS[block[i + 2]]);
  }
  return { road, detour: place => found.get(drives?.zoneAt[place] ?? -1) ?? 1 };
}

/** Longer trips' period shares on a weekday, and a Saturday's and a Sunday's trips per weekday's
 * with their own shares. */
const { out: SHARES, dayRate: WEEKEND, dayOut: WEEKEND_SHARES } = PURPOSE_DAYS.longer;

const WEEKDAY_RATE = LONGER_WEEK / (5 + WEEKEND[0] + WEEKEND[1]);

/** Departures per stored trip, before the rush days' lean or the weekend's touristy extra. */
export function longerShare(day: number, q: number): number {
  const on = (d: number) => WEEKEND[d] * WEEKEND_SHARES[d][q];
  if (day === OUT_DAY) return RUSH_LONGER * SHARES[q];
  if (day === BACK_DAY) return RUSH_LONGER * WEEKEND_SHARES[1][q];
  return WEEKDAY_RATE * (day === 0 ? SHARES[q] : day === AVERAGE_DAY ? (5 * SHARES[q] + on(0) + on(1)) / 7 : on(Math.min(day, 2) - 1));
}
/** Longer trips and commutes on demand day `day` per weekday's (their rows' day rates in purposeTable.ts) */
export const longDay = (day: number) => PERIODS.reduce((s, _, q) => s + longerShare(day, q), 0);
const WORK_RATE = PURPOSE_DAYS.work.dayRate;
export const workDay = (day: number) => (day === 0 || day === OUT_DAY ? 1 : day === AVERAGE_DAY ? 5 / 7 + (WORK_RATE[0] + WORK_RATE[1]) / 7 : day === AWAY_DAY || day === BACK_DAY ? WORK_RATE[1] : WORK_RATE[day - 1]);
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
/** `detoursIn` the table last downloaded (empty with no table); undefined before the first */
let detours: Map<string, [number, number]> | undefined;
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
        detours = new Map();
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
  ]).then(([j, d]) => (setMarketDrives(d), setMarketRows(j), true))
    .catch((err) => { console.error(err); loading = null; return false; }));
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
/** `km` is the great circle between them, `AIR_FROM_KM` or more. */
export function flightOf(a: MarketRow, b: MarketRow, km: number): FlightCost | null {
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
    for (const { share, w } of travelGroups(p.country)) {
      const c = carCost(km, park, car.crossings, driveOf(a, b), w, cu).total;
      const v = longWeight(flight.min + flight.fareUsd * w, c);
      air += share * (v / (1 + v));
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
/** The longer trips' travellers from `country` by income group: each one's part of the trips and minutes a dollar. */
export function travelGroups(country: string | undefined): { share: number; w: number }[] {
  const w = fareWeight(country);
  return incomeGroups(country, RULE.eps).map((g) => ({ share: g.share, w: w * g.factor }));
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
  const keep = 1 - tailOn(d);
  return on === 0 || keep === 0 ? 0 : (on * keep) / Math.max(d, RULE.d0_km) ** RULE.A;
};
const tail = (d: number) => {
  const on = tailOn(d);
  return on === 0 ? 0 : on / d ** RULE.domestic_fall;
};
export function borderX(a: string, b: string): number {
  if (a === b) return 1;
  const key = a < b ? `${a}|${b}` : `${b}|${a}`;
  return borderRatios.value[key]?.[0] ?? 1;
}
function abroadFactors(p: MarketRow, q: MarketRow, km: number, n: number): [number, number] {
  return [n * RULE.near_abroad * p.near_open, km < RULE.near_km ? 0 : n * p.fx * q.tx];
}
function pairFactors(p: MarketRow, q: MarketRow, km: number): [number, number] {
  if (p.country === q.country) return [RULE.domestic, km < RULE.near_km ? 0 : (p.fh ?? 0) * (q.th ?? 1)];
  return abroadFactors(p, q, km, borderNumber(p.country, q.country) * borderX(p.country, q.country));
}
function directed(p: MarketRow, q: MarketRow, [bg, bt]: [number, number], gr: number, tl: number): number {
  return (p.g > 0 ? bg * p.g * gr * q.a : 0) + (p.pop > 0 ? bt * p.pop * tl * q.ta : 0);
}
/** Two places' stored longer trips each way: near ones from the rows, far ones by the rule at
 * their centres (`place_eachway`). */
export function placeTrips(a: number, b: number): number {
  const p = marketRow(a), q = marketRow(b);
  if (!p || !q || a === b) return 0;
  const km = placeKm(p, q);
  if (km < RULE.near_km) {
    const t = (p.near.find((x) => x[0] === b) ?? q.near.find((x) => x[0] === a))?.[1] ?? 0;
    return t * borderX(p.country, q.country);
  }
  const gr = ground(km), tl = tail(km);
  return 0.5 * (directed(p, q, pairFactors(p, q, km), gr, tl) + directed(q, p, pairFactors(q, p, km), gr, tl));
}

/** A place's row with its holiday extra alone to draw visitors by, for those from its country or from abroad. */
function holidayDraw(to: MarketRow, abroad: boolean): MarketRow {
  const v = (abroad ? to.hx : to.hh) ?? 0, part = Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0;
  return { ...to, a: Math.max(0, to.a - to.pop * Math.min(to.inc, 1) ** RULE.eps), ta: to.ta * part };
}
/** One direction's trips over `km`, and the holiday share of them (`extra`: `holidayDraw` of `to`): `HOLIDAY_B` of a trip's
 * ordinary draw and all of its destination's holiday extra. Near places' trips come from the rows (`placeTrips`), so theirs
 * here count only against the other way's. */
function way(from: MarketRow, to: MarketRow, extra: MarketRow, km: number): [number, number] {
  const near = km < RULE.near_km, gr = near ? 1 : ground(km), tl = near ? 0 : tail(km), least = HOLIDAY_B[from.country === to.country ? 0 : 1];
  const f = pairFactors(from, to, km), whole = directed(from, to, f, gr, tl);
  return [whole, whole > 0 ? least + ((1 - least) * directed(from, extra, f, gr, tl)) / whole : least];
}
/** The share of two places' longer trips, both ways together, that are holidays (sim `holiday_parts`); 0 where either
 * has no row. */
export function holidayShare(a: number, b: number): number {
  const p = marketRow(a), q = marketRow(b);
  if (!p || !q) return 0;
  const abroad = p.country !== q.country, km = placeKm(p, q);
  const [ab, out] = way(p, q, holidayDraw(q, abroad), km), [ba, home] = way(q, p, holidayDraw(p, abroad), km);
  const res = ab + ba > 0 ? ab / (ab + ba) : 0.5;
  return res * out + (1 - res) * home;
}

/** T-8511: place `a`'s corridors as the sim's table has them (`place_rows`), from the market rows alone: with each other place
 * the stored longer trips both ways, the commute legs, and the shares of the longer trips not by rail that fly and that drive. */
export function placeTable(a: number): { other: number; longer: number; commute: number; air: number; car: number }[] {
  const p = marketRow(a);
  if (!p || !rows) return [];
  const out = [], own = new Map(p.commute);
  for (const q of rows.values()) {
    const b = q.place;
    if (b === a) continue;
    const longer = 2 * placeTrips(a, b);
    let commute = 2 * ((own.get(b) ?? 0) + (q.commute?.find((x) => x[0] === a)?.[1] ?? 0));
    if (commute && p.country !== q.country) {
      const [c, d] = [p.country, q.country].sort(), r = borderRatios.value[`${c}|${d}`], named = r?.[2] && namedKey(a, b);
      commute *= (named ? r[2]![named] : undefined) ?? r?.[1] ?? 1;
    }
    if (!(longer + commute > 0)) continue;
    const there = corridorOf(a, b)!, air = 0.5 * (there.air + corridorOf(b, a)!.air);
    out.push({ other: b, longer, commute, air, car: there.road ? 1 - air : 0 });
  }
  return out;
}

// ---------------------------------------------------------------- T-4617: trips across a border

/** Long trips at number 1, in country key order so either country's cached sums work. */
export interface BorderSums { out: number; back: number; commuters: number; named: Map<string, number> }

/** The hand-listed pairs of zones (pipeline/border_pairs.json, `market.national.named`) made at a factor above 0, each with
 * its zones' countries and places; ones naming a zone this world lacks are left out */
const NAMED = Object.entries(REGISTRY.market.national?.named ?? {}).flatMap(([key, f]) => {
  const [x, y] = key.split("|");
  return f > 0 && isCity(x) && isCity(y) ? [{ key, f, cx: zoneCountry(x), cy: zoneCountry(y), placeX: cityById(x).place, placeY: cityById(y).place }] : [];
});
const namedKey = (p: number, q: number) => NAMED.find((n) => (n.placeX === p && n.placeY === q) || (n.placeX === q && n.placeY === p))?.key;
export function namedAcross(a: string, b: string): Record<string, number> {
  return Object.fromEntries(NAMED.filter((n) => (n.cx === a && n.cy === b) || (n.cx === b && n.cy === a)).map((n) => [n.key, n.f]));
}

export function borderLong(key: string, s: BorderSums, k: number): number {
  const [a, b] = key.split("|");
  return k * (borderNumber(a, b) * s.out + borderNumber(b, a) * s.back);
}
export function borderShare(key: string, s: BorderSums): number {
  const free = s.out + s.back;
  return free > 0 ? borderLong(key, s, 1) / free : NaN;
}

/** Per row, what every pair across a border reads (the rows in registry order) */
interface Across { all: MarketRow[]; u: Float64Array; byPlace: Map<number, number>; near: (Map<number, number> | undefined)[] }
let across: { of: Map<number, MarketRow>; a: Across } | null = null;
function acrossOf(r: Map<number, MarketRow>): Across {
  if (across?.of === r) return across.a;
  const all = [...r.values()], n = all.length;
  const u = new Float64Array(3 * n);
  all.forEach((p, i) => u.set(unit(p), 3 * i));
  const a: Across = { all, u, byPlace: new Map(all.map((p, i) => [p.place, i])), near: new Array(n) };
  across = { of: r, a };
  return a;
}
/** Rows `i` and `j`'s `placeKm` */
function kmAcross({ u }: Across, i: number, j: number): number {
  const c = Math.hypot(u[3 * i] - u[3 * j], u[3 * i + 1] - u[3 * j + 1], u[3 * i + 2] - u[3 * j + 2]);
  return ((2 * EARTH_R) / 1000) * Math.asin(Math.min(c / 2, 1));
}
/** Rows `i` and `j`'s stored trips each way where they are near, the border's multiplier left out */
function nearAcross(x: Across, i: number, j: number): number {
  const of = (k: number) => (x.near[k] ??= new Map(x.all[k].near.map(([q, t]) => [q, t])));
  return of(i).get(x.all[j].place) ?? of(j).get(x.all[i].place) ?? 0;
}
/** Waits a moment once it has been 12 ms since the last wait, so the page keeps drawing under a long sum. */
function breather(): () => Promise<void> | void {
  let t0 = performance.now();
  return () => (performance.now() - t0 > 12 ? new Promise<void>((r) => setTimeout(r, 0)).then(() => { t0 = performance.now(); }) : undefined);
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
  const x = acrossOf(rows), { all, byPlace } = x, n = all.length;
  const codes = [...new Set(all.map((r) => r.country))], ci = new Map(codes.map((c, i) => [c, i]));
  const cOf = Int32Array.from(all, (r) => ci.get(r.country)!), me = ci.get(a) ?? -1;
  const outN = codes.map((b) => borderNumber(a, b)), backN = codes.map((b) => borderNumber(b, a));
  const free = (p: MarketRow, q: MarketRow, km: number, gr: number, tl: number) => directed(p, q, abroadFactors(p, q, km, 1), gr, tl);
  const lists: BorderSums[] = codes.map(() => ({ out: 0, back: 0, commuters: 0, named: new Map() }));
  const work = (l: BorderSums, from: number, to: number, k: number) => {
    l.commuters += k;
    const key = namedKey(from, to);
    if (key) l.named.set(key, (l.named.get(key) ?? 0) + k);
  };
  const rest = breather();
  for (let i = 0; i < n; i++) {
    if (cOf[i] !== me) continue;
    for (let j = 0; j < n; j++) {
      const cj = cOf[j];
      if (cj === me) continue;
      const km = kmAcross(x, i, j), p = all[i], q = all[j], sum = lists[cj];
      if (km < RULE.near_km) {
        const t = nearAcross(x, i, j);
        if (!(t > 0)) continue;
        // The ground curve cancels in the split, even for centres below its onset.
        const dpq = free(p, q, km, 1, 0), dqp = free(q, p, km, 1, 0);
        const w = outN[cj] * dpq + backN[cj] * dqp;
        if (!(w > 0)) continue;
        sum.out += (2 * t * dpq) / w;
        sum.back += (2 * t * dqp) / w;
      } else {
        const gr = ground(km), tl = tail(km);
        sum.out += free(p, q, km, gr, tl);
        sum.back += free(q, p, km, gr, tl);
      }
    }
    for (const [w, k] of all[i].commute ?? []) { const j = byPlace.get(w); if (j !== undefined && cOf[j] !== me) work(lists[cOf[j]], all[i].place, w, k); }
    await rest();
  }
  for (let j = 0; j < n; j++) {
    if (cOf[j] === me) continue;
    for (const [w, k] of all[j].commute ?? []) { const i = byPlace.get(w); if (i !== undefined && cOf[i] === me) work(lists[cOf[j]], all[j].place, w, k); }
  }
  const out = new Map<string, BorderSums>();
  lists.forEach((l, c) => {
    if (a > codes[c]) [l.out, l.back] = [l.back, l.out];
    if (c !== me && (l.out + l.back > 0 || l.commuters > 0)) out.set(codes[c], l);
  });
  return out;
}

/** T-8563: a place's visitors, as stored trips each way, and the ones on holiday */
export interface Visitors { home: number; homeHolidays: number; abroad: number; abroadHolidays: number }
let visitorsOf: { country: string; borders: typeof borderRatios.value; got: Promise<Map<number, Visitors>> } | null = null;
/** Country `code`'s visitors by place at the player's border multipliers: `placeTrips` with every other place, the part of them
 * that come to it. The last country asked about is kept, and the work is sliced as in `countrySums`. */
export function countryVisitors(code: string): Promise<Map<number, Visitors>> {
  const borders = borderRatios.value;
  if (visitorsOf?.country !== code || visitorsOf.borders !== borders) {
    const own = (visitorsOf = { country: code, borders, got: workVisitors(code) });
    own.got.catch(() => { if (visitorsOf === own) visitorsOf = null; });
  }
  return visitorsOf.got;
}
async function workVisitors(code: string): Promise<Map<number, Visitors>> {
  if (!(await loadMarketRows()) || !rows) throw new Error("market rows");
  const x = acrossOf(rows), { all } = x, out = new Map<number, Visitors>(), rest = breather();
  for (let i = 0; i < all.length; i++) {
    const to = all[i];
    if (to.country !== code) continue;
    const v: Visitors = { home: 0, homeHolidays: 0, abroad: 0, abroadHolidays: 0 }, draw = [holidayDraw(to, false), holidayDraw(to, true)];
    for (let j = 0; j < all.length; j++) {
      if (j === i) continue;
      const from = all[j], abroad = from.country !== code, km = kmAcross(x, i, j);
      let [trips, holidays] = way(from, to, draw[abroad ? 1 : 0], km);
      if (!(trips > 0)) continue;
      if (km < RULE.near_km) {
        const t = nearAcross(x, i, j);
        trips = t > 0 ? (t * borderX(from.country, code) * trips) / (trips + directed(to, from, pairFactors(to, from, km), 1, 0)) : 0;
      } else trips *= 0.5;
      if (abroad) (v.abroad += trips), (v.abroadHolidays += trips * holidays);
      else (v.home += trips), (v.homeHolidays += trips * holidays);
    }
    out.set(to.place, v);
    await rest();
  }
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
export function rowsAnswer(from: MarketEnd, to: MarketEnd, day: number, kinds?: Omit<ReturnType<typeof marketKinds>, "holidays"> | null): (MarketPeriod | null)[] | null {
  const c = corridorOf(from.place, to.place);
  if (!c) return null;
  const trips = placeTrips(from.place, to.place) * (1 + leanSign(day) * placeLean(from.place, to.place));
  const car = carBetween(from.place, to.place), holidays = holidayShare(from.place, to.place);
  const wholeDay = PERIODS.reduce((s, _, q) => s + longerShare(day, q), 0);
  return PERIODS.map((_, q) => {
    // `kinds` are the day's legs; a period's longer trips are one way
    const part = longerShare(day, q) / wholeDay;
    const n = kinds ? (kinds.long / LONG_LEGS) * part : trips * longerShare(day, q);
    return {
      round: 0, trips: n, rail: 0, air: n * c.air, car: n * c.carShare, holidays: n * holidays,
      railPerceived: NaN, otherPerceived: NaN, carPerceived: car ? car.total : NaN, refPerceived: c.refMin, driveMin: car ? car.driveMin : NaN, roadKm: car ? car.roadKm : NaN,
      km: c.km, zonePairs: 0, served: 0, baseFarePerceived: 0, minPerUsd: curveWeight(), why: "noRail", pairs: [], routes: [], cut: 0, everyday: { legs: (kinds?.everyday ?? 0) * part, rail: 0, walk: (kinds?.walk ?? 0) * part, none: 0 }, commute: { legs: (kinds?.commute ?? 0) * part, rail: 0, none: 0 },
    };
  });
}
