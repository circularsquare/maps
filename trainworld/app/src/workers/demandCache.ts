// T-328: the last final demand result, kept beside the save so a reload shows it at once while the
// workers solve again (docs/architecture.md 11 "Demand cache"). workers/demandClient.ts writes it
// when a final result lands and reads it when a whole game loads; IndexedDB in workers/saveFile.ts.
//
// It holds what the page shows from a final solve (game/demand.ts `DayDemand` for each kind of
// day: the network's view with its lines, stations and purposes, each solved zone's split, the
// market's trips), not worker state. Lines and stations are stored by their place in the network
// snapshot, not their ids, since a load renumbers ids; the key is made the same way.
//
// The key: a SHA-256 of the network demand reads (the canonical form below), the SHA-256 of every
// pack the solve covered and the market's, the demand code's version (DEMAND_KEY, T-3926), the worker
// count and the perfOff flags. Any other difference means no cache, never a
// wrong one. T-4202, T-4586, T-5453: a result of the same network whose key differs otherwise than in its layout or
// flags (an update, a country run, a city pack rebuilt, other zones or levels) stands in while this build solves:
// shown as the cache is, without bubbles whose pack changed, its figures replaced by the fresh final (`noStandIn`).
// T-5453: so does a provisional result (`standIn`), the figures on screen kept under an edited network.

import { figuresFit } from "../game/lineRuns";
import type { CityId } from "../game/cities";
import { cityFareScales } from "../game/fareDefault";
import type { CorridorBook, CorridorRows, DayDemand, DemandView, IntercityDemand, LineDemand, PurposeLine, StationDemand } from "../game/demand";
import type { DemandDay } from "../game/days";
import type { PurposeKey } from "../game/purposes";
import type { ModeSplit } from "../game/types";
import type { NetDigest } from "./netDigest";
import type { NetworkSnapshot } from "./protocol";
import type { Service } from "./demandClientCores";
import { allNamed } from "./demandProtocol";

declare const __TW_BUILD__: string | undefined;
/** The app build: set by vite.config.ts at each build and each dev-server start. */
export const BUILD = typeof __TW_BUILD__ === "string" ? __TW_BUILD__ : "unknown";
declare const __TW_DEMAND__: string | undefined;
/** T-3926: the demand code's version, set by vite.config.ts: in a build a hash of every source and data file the
 * demand side runs (the same in every build of the same demand code), on the dev server new at each start. */
export const DEMAND_KEY = typeof __TW_DEMAND__ === "string" ? __TW_DEMAND__ : "unknown";
export const CACHE_FORMAT = 14; // raise when the cached result's layout changes (T-4202: an older demand code's result is read as a stand-in)
/** A market pack's item in a key's `packs` (demandClient's), before the zone's id. */
export const MARKET = "market:";
/** The view version a cached result is shown under: no solve has it, so the workers answer no
 * question about it (a click waits for the fresh solve). */
export const CACHE_VERSION = 0;

/** What the cache key is made of, besides the network's hash (its storage key). */
export interface CacheKey {
  format: number;
  /** DEMAND_KEY */
  demand: string;
  workers: number;
  flags: string;
  /** zone id (and "market") -> SHA-256 of the pack's bytes; the zones are exactly the solve's */
  packs: Record<string, string>;
}

type Stations = ([number, number, number] | [number, number, number, number])[]; // place, boardings, alightings, transfers if known (T-1530)
interface StoredView {
  split: ModeSplit;
  trainShareByPeriod: [string, number][];
  peakHourFactor: number[];
  tripsPerDay: number;
  railTripsPerDay: number;
  lines: [number, Omit<LineDemand, "estimate">][];
  stations: Stations;
  purposes?: [PurposeKey, { lines: [number, PurposeLine][]; stations: Stations }][];
}
type CityFigures = Pick<DemandView, "split" | "trainShareByPeriod" | "tripsPerDay" | "railTripsPerDay">;
interface StoredDay { view: StoredView; cities: [CityId, CityFigures][]; intercity: Omit<IntercityDemand, "version"> | null }
/** `modes`: the viewed zone's bubbles on the kind of day shown (`day`, a weekday when absent), all
 * purposes (`CellModes`' eight arrays one after another, pack cell order), when they were on show as
 * the result landed */
export interface StoredDemand extends CacheKey { at: number; round: number; days: StoredDay[]; modes?: { city: CityId; data: Float32Array; day?: number }; ahead?: CacheAhead;
  /** T-2136: the corridor rows the page held of the result's market, one place each (the zone in view's
   * and the built zones'), so a cached result shows them before any worker holds the market */
  rows?: { place: number; rows: CorridorRows }[];
  /** T-2188: the figures are a city edit's local results, not a whole solve's: a load schedules the quiet refresh */
  local?: true;
  /** T-4585: the network's digest (netDigest.ts), kept beside the result too (saveFile.ts `readDemandNet`) for the diagnostics */
  net?: NetDigest;
  /** T-5453: the figures on screen kept under an edited network before its final landed: never an exact hit */
  standIn?: true }
/** T-1539: the network a load of a save works out, when this result is that network's: `save` the
 * clock worker's key of the save's network inputs (`saveNetKey`), `snapshot` the network it sent, `build` the app
 * build that sent it (T-5453) */
export interface CacheAhead { save: string; snapshot: NetworkSnapshot; build?: string }

/**
 * T-1539: a key of what a save's network snapshot is made from: its track bytes (ids dense) and the header fields the
 * snapshot reads. T-5453: not the app build, so a release does not lose the lookup; another build's clock worker may
 * work out another snapshot, which the network's arrival finds (`dropEarly`). So only an `ahead` of this build holds
 * the demand workers' packs back through the network's load (`holdsAhead`): a dropped one would only have delayed them.
 */
export async function saveNetKey(track: Uint8Array, h: { city?: string; fares?: unknown; fleet?: number; fleetFast?: number; fleetBus?: number; mode?: string; borders?: Record<string, number>; inactive?: string[] }): Promise<string> {
  // T-2679: the reference country changes no fare, so no key
  const { ref: _, ...fares } = (h.fares ?? {}) as { ref?: unknown };
  // T-4617: a sandbox's border multipliers, which only a sandbox reads; none leaves the key as it was
  const borders = h.mode === "sandbox" && h.borders ? Object.entries(h.borders).sort(([a], [b]) => (a < b ? -1 : 1)) : [];
  const head = new TextEncoder().encode(JSON.stringify([h.city ?? "", h.fares ? fares : null, h.fleet ?? 0, h.fleetFast ?? 0, h.fleetBus ?? 0, h.mode ?? "normal", ...(borders.length ? [borders] : []), ...(h.inactive?.length ? [{ inactive: [...h.inactive].sort() }] : [])]));
  const net = withoutEras(track);
  const all = new Uint8Array(net.length + head.length);
  all.set(net);
  all.set(head, net.length);
  return sha256(all);
}

/** T-5453: a kept result found ahead of the network for save key `key` whose network this build worked out */
export const holdsAhead = (stored: { ahead?: CacheAhead } | null | undefined, key: string, build = BUILD): boolean => stored?.ahead?.save === key && stored.ahead.build === build;

/** T-2588: a save's network bytes without the eras tail (sim `split_eras`): the trains changing over
 * after an edit (T-1071), which only the drawing reads and which every autosave prunes as the clock
 * runs, so a save that has any would key differently on each load. */
function withoutEras(track: Uint8Array): Uint8Array {
  const n = track.length;
  if (n < 8) return track;
  const tag = String.fromCharCode(...track.subarray(n - 4));
  if (tag !== "ERA2" && tag !== "ERA1" && tag !== "ERA3" && tag !== "ERA4") return track;
  const len = new DataView(track.buffer, track.byteOffset, n).getUint32(n - 8, true);
  return len <= n - 8 ? track.subarray(0, n - 8 - len) : track;
}

/** T-3542: five periods' values (morning, midday, afternoon, evening, night) as the three rows they
 * were keyed by before periods, where the day's three agree, so a game of three rows keeps its keys. */
function asRows(v: unknown): unknown {
  if (!Array.isArray(v) || v.length !== 5) return v;
  const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
  return same(v[0], v[1]) && same(v[1], v[2]) ? [v[0], v[3], v[4]] : v;
}
/** `asRows` of each run's periods. */
function runsAsRows(v: unknown): unknown {
  return Array.isArray(v) ? v.map(asRows) : v;
}

/** The network as demand reads it with ids replaced by places (stations, lines) and complexes
 * numbered in order of first appearance; and the ids of each place now. */
export function canonical(svc: Service): Ids & { text: string } {
  // every field of the service, a station and a line is named, so a new one fails the typecheck until it is in the key
  // or named here as left out: `alone` and `standInZone` (never read by the solve), a line's `runCost`
  const { fare, stations: _s, lines: _l, passages: _p, apart: _a, borders: _b, alone, standInZone, ...restSvc } = svc;
  allNamed(restSvc);
  const place = new Map(svc.stations.map((s, i) => [s.id, i]));
  const cx = new Map<number, number>();
  const stations = svc.stations.map((s) => {
    const { id, x, y, level, complex, upgrades, fare: zoneFare, street, zone, ...rest } = s;
    allNamed(rest);
    let c: number | null = null;
    if (s.complex !== undefined) { if (!cx.has(s.complex)) cx.set(s.complex, cx.size); c = cx.get(s.complex)!; }
    // T-4041: a tram stop on the street, only where it is one (`zone` is read below)
    if (s.street) return [s.x, s.y, c, s.upgrades ?? 0, s.fare ?? 0, s.level ?? 0, 1];
    // T-3740: a fare zone only where there is one, so other networks keep their keys; T-3888: a level (the stairs) alike
    if (s.level) return [s.x, s.y, c, s.upgrades ?? 0, s.fare ?? 0, s.level];
    return s.fare ?[s.x, s.y, c, s.upgrades ?? 0, s.fare] : s.upgrades ? [s.x, s.y, c, s.upgrades] : [s.x, s.y, c];
  });
  // a circle's stand (T-798), a service span (T-842), shared stretches' gaps (T-4514) and island ids (T-3978) only where there is one, so other
  // networks keep their keys; T-3926: the way back's stations, the boat size, a busway and a bus's
  // catchment alike (the solve reads them, and the key no longer carries the clock worker's code)
  const isl = new Map<number, number>();
  const normIsl = (a: number[]) => a.map((v) => (v ? (isl.has(v) ? isl.get(v)! : (isl.set(v, isl.size + 1), isl.size)) : 0));
  const lines = svc.lines.map((l) => {
    const { id, stops, back, backRun, tph, runCost, hopS, hopKm, railFare, ferry, boat, brt, tram, cable, fareDist, passFares, dwellS, normalDwellS, runsOn, onS, cars, span, gaps, islands, catches, ...rest } = l;
    allNamed(rest);
    return { stops: l.stops.map((s) => place.get(s) ?? -1), ...(l.backRun ? { backRun: { ...l.backRun, stops: l.backRun.stops.map(s => place.get(s) ?? -1) } } : {}), ...(l.back ? { back: l.back.map((s) => place.get(s) ?? -1) } : {}), tph: asRows(l.tph), hopS: runsAsRows(l.hopS), hopKm: l.hopKm ?? null, ...(l.railFare === "hsr" ? { fast: true } : l.railFare ? { railFare: l.railFare } : {}), ...(l.ferry ? { ferry: true } : {}), ...(l.boat !== undefined ? { boat: l.boat } : {}), ...(l.brt ? { brt: true } : {}), ...(l.catches ? { catches: l.catches } : {}), ...(l.tram ? { tram: true } : {}), ...(l.cable ? { cable: l.cable } : {}), ...(l.fareDist ? { fareDist: true } : {}), ...(l.passFares ? { passFares: l.passFares } : {}), dwellS: runsAsRows(l.dwellS), ...(l.normalDwellS !== undefined ? { normalDwellS: l.normalDwellS } : {}), ...(l.runsOn ? { runsOn: l.runsOn, onS: l.onS } : {}), cars: l.cars, ...(l.span ? { span: l.span } : {}), ...(l.gaps ? { gaps: l.gaps } : {}), ...(l.islands ? { islands: normIsl(l.islands) } : {}) };
  });
  // passages (T-1281) only where there are any
  const passages = svc.passages?.length ? { passages: svc.passages.map(([a, b]) => [place.get(a) ?? -1, place.get(b) ?? -1]) } : {};
  // T-4048: the separated pairs alike
  const apart = svc.apart?.length ? { apart: svc.apart.map(([a, b]) => [place.get(a) ?? -1, place.get(b) ?? -1]) } : {};
  // T-4617: a sandbox's border table alike (another table is other trips)
  const borders = svc.borders ? { borders: svc.borders } : {};
  // T-6525: station zones in the key only where stops' fare multiples are not all the same
  let zones: { zones?: string[] } = {};
  if (svc.stations.length > 1 && svc.fare && typeof svc.fare === "object") {
    const f = svc.fare as Parameters<typeof cityFareScales>[1];
    const m0 = cityFareScales(svc.stations[0].zone ?? null, f);
    if (svc.stations.some((s) => { const m = cityFareScales(s.zone ?? null, f); return m.base !== m0.base || m.rate !== m0.rate; })) {
      zones = { zones: svc.stations.map((s) => s.zone ?? "") };
    }
  }
  return { text: JSON.stringify({ fare, stations, lines, ...passages, ...apart, ...borders, ...zones }), stationIds: svc.stations.map((s) => s.id), lineIds: svc.lines.map((l) => l.id) };
}

/** The ids of each place in a network now. T-5453: `lineStops`, each line's stop count, for figures that may be of an
 * earlier network (a provisional result's): a line's whose stops differ in number are left out. */
export interface Ids { stationIds: string[]; lineIds: string[]; lineStops?: number[]; backCounts?: (number | undefined)[] }

export async function sha256(data: BufferSource | string): Promise<string> {
  const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
  const h = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)); // i18n-ignore
  let s = "";
  for (const b of h) s += b.toString(16).padStart(2, "0");
  return s;
}

/** Whether the cache can work here (WebCrypto needs a secure context; localhost is one). */
export const cacheAvailable = (): boolean => typeof crypto !== "undefined" && !!crypto.subtle && typeof indexedDB !== "undefined";

export function sameKey(a: CacheKey, b: CacheKey): string | null {
  if (a.format !== b.format) return "format";
  if (a.demand !== b.demand) return "demand";
  if (a.workers !== b.workers) return "workers";
  if (a.flags !== b.flags) return "flags";
  const ka = Object.keys(a.packs).sort(), kb = Object.keys(b.packs).sort();
  if (ka.join() !== kb.join()) return cityPart(a.packs).join() !== cityPart(b.packs).join() ? "zones" : "markets";
  for (const k of ka) if (a.packs[k] !== b.packs[k]) return "pack " + k;
  return null;
}

/** The zones' items of a key's packs, sorted: every pack but the market's. */
const cityPart = (packs: Record<string, string>): string[] => Object.keys(packs).filter((k) => !k.startsWith(MARKET)).sort();

/**
 * T-4202, T-4586, T-5453: why the kept result with key `a` cannot stand in for this build's solve of the same network,
 * key `b` (null: it can). Its layout and flags must be the same; the demand code's version, the worker count, the
 * market, the zones, their city packs and their levels may differ. Lines and stations are stored by network place and
 * zones by id, so they read in this build's; only the bubbles are in a pack's cell order (`keptModes`). Market places
 * are never renumbered (the pipeline appends), so its corridors name this build's places.
 */
export function noStandIn(a: CacheKey, b: CacheKey): string | null {
  if (a.format !== b.format) return "format";
  if (a.flags !== b.flags) return "flags";
  return null;
}

/** T-4202, T-5453: why the kept result `a` shows only as a stand-in for the solve with key `b` (the solve's final is
 * written over it), null for the very result: a provisional one is never that. */
export function standsIn(a: StoredDemand, b: CacheKey): string | null {
  return sameKey(a, b) ?? (a.standIn ? "provisional" : null);
}

/** T-5453: `standsIn`, and a zone this solve covers that the kept result did not solve (`covered` of `need` zones kept)
 * stands in too, so its final is written over it. */
export const standsInNeed = (a: StoredDemand, b: CacheKey, covered: number, need: number): string | null => standsIn(a, b) ?? (covered !== need ? "zones" : null);

/** T-5453: the kept bubbles, unless the demand code, or their zone's pack or level, is not the solve's (its cells may be
 * numbered otherwise). */
export function keptModes(a: StoredDemand, b: CacheKey): StoredDemand["modes"] {
  const m = a.modes;
  return m && a.demand === b.demand && a.packs?.[m.city] !== undefined && a.packs[m.city] === b.packs[m.city] ? m : undefined;
}

/** T-5453: the zones a kept key's packs were solved coarse (T-1223). */
export const coarseOf = (packs: Record<string, string>): CityId[] => cityPart(packs).filter((id) => packs[id].endsWith(":coarse"));

// Provisional figures may have the right total length but a different split between runs.
export function withCounts(ids: Ids, svc: Service): Ids {
  return { ...ids, lineStops: svc.lines.map(l => l.stops.length), backCounts: svc.lines.map(l => l.backRun?.stops.length) };
}
const fits = (l: PurposeLine, ids: Ids, i: number) => !ids.lineStops || figuresFit(l.loads, ids.lineStops[i], ids.backCounts?.[i], l);

/** A result's days as stored: `cities` the zones the solve covered (bare zones are left out; they come from the aux
 * worker again). T-5453: figures shown under an earlier network than `ids` leave out the lines and stations it no
 * longer has and the lines whose stops changed in number. */
export function toStored(days: DayDemand[], cities: CityId[], ids: Ids): StoredDay[] {
  const st = new Map(ids.stationIds.map((id, i) => [id, i])), ln = new Map(ids.lineIds.map((id, i) => [id, i]));
  const line = (id: string, l: PurposeLine) => { const i = ln.get(id); return i !== undefined && fits(l, ids, i) ? i : undefined; };
  const stations = (m: Map<string, StationDemand>): Stations => [...m].flatMap(([id, s]): Stations => {
    const i = st.get(id);
    if (i === undefined) return [];
    return [s.transfers === undefined ? [i, s.boardings, s.alightings] : [i, s.boardings, s.alightings, s.transfers]];
  });
  return days.map((d) => {
    const v = d.view!;
    const view: StoredView = {
      split: v.split, trainShareByPeriod: v.trainShareByPeriod, peakHourFactor: v.peakHourFactor, tripsPerDay: v.tripsPerDay, railTripsPerDay: v.railTripsPerDay,
      lines: [...v.lines].flatMap(([id, l]): StoredView["lines"] => { const i = line(id, l); if (i === undefined) return []; const { estimate: _e, ...rest } = l; return [[i, rest]]; }),
      stations: stations(v.stations),
      purposes: v.purposes && [...v.purposes].map(([k, p]) => [k, { lines: [...p.lines].flatMap(([id, l]) => { const i = line(id, l); return i === undefined ? [] : [[i, l] as [number, typeof l]]; }), stations: stations(p.stations) }]),
    };
    const own: [CityId, CityFigures][] = [...d.cities].filter(([id]) => cities.includes(id)).map(([id, c]) => [id, { split: c.split, trainShareByPeriod: c.trainShareByPeriod, tripsPerDay: c.tripsPerDay, railTripsPerDay: c.railTripsPerDay }]);
    const intercity = d.intercity && (({ version: _v, ...rest }) => rest)(d.intercity);
    return { view, cities: own, intercity };
  });
}

/** The stored days as the page shows them, under `CACHE_VERSION`, with today's ids. T-4586: a stand-in's corridor book
 * made before places were added (`places` the market's now) reads none for them, not past its end. */
export function fromStored(stored: StoredDemand, ids: Ids, places: number): DayDemand[] {
  const grown = new Map<CorridorBook, CorridorBook>();
  const pad = (a: Float64Array, n: number) => { const out = new Float64Array(n); out.set(a.subarray(0, n)); return out; };
  const bookOf = (b: CorridorBook): CorridorBook => {
    if (!b.key || b.totals.length >= 3 * places) return b;
    let g = grown.get(b);
    if (!g) grown.set(b, (g = { ...b, totals: pad(b.totals, 3 * places), own: pad(b.own, 2 * places), ...(b.apart ? { apart: pad(b.apart, places) } : {}) }));
    return g;
  };
  // T-5453: a place the network now lacks, or a line whose stops differ in number, reads nothing (no undefined id)
  const stations = (s: Stations) => new Map(s.filter(([i]) => ids.stationIds[i] !== undefined).map(([i, b, a, t]): [string, StationDemand] => [ids.stationIds[i], t === undefined ? { boardings: b, alightings: a } : { boardings: b, alightings: a, transfers: t }]));
  const lines = <L extends PurposeLine>(s: [number, L][]) => new Map(s.filter(([i, l]) => ids.lineIds[i] !== undefined && fits(l, ids, i)).map(([i, l]) => [ids.lineIds[i], l]));
  return stored.days.map((d, day) => {
    const v = d.view;
    const view: DemandView = {
      version: CACHE_VERSION, day: day as DemandDay, round: stored.round, final: true,
      split: v.split, trainShareByPeriod: v.trainShareByPeriod, peakHourFactor: v.peakHourFactor, tripsPerDay: v.tripsPerDay, railTripsPerDay: v.railTripsPerDay,
      lines: lines(v.lines),
      stations: stations(v.stations),
      purposes: v.purposes && new Map(v.purposes.map(([k, p]) => [k, { lines: lines(p.lines), stations: stations(p.stations) }])),
    };
    const cities = new Map<CityId, DemandView>(d.cities.map(([id, c]) => [id, { ...view, ...c }]));
    const ic = d.intercity;
    return { view, cities, intercity: ic && { ...ic, version: CACHE_VERSION, ...(ic.corridors ? { corridors: { ...ic.corridors, book: bookOf(ic.corridors.book) } } : {}) } };
  });
}

/** T-7606: every total of kept figures is a number (a result kept before the page refused such figures may hold one
 * that is not) */
export const finiteTotals = (days: DayDemand[]): boolean => days.every((d) => {
  let sum = (d.intercity?.tripsPerDay ?? 0) + (d.intercity?.railTripsPerDay ?? 0);
  for (const v of [d.view!, ...d.cities.values()]) sum += v.tripsPerDay + v.railTripsPerDay;
  for (const l of d.view!.lines.values()) sum += l.ridersPerDay;
  return Number.isFinite(sum);
});

/** Bytes of the typed arrays in a stored result, and the count of other numbers: its size, near enough.
 * T-2499: an array the days share (the corridor table, T-1008) counts once, as it is stored. */
export function storedSize(days: StoredDay[]): number {
  let bytes = 0;
  const seen = new Set<unknown>();
  const walk = (x: unknown) => {
    if (x && typeof x === "object") { if (seen.has(x)) return; seen.add(x); }
    if (ArrayBuffer.isView(x)) bytes += x.byteLength;
    else if (typeof x === "number") bytes += 8;
    else if (typeof x === "string") bytes += x.length;
    else if (Array.isArray(x)) x.forEach(walk);
    else if (x && typeof x === "object") Object.values(x).forEach(walk);
  };
  walk(days);
  return bytes;
}
