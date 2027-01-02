// T-5134: Semantic JSON game bridge (`window.trainsworld.bridge`).
// Phase 1: typed read methods (status, stations, lines, crowding, timetables) and bulk metadata edits
// (rename stations, lines, groups) backed by `edit(...)` so undo, autosave and UI reactivity stay intact.
// Every method accepts at most one plain JSON object and returns plain JSON (no Map/Set/TypedArray/NaN).

import { clock, lineSeconds } from "./clock";
import { complexTitle } from "./complexLead";
import { complexes } from "./complexView";
import { demandView } from "./demand";
import { metresBetween } from "./frame";
import { kindIn, lineCountry } from "./holidays";
import { moneyState } from "./money";
import { PERIOD_CODE, PERIODS, rowHoursText, rowsOf } from "./periods";
import { crowdGrade, HOURS, PERIOD_STRIDE, readToday, stretchLoad, today } from "./today";
import type { LineInput, LineStats, LineStatus, StationInput, WorldView } from "./types";
import { busStopsById, edit, linesAtMap, linesById, stationNames, stationsById, stopsById, world } from "./world";
import { gameStamp, queryClock, type EditAnswer } from "../workers/clockClient";
import { lineTrips } from "../ui/inspector/lineTrips";
import { profileRun } from "../map/profiles";

export const BRIDGE_VERSION = 1;
export const BRIDGE_PHASE = 1;

export type StationKind = "rail" | "tram" | "brt" | "port" | "bus";
export type LineKind = "rail" | "hsr" | "tram" | "bus" | "ferry";
export type DayName = "weekday" | "saturday" | "sunday";

export interface BridgeCapabilities {
  version: number;
  phase: number;
  methods: string[];
}

export interface BridgeStatus {
  version: number;
  phase: number;
  ready: boolean;
  worldVersion: number | null;
  mode: string | null;
  cash: number | null;
  clock: { nowS: number; running: boolean; speed: number };
  counts: { stations: number; lines: number; edges: number; nodes: number; trackKm: number };
  demand: { version: number | null; final: boolean; round: number | null; tripsPerDay: number | null; railTripsPerDay: number | null };
}

export interface ListStationsOpts {
  lineId?: string;
  complexId?: string;
  search?: string;
  near?: [number, number];
  builtOnly?: boolean;
  includeBusStops?: boolean;
  limit?: number;
  offset?: number;
}

export interface BridgeStation {
  id: string;
  nodeId: number;
  name: string;
  complexName: string;
  complexId: string;
  complexMembers: string[];
  unbound: boolean;
  named: boolean;
  kind: StationKind;
  lng: number;
  lat: number;
  level: number;
  lengthM: number;
  built: boolean;
  lineIds: string[];
  boardingsPerDay: number | null;
  distanceM?: number;
}

type BridgeLineStatus = Exclude<LineStatus, "owed">;

function bridgeLineStatus(st?: LineStats): BridgeLineStatus | null {
  return !st || st.status === "owed" ? null : st.status;
}

export interface ListLinesOpts {
  kind?: LineKind;
  status?: BridgeLineStatus;
  search?: string;
  groupId?: number;
  includeStops?: boolean;
  limit?: number;
  offset?: number;
}

export interface BridgeLineStop {
  id: string;
  nodeId: number;
  name: string;
}

export interface BridgeLine {
  id: string;
  num: number;
  name: string;
  letter: string;
  colour: string;
  kind: LineKind;
  status: BridgeLineStatus | null;
  group: { id: number; name: string } | null;
  km: number;
  cars: number;
  carsSet: number;
  loop: "circle" | "balloon" | null;
  oneWay: boolean;
  stopCount: number;
  stops?: BridgeLineStop[];
  roundTripS: number | null;
  trainsNeeded: [number, number, number] | null;
  tph: { high: number; medium: number; low: number };
  ridersPerDay: number | null;
  crowdLoad: number | null;
  leftBehind: number | null;
  fullTrains: number | null;
  trainsToday: number | null;
}

export interface GetCrowdingOpts {
  lineId?: string;
  day?: DayName;
  minLoad?: number;
  limit?: number;
}

export interface BridgeCrowdingSummaryItem {
  lineId: string;
  name: string;
  kind: LineKind;
  crowdLoad: number;
  grade: 0 | 1 | 2 | 3;
  riders: number;
  came: number;
  leftBehind: number;
  fullTrains: number;
  trains: number;
  trainsNow: number;
  fullNow: number;
  fullestPct: number | null;
}

export interface BridgeCrowdingStretch {
  index: number;
  fromId: string;
  fromName: string;
  toId: string;
  toName: string;
  peakLoad: number;
  grade: 0 | 1 | 2 | 3;
}

export interface BridgeCrowdingPeriod {
  code: string;
  fromHour: number;
  toHour: number;
  trains: number;
  peakLoad: number;
  meanLoad: number;
  grade: 0 | 1 | 2 | 3;
  leftBehind: number;
  turnedAway: number;
  stretches: BridgeCrowdingStretch[];
}

export interface BridgeCrowdingDetail {
  lineId: string;
  name: string;
  kind: LineKind;
  day: DayName;
  crowdLoad: number | null;
  grade: 0 | 1 | 2 | 3 | null;
  riders: number | null;
  came: number | null;
  leftBehind: number | null;
  fullTrains: number | null;
  trains: number | null;
  trainsNow: number | null;
  fullNow: number | null;
  periods: BridgeCrowdingPeriod[];
  hourlyPeakLoad: number[];
}

export interface GetTimetableOpts {
  lineId: string;
  stationId?: string;
  day?: DayName;
  fromHour?: number;
  toHour?: number;
  includeDepartures?: boolean;
  limit?: number;
}

export interface BridgeScheduleRow {
  code: string;
  hours: string;
  trains: number;
  headwayS: number | null;
  tph: number;
  delayS: number;
  roundTripS: number;
  weekendTrains: number | null;
  weekendHeadwayS: number | null;
  weekendTph: number | null;
}

export interface BridgeTimetable {
  lineId: string;
  name: string;
  kind: LineKind;
  status: BridgeLineStatus | null;
  day: DayName;
  localUtcOffsetS: number;
  periodsCount: number;
  hourCuts: number[];
  dwellS: number;
  turnaroundS: number;
  hasTimetable: boolean;
  rows: BridgeScheduleRow[];
  stops: { id: string; nodeId: number; name: string; fromStartS: number | null }[];
  stationDepartures?: {
    stationId: string;
    stationName: string;
    total: number;
    departures: { run: number; stopIndex: number; localTime: string; localS: number }[];
  };
  trips?: {
    total: number;
    items: { run: number; depLocal: string; depLocalS: number; endLocal: string; endLocalS: number; movedS: number; movedBy: string | null }[];
  };
}

export interface RenameStationsOpts {
  renames: { id: string; name: string; complex?: boolean }[];
}

export interface RenameLinesOpts {
  renames: { id: string; name?: string; letter?: string; colour?: string }[];
}

export interface RenameGroupsOpts {
  renames: { group: number; name: string }[];
}

const DAY_SEC = 86400;
const DAY_INDEX: Record<DayName, number> = { weekday: 0, saturday: 1, sunday: 2 };
const HEX_COLOUR = /^#[0-9a-f]{6}$/i;

function round(n: number, digits = 3): number {
  if (!Number.isFinite(n)) return 0;
  const k = 10 ** digits;
  return Math.round(n * k) / k;
}

function requireWorld(): WorldView {
  const w = world.peek();
  if (!w) throw new Error("No game loaded");
  return w;
}

function stationKind(s: StationInput, isBus: boolean): StationKind {
  if (isBus) return "bus";
  if (s.port) return "port";
  if (s.brt) return "brt";
  if (s.tram) return "tram";
  return "rail";
}

function lineKind(st: LineStats | undefined): LineKind {
  if (!st) return "rail";
  if (st.bus?.ferry) return "ferry";
  if (st.bus) return "bus";
  if (st.tram) return "tram";
  if (st.type === "highSpeed") return "hsr";
  return "rail";
}

function formatLocalTime(secOfDay: number): string {
  const s = ((Math.floor(secOfDay) % DAY_SEC) + DAY_SEC) % DAY_SEC;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const hh = String(h).padStart(2, "0");
  const mm = String(m).padStart(2, "0");
  return sec ? `${hh}:${mm}:${String(sec).padStart(2, "0")}` : `${hh}:${mm}`;
}

function dayNameFromKind(kind: number): DayName {
  if (kind === 1) return "saturday";
  if (kind === 2) return "sunday";
  return "weekday";
}

function resolveDay(day: DayName | undefined, l: LineInput, st: LineStats | undefined): { name: DayName; kind: number } {
  if (day && Object.hasOwn(DAY_INDEX, day)) return { name: day, kind: DAY_INDEX[day] };
  const k = kindIn(lineCountry(l.stops), Math.floor(lineSeconds(st) / DAY_SEC));
  const clamped = k === 1 || k === 2 ? k : 0;
  return { name: dayNameFromKind(clamped), kind: clamped };
}

/** Game seconds [t0, t1) for a local hour range on the requested day kind (matching clock's local day). */
function localWindow(st: LineStats, dayKind: number, fromHour: number, toHour: number): [number, number] {
  const shift = st.shift;
  // Find a day index matching dayKind near the current game day (0 = Monday/weekday, 5 = Saturday, 6 = Sunday).
  const curDay = Math.floor((clock.now() + shift) / DAY_SEC);
  const wantDow = dayKind === 1 ? 5 : dayKind === 2 ? 6 : 0;
  const curDow = ((curDay % 7) + 7) % 7;
  const targetDay = curDay + ((wantDow - curDow + 7) % 7);
  const base = targetDay * DAY_SEC - shift;
  return [base + fromHour * 3600, base + toHour * 3600];
}

function complexKey(cxIndex: number | undefined, id: string): string {
  return cxIndex === undefined ? `s:${id}` : `c:${cxIndex}`;
}

function peaksOffset(v: ArrayLike<number>, stops: number): number {
  const s = stops - 1;
  const n = PERIODS.length;
  return s >= 1 && (v.length === n * (PERIOD_STRIDE + 2 * stops + 3 * s) + HOURS || v.length === n * (PERIOD_STRIDE + s) + HOURS)
    ? v.length - HOURS - n * s
    : -1;
}

function buildScheduleRows(st: LineStats): BridgeScheduleRow[] {
  const rows = rowsOf(st.periods);
  const cuts = st.hours;
  const fig = st.rows, wk = fig.weekend;
  const n = rows.length;
  return rows.map((r, i) => {
    const trains = fig.trains[i] ?? 0;
    const headwayS = fig.auto ? fig.auto[i] ?? null : null;
    const tph = fig.tph[i] ?? 0;
    const delayS = fig.delay[i] ?? 0;
    const roundTripS = fig.roundTrip[i] ?? 0;
    const weekendTph = fig.restTph[i] ?? null;
    const weekendTrains = wk && wk.length >= 2 + n ? (wk[2 + i] ?? null) : null;
    const weekendHeadwayS = wk && wk.length >= 2 + 2 * n ? (wk[2 + n + i] || null) : null;
    return {
      code: r.code,
      hours: rowHoursText(cuts, r),
      trains,
      headwayS: headwayS !== null ? round(headwayS, 1) : null,
      tph: round(tph, 2),
      delayS: round(delayS, 1),
      roundTripS: round(roundTripS, 1),
      weekendTrains,
      weekendHeadwayS: weekendHeadwayS !== null ? round(weekendHeadwayS, 1) : null,
      weekendTph: weekendTph !== null ? round(weekendTph, 2) : null,
    };
  });
}

// ---- Bridge methods ----

function status(): BridgeStatus {
  const w = world.peek();
  const m = moneyState.peek();
  const dv = demandView.peek();
  return {
    version: BRIDGE_VERSION,
    phase: BRIDGE_PHASE,
    ready: !!w,
    worldVersion: w?.version ?? null,
    mode: m?.mode ?? null,
    cash: m?.cash !== undefined ? round(m.cash, 3) : null,
    clock: {
      nowS: round(clock.now(), 1),
      running: clock.running.peek(),
      speed: clock.speed.peek(),
    },
    counts: w
      ? {
          stations: w.save.stations.length,
          lines: w.save.lines.length,
          edges: w.edges.length,
          nodes: w.nodes.size,
          trackKm: round(w.edges.reduce((a, e) => a + e.lengthM, 0) / 1000, 2),
        }
      : { stations: 0, lines: 0, edges: 0, nodes: 0, trackKm: 0 },
    demand: {
      version: dv?.version ?? null,
      final: !!dv?.final,
      round: dv?.round ?? null,
      tripsPerDay: dv ? Math.round(dv.tripsPerDay) : null,
      railTripsPerDay: dv ? Math.round(dv.railTripsPerDay) : null,
    },
  };
}

function listStations(opts: ListStationsOpts = {}): { total: number; stations: BridgeStation[] } {
  const w = requireWorld();
  const cx = complexes.peek();
  const atMap = linesAtMap(w);
  const dv = demandView.peek();
  const names = stationNames(w);
  const byId = stationsById(w);
  const busMap = opts.includeBusStops ? busStopsById(w) : null;

  let source: { s: StationInput; isBus: boolean }[];
  if (opts.lineId !== undefined) {
    const l = linesById(w).get(String(opts.lineId));
    if (!l) throw new Error(`Unknown lineId: ${opts.lineId}`);
    const seen = new Set<string>();
    source = [];
    for (const sid of l.stops) {
      if (seen.has(sid)) continue;
      seen.add(sid);
      const st = byId.get(sid);
      if (st) source.push({ s: st, isBus: false });
      else if (busMap?.has(sid)) source.push({ s: busMap.get(sid)!, isBus: true });
    }
  } else {
    source = w.save.stations.map((s) => ({ s, isBus: false }));
    if (busMap) for (const s of busMap.values()) source.push({ s, isBus: true });
  }

  const search = opts.search?.trim().toLowerCase() || "";
  const near = opts.near;

  const out: BridgeStation[] = [];
  for (const { s, isBus } of source) {
    if (opts.builtOnly && !s.built) continue;
    const cxIdx = isBus ? undefined : cx.of.get(s.id);
    const cid = complexKey(cxIdx, s.id);
    if (opts.complexId && cid !== opts.complexId) continue;
    const name = isBus ? (names.get(s.id) ?? s.name) : s.name;
    const complexName = isBus ? name : complexTitle(s);
    if (search && !name.toLowerCase().includes(search) && !complexName.toLowerCase().includes(search)) continue;
    const members = cxIdx === undefined ? [s.id] : (cx.members.get(cxIdx) ?? [s.id]);
    const lines = atMap.get(s.id) ?? [];
    const sd = dv?.stations.get(s.id);
    const row: BridgeStation = {
      id: s.id,
      nodeId: s.num,
      name,
      complexName,
      complexId: cid,
      complexMembers: [...members],
      unbound: !!s.unbound,
      named: !!s.named,
      kind: stationKind(s, isBus),
      lng: round(s.lng, 6),
      lat: round(s.lat, 6),
      level: s.level,
      lengthM: s.length,
      built: s.built,
      lineIds: lines.map((l) => l.id),
      boardingsPerDay: sd ? Math.round(sd.boardings) : null,
    };
    if (near) {
      row.distanceM = Math.round(metresBetween(s.lng, s.lat, near[0], near[1]));
    }
    out.push(row);
  }

  if (near) out.sort((a, b) => (a.distanceM ?? 0) - (b.distanceM ?? 0));
  const total = out.length;
  const offset = Math.max(0, Math.floor(opts.offset ?? 0));
  const limit = opts.limit !== undefined ? Math.max(0, Math.floor(opts.limit)) : total;
  return { total, stations: out.slice(offset, offset + limit) };
}

function listLines(opts: ListLinesOpts = {}): { total: number; lines: BridgeLine[] } {
  const w = requireWorld();
  const dv = demandView.peek();
  const td = today.peek();
  const names = stationNames(w);
  const byId = stationsById(w);
  const search = opts.search?.trim().toLowerCase() || "";
  const includeStops = opts.includeStops !== false;

  const out: BridgeLine[] = [];
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    const kind = lineKind(st);
    if (opts.kind && kind !== opts.kind) continue;
    const status = bridgeLineStatus(st);
    if (opts.status && status !== opts.status) continue;
    if (opts.groupId !== undefined && (l.group ?? null) !== opts.groupId) continue;
    if (search && !l.name.toLowerCase().includes(search) && !l.letter.toLowerCase().includes(search)) continue;

    const lt = td.get(l.id);
    const ld = dv?.lines.get(l.id);
    const riders = lt && lt.riders >= 1 ? Math.round(lt.riders) : ld ? Math.round(ld.ridersPerDay) : null;
    const item: BridgeLine = {
      id: l.id,
      num: l.num,
      name: l.name,
      letter: l.letter,
      colour: l.colour,
      kind,
      status,
      group: l.group !== undefined ? { id: l.group, name: l.groupName ?? "" } : null,
      km: st ? round(st.km, 2) : 0,
      cars: st?.cars ?? 0,
      carsSet: st?.carsSet ?? 0,
      loop: st?.loop ?? null,
      oneWay: !!st?.oneWay,
      stopCount: l.stops.length,
      ...(includeStops
        ? {
            stops: l.stops.map((sid) => ({
              id: sid,
              nodeId: byId.get(sid)?.num ?? Number(sid),
              name: names.get(sid) ?? "",
            })),
          }
        : {}),
      roundTripS: st ? round(st.roundTripS, 1) : null,
      trainsNeeded: st ? [st.trainsNeeded[0], st.trainsNeeded[1], st.trainsNeeded[2]] : null,
      tph: { high: round(l.tph.high, 2), medium: round(l.tph.medium, 2), low: round(l.tph.low, 2) },
      ridersPerDay: riders,
      crowdLoad: lt ? round(lt.crowdLoad, 3) : null,
      leftBehind: lt ? Math.round(lt.leftBehind) : null,
      fullTrains: lt ? Math.round(lt.fullTrains) : null,
      trainsToday: lt ? Math.round(lt.trains) : null,
    };
    out.push(item);
  }

  const total = out.length;
  const offset = Math.max(0, Math.floor(opts.offset ?? 0));
  const limit = opts.limit !== undefined ? Math.max(0, Math.floor(opts.limit)) : total;
  return { total, lines: out.slice(offset, offset + limit) };
}

async function getCrowding(opts: GetCrowdingOpts = {}): Promise<{ total: number; lines: BridgeCrowdingSummaryItem[] } | BridgeCrowdingDetail> {
  const w = requireWorld();
  const dv = demandView.peek();
  const rawToday = await queryClock({ what: "today" }, true);
  const td = rawToday ? readToday(rawToday) : today.peek();

  if (opts.lineId !== undefined) {
    const l = linesById(w).get(String(opts.lineId));
    if (!l) throw new Error(`Unknown lineId: ${opts.lineId}`);
    const st = w.lineStats[l.id];
    const lt = td.get(l.id);
    const { name: dayName, kind: dayKind } = resolveDay(opts.day, l, st);
    const v = await queryClock({ what: "linePeriods", line: l.num, day: dayKind }, true);
    const names = stationNames(w);
    const stops = l.stops;
    const sCount = Math.max(0, stops.length - 1);
    const periods: BridgeCrowdingPeriod[] = [];
    let hourlyPeakLoad: number[] = [];

    if (v && v.length >= PERIODS.length * PERIOD_STRIDE) {
      const pAt = peaksOffset(v, stops.length);
      for (let i = 0; i < PERIODS.length; i++) {
        const o = i * PERIOD_STRIDE;
        const trains = Math.round(v[o]);
        const leftBehind = Math.round(v[o + 3]);
        const turnedAway = Math.round(v[o + 8]);
        const stretches: BridgeCrowdingStretch[] = [];
        let peak = 0;
        const per: number[] = [];
        if (pAt >= 0) {
          for (let k = 0; k < sCount; k++) {
            const load = v[pAt + i * sCount + k] ?? 0;
            per.push(load);
            if (load > peak) peak = load;
            stretches.push({
              index: k,
              fromId: stops[k],
              fromName: names.get(stops[k]) ?? "",
              toId: stops[k + 1],
              toName: names.get(stops[k + 1]) ?? "",
              peakLoad: round(load, 3),
              grade: crowdGrade(load),
            });
          }
        }
        const mean = per.length ? stretchLoad(per) : 0;
        periods.push({
          code: PERIOD_CODE[i],
          fromHour: PERIODS[i].from,
          toHour: PERIODS[i].to,
          trains,
          peakLoad: round(peak, 3),
          meanLoad: round(mean, 3),
          grade: crowdGrade(peak),
          leftBehind,
          turnedAway,
          stretches,
        });
      }
      if (v.length >= HOURS) {
        const hAt = v.length - HOURS;
        hourlyPeakLoad = Array.from({ length: HOURS }, (_, h) => round(v[hAt + h] ?? 0, 3));
      }
    }

    return {
      lineId: l.id,
      name: l.name,
      kind: lineKind(st),
      day: dayName,
      crowdLoad: lt ? round(lt.crowdLoad, 3) : null,
      grade: lt ? crowdGrade(lt.crowdLoad) : null,
      riders: lt ? Math.round(lt.riders) : null,
      came: lt ? Math.round(lt.came) : null,
      leftBehind: lt ? Math.round(lt.leftBehind) : null,
      fullTrains: lt ? Math.round(lt.fullTrains) : null,
      trains: lt ? Math.round(lt.trains) : null,
      trainsNow: lt ? Math.round(lt.trainsNow) : null,
      fullNow: lt ? Math.round(lt.fullNow) : null,
      periods,
      hourlyPeakLoad,
    };
  }

  const minLoad = opts.minLoad ?? 0;
  const items: BridgeCrowdingSummaryItem[] = [];
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    if (!st || st.status !== "running") continue;
    const lt = td.get(l.id);
    if (!lt) continue;
    if (lt.crowdLoad < minLoad) continue;
    const ld = dv?.lines.get(l.id);
    items.push({
      lineId: l.id,
      name: l.name,
      kind: lineKind(st),
      crowdLoad: round(lt.crowdLoad, 3),
      grade: crowdGrade(lt.crowdLoad),
      riders: Math.round(lt.riders),
      came: Math.round(lt.came),
      leftBehind: Math.round(lt.leftBehind),
      fullTrains: Math.round(lt.fullTrains),
      trains: Math.round(lt.trains),
      trainsNow: Math.round(lt.trainsNow),
      fullNow: Math.round(lt.fullNow),
      fullestPct: ld ? round(ld.fullestPct, 1) : null,
    });
  }
  items.sort((a, b) => b.crowdLoad - a.crowdLoad || b.leftBehind - a.leftBehind);
  const limit = opts.limit !== undefined ? Math.max(0, Math.floor(opts.limit)) : 50;
  return { total: items.length, lines: items.slice(0, limit) };
}

async function getTimetable(opts: GetTimetableOpts): Promise<BridgeTimetable> {
  if (!opts || !opts.lineId) throw new Error("getTimetable requires { lineId }");
  const w = requireWorld();
  const l = linesById(w).get(String(opts.lineId));
  if (!l) throw new Error(`Unknown lineId: ${opts.lineId}`);
  const st = w.lineStats[l.id];
  if (!st) throw new Error(`No stats available for lineId: ${opts.lineId}`);

  const { name: dayName, kind: dayKind } = resolveDay(opts.day, l, st);
  const names = stationNames(w);
  const byId = stopsById(w);
  const hasTimetable = st.status === "running" && l.stops.length >= 2;
  const fromHour = Math.max(0, Math.min(24, opts.fromHour ?? 0));
  const toHour = Math.max(fromHour, Math.min(24, opts.toHour ?? 24));
  if (Number.isNaN(toHour)) throw new Error("fromHour and toHour are numbers from 0 to 24");
  const limit = opts.limit !== undefined ? Math.max(0, Math.floor(opts.limit)) : 120;

  const out: BridgeTimetable = {
    lineId: l.id,
    name: l.name,
    kind: lineKind(st),
    status: bridgeLineStatus(st),
    day: dayName,
    localUtcOffsetS: st.shift,
    periodsCount: st.periods,
    hourCuts: [...st.hours],
    dwellS: round(st.dwellS, 1),
    turnaroundS: round(st.turnaroundS, 1),
    hasTimetable,
    rows: buildScheduleRows(st),
    stops: l.stops.map((sid, k) => ({
      id: sid,
      nodeId: byId.get(sid)?.num ?? Number(sid),
      name: names.get(sid) ?? "",
      fromStartS: st.fromStartS[k] !== undefined ? round(st.fromStartS[k], 1) : null,
    })),
  };

  if (!hasTimetable) return out;
  const [t0, t1] = localWindow(st, dayKind, fromHour, toHour);

  if (opts.stationId !== undefined) {
    const sid = String(opts.stationId);
    const s = byId.get(sid);
    if (!s) throw new Error(`Unknown stationId: ${sid}`);
    const d = await queryClock({ what: "stationDeps", line: l.num, node: s.num, t0, t1 }, true);
    const deps: { run: number; stopIndex: number; localTime: string; localS: number }[] = [];
    if (d) {
      for (let i = 0; i + 2 < d.length; i += 3) {
        const localS = (((d[i + 2] + st.shift) % DAY_SEC) + DAY_SEC) % DAY_SEC;
        deps.push({ run: d[i], stopIndex: d[i + 1], localTime: formatLocalTime(localS), localS: round(localS, 1) });
      }
      deps.sort((a, b) => a.localS - b.localS);
    }
    out.stationDepartures = {
      stationId: sid,
      stationName: names.get(sid) ?? s.name,
      total: deps.length,
      departures: deps.slice(0, limit),
    };
  } else if (opts.includeDepartures !== false) {
    const d = await queryClock({ what: "lineTrips", line: l.num, t0, t1 }, true);
    const trips = d ? lineTrips(d) : [];
    const items = trips.map((tr) => {
      const depLocalS = (((tr.dep + st.shift) % DAY_SEC) + DAY_SEC) % DAY_SEC;
      const endLocalS = (((tr.end + st.shift) % DAY_SEC) + DAY_SEC) % DAY_SEC;
      return {
        run: profileRun(tr.p),
        depLocal: formatLocalTime(depLocalS),
        depLocalS: round(depLocalS, 1),
        endLocal: formatLocalTime(endLocalS),
        endLocalS: round(endLocalS, 1),
        movedS: round(tr.moved, 1),
        movedBy: tr.by,
      };
    });
    items.sort((a, b) => a.depLocalS - b.depLocalS);
    out.trips = { total: items.length, items: items.slice(0, limit) };
  }

  return out;
}

/** Sends the edits of one call: all to the game open now, and none once `live` says no. */
function sender(live: () => boolean) {
  const game = gameStamp.peek();
  return async (op: Parameters<typeof edit>[0]): Promise<EditAnswer> =>
    live() ? edit(op, true, true, false, game) : { ok: false, issues: ["stopped"], charge: 0 };
}

async function renameStations(opts: RenameStationsOpts, live = () => true): Promise<{ ok: boolean; renamed?: number; results?: { id: string; oldName: string; newName: string }[]; error?: string }> {
  const w = requireWorld();
  if (!opts || !Array.isArray(opts.renames) || !opts.renames.length) {
    return { ok: false, error: "renameStations requires a non-empty renames array" };
  }
  const byId = stationsById(w), send = sender(live);
  const validated: { id: string; node: number; oldName: string; newName: string; complex: boolean }[] = [];
  for (const item of opts.renames) {
    const id = String(item?.id ?? "");
    const s = byId.get(id);
    if (!s) return { ok: false, error: `Unknown station id: ${id}` };
    const newName = typeof item?.name === "string" ? item.name.trim() : "";
    if (!newName) return { ok: false, error: `Empty name for station ${id}` };
    validated.push({ id, node: s.num, oldName: s.name, newName, complex: !!item.complex });
  }

  // Batch plain station renames as a single undoable edit (`renameStations`).
  const plain = validated.filter((r) => !r.complex);
  const complexOnes = validated.filter((r) => r.complex);
  if (plain.length) {
    const a = await send({ op: "renameStations", nodes: plain.map((r) => r.node), names: plain.map((r) => r.newName) });
    if (!a.ok) return { ok: false, error: `renameStations refused (${a.issues.join(", ") || "unknown"})` };
  }
  for (const r of complexOnes) {
    const a = await send({ op: "renameComplex", node: r.node, name: r.newName });
    if (!a.ok) return { ok: false, error: `renameComplex refused for ${r.id} (${a.issues.join(", ") || "unknown"})` };
  }
  return {
    ok: true,
    renamed: validated.length,
    results: validated.map(({ id, oldName, newName }) => ({ id, oldName, newName })),
  };
}

async function renameLines(opts: RenameLinesOpts, live = () => true): Promise<{ ok: boolean; updated?: number; results?: { id: string; oldName: string; newName: string; letter: string; colour: string }[]; error?: string }> {
  const w = requireWorld();
  if (!opts || !Array.isArray(opts.renames) || !opts.renames.length) {
    return { ok: false, error: "renameLines requires a non-empty renames array" };
  }
  const byId = linesById(w), send = sender(live);
  const validated: { l: LineInput; name?: string; letter?: string; colour?: string }[] = [];
  for (const item of opts.renames) {
    const id = String(item?.id ?? "");
    const l = byId.get(id);
    if (!l) return { ok: false, error: `Unknown line id: ${id}` };
    const name = item.name !== undefined ? item.name.trim() : undefined;
    if (item.name !== undefined && !name) return { ok: false, error: `Empty name for line ${id}` };
    const letter = item.letter !== undefined ? item.letter.trim() : undefined;
    const colour = item.colour !== undefined ? item.colour.trim() : undefined;
    if (colour !== undefined && !HEX_COLOUR.test(colour)) return { ok: false, error: `Invalid hex colour "${colour}" for line ${id}` };
    if (name === undefined && letter === undefined && colour === undefined) {
      return { ok: false, error: `Nothing to update for line ${id} (pass name, letter, or colour)` };
    }
    validated.push({ l, name, letter, colour });
  }

  const results: { id: string; oldName: string; newName: string; letter: string; colour: string }[] = [];
  for (const r of validated) {
    const a = await send({ op: "lineLook", line: r.l.num, ...(r.name !== undefined ? { name: r.name } : {}), ...(r.letter !== undefined ? { letter: r.letter } : {}), ...(r.colour !== undefined ? { colour: r.colour } : {}) });
    if (!a.ok) return { ok: false, error: `lineLook refused for line ${r.l.id} (${a.issues.join(", ") || "unknown"})` };
    results.push({
      id: r.l.id,
      oldName: r.l.name,
      newName: r.name ?? r.l.name,
      letter: r.letter ?? r.l.letter,
      colour: r.colour ?? r.l.colour,
    });
  }
  return { ok: true, updated: results.length, results };
}

async function renameGroups(opts: RenameGroupsOpts, live = () => true): Promise<{ ok: boolean; updated?: number; error?: string }> {
  requireWorld();
  const send = sender(live);
  if (!opts || !Array.isArray(opts.renames) || !opts.renames.length) {
    return { ok: false, error: "renameGroups requires a non-empty renames array" };
  }
  for (const item of opts.renames) {
    if (!Number.isInteger(item?.group) || item.group <= 0) return { ok: false, error: `Invalid group id: ${item?.group}` };
    if (typeof item?.name !== "string") return { ok: false, error: `Invalid name for group ${item.group}` };
  }
  for (const item of opts.renames) {
    const a = await send({ op: "groupName", group: item.group, name: item.name.trim() });
    if (!a.ok) return { ok: false, error: `groupName refused for group ${item.group} (${a.issues.join(", ") || "unknown"})` };
  }
  return { ok: true, updated: opts.renames.length };
}

export const METHODS = ["capabilities", "status", "listStations", "listLines", "getCrowding", "getTimetable", "renameStations", "renameLines", "renameGroups"] as const;

function capabilities(): BridgeCapabilities {
  return { version: BRIDGE_VERSION, phase: BRIDGE_PHASE, methods: [...METHODS] };
}

export const bridge = Object.freeze({
  version: BRIDGE_VERSION,
  phase: BRIDGE_PHASE,
  capabilities,
  status,
  listStations,
  listLines,
  getCrowding,
  getTimetable,
  renameStations,
  renameLines,
  renameGroups,
});
