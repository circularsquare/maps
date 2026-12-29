// A world's stations, stops and lines by id (re-exported by game/world.ts; T-5494: apart from it, so a worker loads them).
// Built once per list they read (T-4284: not per save, which every state makes anew): a state keeps a list's object while
// none of its records changed (workers/clockClient.ts `toWorld`) and nothing edits one in place, so a WeakMap keyed on it
// never goes stale.

import { t } from "../i18n";
import { groundDist, groundScale } from "./coords";
import { nearX, worldStep } from "./frame";
import { busPlaces } from "./busLinks";
import { runsOf } from "./lineRuns";
import { checkPatches, freshly, freshNow, sameBuilt, worldDiff } from "./worldDiff";
import { timed } from "./stepTimes";
import type { KeepInput, LineInput, LineStats, Save, StationInput, WorldView } from "./types";

const looked = new WeakMap<readonly unknown[], Map<string, unknown>>();
export const edgesById = (w: WorldView) => lookup(w.edges, "edges", edges => new Map(edges.map(e => [e.id, e])));
function lookup<L extends readonly unknown[], T>(list: L, key: string, build: (list: L) => T): T {
  let m = looked.get(list);
  if (!m) looked.set(list, (m = new Map()));
  if (!m.has(key)) m.set(key, build(list));
  return m.get(key) as T;
}
export const stationsById = (w: WorldView) => lookup(w.save.stations, "stations", (s) => { const m = new Map<string, StationInput>(); for (const x of s) m.set(x.id, x); return m; });
const stopMemo = new WeakMap<WorldView, { byId: Map<string, StationInput>; names: Map<string, string>; bus: Map<string, StationInput>; custom: Map<string, string>; kept: KeepInput[] }>();
/** T-1464: the stations and a bus line's other stops (no station, no name of their own) by id: a stop's
 * place for the figures, its words for the panels. A bus stop is named for the station within 1 km
 * (the nearest), else "Bus stop". `stationsById` stays stations only. */
const BUS_NAME_M = 1000;
/** T-4125: named stations in squares of this many world metres, per stations list (kept while no station changed) */
const NAMED_CELL = 2048;
const namedGrids = new WeakMap<readonly StationInput[], Map<number, number[]>>();
const cellKey = (cx: number, cy: number) => cx * 0x200000 + cy;
/** The named stations within `r` world metres of (x, y) on each axis, perhaps with others, in the list's order. */
function namedNear(stations: readonly StationInput[], x: number, y: number, r: number): StationInput[] {
  let g = namedGrids.get(stations);
  if (!g) {
    g = new Map();
    stations.forEach((s, i) => {
      if (!s.name) return;
      const k = cellKey(Math.floor(s.x / NAMED_CELL), Math.floor(s.y / NAMED_CELL));
      (g!.get(k) ?? g!.set(k, []).get(k)!).push(i);
    });
    namedGrids.set(stations, g);
  }
  const out: number[] = [];
  const xs = [x];
  for (const e of [x - r, x + r]) if (worldStep(e) !== e) xs.push(x + worldStep(e) - e); // (those over 180 are on the other side)
  for (const x of xs) for (let cx = Math.floor((x - r) / NAMED_CELL); cx <= Math.floor((x + r) / NAMED_CELL); cx++)
    for (let cy = Math.floor((y - r) / NAMED_CELL); cy <= Math.floor((y + r) / NAMED_CELL); cy++) out.push(...(g.get(cellKey(cx, cy)) ?? []));
  return out.sort((a, b) => a - b).map((i) => stations[i]);
}
/** A bus line's stops that are no station, each with its name, and the box (world m) a station must be in to change one */
type BusNamed = { bus: NonNullable<LineStats["bus"]>; plain: string; keeps: Save["keeps"]; box: [number, number, number, number]; stops: { id: string; stop: StationInput; name: string; custom: boolean; keep?: KeepInput }[] };
/** T-4080: a bus stop takes the name of the nearest named kept stop this near (`bus::KEEP_M` in the sim), ground m */
export const KEEP_M = 50;
function namedBus(w: WorldView, b: NonNullable<LineStats["bus"]>, plain: string): BusNamed {
  const stops: BusNamed["stops"] = [];
  const box: BusNamed["box"] = [Infinity, Infinity, -Infinity, -Infinity];
  for (const p of b.stops) {
    if (p.station >= 0) continue;
    const id = String(p.id);
    const stop: StationInput = { id, num: p.id, name: "", lng: p.lng, lat: p.lat, x: p.x, y: p.y, level: 0, length: 0, built: b.built, heading: 0 };
    const r = BUS_NAME_M * groundScale(p.y) * 1.1;
    let kept = "", away = KEEP_M, keep: KeepInput | undefined;
    if (w.save.keeps) {
      const rk = KEEP_M * groundScale(p.y) * 1.1;
      for (const k of w.save.keeps) {
        if (!k.name || Math.abs(worldStep(k.x - p.x)) > rk || Math.abs(k.y - p.y) > rk) continue;
        const d = groundDist(k.x, k.y, p.x, p.y);
        if (d <= away) { away = d; kept = k.name; keep = k; }
      }
    }
    let near = "", best = 1000;
    if (!kept) for (const s of namedNear(w.save.stations, p.x, p.y, r)) {
      const d = groundDist(s.x, s.y, p.x, p.y);
      if (d < best) { best = d; near = s.name; }
    }
    stops.push({ id, stop, name: kept || (near ? t("world.busStopNear", { name: near }) : plain), custom: !!kept, keep });
    const x = nearX(p.x, b.stops[0].x);
    box[0] = Math.min(box[0], x - r); box[1] = Math.min(box[1], p.y - r); box[2] = Math.max(box[2], x + r); box[3] = Math.max(box[3], p.y + r);
  }
  return { bus: b, plain, keeps: w.save.keeps, box, stops };
}
/** T-4150: the last world's bus stops by line, kept for a line while its route is the same and no station changed in its box */
let lastBusNamed: { w: WorldView; lines: Map<string, BusNamed> } | null = null;

/** more stations changed than this: a world's stops are made again from its lists */
const STATIONS_LAID_MAX = 512;

function stopsOf(w: WorldView) {
  let m = stopMemo.get(w);
  if (m) return m;
  const was = freshNow() ? null : lastBusNamed, d = was ? worldDiff(was.w, w) : null;
  // where the stations that changed stand, before and after
  const moved: [number, number][] = [];
  if (d) for (const pair of d.stations.values()) for (const s of pair) if (s) moved.push([s.x, s.y]);
  const plain = t("world.busStop"), lines = new Map<string, BusNamed>();
  let busKept = !!d && d.stations.size <= STATIONS_LAID_MAX;
  for (const [lid, st] of Object.entries(w.lineStats)) {
    if (!st.bus) continue;
    let e = d ? was!.lines.get(lid) : undefined;
    if (!e || e.bus !== st.bus || e.plain !== plain || e.keeps !== w.save.keeps || moved.some(([at, y]) => { const x = nearX(at, (e!.box[0] + e!.box[2]) / 2); return x >= e!.box[0] && x <= e!.box[2] && y >= e!.box[1] && y <= e!.box[3]; })) { e = namedBus(w, st.bus, plain); busKept = false; }
    lines.set(lid, e);
  }
  // T-4284: the last world's stops with the stations its diff names laid in, while every bus line's stops are as they were
  // (no bus stop came, went or was named again) and none has a name of its place's (T-4080): a copy of each map
  const prev = busKept && lines.size === was!.lines.size ? stopMemo.get(was!.w) : undefined;
  if (prev && !prev.custom.size && [...d!.stations].every(([id, [, s]]) => s || !w.nodes.get(Number(id))?.bus)) {
    const byId = new Map(prev.byId), names = new Map(prev.names);
    for (const [id, [, s]] of d!.stations) {
      if (s) { byId.set(id, s); names.set(id, s.name); }
      else { byId.delete(id); names.delete(id); }
    }
    m = { byId, names, bus: prev.bus, custom: prev.custom, kept: prev.kept };
  } else {
    const byId = new Map<string, StationInput>(), names = new Map<string, string>();
    for (const x of w.save.stations) { byId.set(x.id, x); names.set(x.id, x.name); }
    const bus = new Map<string, StationInput>(), custom = new Map<string, string>(), taken = new Set<KeepInput>();
    for (const e of lines.values()) for (const s of e.stops) {
      if (byId.has(s.id)) continue;
      byId.set(s.id, s.stop);
      bus.set(s.id, s.stop);
      names.set(s.id, s.name);
      if (s.custom) custom.set(s.id, s.name);
      if (s.keep) taken.add(s.keep);
    }
    // T-4080: a stop with no name of its own, where another stop of its place has one, shows that one
    if (custom.size) {
      const p = busPlaces(w), at = new Map<number, string>();
      for (const [id, name] of custom) {
        const k = p.placeOf.get(Number(id));
        if (k !== undefined && !at.has(k)) at.set(k, name);
      }
      for (const [k, name] of at) for (const s of p.places[k].stops) if (s.station < 0 && bus.has(String(s.id)) && !custom.has(String(s.id))) { names.set(String(s.id), name); custom.set(String(s.id), name); }
    }
    m = { byId, names, bus, custom, kept: w.save.keeps?.filter((k) => taken.has(k)) ?? [] };
  }
  if (!freshNow()) lastBusNamed = { w, lines };
  stopMemo.set(w, m);
  if (checkPatches() && d && !sameBuilt(m, freshly(() => stopsOf({ ...w })))) console.error("T-4150 check: the bus stops kept differ from a whole build");
  return m;
}
export const stopsById = (w: WorldView) => stopMemo.get(w)?.byId ?? timed("world.stops", () => stopsOf(w)).byId;
/** Only the bus stops that are no station. */
export const busStopsById = (w: WorldView) => stopsOf(w).bus;
/** T-4080: the bus stops that show a name the player gave, by id (their own, or their place's) */
export const namedBusStops = (w: WorldView) => stopsOf(w).custom;
/** T-4378: the named kept stops some bus stop takes its name from, in the save's order: a name is drawn once, where the
 * player named it, not once for each line's stop beside it (those move when a line is laid out again) */
export const namedKeeps = (w: WorldView) => stopsOf(w).kept;
/** Every stop's name by id, a bus stop's included. */
export const stationNames = (w: WorldView) => stopsOf(w).names;
/** A station's or bus stop's name as text names it, by id: "Station" or "Bus stop" while it has none (T-4083). */
export const stopLabel = (w: WorldView, id: string): string => stationNames(w).get(id) || t(busStopsById(w).has(id) ? "world.busStop" : "world.station");
export const stationsByNum = (w: WorldView) => lookup(w.save.stations, "stationNums", (s) => { const m = new Map<number, StationInput>(); for (const x of s) m.set(x.num, x); return m; });
export const linesById = (w: WorldView) => lookup(w.save.lines, "lines", (s) => new Map(s.map((l) => [l.id, l])));
export const linesByNum = (w: WorldView) => lookup(w.save.lines, "lineNums", (s) => new Map(s.map((l) => [l.num, l])));
const linesAtMemo = new WeakMap<WorldView, { lines: Map<string, LineInput[]>; indices: Map<string, number[]> }>();
function linesAtBuilt(w: WorldView) {
  let cached = linesAtMemo.get(w);
  if (cached) return cached;
  const lines = new Map<string, LineInput[]>(), indices = new Map<string, number[]>();
  w.save.lines.forEach((l, i) => {
    for (const st of runsOf(l.stops, w.lineStats[l.id])) {
      const idx = indices.get(st) ?? indices.set(st, []).get(st)!;
      if (idx[idx.length - 1] !== i) {
        idx.push(i);
        (lines.get(st) ?? lines.set(st, []).get(st)!).push(l);
      }
    }
  });
  cached = { lines, indices };
  linesAtMemo.set(w, cached);
  return cached;
}
/** The lines that stop at each station, in line order (both runs on an exact-stops line). */
export const linesAtMap = (w: WorldView) => linesAtBuilt(w).lines;

/** T-4125: the lines stopping at each station, as indices into the save's lines, ascending and once each. */
export const lineIndicesAt = (w: WorldView) => linesAtBuilt(w).indices;
