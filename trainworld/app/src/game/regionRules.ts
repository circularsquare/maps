// T-531: how each line's money divides between regions, the rules (game/regionMoney.ts reads them for the page), with no
// signal (T-5494), so a worker can load them. Splits (docs/track-and-service.md 6.4): a line's fares by where its riders
// board (the base fare) and ride (the per-km part, each stretch between two stops half to each stop's region); its
// running cost by its route km the same way.

import { lonHome, lonNear } from "./frame";
import { figuresFit, runsFit } from "./lineRuns";
import type { DemandView, LineDemand } from "./demand";
import { baseTrips, busUpkeepDay, fareMulOf, lineGeo, scalesOf, SNAP_CHECK, type LineGeo, type MoneyTerms } from "./moneyRules";
import { blendLevels, specOf, TRACK_SPECS, type TrackSpec } from "./trackKinds";
import { builtShare } from "./trackShare";
import type { MoneyState } from "../workers/protocol";
import { zoneCountry, type CityId } from "./cities";
import { runFactorOf, upkeepScale } from "./income";
import { inactiveAt, isInactive } from "./inactiveCities";
import { placeAt, stationZone, zonesIn } from "./zonePlace";
import { groundDist } from "./coords";
import { lineFares } from "./fareInEffect";
import { busStopsById, stopsById } from "./stops";
import type { LineInput, LineStats, StationInput, WorldView } from "./types";
import { upgradeUpkeep } from "./upgrades";
import { checkPatches, freshly, perLineOf, sameBuilt, type PerLine } from "./worldDiff";

/** [region, share] pairs adding up to 1 ("" outside every zone). */
export type Shares = [string, number][];

export function norm(m: Map<string, number>): Shares {
  let t = 0;
  for (const v of m.values()) t += v;
  return t > 0 ? [...m].filter(([, v]) => v > 0).map(([k, v]) => [k, v / t]) : [];
}
export const add =(m: Map<string, number>, k: string, v: number) => m.set(k, (m.get(k) ?? 0) + v);

export type LineShares = Map<number, { fare: Shares; ride: Shares; run: Shares }>;
type Parts = { run: Shares; ride: Shares; byPaid: Shares | null; pkm: Shares; perKm: number; lfBase: number };
/** T-4284: a running line's parts and its split at the base share it was made with, per demand view; null: not running */
type SharesLine = { parts: Parts; based: number; split: { fare: Shares; ride: Shares; run: Shares } };
const sharesLinesBy = new Map<unknown, PerLine<SharesLine | null>>();
/** as `forgetIncomeLines` */
export function forgetShareLines() { sharesLinesBy.clear(); }

/** Each running line's split of its fares, its train rides (by where they board, T-565) and its running cost between
 * regions, by line number, on the weekday's figures `dv`. */
export function lineSharesFor(w: WorldView, m: MoneyTerms, dv: DemandView | null): LineShares {
  const out: LineShares = new Map();
  const baseOf = baseTrips(w, dv, m.fares, 0);
  // T-4284: each line's parts kept from the world last read and its own figures, its split while its part of the base
  // fares (moved by any line's edit) is the same
  const kept = perLineOf(sharesLinesBy, 0);
  kept.start(w, [m.fares, zonesIn()]);
  for (const l of w.save.lines) {
    const dm = dv?.lines.get(l.id);
    let e = kept.kept(l.id, dm);
    if (e === undefined) e = kept.put(l.id, sharesLine(w, l, dv, m), dm);
    if (!e) continue;
    const based = baseOf.get(l.id) ?? 0;
    if (e.based !== based) { const got = { parts: e.parts, based, split: shareWith(e.parts, based) }; kept.put(l.id, got, dm); e = got; }
    out.set(l.num, e.split);
  }
  kept.end();
  if (checkPatches()) freshly(() => {
    const whole: LineShares = new Map(), base = baseTrips(w, dv, m.fares, 0), byId = stopsById(w);
    for (const l of w.save.lines) { const st = w.lineStats[l.id]; if (st && st.status === "running" && l.stops.length >= 2) whole.set(l.num, shareWith(shareParts(l, st, lineGeo(w, l, byId), dv?.lines.get(l.id), m, byId), base.get(l.id) ?? 0)); }
    if (!sameBuilt(out, whole, SNAP_CHECK)) console.error("T-4150 check: the region shares kept per line differ from a whole build");
  });
  return out;
}
function sharesLine(w: WorldView, l: LineInput, dv: DemandView | null, m: MoneyTerms): SharesLine | null {
  const st = w.lineStats[l.id], n = l.stops.length;
  if (!st || st.status !== "running" || n < 2) return null;
  const byId = stopsById(w), parts = shareParts(l, st, lineGeo(w, l, byId), dv?.lines.get(l.id), m, byId);
  return { parts, based: NaN, split: shareWith(parts, NaN) };
}

/** A line's split from its parts and its part of the network's base fares. */
function shareWith(p: Parts, based: number): { fare: Shares; ride: Shares; run: Shares } {
  let fare = p.run;
  if (p.byPaid) {
    const base = p.lfBase * based;
    if (base + p.perKm > 0) {
      const mix = new Map<string, number>();
      for (const [k, v] of p.byPaid) add(mix, k, v * base);
      for (const [k, v] of p.pkm) add(mix, k, v * p.perKm);
      fare = norm(mix);
    }
  }
  return { fare, ride: p.ride, run: p.run };
}

/** One running line's split of its rides and its running cost, and what its split of its fares is made of. */
function shareParts(l: LineInput, st: LineStats, g: LineGeo, dm: LineDemand | undefined, m: MoneyTerms, byId: Map<string, StationInput>): Parts {
  const n = l.stops.length, z = g.zones;
  const s0 = st.stopS[0] ?? [];
  const km = new Map<string, number>();
  for (let k = 0; k + 1 < n; k++) {
    const d = Math.max(0, ((s0[k + 1] ?? 0) - (s0[k] ?? 0)) / 1000);
    add(km, z[k], d / 2);
    add(km, z[k + 1], d / 2);
  }
  const run = norm(km);
  let ride = run;
  if (dm && runsFit(n, st) && figuresFit(dm.loads, n, st.backRun?.length, dm)) {
    const ends: [string, string, number][] = [];
    for (let r = 0; r < 2; r++) {
      const s = st.stopS[r], zz = r === 0 ? z : st.backRun ? z.slice(n) : [...z].reverse();
      for (let k = 0; k + 1 < s.length; k++) ends.push([zz[k], zz[k + 1], Math.abs(s[k + 1] - s[k]) / 1000]);
    }
    // T-1277: a stretch pays its starting stop's fare scale, the base its boarding stop's
    const lf = lineFares(dm, m.fares); // T-2266: its riders pay the fares they were solved with
    const { sc, from } = scalesOf(g, l, byId, lf);
    const pkm = new Map<string, number>(), board = new Map<string, number>(), paid = new Map<string, number>();
    let pkmAll = 0;
    for (const per of dm.loads) {
      if (per.length !== ends.length) continue;
      ends.forEach(([a, b, d], k) => { const v = per[k] * d * from[k]; add(pkm, a, v / 2); add(pkm, b, v / 2); pkmAll += v; });
    }
    dm.boardings.forEach((v, k) => { add(board, z[k] ?? "", v); add(paid, z[k] ?? "", v * (sc[k] ?? 1)); });
    const byBoarding = norm(board), byPaid = norm(paid);
    if (byBoarding.length) ride = byBoarding;
    // a bent curve's extra goes with the per-km part, as it is counted on the km ridden (T-1516)
    const fx = dm.fareX?.reduce((a, b) => a + b, 0) ?? 0;
    // T-1626, T-2195: a high-speed or ferry line's rate times its multiplier, T-3567 its own (its extra came so from demand)
    const mul = fareMulOf(l.id, st, lf);
    return { run, ride, byPaid, pkm: norm(pkm), perKm: Math.max(0, mul * lf.perKm * pkmAll + fx), lfBase: lf.base };
  }
  return { run, ride, byPaid: null, pkm: [], perKm: 0, lfBase: 0 };
}
/** T-1502: a bus route's road km by region, each piece of the route's own points (about 200 m of it) to the region
 * at its middle, the drawn ground distances scaled to the road length; a route with no points keeps T-1464's
 * chords, each stretch between two stops half to each stop's region. */
export function busKmByRegion(w: WorldView, line: string): Map<string, number> {
  const bus = w.lineStats[line]?.bus, out = new Map<string, number>();
  if (!bus) return out;
  const r = bus.route, ll = bus.routeLL;
  if (r?.length >= 4 && ll?.length === r.length) {
    let ground = 0;
    for (let k = 0; k + 3 < r.length; k += 2) ground += groundDist(r[k], r[k + 1], r[k + 2], r[k + 3]);
    if (ground > 0) {
      const scale = bus.roadM / 1000 / ground, piece = 200;
      let from = 0, acc = 0;
      for (let k = 0; k + 3 < r.length; k += 2) {
        acc += groundDist(r[k], r[k + 1], r[k + 2], r[k + 3]);
        if (acc < piece && k + 4 < r.length) continue;
        add(out, placeAt(lonHome((ll[from] + lonNear(ll[k + 2], ll[from])) / 2), (ll[from + 1] + ll[k + 3]) / 2) ?? "", acc * scale);
        from = k + 2;
        acc = 0;
      }
      return out;
    }
  }
  const byId = stopsById(w), p = bus.stops;
  const zone = (id: number) => { const s = byId.get(String(id)); return (s && stationZone(s)) ?? ""; };
  const d: number[] = [];
  let ground = 0;
  for (let k = 0; k + 1 < p.length; k++) ground += d[k] = groundDist(p[k].x, p[k].y, p[k + 1].x, p[k + 1].y);
  const scale = ground > 0 ? bus.roadM / 1000 / ground : 0;
  for (let k = 0; k + 1 < p.length; k++) {
    add(out, zone(p[k].id), d[k] * scale / 2);
    add(out, zone(p[k + 1].id), d[k] * scale / 2);
  }
  return out;
}
type UpkeepTerms = Pick<MoneyState, "upkeepTrackKm" | "upkeepViaductKm" | "upkeepCutKm" | "upkeepBoredKm" | "upkeepSingle" | "economy">;
/** A piece's rate per km of double track a day, before the economy, and the height that sets it.
 * T-1931: the dearest structure the edge touches, as the track model counts it (`cost::upkeep_km_along`); T-4754: a height
 * between two levels pays the two either side blended. The rate only falls toward the ground and rises away from it, so the
 * dearest height is one of the edge's two ends. */
export function upkeepRateAt(e: { levelMin: number; levelMax: number }, m: UpkeepTerms): { rate: number; level: number } {
  const at = (l: number) => blendLevels(l, (w) => w <= -2 ? m.upkeepBoredKm : w === -1 ? m.upkeepCutKm : w > 0 ? m.upkeepViaductKm : m.upkeepTrackKm);
  const low = at(e.levelMin), high = at(e.levelMax);
  return { rate: Math.max(low, high, m.upkeepTrackKm), level: low > high ? e.levelMin : e.levelMax };
}
/** T-867: a constructed edge's upkeep a game day, US$ (0 for blueprint; T-4085: its tracks still in the blueprint,
 * `plannedSlots`, left out): `flatRate` times its tracks' share, its cut taken last as the track model does
 * (`cost::track_upkeep`), so a cut of 0 leaves every bit. What its trains pay is their lines' (`lineWearADay`). */
export function edgeUpkeepAt(e: { built: boolean; tracks: number; plannedSlots?: number[]; hsr?: boolean; kind?: number; ordinary?: number; lengthM: number; levelMin: number; levelMax: number }, m: UpkeepTerms): number {
  if (!e.built) return 0;
  const planned = e.plannedSlots?.length ?? 0, km = e.lengthM / 1000, share = builtShare(e.tracks, planned, m.upkeepSingle), rate = upkeepRateAt(e, m).rate;
  const of = (spec: TrackSpec, s: number) => km * rate * s * spec.upkeep - km * spec.upkeepCut * s;
  if (!e.ordinary) return of(specOf(e), share) * m.economy;
  // each constructed track's equal part of the share, at its own type's rate (the sim's `Tracks::shares`)
  let marked = 0;
  for (let s = 0; s < e.tracks; s++) if ((e.ordinary >> s) & 1 && !e.plannedSlots?.includes(s)) marked++;
  const ordinary = share * marked / (e.tracks - planned || 1);
  return (of(specOf(e), share - ordinary) + of(TRACK_SPECS.regular, ordinary)) * m.economy;
}
type StationTerms = Pick<MoneyState, "upkeepPort" | "upkeepStation" | "upkeepStationUnder" | "upkeepOnePlatform" | "upkeepStop" | "upkeepBusStation" | "economy">;
/** T-867: a station's flat upkeep a day (sim `UpkeepRates`; what its riders cost: `useByStop`), without what is bought on
 * it; T-2619: dearer below ground, as the track model counts it (`cost::station_upkeep`) */
export const stationUpkeepOf = (m: StationTerms, s: Pick<StationInput, "level" | "kind" | "tram" | "brt" | "onePlatform"> & { port?: unknown }) =>
  s.port || s.kind === TRACK_SPECS.cable.id ? (m.upkeepPort ?? 0) * m.economy :
  s.tram ? m.upkeepStop * m.economy : s.brt ? m.upkeepBusStation * m.economy : stationUpkeep(m, s.level) * (s.onePlatform ? m.upkeepOnePlatform : 1);
/** T-3922: a station's or port's flat upkeep a day, US$, what is bought on it included (as the track model's
 * `line_upkeep_periods` counts it) */
export const nodeUpkeepOf = (m: StationTerms, s: Parameters<typeof stationUpkeepOf>[1] & { upgradeUpkeep?: number }) =>
  stationUpkeepOf(m, s) + (s.upgradeUpkeep ?? 0);
export const stationUpkeep = (m: Pick<MoneyState, "upkeepStation" | "upkeepStationUnder" | "economy">, level: number) =>
  blendLevels(level, (w) => (w < 0 ? m.upkeepStationUnder : m.upkeepStation)) * m.economy;

/** A region's upkeep over the world price list. */
export const upkeepScaleAt = (zone: string | null): number => upkeepScale(zoneCountry(zone));
/** The same of an upkeep spread over regions that already leaves inactive cities out, by its amount in each region. */
export const upkeepFactorOver = (parts: Iterable<[string, number]>): number =>
  runFactorOf([...parts].filter(([z]) => !isInactive(z)), zoneCountry, upkeepScale);

/** T-867: how the upkeep charged divides between regions: each constructed edge by its midpoint, each constructed station
 * by its own region, each bus route's by its road km; an inactive city's is free (T-7505), as the track model has it.
 * `factor`: all of it over the track model's total, which is at world prices. */
export function upkeepSharesFor(w: WorldView, m: MoneyTerms): { shares: Shares; factor: number } {
  const out = new Map<string, number>();
  for (const e of w.edges) {
    const u = edgeUpkeepAt(e, m);
    if (u > 0) add(out, edgeZone(w, e), u);
  }
  for (const s of w.save.stations) if (s.built) add(out, stationZone(s) ?? "", nodeUpkeepOf(m, s));
  for (const l of w.save.lines) {
    if (!w.lineStats[l.id]?.bus?.built || w.lineStats[l.id]?.bus?.ferry) continue; // T-2194: a ferry route has no upkeep
    // T-3907: a BRT route's upkeep spread over its road as an average a km
    const b = w.lineStats[l.id]!.bus!, perKm = b.roadM > 0 ? busUpkeepDay(m, b) / (b.roadM / 1000) : 0;
    for (const [z, km] of busKmByRegion(w, l.id)) add(out, z, km * perKm * m.economy);
  }
  let world = 0, here = 0;
  for (const [z, u] of out) {
    if (isInactive(z)) { out.delete(z); continue; }
    const paid = u * upkeepScaleAt(z);
    world += u;
    here += paid;
    out.set(z, paid);
  }
  return { shares: norm(out), factor: world > 0 ? here / world : 1 };
}

/** What a piece of track costs a day where it is: at its country's prices, and nothing in an inactive city (T-7505). */
export function edgeUpkeepHere(w: WorldView, e: Parameters<typeof edgeUpkeepAt>[0] & Parameters<typeof edgeZone>[1], m: UpkeepTerms): number {
  const zone = edgeZone(w, e);
  return isInactive(zone) ? 0 : edgeUpkeepAt(e, m) * upkeepScaleAt(zone);
}
/** The same of a station or port. */
export const nodeUpkeepHere = (m: Parameters<typeof nodeUpkeepOf>[0], s: Parameters<typeof nodeUpkeepOf>[1] & { lng: number; lat: number }): number =>
  inactiveAt(s.lng, s.lat) ? 0 : nodeUpkeepOf(m, s) * upkeepScaleAt(placeAt(s.lng, s.lat));
/** What an upgrade bought at each of `list` adds to upkeep a day, US$, `priceOf` its price, US$M: each at its own station's
 * country's prices, in an inactive city too, where it is what it will cost once the city is active. 0 before the money has come. */
export const boughtUpkeep = (list: readonly StationInput[], priceOf: (s: StationInput) => number, m: Parameters<typeof upgradeUpkeep>[1]): number =>
  list.reduce((sum, s) => sum + upgradeUpkeep(priceOf(s), m, upkeepScaleAt(stationZone(s))), 0);
/** What bus line `line`'s route costs a day where it is; `plan`: with its bus lanes in the blueprint built. */
export function busUpkeepHere(w: WorldView, line: string, m: Parameters<typeof busUpkeepDay>[0] & Pick<MoneyState, "economy">, plan = false): number {
  const bus = w.lineStats[line]?.bus;
  return bus ? busUpkeepDay(m, bus, plan) * m.economy * (bus.paidShare ?? 1) * upkeepFactorOver(busKmByRegion(w, line)) : 0;
}

/** The cities something is in, built or blueprint: a station, a junction, a bus stop, a piece of track, a bus route's road
 * or a station building (`corners`: each one's first corner, lng, lat). The track model asks about each of these places, so
 * a city left out here could go off the list after its upkeep was left out. */
export function placesUsed(w: WorldView, corners: readonly [number, number][] = []): Set<CityId | null> {
  const out = new Set<CityId | null>(w.edges.map((e) => edgeZone(w, e)));
  for (const p of [...w.nodes.values(), ...busStopsById(w).values()]) out.add(placeAt(p.lng, p.lat));
  for (const [id, { bus }] of Object.entries(w.lineStats)) if (bus && !bus.ferry) for (const z of busKmByRegion(w, id).keys()) out.add(z || null);
  for (const [lng, lat] of corners) out.add(placeAt(lng, lat));
  return out;
}

const wrapLng = (d: number): number => d > 180 ? d - 360 : d < -180 ? d + 360 : d;
/** The region a piece of track is in: its middle's ("" outside every zone), the short way round over 180° as the sim's
 * `edge_inactive` has it. */
export function edgeZone(w: WorldView, e: Pick<WorldView["edges"][number], "id" | "a" | "b">): string {
  const a = w.nodes.get(e.a), b = w.nodes.get(e.b);
  return a && b ? midZone(e.id, wrapLng(a.lng + wrapLng(b.lng - a.lng) / 2), (a.lat + b.lat) / 2) : "";
}
let trackCitiesOf: { w: WorldView; at: number; got: ReadonlyMap<number, CityId> } | null = null;
/** The city of each built piece of track that is in one, by the piece's id. Kept for the world last asked about, while the
 * zone boundaries are the same. */
export function trackCities(w: WorldView): ReadonlyMap<number, CityId> {
  if (trackCitiesOf?.w === w && trackCitiesOf.at === zonesIn()) return trackCitiesOf.got;
  const got = new Map<number, CityId>();
  for (const e of w.edges) {
    const city = e.built && edgeZone(w, e);
    if (city) got.set(e.id, city);
  }
  trackCitiesOf = { w, at: zonesIn(), got };
  return got;
}
/** Each edge midpoint's zone, kept while the edge's ends and the zone boundaries stay (T-1209). */
const midZones = new Map<number, { lng: number; lat: number; zone: string }>();
let midZonesAt = -1;
function midZone(id: number, lng: number, lat: number): string {
  if (midZonesAt !== zonesIn()) { midZones.clear(); midZonesAt = zonesIn(); }
  const c = midZones.get(id);
  if (c && c.lng === lng && c.lat === lat) return c.zone;
  const zone = placeAt(lng, lat) ?? "";
  midZones.set(id, { lng, lat, zone });
  return zone;
}
