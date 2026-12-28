// Fare income's rules (T-028; SPEC 6.4), with no signal (T-5494): the page's `incomeByDay` (game/money.ts) reads them,
// and a worker can load them. What they read of the zone boundaries is this thread's (`zonesIn`, game/zonePlace.ts).
//
// Fare per ride = base + per km x the ride's length along the line, on the fare curve's first
// stretch. A ride that changes lines pays the base once: the network's base fares
// are shared between lines by `baseTrips`
// (T-2104). What the rest of a bent curve adds (or takes off) on each
// trip's length is demand's own figure, shared between the lines the trip rides by their km
// (`LineDemand.fareX`, T-1143, T-1516), so income is what demand charged and no line's is below its
// base and rate.

import { atStop, runsFit, runsOf } from "./lineRuns";
import { cityById, cityNear, isCity, zoneCountry, type CityId } from "./cities";
import { upkeepScale } from "./income";
import { isInactive } from "./inactiveCities";
import { faresFor, faresOf, lineFareMul, railFareOf, ownLineFare, type Fares } from "./fareCurve";
import { boatOf } from "./boats";
import { cityFareScales, cityScale, meanScale } from "./fareDefault";
import { lineFares } from "./fareInEffect";
import { lineLoadsFor } from "./carryLoads";
import { stationZone, zonesIn } from "./zonePlace";
import { PERIOD_HOURS, PERIODS } from "./periods";
import { stopsById } from "./stops";
import type { DemandView, LineDemand } from "./demand";
import type { LineInput, LineStats, StationInput, WorldView } from "./types";
import { freshNow, perLineOf, PerRecord, worldDiff, type PerLine } from "./worldDiff";
import { timed } from "./stepTimes";
import type { MoneyState } from "../workers/protocol";

export interface LineMoney {
  /** fare income per game hour in each period, US$M (the worker's fares taken today, T-293) */
  perHour: number[];
  /** train rides per game hour in each period, by the share of each period's passenger-km (T-565) */
  rides: number[];
  /** what its riders boarding and disembarking cost to keep the stations, per game hour in each period, US$M (`useByStop`) */
  use: number[];
}

export interface Income {
  /** fare income per game hour in each period, US$M */
  perHour: number[];
  /** the lines' `use` added up */
  use: number[];
  lines: Map<string, LineMoney>;
}
/** US$ a day of a figure in US$M per game hour in each period (a line's or the network's fares or `use`; none: 0). */
export const aDay = (perHour: readonly number[] | undefined): number => (perHour ?? []).reduce((a, v, p) => a + v * PERIOD_HOURS[p], 0) * 1e6;

/** T-3907: a bus route's upkeep a day, real US$ (times the economy in the game): a BRT one's lanes at their own
 * rate, T-3378: its part of them (a lane two lines share, half each). */
export const busUpkeepDay = (t: { upkeepBusKm?: number; upkeepBrtKm?: number }, b: { roadM: number; brt?: boolean; laneM?: number; buswayM?: number; plannedBuswayM?: number }, planned = false) => {
  const road = Math.max(0, b.roadM - (b.buswayM ?? 0) - (planned ? b.plannedBuswayM ?? 0 : 0));
  const town = b.brt ? Math.min(road, b.laneM ?? 0) : 0;
  return ((road - town) * (t.upkeepBusKm ?? 0) + town * (t.upkeepBrtKm ?? 0)) / 1000;
};

/** What the money, points and region figures read of `moneyState`: the same object while these are
 * the same, so a state or an hour's money that leaves them alone redoes no sums (T-1209). */
export type MoneyTerms = Pick<MoneyState, "fares" | "economy" | "upkeepTrackKm" | "upkeepViaductKm" | "upkeepCutKm" | "upkeepBoredKm" | "upkeepStation" | "upkeepStationUnder" | "upkeepOnePlatform" | "upkeepSingle" | "upkeepHsr" | "upkeepBusKm" | "upkeepBrtKm" | "upkeepPort" | "upkeepStop" | "upkeepBusStation" | "upkeepRider" | "upkeepRiderStop" | "upkeepRiderBus">;
export const termsOf = (m: MoneyTerms): MoneyTerms => ({ fares: m.fares, economy: m.economy, upkeepTrackKm: m.upkeepTrackKm, upkeepViaductKm: m.upkeepViaductKm, upkeepCutKm: m.upkeepCutKm, upkeepBoredKm: m.upkeepBoredKm, upkeepStation: m.upkeepStation, upkeepStationUnder: m.upkeepStationUnder, upkeepOnePlatform: m.upkeepOnePlatform, upkeepSingle: m.upkeepSingle, upkeepHsr: m.upkeepHsr, upkeepBusKm: m.upkeepBusKm, upkeepBrtKm: m.upkeepBrtKm, upkeepPort: m.upkeepPort, upkeepStop: m.upkeepStop, upkeepBusStation: m.upkeepBusStation, upkeepRider: m.upkeepRider, upkeepRiderStop: m.upkeepRiderStop, upkeepRiderBus: m.upkeepRiderBus });
/** `pick` of a money state, the same object while its JSON is the same (the money state is a new object every settle, and
 * the rules keep their sums while these are the same objects) */
export function keptEqual<A, T>(pick: (m: A) => T): (m: A | null) => T | null {
  let key = "", last: T | null = null;
  return (m) => {
    if (!m) return (key = "", last = null);
    const v = pick(m), k = JSON.stringify(v);
    if (k !== key || !last) { key = k; last = v; }
    return last;
  };
}

/** `faresOf` of each fares object priced at (the same object, the same curve) */
const curves = new WeakMap<Fares, Fares>();
/** T-4150: values kept per line, one set for each demand view (each kind of day has its own) */
const NO_VIEW = {};
export function keptFor<V>(by: WeakMap<object, PerRecord<string, V>>, dv: DemandView | null): PerRecord<string, V> {
  const k = dv ?? NO_VIEW;
  let p = by.get(k);
  if (!p) by.set(k, (p = new PerRecord()));
  return p;
}
/** What a rider boarding or disembarking a line's vehicle costs at a station, real US$: by the kind of station, but a bus's riders
 * pay only at a bus station, as the line pays no share of any other. */
export const riderRate = (m: MoneyTerms, s: Pick<StationInput, "tram" | "brt">, bus: boolean): number =>
  bus ? (s.brt ? m.upkeepRiderBus : 0) : s.tram ? m.upkeepRiderStop : m.upkeepRider;
/** What a running line's riders cost to keep each station they board or disembark at, by stop (`k`, the place among the
 * stops its figures are for): US$ a day in each period at the station's country's prices, before the economy; nothing in an
 * inactive city. */
export function useByStop(w: WorldView, l: LineInput, dm: LineDemand | undefined, m: MoneyTerms, byId = stopsById(w)): { id: string; k: number; per: number[] }[] {
  const st = w.lineStats[l.id], out: { id: string; k: number; per: number[] }[] = [];
  if (!dm?.board || st?.status !== "running") return out;
  const separate = dm.backCount !== undefined, fits = (stops: string[], row?: Float32Array) => row?.length === (separate ? 1 : 2) * stops.length;
  // (figures for as many stops as the line has are its stops', as `lineLoadsFor` takes them: a cached result's ids are old)
  const own = separate ? runsOf(l.stops, st) : l.stops, stops = fits(own, dm.board[0]) ? own : dm.stops ?? own;
  const at = (rows: Float32Array[], p: number, k: number) => (fits(stops, rows[p]) ? atStop(rows[p], k, separate) : 0);
  // (without alightings, over a day as many get off as on)
  const { board, alight = board } = dm, bus = !!st.bus && !st.bus.ferry;
  stops.forEach((id, k) => {
    const s = byId.get(id), rate = s ? riderRate(m, s, bus) : 0;
    if (!s || !(rate > 0)) return;
    const zone = stationZone(s);
    if (zone && isInactive(zone)) return;
    const each = rate * upkeepScale(zoneCountry(zone));
    out.push({ id, k, per: PERIODS.map((_, p) => (at(board, p, k) + at(alight, p, k)) * each) });
  });
  return out;
}
/** T-4284: what a running line's riders pay on one kind of day, from its own figures (its part of the base fares aside);
 * `use`: `useByStop` over its stops */
type IncomeOwn = { fares: Fares; share: number[]; pkmPaid: number[]; mul: number; fareX: number[] | undefined; riders: number; use: number[] };
/** T-4284: a line's terms in one kind of day's income: `per` added to the day's in line order (null: none; a line
 * with no figures yet), `money` its entry; `own` with the base share, trips a boarding and economy its money was made at,
 * or `old` (its income as it last earned, read again from that day's last figures each time) */
type IncomeLine = { own: IncomeOwn | null; old: boolean; based: number; tpb: number; x: number; per: number[] | null; money: LineMoney };
/** T-4284: each line's terms kept per kind of day from the world last read and the line's own figures (`PerLine`): a line
 * neither the edit nor a new result touched costs its sums, and a few more when the network-wide terms moved; null for a
 * line that is not running */
const incomeLinesBy = new Map<unknown, PerLine<IncomeLine | null>>();

export function incomeFor(w: WorldView | null, m: MoneyTerms | null, dv: DemandView | null, prev: Income | undefined, kind: number): Income {
  const perPeriod = PERIODS.map(() => 0), use = PERIODS.map(() => 0);
  const lines = new Map<string, LineMoney>();
  if (!w || !m) return { perHour: perPeriod, use, lines };
  const x = m.economy;
  let boardings = 0;
  for (const l of w.save.lines) boardings += dv?.lines.get(l.id)?.ridersPerDay ?? 0;
  const tripsPerBoarding = dv && boardings > 0 ? Math.min(1, dv.railTripsPerDay / boardings) : 1;
  const baseOf = timed("money.base", () => baseTrips(w, dv, m.fares, kind));
  const kept = perLineOf(incomeLinesBy, kind);
  kept.start(w, [m.fares, zonesIn(), m.upkeepRider, m.upkeepRiderStop, m.upkeepRiderBus]);
  for (const l of w.save.lines) {
    const dm = dv?.lines.get(l.id);
    let e = kept.kept(l.id, dm);
    // (a line paid as it last earned reads that day's last figures, which are another object each time)
    if (e === undefined || e?.old) e = kept.put(l.id, timed("money.income.line", () => incomeLine(w, l, dv, m, prev)), dm);
    if (!e) continue;
    const based = e.own ? baseOf.get(l.id) ?? 0 : 0;
    if (e.own && (e.based !== based || e.tpb !== tripsPerBoarding || e.x !== x)) { const got = ownMoney(e.own, based, tripsPerBoarding, x); kept.put(l.id, got, dm); e = got; }
    // (each period one term a line, added in line order)
    if (e.per) for (let p = 0; p < e.per.length; p++) perPeriod[p] += e.per[p];
    for (let p = 0; p < use.length; p++) use[p] += e.money.use[p];
    lines.set(l.id, e.money);
  }
  kept.end();
  return { perHour: perPeriod.map((v, p) => v / PERIOD_HOURS[p] / 1e6), use, lines };
}
/** `lineFareMul` of a line from its figures: high speed's own fare goes by the type of train. */
export const fareMulOf = (id: string, st: LineStats, f: Parameters<typeof lineFareMul>[1]): number =>
  lineFareMul({ id, railFare: railFareOf(st.type), ferry: !!st.bus?.ferry, boat: boatOf(st.bus), bus: !!st.bus && !st.bus.ferry, brt: !!st.bus?.brt }, f);
/** A line's income terms on one kind of day (its money still to be made at its part of the base fares: `ownMoney`). */
function incomeLine(w: WorldView, l: LineInput, dv: DemandView | null, m: MoneyTerms, prev: Income | undefined): IncomeLine | null {
  const st = w.lineStats[l.id];
  if (!st || st.status !== "running") return null;
  const dm = dv?.lines.get(l.id);
  const n = l.stops.length;
  // T-2793: figures solved for other stops (a stop edit, until its riders land) are carried onto the stops as they
  // are now, so the line earns as it did; without carried figures (a cached result) it keeps its last income
  const loads = dv ? lineLoadsFor(dv, l.id, "all", l.stops, undefined, st.backRun?.length) : undefined;
  const old = dm && !loads ? prev?.lines.get(l.id) : undefined;
  if (old) return { own: null, old: true, based: 0, tpb: 0, x: 0, per: old.perHour.map((v, p) => v * PERIOD_HOURS[p] * 1e6), money: old };
  if (!dm || !loads || !runsFit(n, st)) {
    const zero = PERIODS.map(() => 0);
    return { own: null, old: false, based: 0, tpb: 0, x: 0, per: null, money: { perHour: zero.map((v, p) => v / PERIOD_HOURS[p] / 1e6), rides: zero.map((v, p) => v / PERIOD_HOURS[p]), use: zero } };
  }
  const byId = stopsById(w), g = lineGeo(w, l, byId), km = g.km;
  // T-1277: a stretch pays its starting stop's fare scale (the base its boarding stop's, in `baseOf`)
  // T-2266: its riders pay the fares they were solved with
  const lf = lineFares(dm, m.fares);
  let fares = curves.get(lf);
  if (!fares) curves.set(lf, (fares = faresOf(lf, lf)));
  const { from } = scalesOf(g, l, byId, lf);
  const pkm: number[] = [], pkmPaid: number[] = [];
  for (const seg of loads) {
    let a = 0, b = 0;
    if (seg.length === km.length) for (let k = 0; k < seg.length; k++) { a += seg[k] * km[k]; b += seg[k] * km[k] * from[k]; }
    pkm.push(a);
    pkmPaid.push(b);
  }
  let total = 0;
  for (const v of pkm) total += v;
  // T-1626, T-2195: a high-speed or ferry line's rides pay its multiplier on the rate, T-3567 times the line's own;
  // demand's extra has it already
  const mul = fareMulOf(l.id, st, lf);
  const use = PERIODS.map(() => 0);
  for (const { per } of useByStop(w, l, dm, m, byId)) for (let p = 0; p < use.length; p++) use[p] += per[p];
  return ownMoney({ fares, share: pkm.map((pk) => (total > 0 ? pk / total : 0)), pkmPaid, mul, fareX: dm.fareX, riders: dm.ridersPerDay, use }, NaN, NaN, NaN);
}
/** A running line's income terms from its own figures, its part of the network's base fares (`baseTrips`, which any line's
 * edit moves), the network's rail trips a boarding and the economy; NaN for any: not made yet. */
function ownMoney(own: IncomeOwn, based: number, tpb: number, x: number): IncomeLine {
  // T-4284 stage 5: every line's money is made again whenever any line's part of the base moves, so no closures here
  const n = PERIODS.length, share = own.share, fareX = own.fareX, rides = own.riders * tpb;
  const per = new Array<number>(n).fill(0), ridesHour = new Array<number>(n).fill(0);
  for (let p = 0; p < share.length; p++) {
    per[p] = (faresFor(own.fares, based * share[p], own.pkmPaid[p], own.mul) + (fareX?.[p] ?? 0)) * x;
    ridesHour[p] = (rides * share[p]) / PERIOD_HOURS[p];
  }
  const perHour = new Array<number>(per.length), use = new Array<number>(per.length);
  for (let p = 0; p < per.length; p++) { perHour[p] = per[p] / PERIOD_HOURS[p] / 1e6; use[p] = own.use[p] * x / PERIOD_HOURS[p] / 1e6; }
  return { own, old: false, based, tpb, x, per, money: { perHour, rides: ridesHour, use } };
}

/** A line's mean base fare multiplier: the mean of its boardings' stops' scales and (when known) its
 * alightings' stops' scales (`meanScale`), matching the rule that a trip's base is the mean of its
 * first and last stops' multiples (T-1277, T-6525). */
export function lineBaseScale(boardings: readonly number[], sc: readonly number[], alight?: readonly Float32Array[], separate = false): number {
  let boarded = 0, bScaled = 0;
  for (let k = 0; k < boardings.length; k++) { boarded += boardings[k]; bScaled += boardings[k] * (sc[k] ?? 1); }
  const bMean = boarded > 0 ? bScaled / boarded : (sc[0] ?? 1);
  if (!alight?.length) return bMean;
  const n = sc.length;
  let alighted = 0, aScaled = 0;
  for (const q of alight) {
    if (q.length !== (separate ? n : 2 * n)) continue;
    for (let k = 0; k < n; k++) {
      const v = atStop(q, k, separate);
      alighted += v;
      aScaled += v * (sc[k] ?? 1);
    }
  }
  return alighted > 0 ? meanScale(bMean, aScaled / alighted) : bMean;
}

/** Half of what the network's base fares are shared out by boardings, half by passenger-km. */
const BASE_BY_BOARDINGS = 0.5;

/** T-2104: share one base per trip by boardings and passenger-km, capped at one base per
 * boarding. Line multiples scale the weights and caps. The sim supplies their extra income. */
/** T-4150: the last `baseTrips` of each demand view (the fares' and the regions' figures both ask it of one world) */
const baseLast = new WeakMap<DemandView, { w: WorldView; fares: MoneyTerms["fares"]; by: number; zl: number; out: Map<string, number> }>();
/** Even lines taking no income can have riders in the network's trip total. */
type BasePart = { transfers: number } | { transfers: number; endpoints: number; extra: number[]; pk: number; sc: number; b: number; own: number; uniform: number };
const baseLinesBy = new Map<unknown, PerLine<BasePart>>();
/** T-4284: the part of the base fares last given to each line, by kind (see `baseTrips`) */
const snappedLast = new Map<unknown, Map<string, number>>();
/** a game's line ids are used again by the next game's: what is kept per line goes with a load */
export function forgetIncomeLines() { incomeLinesBy.clear(); baseLinesBy.clear(); snappedLast.clear(); }
/** a line's part of the base fares counts as unmoved within this fraction of itself: far under what any figure shows */
const BASE_SNAP = 1e-6;
/** what the DEV checks of the figures made from those parts allow between a kept build and a whole one */
export const SNAP_CHECK = 1e-5;

/** `kind`: which of the caller's demand views `dv` is (each line's parts are kept per kind, T-4284) */
export function baseTrips(w: WorldView, dv: DemandView | null, fares: MoneyTerms["fares"], kind: unknown, byBoardings = BASE_BY_BOARDINGS): ReadonlyMap<string, number> {
  const out = new Map<string, number>();
  if (!dv) return out;
  // (zone boundaries arriving re-place the stops, and with them their fare scales: `lineGeo`)
  const was = baseLast.get(dv), zl = zonesIn();
  if (was && !freshNow() && was.w === w && was.fares === fares && was.by === byBoardings && was.zl === zl) return was.out;
  let boardingsAll = 0;
  for (const l of w.save.lines) boardingsAll += dv.lines.get(l.id)?.ridersPerDay ?? 0;
  const perBoarding = boardingsAll > 0 ? Math.min(1, dv.railTripsPerDay / boardingsAll) : 1;
  const ids: string[] = [], cap: number[] = [], byB: number[] = [], byKm: number[] = [];
  let sumB = 0, sumKm = 0, pool = 0, extra = 0;
  let transfers = 0, endpoints = 0, uniform: number | undefined;
  const kept = perLineOf(baseLinesBy, kind);
  kept.start(w, [fares, zl]);
  for (const l of w.save.lines) {
    const dm = dv.lines.get(l.id);
    let p = kept.kept(l.id, dm);
    if (p === undefined) p = kept.put(l.id, basePart(w, l, dv, fares), dm);
    transfers += p.transfers;
    if (!("pk" in p)) continue;
    for (const x of p.extra) extra += x;
    // a line with no passenger-km takes no fare in `incomeFor`, so none of the pool either
    if (!(p.pk > 0)) continue;
    const b = p.b, sc = p.sc, pk = p.pk;
    // The line's own multiple weights its share and cap. The trip limit reduces the pool even at 1x.
    const boardWeight = b * p.own, kmWeight = pk * sc * p.own;
    ids.push(l.id); cap.push(boardWeight); byB.push(boardWeight); byKm.push(kmWeight);
    sumB += boardWeight; sumKm += kmWeight; pool += b * perBoarding;
    endpoints += p.endpoints;
    uniform ??= p.uniform;
    if (uniform !== p.uniform) uniform = NaN;
  }
  kept.end();
  // Keep the original arithmetic where transfers are unknown or cannot change the mean.
  const starts = boardingsAll - transfers;
  if (transfers > 0 && Number.isNaN(uniform) && starts > 0) pool = Math.max(0, endpoints / starts * Math.min(boardingsAll, dv.railTripsPerDay));
  pool = Math.max(0, pool + extra);
  const kmPart = sumKm > 0 ? 1 - byBoardings : 0;
  const wt = ids.map((_, i) => (sumB > 0 ? (1 - kmPart) * byB[i] / sumB : 0) + (kmPart > 0 ? kmPart * byKm[i] / sumKm : 0));
  // fill to the caps: lines whose share would pass one base a boarding are held there, the rest re-shared
  const got = ids.map(() => 0), held = ids.map(() => false);
  let left = pool;
  for (let round = 0; round < ids.length && left > 0; round++) {
    let free = 0;
    for (let i = 0; i < ids.length; i++) if (!held[i]) free += wt[i];
    if (!(free > 0)) break;
    const c = left / free;
    let more = false;
    for (let i = 0; i < ids.length; i++) if (!held[i] && c * wt[i] > cap[i]) { held[i] = true; got[i] = cap[i]; left -= cap[i]; more = true; }
    if (!more) { for (let i = 0; i < ids.length; i++) if (!held[i]) got[i] = c * wt[i]; break; }
  }
  if (freshNow()) ids.forEach((id, i) => out.set(id, got[i]));
  else {
    // T-4284: a part within BASE_SNAP of the one last given for this kind is that one, so a line the edit did not touch
    // keeps its money (every line's part moves in the last digits when any line's does)
    let was = snappedLast.get(kind);
    if (!was) snappedLast.set(kind, was = new Map());
    ids.forEach((id, i) => {
      const o = was!.get(id), v = got[i], s = o !== undefined && Math.abs(v - o) <= BASE_SNAP * Math.abs(o) ? o : v;
      was!.set(id, s);
      out.set(id, s);
    });
    baseLast.set(dv, { w, fares, by: byBoardings, zl, out });
  }
  return out;
}
// A change contributes half a boarding and half an alighting. Subtract both at the
// boarding stop, including when the rider walked from a neighbouring platform.
function tripEnds(dm?: LineDemand, endpoints = 0, scales?: number[]) {
  let transfers = 0;
  const starts = dm?.tripStarts;
  if (dm && starts?.length && starts.length === dm.loads.length) {
    for (const q of starts) if (q?.length !== dm.boardings.length) return { transfers, endpoints };
    for (let k = 0; k < dm.boardings.length; k++) {
      let changes = dm.boardings[k];
      for (const q of starts) changes -= q[k];
      changes = Math.max(0, changes);
      transfers += changes;
      endpoints -= changes * (scales?.[k] ?? 0);
    }
  }
  return { transfers, endpoints };
}

function basePart(w: WorldView, l: LineInput, dv: DemandView, fares: MoneyTerms["fares"]): BasePart {
  const st = w.lineStats[l.id], dm = dv.lines.get(l.id), n = l.stops.length;
  if (!st || st.status !== "running" || !dm || !runsFit(n, st)) return tripEnds(dm);
  const loads = lineLoadsFor(dv, l.id, "all", l.stops, undefined, st.backRun?.length);
  if (!loads) return tripEnds(dm);
  const byId = stopsById(w), g = lineGeo(w, l, byId);
  const km = g.km, lf = lineFares(dm, fares as Fares);
  const scales = scalesOf(g, l, byId, lf).sc;
  const sc = lineBaseScale(dm.boardings, scales, dm.alight, !!st.backRun), b = dm.ridersPerDay * sc;
  const uniform = scales.every((m) => m === scales[0]) ? scales[0] : NaN;
  // T-3578: what the trips riding it paid past one base, in base fares of its curve
  const ex: number[] = [];
  if (dm.baseX && lf.base > 0) for (const x of dm.baseX) ex.push(x / lf.base);
  let pk = 0;
  for (const seg of loads) for (let k = 0; k < seg.length; k++) pk += seg[k] * km[k];
  return { ...tripEnds(dm, b, scales), extra: ex, pk, sc, b, uniform, own: ownLineFare(lf, l.id) };
}

/** What the figures read of a running line with both runs' stop positions: its stretches' km, run
 * 0's then run 1's in its own order (as `LineDemand.loads`), signed and not, and its stops' zones
 * ("" outside every zone); built once per network and zone boundaries (T-1209). */
export interface LineGeo {
  stops: string[];
  km: number[];
  kmAbs: number[];
  zones: string[];
  scales?: { of: unknown; sc: number[]; from: number[] };
}
/** each world's geos as read (several worlds are read at once: `moneyWorld`, the stretches' shapes), and the world's
 * before it whose geos a line reads as they were (T-4150 stage 2: every line the diff does not name) */
type Geos = { zl: number; lines: Map<string, LineGeo>; from: { lines: Map<string, LineGeo>; reading: ReadonlySet<string> } | null };
const geoOf = new WeakMap<WorldView, Geos>();
/** the world whose geos were last made */
let geoLast: WorldView | null = null;
/** T-4150: each line's, from world to world while its row, its stop positions and its stops' stations are the same */
const geoKept = new PerRecord<string, LineGeo>();
export function lineGeo(w: WorldView, l: LineInput, byId: Map<string, StationInput>): LineGeo {
  const zl = zonesIn();
  let mine = geoOf.get(w);
  if (!mine || mine.zl !== zl) {
    const last = geoLast && geoLast !== w ? geoOf.get(geoLast) : undefined;
    const d = last && last.zl === zl ? worldDiff(geoLast, w) : null;
    geoOf.set(w, (mine = { zl, lines: new Map(), from: d ? { lines: last!.lines, reading: d.reading } : null }));
    geoLast = w;
    geoKept.trim(w.save.lines.length);
  }
  let g = freshNow() ? undefined : mine.lines.get(l.id);
  if (g) return g;
  // T-4150 stage 2: a line the edit did not touch, nor any of its stops, has the geo it had
  const was = freshNow() || !mine.from || mine.from.reading.has(l.id) ? undefined : mine.from.lines.get(l.id);
  if (was) {
    geoKept.keep(l.id);
    mine.lines.set(l.id, was);
    return was;
  }
  const st = w.lineStats[l.id], stopS = st?.stopS, stops = st ? runsOf(l.stops, st) : l.stops;
  g = geoKept.get(l.id, [l, stopS, st?.backRun, zl, ...stops.map((id) => byId.get(id))], () => {
    const km: number[] = [], kmAbs: number[] = [];
    for (const s of stopS ?? []) for (let k = 0; k + 1 < s.length; k++) { km.push((s[k + 1] - s[k]) / 1000); kmAbs.push(Math.abs(s[k + 1] - s[k]) / 1000); }
    const zones = stops.map((id) => { const s = byId.get(id); return (s && stationZone(s)) ?? ""; });
    return { stops, km, kmAbs, zones };
  });
  mine.lines.set(l.id, g);
  return g;
}
/** A line's stops' base fare multipliers (`sc`) and each stretch's rate multiplier, its starting
 * stop's (`from`), on the curve's first stretch (T-1277; T-1662: a country's rounded default
 * fares are not the curve times its scale). `fares` is the cache key: the same object, the same multipliers. */
/** T-4284: each fares object's multipliers by the zone a stop is in (`stopFareScales` is the same for every stop of a zone) */
const zoneScales = new WeakMap<object, Map<string | null, { base: number; rate: number }>>();
export function scalesOf(g: LineGeo, l: LineInput, byId: Map<string, StationInput>, fares: Pick<Fares, "base" | "perKm" | "nodes" | "scales">) {
  if (g.scales?.of !== fares || !g.scales) {
    const n = l.stops.length, sc: number[] = [], rate: number[] = [];
    let byZone = zoneScales.get(fares);
    if (!byZone) zoneScales.set(fares, (byZone = new Map()));
    for (const id of g.stops) {
      const s = byId.get(id), city = s ? stationFareCity(s) : null;
      let m = byZone.get(city);
      if (!m) byZone.set(city, (m = cityFareScales(city, fares)));
      sc.push(m.base);
      rate.push(m.rate);
    }
    const fwd: number[] = [];
    for (let k = 0; k + 1 < n; k++) fwd.push(meanScale(rate[k], rate[k + 1]));
    const from = rate.length === n ? [...fwd, ...[...fwd].reverse()] : fwd;
    for (let k = n; k + 1 < rate.length; k++) from.push(meanScale(rate[k], rate[k + 1]));
    g.scales = { of: fares, sc, from };
  }
  return g.scales;
}
/** A stop's multipliers on the curve as set: its zone's (`cityFareScales`: its country's, or with fares by city its
 * city's), on the base of a boarding there and on the rate of a stretch from there. A stop outside every city zone
 * takes its nearest city's fares (`stationFareCity`). */
export function stopFareScales(s: Pick<StationInput, "id" | "lng" | "lat"> | undefined, fares: Pick<Fares, "base" | "perKm" | "scales" | "byCity" | "cityScales"> & { nodes?: Fares["nodes"] }): { base: number; rate: number } {
  return cityFareScales(s ? stationFareCity(s) : null, fares);
}
/** T-6525: the city whose fares a station charges: its own city zone, else its nearest city. */
export function stationFareCity(s: Pick<StationInput, "id" | "lng" | "lat">): CityId {
  return (stationCity(s) as CityId | null) ?? cityNear(s.lng, s.lat);
}
/** T-3766: the zone a station is in, null outside every zone. */
export function stationCity(s: Pick<StationInput, "id" | "lng" | "lat">): string | null {
  const z = stationZone(s);
  return z && isCity(z) ? z : null;
}

/** T-1277: the country of the zone a station is in (null outside every zone). */
export function stationCountry(s: Pick<StationInput, "id" | "lng" | "lat">): string | null {
  const z = stationZone(s);
  return z && isCity(z) ? cityById(z).country ?? null : null;
}
/** T-1277: each stop's fare scale, by the country it is in (T-3766: or with fares by city its city); a stop outside
 * every zone takes its nearest city's. */
export function stopScales(stops: string[], byId: Map<string, StationInput>, fares: Pick<Fares, "scales" | "byCity" | "cityScales">): number[] {
  return stops.map((id) => {
    const s = byId.get(id);
    return cityScale(s ? stationFareCity(s) : null, fares);
  });
}
