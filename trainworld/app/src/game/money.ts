// Money as the UI reads it (T-028; SPEC 6.4). The clock worker keeps the cash, the cars owned,
// the fare curve and the day ledger, and sends them with every state and whenever an hour ends
// (`moneyState`), and the cash and today's ledger several times a wall second (`liveMoney`, T-284).
// Fare income is worked out here, on the main thread, because the riders are here
// (game/demand.ts): each period's riders times the fare curve, sent back to the worker as income
// per game hour (workers/clockClient.ts). The worker pays each hour's fares into the cash as that
// hour's trains pick up riders, and its running cost evenly.
//
// Fare per ride = base + per km x the ride's length along the line, on the fare curve's first
// stretch. A ride that changes lines pays the base once: the network's base fares (its boardings
// scaled to trips by rail trips over all boardings) are shared between lines by `baseTrips`
// (T-2104). What the rest of a bent curve adds (or takes off) on each
// trip's length is demand's own figure, shared between the lines the trip rides by their km
// (`LineDemand.fareX`, T-1143, T-1516), so income is what demand charged and no line's is below its
// base and rate.
//
// The economy runs at 100x (T-081, `ECONOMY` in sim/src/track/params.rs, sent as
// `MoneyState.economy`): a game day's fares and running costs are that many times a real day's,
// so a line pays back in about a game week. The fare the player sets stays a real fare.

import { computed, signal } from "@preact/signals";
import { awayNear, DAY_KINDS, kindMade, PLAIN_KIND, rushRun } from "./days";
import { mainDemandByDay, lineLoadsFor, type DemandView } from "./demand";
import { cityById, isCity } from "./cities";
import { faresFor, faresOf, lineFareMul, ownLineFare, type Fares } from "./fareCurve";
import { boatFleet, boatOf } from "./boats";
import { cityFareScales, cityScale } from "./fareDefault";
import { lineFares } from "./fareInEffect";
import { stationZone } from "./listScope";
import { PERIODS } from "./periods";
import { pairRows, pairStats, setCarBuyCheck, setTrainBuyCheck, stopsById, world } from "./world";
import { zonesLoaded } from "./zones";
import type { LineId, LineInput, LineStats, StationInput, WorldView } from "./types";
import { checkPatches, freshly, freshNow, perLineOf, PerRecord, sameBuilt, worldDiff, type PerLine } from "./worldDiff";
import { timed } from "./stepTimes";
import type { MoneyState, RegionNow } from "../workers/protocol";
import type { DayLedger, HourLedger } from "../workers/saveFile";

export type { MoneyState };

export const moneyState = signal<MoneyState | null>(null);
/** T-284: the cash and today's ledger as they move, several times a wall second while the clock
 * runs (the worker's "cash" message; also set from every `moneyState`). Only the figures that show
 * them read it (the top bar's cash, the Money tab's cash and today), each its own small component,
 * so nothing else re-renders as fares land. */
export const liveMoney = signal<{ cash: number; today: DayLedger | null; hour: HourLedger | null; regions?: RegionNow }>({ cash: 0, today: null, hour: null });
export function setMoneyState(m: MoneyState) {
  moneyState.value = m;
  liveMoney.value = { cash: m.cash, today: m.ledger[m.ledger.length - 1] ?? null, hour: m.hours[m.hours.length - 1] ?? null };
}
/** T-1797: the rule the worker applies to a train count edit (`apply_paid`): a running line pays for
 * the cars its busiest level needs beyond the cars the network owns, and the edit is refused when
 * that comes to more than the cash. A sandbox is never refused. */
export function trainShortfall(id: LineId, trains: readonly number[]): { need: number; have: number } | null {
  const w = world.peek(), raw = w?.lineStats[id], st = raw && pairStats(w!, raw);
  if (!st) return null;
  // T-3542: a line of four or five rows needs its busiest row's
  const more = Math.max(...trains) - Math.max(...(raw.rows ? pairRows(w!, raw)!.trains : st.trainsNeeded));
  return more > 0 ? carShortfall(id, more * (st.bus ? 1 : st.cars)) : null;
}
/** The same rule for `more` cars (buses on a bus line) a running line would need beyond the ones in
 * use, whether from more trains or longer ones (T-1844). */
export function carShortfall(id: LineId, more: number): { need: number; have: number } | null {
  const m = moneyState.peek(), st = world.peek()?.lineStats[id];
  if (!m || !st || st.status !== "running" || m.mode === "sandbox" || !(more > 0)) return null;
  const [owned, needed, price] = st.bus?.ferry ? boatFleet(m, st) : st.bus ? [m.fleetBus, m.busesNeeded, m.busPrice]
    : st.tram ? [m.fleetTram, m.tramsNeeded, m.tramPrice] : st.fast ? [m.fleetFast, m.carsNeededFast, m.hsCarPrice] : [m.fleet, m.carsNeeded, m.carPrice];
  const need = Math.max(0, needed + more - owned) * price, have = liveMoney.peek().cash;
  return need > 1e-9 && need > have + 1e-6 ? { need, have } : null;
}
setTrainBuyCheck(trainShortfall);
setCarBuyCheck(carShortfall);
/** When the last autosave was written (Date.now()), null before the first. */
export const lastSaved = signal<number | null>(null);

const PERIOD_HOURS = PERIODS.map((p) => p.to - p.from);

export interface LineMoney {
  /** fare income per game hour in each period, US$M (the worker's fares taken today, T-293) */
  perHour: number[];
  /** train rides per game hour in each period (T-565) */
  rides: number[];
}

export interface Income {
  /** fare income per game hour in each period, US$M */
  perHour: number[];
  /** train rides per game hour in each period, by the share of each period's passenger-km (T-565) */
  rides: number[];
  lines: Map<string, LineMoney>;
}

/** T-3907: a bus route's upkeep a day, real US$ (times the economy in the game): a BRT one's lanes at their own
 * rate, T-3378: its part of them (a lane two lines share, half each). */
export const busUpkeepDay = (t: { upkeepBusKm?: number; upkeepBrtKm?: number }, b: { roadM: number; brt?: boolean; laneM?: number }) => {
  const town = b.brt ? Math.min(b.roadM, b.laneM ?? 0) : 0;
  return ((b.roadM - town) * (t.upkeepBusKm ?? 0) + town * (t.upkeepBrtKm ?? 0)) / 1000;
};

/** What the money, points and region figures read of `moneyState`: the same object while these are
 * the same, so a state or an hour's money that leaves them alone redoes no sums (T-1209). */
export type MoneyTerms = Pick<MoneyState, "fares" | "economy" | "upkeepTrackKm" | "upkeepViaductKm" | "upkeepCutKm" | "upkeepBoredKm" | "upkeepStation" | "upkeepStationUnder" | "upkeepOnePlatform" | "upkeepSingle" | "upkeepHsr" | "upkeepBusKm" | "upkeepBrtKm" | "upkeepPort">;
let termsKey = "", terms: MoneyTerms | null = null;
export const moneyTerms = computed<MoneyTerms | null>(() => {
  const m = moneyState.value;
  if (!m) return (termsKey = "", terms = null);
  const t: MoneyTerms = { fares: m.fares, economy: m.economy, upkeepTrackKm: m.upkeepTrackKm, upkeepViaductKm: m.upkeepViaductKm, upkeepCutKm: m.upkeepCutKm, upkeepBoredKm: m.upkeepBoredKm, upkeepStation: m.upkeepStation, upkeepStationUnder: m.upkeepStationUnder, upkeepOnePlatform: m.upkeepOnePlatform, upkeepSingle: m.upkeepSingle, upkeepHsr: m.upkeepHsr, upkeepBusKm: m.upkeepBusKm, upkeepBrtKm: m.upkeepBrtKm, upkeepPort: m.upkeepPort };
  const key = JSON.stringify(t);
  if (key !== termsKey || !terms) { termsKey = key; terms = t; }
  return terms;
});

const sameList = (a: readonly unknown[] | undefined, b: readonly unknown[] | undefined) => {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};
/** The same network as these figures read it: each line's id, number, stops, status and stop
 * positions, each station's place and whether it is built. */
function sameShape(a: WorldView, b: WorldView): boolean {
  const la = a.save.lines, lb = b.save.lines, sa = a.save.stations, sb = b.save.stations;
  if (la.length !== lb.length || sa.length !== sb.length) return false;
  for (let i = 0; i < sa.length; i++) {
    const x = sa[i], y = sb[i];
    if (x.id !== y.id || x.lng !== y.lng || x.lat !== y.lat || x.built !== y.built) return false;
  }
  for (let i = 0; i < la.length; i++) {
    const x = la[i], y = lb[i];
    if (x.id !== y.id || x.num !== y.num || !sameList(x.stops, y.stops)) return false;
    const p = a.lineStats[x.id], q = b.lineStats[y.id];
    if (!p || !q) { if (p !== q) return false; continue; }
    // T-1626: high-speed trains change the line's fares
    if (p.status !== q.status || p.fast !== q.fast || !sameList(p.stopS[0], q.stopS[0]) || !sameList(p.stopS[1], q.stopS[1])) return false;
    if (p.bus !== q.bus && !sameBus(p.bus, q.bus)) return false;
  }
  return true;
}
/** T-1464: a bus line's stops in the same places, built or not, the same road length; T-3892: a ferry line's boat
 * size too (its fare multiple); T-3907: on BRT or not (its upkeep). */
function sameBus(a: LineStats["bus"], b: LineStats["bus"]): boolean {
  if (!a || !b) return a === b;
  if (a.built !== b.built || a.roadM !== b.roadM || a.stops.length !== b.stops.length || a.ferry?.boat !== b.ferry?.boat || a.brt !== b.brt || a.townM !== b.townM || a.laneM !== b.laneM || a.newM !== b.newM) return false;
  return a.stops.every((s, i) => s.id === b.stops[i].id && s.lng === b.stops[i].lng && s.lat === b.stops[i].lat);
}
let shaped: WorldView | null = null;
/** `world` for the money, points and region figures: the last world while its network is the same
 * as they read it (`sameShape`), so the clock's states redo their sums only when that changes. */
export const moneyWorld = computed<WorldView | null>(() => {
  const w = world.value;
  if (!w || !shaped || !sameShape(shaped, w)) shaped = w;
  return shaped;
});

let incomeMemo: { w: WorldView | null; t: MoneyTerms | null; zl: number; views: (DemandView | null)[]; out: Income[] } | null = null;
/** Fare income on each kind of day; the worker settles each hour by its own day's (T-260). The
 * average day (T-464) is a view only, so it has none. A day whose view, network and fares are as
 * before keeps its figures. */
export const incomeByDay = computed<Income[]>(() => {
  const w = moneyWorld.value, t = moneyTerms.value, zl = zonesLoaded.value;
  // T-264, T-1373: a superholiday's days have their own figures only while one is near, else the
  // ordinary day's they stand in for
  const near = awayNear.value, rush = rushRun.value;
  const views = mainDemandByDay.value.slice(0, DAY_KINDS.length).map((d, k) => (kindMade(k, near, rush) ? d.view : null));
  const was = incomeMemo, same = !!was && was.w === w && was.t === t && was.zl === zl;
  if (same && sameList(views, was.views)) return was.out;
  const own = views.map((v, k) => (!kindMade(k, near, rush) ? null : same && v === was.views[k] ? was.out[k] : timed("money.income", () => incomeFor(w, t, v, was?.out[k], k))));
  if (checkPatches()) own.forEach((x, k) => { if (x && x !== was?.out[k] && !sameBuilt(x, freshly(() => incomeFor(w, t, views[k], was?.out[k], k)), SNAP_CHECK)) console.error("T-4150 check: the fare income kept per line differs from a whole build"); });
  const out = own.map((x, k) => x ?? own[PLAIN_KIND[k]]!);
  incomeMemo = { w, t, zl, views, out };
  return out;
});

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
/** T-4284: what a running line's riders pay on one kind of day, from its own figures (its part of the base fares aside) */
type IncomeOwn = { fares: Fares; share: number[]; pkmPaid: number[]; mul: number; fareX: number[] | undefined; riders: number };
/** T-4284: a line's terms in one kind of day's income: `per` and `rode` added to the day's in line order (null: none; a line
 * with no figures yet), `money` its entry; `own` with the base share, trips a boarding and economy its money was made at,
 * or `old` (its income as it last earned, read again from that day's last figures each time) */
type IncomeLine = { own: IncomeOwn | null; old: boolean; based: number; tpb: number; x: number; per: number[] | null; rode: number[] | null; money: LineMoney };
/** T-4284: each line's terms kept per kind of day from the world last read and the line's own figures (`PerLine`): a line
 * neither the edit nor a new result touched costs its sums, and a few more when the network-wide terms moved; null for a
 * line that is not running */
const incomeLinesBy = new Map<unknown, PerLine<IncomeLine | null>>();

function incomeFor(w: WorldView | null, m: MoneyTerms | null, dv: DemandView | null, prev: Income | undefined, kind: number): Income {
  const perPeriod = PERIODS.map(() => 0), ridesPeriod = PERIODS.map(() => 0);
  const lines = new Map<string, LineMoney>();
  if (!w || !m) return { perHour: perPeriod, rides: ridesPeriod, lines };
  const x = m.economy;
  let boardings = 0;
  for (const l of w.save.lines) boardings += dv?.lines.get(l.id)?.ridersPerDay ?? 0;
  const tripsPerBoarding = dv && boardings > 0 ? Math.min(1, dv.railTripsPerDay / boardings) : 1;
  const baseOf = timed("money.base", () => baseTrips(w, dv, m.fares, kind));
  const kept = perLineOf(incomeLinesBy, kind);
  kept.start(w, [m.fares, zonesLoaded.peek()]);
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
    if (e.rode) for (let p = 0; p < e.rode.length; p++) ridesPeriod[p] += e.rode[p];
    lines.set(l.id, e.money);
  }
  kept.end();
  return { perHour: perPeriod.map((v, p) => v / PERIOD_HOURS[p] / 1e6), rides: ridesPeriod.map((v, p) => v / PERIOD_HOURS[p]), lines };
}
/** A line's income terms on one kind of day (its money still to be made at its part of the base fares: `ownMoney`). */
function incomeLine(w: WorldView, l: LineInput, dv: DemandView | null, m: MoneyTerms, prev: Income | undefined): IncomeLine | null {
  const st = w.lineStats[l.id];
  if (!st || st.status !== "running") return null;
  const dm = dv?.lines.get(l.id);
  const n = l.stops.length;
  // T-2793: figures solved for other stops (a stop edit, until its riders land) are carried onto the stops as they
  // are now, so the line earns as it did; without carried figures (a cached result) it keeps its last income
  const loads = dv ? lineLoadsFor(dv, l.id, "all", l.stops) : undefined;
  const old = dm && !loads?.every((p) => p.length === 2 * (n - 1)) ? prev?.lines.get(l.id) : undefined;
  if (old) return { own: null, old: true, based: 0, tpb: 0, x: 0, per: old.perHour.map((v, p) => v * PERIOD_HOURS[p] * 1e6), rode: old.rides.map((v, p) => v * PERIOD_HOURS[p]), money: old };
  if (!(dm && st.stopS[0]?.length === n && st.stopS[1]?.length === n)) {
    const zero = PERIODS.map(() => 0);
    return { own: null, old: false, based: 0, tpb: 0, x: 0, per: null, rode: null, money: { perHour: zero.map((v, p) => v / PERIOD_HOURS[p] / 1e6), rides: zero.map((v, p) => v / PERIOD_HOURS[p]) } };
  }
  const byId = stopsById(w), g = lineGeo(w, l, byId), km = g.km;
  // T-1277: a stretch pays its starting stop's fare scale (the base its boarding stop's, in `baseOf`)
  // T-2266: its riders pay the fares they were solved with
  const lf = lineFares(dm, m.fares);
  let fares = curves.get(lf);
  if (!fares) curves.set(lf, (fares = faresOf(lf, lf)));
  const { from } = scalesOf(g, l, byId, lf);
  const pkm: number[] = [], pkmPaid: number[] = [];
  for (const seg of loads ?? dm.loads) {
    let a = 0, b = 0;
    if (seg.length === km.length) for (let k = 0; k < seg.length; k++) { a += seg[k] * km[k]; b += seg[k] * km[k] * from[k]; }
    pkm.push(a);
    pkmPaid.push(b);
  }
  let total = 0;
  for (const v of pkm) total += v;
  // T-1626, T-2195: a high-speed or ferry line's rides pay its multiplier on the rate, T-3567 times the line's own;
  // demand's extra has it already
  const mul = lineFareMul({ id: l.id, fast: st.fast, ferry: !!st.bus?.ferry, boat: boatOf(st.bus), bus: !!st.bus && !st.bus.ferry, brt: !!st.bus?.brt }, lf);
  return ownMoney({ fares, share: pkm.map((pk) => (total > 0 ? pk / total : 0)), pkmPaid, mul, fareX: dm.fareX, riders: dm.ridersPerDay }, NaN, NaN, NaN);
}
/** A running line's income terms from its own figures, its part of the network's base fares (`baseTrips`, which any line's
 * edit moves), the network's rail trips a boarding and the economy; NaN for any: not made yet. */
function ownMoney(own: IncomeOwn, based: number, tpb: number, x: number): IncomeLine {
  // T-4284 stage 5: every line's money is made again whenever any line's part of the base moves, so no closures here
  const n = PERIODS.length, share = own.share, fareX = own.fareX, rides = own.riders * tpb;
  const per = new Array<number>(n).fill(0), rode = new Array<number>(n).fill(0);
  for (let p = 0; p < share.length; p++) {
    per[p] = (faresFor(own.fares, based * share[p], own.pkmPaid[p], own.mul) + (fareX?.[p] ?? 0)) * x;
    rode[p] = rides * share[p];
  }
  const perHour = new Array<number>(per.length), ridesHour = new Array<number>(rode.length);
  for (let p = 0; p < per.length; p++) perHour[p] = per[p] / PERIOD_HOURS[p] / 1e6;
  for (let p = 0; p < rode.length; p++) ridesHour[p] = rode[p] / PERIOD_HOURS[p];
  return { own, old: false, based, tpb, x, per, rode, money: { perHour, rides: ridesHour } };
}

/** A line's boardings' mean base fare multiplier, by the stop each boards at (T-1277). */
export function lineBaseScale(boardings: readonly number[], sc: readonly number[]): number {
  let boarded = 0, scaled = 0;
  for (let k = 0; k < boardings.length; k++) { boarded += boardings[k]; scaled += boardings[k] * (sc[k] ?? 1); }
  return boarded > 0 ? scaled / boarded : (sc[0] ?? 1);
}

/** Half of what the network's base fares are shared out by boardings, half by passenger-km. */
const BASE_BY_BOARDINGS = 0.5;

/** T-2104: each running line's part of the network's base fares a day, in base fares (each times
 * its boarding stop's fare scale, T-1277). The pool is what the base comes to over every line
 * (each boarding times rail trips over boardings), so the network's fares stay the same; it is
 * shared `byBoardings` by boardings and the rest by passenger-km, and no line takes more than one
 * base fare a boarding (a trip pays one base whatever it rides), the excess going to the others by
 * the same weights. Pool and weights are network-wide, since a trip's own legs are not known on
 * the main thread: a short leg (a feeder bus) gets less than an even share and a long one more.
 * `byBoardings` 1 is the even share per boarding. T-3578: with a line's own fare multiple set, the pool also takes what the`r`n * multiples add past one base (demand's `LineDemand.baseX`), and each line's weights and cap are times its own multiple. */
/** T-4150: the last `baseTrips` of each demand view (the fares' and the regions' figures both ask it of one world) */
const baseLast = new WeakMap<DemandView, { w: WorldView; fares: MoneyTerms["fares"]; by: number; zl: number; out: Map<string, number> }>();
/** T-4150: each line's own part of the base share (its terms in order, so the sums add as before); T-4284: kept per line from
 * the world last read, null for a line that takes none */
type BasePart = { extra: number[]; pk: number; sc: number; b: number; own: number };
const baseLinesBy = new Map<unknown, PerLine<BasePart | null>>();
/** T-4284: the part of the base fares last given to each line, by kind (see `baseTrips`) */
const snappedLast = new Map<unknown, Map<string, number>>();
/** a line's part of the base fares counts as unmoved within this fraction of itself: far under what any figure shows */
const BASE_SNAP = 1e-6;
/** what the DEV checks of the figures made from those parts allow between a kept build and a whole one */
export const SNAP_CHECK = 1e-5;

/** `kind`: which of the caller's demand views `dv` is (each line's parts are kept per kind, T-4284) */
export function baseTrips(w: WorldView, dv: DemandView | null, fares: MoneyTerms["fares"], kind: unknown, byBoardings = BASE_BY_BOARDINGS): ReadonlyMap<string, number> {
  const out = new Map<string, number>();
  if (!dv) return out;
  // (zone boundaries arriving re-place the stops, and with them their fare scales: `lineGeo`)
  const was = baseLast.get(dv), zl = zonesLoaded.peek();
  if (was && !freshNow() && was.w === w && was.fares === fares && was.by === byBoardings && was.zl === zl) return was.out;
  let boardingsAll = 0;
  for (const l of w.save.lines) boardingsAll += dv.lines.get(l.id)?.ridersPerDay ?? 0;
  const perBoarding = boardingsAll > 0 ? Math.min(1, dv.railTripsPerDay / boardingsAll) : 1;
  const ids: string[] = [], cap: number[] = [], byB: number[] = [], byKm: number[] = [], own: number[] = [];
  let sumB = 0, sumKm = 0, pool = 0, extra = 0;
  const kept = perLineOf(baseLinesBy, kind);
  kept.start(w, [fares, zl]);
  for (const l of w.save.lines) {
    const dm = dv.lines.get(l.id);
    let p = kept.kept(l.id, dm);
    if (p === undefined) p = kept.put(l.id, basePart(w, l, dv, fares), dm);
    if (!p) continue;
    for (const x of p.extra) extra += x;
    // a line with no passenger-km takes no fare in `incomeFor`, so none of the pool either
    if (!(p.pk > 0)) continue;
    const b = p.b, sc = p.sc, pk = p.pk;
    ids.push(l.id); cap.push(b); byB.push(b); byKm.push(pk * sc); own.push(p.own);
    sumB += b; sumKm += pk * sc; pool += b * perBoarding;
  }
  kept.end();
  // T-3578: a trip pays the base times the largest own multiple of its lines: the pool takes what that adds (or
  // takes off), and each line's share and cap go by its own multiple, so a line at 0x takes none and none goes below 0
  if (own.some((m) => m !== 1)) {
    sumB = 0; sumKm = 0;
    for (let i = 0; i < ids.length; i++) {
      cap[i] *= own[i]; byB[i] *= own[i]; byKm[i] *= own[i];
      sumB += byB[i]; sumKm += byKm[i];
    }
    pool = Math.max(0, pool + extra);
  }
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
/** A running line's own part of the base share, null when it takes none (not running, no figures for its stops). */
function basePart(w: WorldView, l: LineInput, dv: DemandView, fares: MoneyTerms["fares"]): BasePart | null {
  const st = w.lineStats[l.id], dm = dv.lines.get(l.id), n = l.stops.length;
  if (!st || st.status !== "running" || !dm || st.stopS[0]?.length !== n || st.stopS[1]?.length !== n) return null;
  const byId = stopsById(w), g = lineGeo(w, l, byId);
  const km = g.km, lf = lineFares(dm, fares as Fares);
  const sc = lineBaseScale(dm.boardings, scalesOf(g, l, byId, lf).sc);
  // T-3578: what the trips riding it paid past one base, in base fares of its curve
  const ex: number[] = [];
  if (dm.baseX && lf.base > 0) for (const x of dm.baseX) ex.push(x / lf.base);
  let pk = 0;
  for (const seg of lineLoadsFor(dv, l.id, "all", l.stops) ?? dm.loads) if (seg.length === km.length) for (let k = 0; k < seg.length; k++) pk += seg[k] * km[k];
  return { extra: ex, pk, sc, b: dm.ridersPerDay * sc, own: ownLineFare(lf, l.id) };
}

/** What the figures read of a running line with both runs' stop positions: its stretches' km, run
 * 0's then run 1's in its own order (as `LineDemand.loads`), signed and not, and its stops' zones
 * ("" outside every zone); built once per network and zone boundaries (T-1209). */
export interface LineGeo {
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
  const zl = zonesLoaded.peek();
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
  const stopS = w.lineStats[l.id]?.stopS;
  g = geoKept.get(l.id, [l, stopS, zl, ...l.stops.map((id) => byId.get(id))], () => {
    const n = l.stops.length, km: number[] = [], kmAbs: number[] = [];
    for (const s of stopS ?? []) for (let k = 0; k + 1 < n; k++) { km.push((s[k + 1] - s[k]) / 1000); kmAbs.push(Math.abs(s[k + 1] - s[k]) / 1000); }
    const zones = l.stops.map((id) => { const s = byId.get(id); return (s && stationZone(s)) ?? ""; });
    return { km, kmAbs, zones };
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
    for (const id of l.stops) {
      const s = byId.get(id), city = s ? stationCity(s) : null;
      let m = byZone.get(city);
      if (!m) byZone.set(city, (m = stopFareScales(s, fares)));
      sc.push(m.base);
      rate.push(m.rate);
    }
    g.scales = { of: fares, sc, from: [...rate.slice(0, n - 1), ...[...rate].reverse().slice(0, n - 1)] };
  }
  return g.scales;
}
/** A stop's multipliers on the curve as set: its zone's (`cityFareScales`: its country's, or with fares by city its
 * city's), on the base of a boarding there and on the rate of a stretch from there. T-3748, T-3753: every trip's
 * curve extra and base extra are charged at these too, each route node's at the stop it leaves (demandClient
 * `packService`, the demand worker's `sumAll`). */
export function stopFareScales(s: Pick<StationInput, "id" | "lng" | "lat"> | undefined, fares: Pick<Fares, "base" | "perKm" | "scales" | "byCity" | "cityScales"> & { nodes?: Fares["nodes"] }): { base: number; rate: number } {
  return cityFareScales(s ? stationCity(s) : null, fares);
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
 * every zone takes the baseline's. */
export function stopScales(stops: string[], byId: Map<string, StationInput>, fares: Pick<Fares, "scales" | "byCity" | "cityScales">): number[] {
  return stops.map((id) => {
    const s = byId.get(id);
    return cityScale(s ? stationCity(s) : null, fares);
  });
}
