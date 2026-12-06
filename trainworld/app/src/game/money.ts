// Money as the UI reads it (T-028; SPEC 6.4). The clock worker keeps the cash, the cars owned,
// the fare curve and the day ledger, and sends them with every state and whenever an hour ends
// (`moneyState`), and the cash and today's ledger several times a wall second (`liveMoney`, T-284).
// Fare income is worked out here, on the main thread, because the riders are here
// (game/demand.ts): each period's riders times the fare curve (its rules: game/moneyRules.ts), sent back to the
// worker as income per game hour (workers/clockClient.ts). The worker pays each hour's fares into the cash as that
// hour's trains pick up riders, and its running cost evenly.
//
// The economy runs at 100x (T-081, `ECONOMY` in sim/src/track/params.rs, sent as
// `MoneyState.economy`): a game day's fares and running costs are that many times a real day's,
// so a line pays back in about a game week. The fare the player sets stays a real fare.

import { computed, signal } from "@preact/signals";
import { awayNear, DAY_KINDS, kindMade, PLAIN_KIND, rushRun } from "./days";
import { mainDemandByDay, type DemandView } from "./demand";
import { boatFleet } from "./boats";
import { setCarBuyCheck, setTrainBuyCheck, world } from "./world";
import { zonesLoaded } from "./zones";
import type { LineId, LineStats, WorldView } from "./types";
import { checkPatches, freshly, sameBuilt } from "./worldDiff";
import { timed } from "./stepTimes";
import { incomeFor, SNAP_CHECK, type Income, type MoneyTerms } from "./moneyRules";
import type { MoneyState, RegionNow } from "../workers/protocol";
import type { DayLedger, HourLedger } from "../workers/saveFile";

export type { MoneyState };
export { baseTrips, busUpkeepDay, keptFor, lineBaseScale, lineGeo, scalesOf, SNAP_CHECK, stationCity, stationCountry, stopFareScales, stopScales } from "./moneyRules";
export type { Income, LineGeo, LineMoney, MoneyTerms } from "./moneyRules";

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
  const st = world.peek()?.lineStats[id];
  if (!st) return null;
  // T-3542: a line of four or five rows needs its busiest row's
  const more = Math.max(...trains) - Math.max(...(st.rows ? st.rows.trains : st.trainsNeeded));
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
