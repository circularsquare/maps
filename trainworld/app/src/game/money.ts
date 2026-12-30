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
import { demandByDay, type DemandView } from "./demand";
import { fleetKind, fleetStock } from "./fleets";
import { ownsVehicles } from "./vehicle";
import { fleetOf, setCarBuyCheck, setTrainBuyCheck, world } from "./world";
import { zonesLoaded } from "./zones";
import type { LineId, LineInput, LineStats, StationInput, WorldView } from "./types";
import { checkPatches, freshly, sameBuilt } from "./worldDiff";
import { timed } from "./stepTimes";
import { incomeFor, keptEqual, SNAP_CHECK, termsOf, useByStop, type Income, type MoneyTerms } from "./moneyRules";
import { shownDay } from "./ui";
import { edgesById, linesAtMap } from "./stops";
import type { MoneyState, RegionNow } from "../workers/protocol";
import type { DayLedger, HourLedger } from "../workers/saveFile";

export type { MoneyState };
export { aDay, baseTrips, busUpkeepDay, fareMulOf, keptFor, lineBaseScale, lineGeo, scalesOf, SNAP_CHECK, stationCity, stationCountry, stationFareCity, stopFareScales, stopScales, useByStop } from "./moneyRules";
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
/** T-1797: the rule the worker applies to a train count edit (`apply_paid`): a built line pays for
 * the cars its busiest level needs beyond the cars the network owns, and the edit is refused when
 * that comes to more than the cash. A sandbox is never refused. */
export function trainShortfall(id: LineId, trains: readonly number[]): { need: number; have: number } | null {
  const st = world.peek()?.lineStats[id];
  if (!st) return null;
  // T-3542: a line needs its busiest row's
  const more = Math.max(...trains) - fleetOf(st);
  return more > 0 ? carShortfall(id, more * (st.bus ? 1 : st.cars)) : null;
}
/** Extra vehicles cost US$M only once the built lines need more than the network owns. */
export function carsCost(id: LineId, more: number): number {
  const m = moneyState.peek(), st = world.peek()?.lineStats[id];
  if (!m || !st || !ownsVehicles(st) || !(more > 0)) return 0;
  const { owned, needed, price } = fleetStock(m, fleetKind(st));
  return Math.max(0, needed + more - owned) * price;
}
export function carShortfall(id: LineId, more: number): { need: number; have: number } | null {
  if (moneyState.peek()?.mode === "sandbox") return null;
  const need = carsCost(id, more), have = liveMoney.peek().cash;
  return need > 1e-9 && need > have + 1e-6 ? { need, have } : null;
}
setTrainBuyCheck(trainShortfall);
setCarBuyCheck(carShortfall);
/** When the last autosave was written (Date.now()), null before the first. */
export const lastSaved = signal<number | null>(null);

const keptTerms = keptEqual(termsOf);
export const moneyTerms = computed<MoneyTerms | null>(() => keptTerms(moneyState.value));

const sameList = (a: readonly unknown[] | undefined, b: readonly unknown[] | undefined) => {
  if (a === b) return true;
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
};
type Shape = { w: WorldView; stations?: StationInput[] };
function moneyStations(shape: Shape) {
  const { w } = shape;
  return shape.stations ??= w.save.stations.filter(s => {
    if (s.built || linesAtMap(w).has(s.id)) return true;
    // Even a planned station splits a Profit stretch on built track.
    const n = w.nodes.get(s.num);
    return n && (n.builtPorts > 0 || (n.anchor !== undefined && edgesById(w).get(n.anchor)?.built));
  });
}
function sameStations(sa: StationInput[], sb: StationInput[]): boolean {
  if (sa.length !== sb.length) return false;
  for (let i = 0; i < sa.length; i++) {
    const x = sa[i], y = sb[i];
    if (x.id !== y.id || x.lng !== y.lng || x.lat !== y.lat || x.built !== y.built || x.tram !== y.tram) return false;
  }
  return true;
}
function sameShape(held: Shape, next: Shape): boolean {
  const a = held.w, b = next.w, la = a.save.lines, lb = b.save.lines;
  if (la.length !== lb.length) return false;
  for (let i = 0; i < la.length; i++) {
    const x = la[i], y = lb[i];
    if (x.id !== y.id || x.num !== y.num || !sameList(x.stops, y.stops)) return false;
    const p = a.lineStats[x.id], q = b.lineStats[y.id];
    if (!p || !q) { if (p !== q) return false; continue; }
    // T-1626: the type of train sets the line's fares
    if (p.status !== q.status || p.type !== q.type || !sameList(p.backRun, q.backRun) || !sameList(p.stopS[0], q.stopS[0]) || !sameList(p.stopS[1], q.stopS[1])) return false;
    if (p.bus !== q.bus && !sameBus(p.bus, q.bus)) return false;
  }
  if (a.save.stations === b.save.stations && la === lb && a.nodes === b.nodes && a.edges === b.edges) return true;
  return sameStations(moneyStations(held), moneyStations(next));
}
/** T-1464: a bus line's stops in the same places, built or not, the same road length; T-3892: a ferry line's boat
 * size too (its fare multiple); T-3907: on BRT or not (its upkeep); T-7662: the share of its road that is paid for; T-5565: its bus size (its running cost). */
function sameBus(a: LineStats["bus"], b: LineStats["bus"]): boolean {
  if (!a || !b) return a === b;
  if (a.built !== b.built || a.roadM !== b.roadM || a.paidShare !== b.paidShare || a.buswayM !== b.buswayM || a.plannedBuswayM !== b.plannedBuswayM || a.stops.length !== b.stops.length || a.ferry?.boat !== b.ferry?.boat || a.size !== b.size || a.brt !== b.brt || a.townM !== b.townM || a.laneM !== b.laneM || a.newM !== b.newM) return false;
  return sameList(a.busways, b.busways) && a.stops.every((s, i) => s.id === b.stops[i].id && s.lng === b.stops[i].lng && s.lat === b.stops[i].lat);
}
let shaped: Shape | null = null;
// "loaded" can arrive while the previous game's last world is still on screen.
let before: WorldView | null | undefined;
export function forgetMoneyWorld() {
  before = world.peek();
}
/** `world` for the money, points and region figures: the last world while its network is the same
 * as they read it (`sameShape`), so the clock's states redo their sums only when that changes. */
export const moneyWorld = computed<WorldView | null>(() => {
  const w = world.value;
  if (!w) { shaped = null; return null; }
  if (w === before) return shaped?.w ?? w;
  if (w === shaped?.w && before === undefined) return w;
  const next = { w };
  if (before !== undefined || !shaped || w.version <= shaped.w.version || !sameShape(shaped, next)) shaped = next;
  before = undefined;
  return shaped.w;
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
  const views = demandByDay.value.slice(0, DAY_KINDS.length).map((d, k) => (kindMade(k, near, rush) ? d.view : null));
  const was = incomeMemo, same = !!was && was.w === w && was.t === t && was.zl === zl;
  if (same && sameList(views, was.views)) return was.out;
  const own = views.map((v, k) => (!kindMade(k, near, rush) ? null : same && v === was.views[k] ? was.out[k] : timed("money.income", () => incomeFor(w, t, v, was?.out[k], k))));
  if (checkPatches()) own.forEach((x, k) => { if (x && x !== was?.out[k] && !sameBuilt(x, freshly(() => incomeFor(w, t, views[k], was?.out[k], k)), SNAP_CHECK)) console.error("T-4150 check: the fare income kept per line differs from a whole build"); });
  const out = own.map((x, k) => x ?? own[PLAIN_KIND[k]]!);
  incomeMemo = { w, t, zl, views, out };
  return out;
});

/** What `lines`' riders boarding and disembarking at station `id` add to its upkeep a day, US$, on the day shown (the average
 * day has no money of its own: the weekday's). */
export function stationUse(id: string, lines: readonly LineInput[]): number {
  const w = moneyWorld.value, t = moneyTerms.value, dv = demandByDay.value[shownDay.value < DAY_KINDS.length ? shownDay.value : 0]?.view;
  if (!w || !t || !dv) return 0;
  let sum = 0;
  for (const l of lines) for (const s of useByStop(w, l, dv.lines.get(l.id), t)) if (s.id === id) for (const v of s.per) sum += v;
  return sum * t.economy;
}
