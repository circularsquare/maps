// T-1300: what a fare change would do to rail trips and fare income a day, shown while the player
// drags or edits the fare curve, until demand has solved the new fares. From demand's own fare
// sensitivity (`DemandView.fareSense`: each layer's rail trips per curve dollar on every fare, from
// the mode choice at its solved shares): each layer's rail trips go to exp(beta x dF) of today's,
// beta its sensitivity over its rail trips and dF the curve's change at its riders' mean trip length
// times its reach (the sensitivity-weighted mean trip km over the rider-weighted one), line by line
// and period by period (the market's on the longer trips' loads, the local layers' on the rest).
// Fare income: today's, plus the change on today's riders, times the riders kept.

import { figuresFit, runsFit } from "./lineRuns";
import { computed, signal } from "@preact/signals";
import { allLong, demandUpdating, demandView, type DemandView, type PurposeDemand } from "./demand";
import { fareAt, meanStopDiscount, perStopFare, type FareNode } from "./fareCurve";
import { fareMulOf, lineGeo } from "./moneyRules";
import { loadDiagramWasm, type DiagramWasm } from "../diagram/carryWasm";
import { incomeByDay, moneyState, stopScales } from "./money";
import { DAY_KINDS } from "./days";
import { PERIODS } from "./periods";
import { stopsById, world } from "./world";

export interface FareEstimate {
  /** rail trips a day: as demand has them now, and at the new curve */
  riders: number;
  ridersNow: number;
  /** fare income a game day, US$ */
  fares: number;
  faresNow: number;
}

const stopMath = signal<DiagramWasm | null>(null);

/** The curve the shown demand was solved with, from a fare edit until demand has solved it. */
const pending = signal<{ nodes: FareNode[]; perStop: number; version: number } | null>(null);

/** A fare curve edit is about to be sent: the shown demand keeps the curve before it until solved. */
export function noteFareEdit() {
  const m = moneyState.peek();
  if (!pending.peek() && m) pending.value = { perStop: perStopFare(m.fares), nodes: m.fares.nodes.map((n) => [...n] as FareNode), version: demandView.peek()?.version ?? -1 };
}

/** Whether demand has solved every fare edit (and then forgets the curve before them). */
const settled = computed(() => {
  const p = pending.value, v = demandView.value;
  return !p || (!!v && v.final && v.version > p.version && !demandUpdating.value);
});

/** T-3739: a line's riders ride a spread of lengths around its mean, so the fare change is averaged
 * over a spread from 0.4 to 1.6 times it: a step moved across the mean then moves the estimate
 * gradually, and one moved well away from every line's mean still shows. */
const SPREAD = [0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6];
const spreadAt = (nodes: FareNode[], km: number) => SPREAD.reduce((a, s) => a + fareAt(nodes, s * km), 0) / SPREAD.length;

/** Over every running line, on `lines` (all riders or one purpose's), each period's trips times the
 * curve's change at their mean trip length: in curve dollars and as charged (times the line's fare
 * scale), and the trips. */
function curveChange(dv: DemandView, lines: PurposeDemand["lines"] | undefined, from: FareNode[], to: FareNode[], reach = 1) {
  const w = world.value, m = moneyState.value;
  let trips = 0, dCurve = 0, dCharged = 0;
  if (!w || !m || !lines) return { trips, dCurve, dCharged };
  const byId = stopsById(w);
  const after = perStopFare(m.fares), before = settled.value ? after : pending.value?.perStop ?? after;
  const boardings = w.save.lines.reduce((a, l) => a + (dv.lines.get(l.id)?.ridersPerDay ?? 0), 0);
  const perBoarding = boardings > 0 ? Math.min(1, dv.railTripsPerDay / boardings) : 1;
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id], dm = lines.get(l.id);
    const n = l.stops.length;
    if (!st || st.status !== "running" || !dm || !runsFit(n, st) || !figuresFit(dm.loads, n, st.backRun?.length, dm)) continue;
    const { km, stops } = lineGeo(w, l, byId);
    const sc = stopScales(stops, byId, m.fares);
    const boarded = dm.boardings.reduce((a, b) => a + b, 0);
    const scale = boarded > 0 ? dm.boardings.reduce((a, b, k) => a + b * (sc[k] ?? 1), 0) / boarded : (sc[0] ?? 1);
    const pkm = dm.loads.map((seg) => (seg.length === km.length ? seg.reduce((a, v, k) => a + v * km[k], 0) : 0));
    const total = pkm.reduce((a, b) => a + b, 0);
    const rides = dm.ridersPerDay * perBoarding;
    if (!(total > 0 && rides > 0)) continue;
    const visits = before || after ? dm.loads.reduce((sum, seg) => sum + seg.reduce((a, b) => a + b, 0), 0) : 0;
    const calls = Math.max(0, visits - dm.ridersPerDay) / rides;
    const mul = before || after ? fareMulOf(l.id, st, m.fares) : 1;
    const charge = (nodes: FareNode[], amount: number) => amount >= 0 ? amount
      : meanStopDiscount(stopMath.value!, nodes, amount, total / visits, mul);
    const old = charge(from, before), next = charge(to, after);
    const cost = (nodes: FareNode[], km: number, rate: number) => {
      const fare = spreadAt(nodes, km);
      return fare + Math.max(calls * rate, mul * (nodes[0][1] - fare));
    };
    const difference = (km: number) => cost(to, km, next) - cost(from, km, old);
    for (const pk of pkm) {
      const t = (rides * pk) / total;
      if (!(t > 0)) continue;
      const d = difference(pk / t);
      const dr = reach === 1 ? d : difference((reach * pk) / t);
      trips += t;
      dCurve += t * dr;
      dCharged += t * d * scale;
    }
  }
  return { trips, dCurve, dCharged };
}

/** The estimate for the curve `to` (curve dollars, before any country's scale) against the curve
 * the shown demand was solved with; null without demand's sensitivity or fare income. */
export function estimateFares(to: FareNode[]): FareEstimate | null {
  const dv = demandView.value, m = moneyState.value;
  const fs = dv?.fareSense;
  if (!dv || !m || !fs || !(dv.railTripsPerDay > 0)) return null;
  if ((perStopFare(m.fares) < 0 || (pending.value?.perStop ?? 0) < 0) && !stopMath.value) {
    void loadDiagramWasm().then((sim) => { stopMath.value = sim; });
    return null;
  }
  const from = (settled.value ? null : pending.value?.nodes) ?? m.fares.nodes;
  const fin = (v: number, or = 0) => (Number.isFinite(v) ? v : or);
  // each layer's fare change at its trips as their sensitivity weighs them: a trip's length
  // stretched by the layer's reach (long trips weigh less a km than short ones, T-1300)
  const longerLines = allLong(dv);
  const all = curveChange(dv, dv.lines, from, to, fin(fs.localReach, 1));
  const longerLocal = curveChange(dv, longerLines, from, to, fin(fs.localReach, 1));
  const longer = curveChange(dv, longerLines, from, to, fin(fs.marketReach, 1));
  const mean = (d: number, t: number) => (t > 0 ? d / t : all.trips > 0 ? all.dCurve / all.trips : 0);
  const rm = Math.min(fin(fs.marketRail), dv.railTripsPerDay), rl = dv.railTripsPerDay - rm;
  const kept = (r: number, sense: number, dF: number) => (r > 0 ? r * Math.exp((fin(sense) / r) * dF) : 0);
  const riders = kept(rl, fs.local, mean(all.dCurve - longerLocal.dCurve, all.trips - longerLocal.trips)) + kept(rm, fs.market, mean(longer.dCurve, longer.trips));
  // the day shown's fare income, a game day (the average day has none of its own: the weekday's)
  const day = dv.day < DAY_KINDS.length ? dv.day : 0;
  const inc = incomeByDay.value[day];
  if (!inc) return null;
  const faresNow = inc.perHour.reduce((a, v, p) => a + v * (PERIODS[p].to - PERIODS[p].from), 0) * 1e6;
  const sameRiders = faresNow + all.dCharged * m.economy;
  return { riders, ridersNow: dv.railTripsPerDay, fares: Math.max(0, sameRiders * (riders / dv.railTripsPerDay)), faresNow };
}

/** The estimate while the player drags the curve (`preview`, curve dollars) or demand has yet to
 * solve a fare edit; null otherwise. */
export function shownEstimate(preview: FareNode[] | null): FareEstimate | null {
  const m = moneyState.value;
  if (!m) return null;
  if (!preview && settled.value) {
    if (pending.peek()) queueMicrotask(() => { if (settled.peek()) pending.value = null; });
    return null;
  }
  return estimateFares(preview ?? m.fares.nodes);
}
