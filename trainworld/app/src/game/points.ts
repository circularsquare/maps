// Points (T-684; SPEC 6): a measure per region, what its network earns on a forecast weekday at 20 a
// rail trip and 1 a passenger-km (T-694). A trip is a rider's whole rail journey, however many
// lines it uses, and counts in the region it starts in.
//
// Trips come from the solve, not from boardings: each region's rail trips (its own demand's, plus
// half of each regional corridor's at each end) are spread over the boardings at that region's
// stations, so a region's trips a day are exact while the hour they land follows its boardings.
// Passenger-km are each line's loads times its stretches' lengths, period by period, carried by
// that period's boardings onto the line (each boarding the line's average km), so the km count in
// the region where riders get on. The clock worker settles both as fares land (clock.worker.ts).
//
// T-3657: each line's points are times its cover, its fares over its running cost, at most 1, so free fares cannot
// buy points. A trip's points sit on its boardings, so each leg takes its own line's cover. The rules: game/pointsRules.ts.

import { computed, effect, signal } from "@preact/signals";
import { AVERAGE_DAY, awayNear, DAY_KINDS, DEMAND_DAYS, kindMade, PLAIN_KIND, rushRun } from "./days";
import { mainDemandByDay, demandHeld, demandUpdating, finalWorld, networkWorld, type DayDemand } from "./demand";
import { checkPatches, freshly, sameBuilt } from "./worldDiff";
import { loadProgress } from "./loading";
import { t } from "../i18n";
import { shorten, sig3 } from "./format";
import { incomeByDay, moneyState, moneyWorld, SNAP_CHECK } from "./money";
import { PERIODS } from "./periods";
import { lineShares } from "./regionMoney";
import { zonesLoaded } from "./zones";
import type { WorldView } from "./types";
import { assemble, coverFor, covered, dayPoints, railTripsByRegion, type CoverLine, type LinePoints, type RunPrices } from "./pointsRules";
import { GOAL_SHARES, STAR_SHARE } from "./goalRules";

export { GOAL_SHARES, STAR_SHARE };
export { POINTS_PER_KM, POINTS_PER_TRIP, railTripsByRegion } from "./pointsRules";

/** The game second region `zone` reached each goal (`GOAL_SHARES` order), undefined where not yet. */
export function goalsReached(zone: string): (number | undefined)[] {
  const m = moneyState.value;
  return GOAL_SHARES.map((g) => (g === STAR_SHARE ? m?.stars?.[zone] : m?.goals?.[zone]?.[g]));
}

const PERIOD_HOURS = PERIODS.map((p) => p.to - p.from);

/** Points short, three significant digits (T-831): 980, 12.3k, 512k, 4.56M, 103M, 1.25B; 1.23万 in Japanese. */
export function pointsShort(n: number): string {
  return shorten(n, sig3);
}

let runKey = "", runSame: RunPrices | null = null;
/** The running cost prices, the same object while they are the same (the money state changes every settle). */
const runPrices = computed<RunPrices | null>(() => {
  const m = moneyState.value;
  if (!m) return (runKey = "", runSame = null);
  const p: RunPrices = { runCostTrainKm: m.runCostTrainKm, runCostCarKm: m.runCostCarKm, hsRunCostTrainKm: m.hsRunCostTrainKm, hsRunCostCarKm: m.hsRunCostCarKm, runCostBusKm: m.runCostBusKm, runCostBoatKm: m.runCostBoatKm, runCostSmallBoatKm: m.runCostSmallBoatKm, runCostLargeBoatKm: m.runCostLargeBoatKm, economy: m.economy };
  const key = JSON.stringify(p);
  if (key !== runKey || !runSame) { runKey = key; runSame = p; }
  return runSame;
});

/** T-3657: each running line's cover, by line number (`coverFor`). */
export const lineCover = computed<Map<number, number>>(() => {
  const w = moneyWorld.value, r = runPrices.value, inc = incomeByDay.value[0], dv = mainDemandByDay.value[0]?.view;
  if (!w || !r || !inc) return (coverLast = new Map(), new Map());
  const shares = lineShares.value;
  const out = coverFor(w, r, inc, dv, shares, coverLast);
  coverLast = out.next;
  if (checkPatches() && !sameBuilt(out.cover, coverFor(w, r, inc, dv, shares, null).cover, SNAP_CHECK)) console.error("T-4284 check: the lines' cover kept per line differs from a whole build");
  return out.cover;
});
let coverLast = new Map<string, CoverLine>();
let pointsMemo: { w: WorldView; zl: number; days: DayDemand[]; per: Map<number, Map<string, number[]>>[]; out: LinePoints } | null = null;
const sameDay = (a: DayDemand, b: DayDemand) => a.view === b.view && a.cities === b.cities && a.intercity === b.intercity;
/** Every running line's points per game hour before its cover (`lineCover`). */
export const fullPoints = computed<LinePoints>(() => {
  const w = moneyWorld.value;
  if (!w) return [];
  const zl = zonesLoaded.value; // boundaries arriving re-place the stations
  // T-264, T-1373: a superholiday's days have their own points only while one is near, else the
  // ordinary day's they stand in for
  const near = awayNear.value, rush = rushRun.value;
  const days = DAY_KINDS.map((k) => mainDemandByDay.value[kindMade(k, near, rush) ? k : PLAIN_KIND[k]]);
  const was = pointsMemo, same = !!was && was.w === w && was.zl === zl;
  if (same && days.every((d, k) => sameDay(d, was.days[k]))) return was.out;
  const own = days.map((d, k) => (!kindMade(k, near, rush) ? null : same && sameDay(d, was.days[k]) ? was.per[k] : dayPoints(w, d.view, railTripsByRegion(d), k)));
  if (checkPatches()) own.forEach((x, k) => { if (x && x !== was?.per[k] && !sameBuilt(x, freshly(() => dayPoints(w, days[k].view, railTripsByRegion(days[k]), k)))) console.error("T-4150 check: the points kept per line differ from a whole build"); });
  const per = own.map((x, k) => x ?? own[PLAIN_KIND[k]]!);
  const base = days.findIndex((d) => d.view);
  const out = base < 0 ? [] : assemble(days, per, base);
  if (checkPatches() && base >= 0 && !sameBuilt(out, freshly(() => assemble(days, per, base)))) console.error("T-4284 check: the points' entries kept per line differ from a whole build");
  pointsMemo = { w, zl, days, per, out };
  return out;
});
/** Every running line's points per game hour as the clock worker settles them (`covered`). A kind of day not solved yet
 * takes the weekday's. A day is redone only when its views, the network or the zone boundaries change (T-1209). */
export const linePoints = computed<LinePoints>(() => covered(fullPoints.value, lineCover.value));

/** T-694: each region's points, the measure shown: what it earned in the past 24 whole game hours,
 * from the hour ledgers, so it moves once a game hour (fewer hours while the ledger is younger). */
export const pointsPast24h = computed<Map<string, number>>(() => {
  const m = moneyState.value, out = new Map<string, number>();
  const now = m?.hours.at(-1)?.hour;
  if (!m || now === undefined) return out;
  for (const [z, r] of Object.entries(m.regions ?? {})) {
    let t = 0;
    for (const e of r.hours) if (e.hour >= now - 24 && e.hour < now) t += e.points ?? 0;
    if (t > 0) out.set(z, t);
  }
  return out;
});

/** Each region's points a day at the riders now, per demand day (`DEMAND_DAYS`). */
export const pointsPerDay = computed<Map<string, number[]>>(() => {
  const out = new Map<string, number[]>();
  for (const x of linePoints.value) {
    // (T-4284: each line's sums a day per region, kept per entry, added in line order)
    let sums = daySums.get(x);
    if (!sums) daySums.set(x, (sums = x.regions.map(([z, per]): [string, number[]] => [z, DAY_KINDS.map((k) => per[k].reduce((a, v, p) => a + v * PERIOD_HOURS[p], 0))])));
    for (const [z, s] of sums) {
      let r = out.get(z);
      if (!r) out.set(z, (r = DEMAND_DAYS.map(() => 0)));
      for (const k of DAY_KINDS) r[k] += s[k];
    }
  }
  for (const r of out.values()) r[AVERAGE_DAY] = (5 * r[0] + r[1] + r[2]) / 7;
  if (checkPatches()) {
    const whole = new Map<string, number[]>();
    for (const { regions } of linePoints.peek()) for (const [z, per] of regions) {
      let r = whole.get(z);
      if (!r) whole.set(z, (r = DEMAND_DAYS.map(() => 0)));
      for (const k of DAY_KINDS) r[k] += per[k].reduce((a, v, p) => a + v * PERIOD_HOURS[p], 0);
    }
    for (const r of whole.values()) r[AVERAGE_DAY] = (5 * r[0] + r[1] + r[2]) / 7;
    if (!sameBuilt(out, whole, SNAP_CHECK)) console.error("T-4284 check: the regions' points a day kept per line differ from a whole build");
  }
  return out;
});
const daySums = new WeakMap<LinePoints[number], [string, number[]][]>();

/** T-3465: each region's points, the score shown and sent everywhere: its forecast weekday's, from the current solve, so an
 * edit moves it as soon as the solve answers and neither the clock, a weekend nor a holiday does. Until a solve exists,
 * what the region earned in the past 24 game hours. */
export const pointsScore = computed<Map<string, number>>(() => {
  const out = new Map<string, number>();
  let any = false;
  for (const [z, r] of pointsPerDay.value) {
    if (z) any = true;
    if (z && r[0] > 0) out.set(z, Math.round(r[0]));
  }
  // (T-3657: a region whose lines' fares pay none of their running cost has points of 0, not the past 24 hours')
  return any ? out : pointsPast24h.value;
});

/** T-3657: whether the network's riders earn points before cover, so a score of 0 is its fares paying none of the
 * running cost and goes up to the boards like any other. */
export const pointsBeforeCover = computed<boolean>(() => fullPoints.value.some(({ regions }) => regions.some(([z, per]) => !!z && per[0].some((v) => v > 0))));

/** T-3639, T-3644: whether the figures are a whole final of the network as it is ("solved"), or there is nothing running
 * to solve ("idle"). Before that a score is a load's or an edit's early figure, the past 24 hours' before any solve, or
 * (a game just opened in a running page) the last game's view. The board is sent only then, and the score on screen
 * shows only then. */
export const scoreSettled = computed<"solved" | "idle" | null>(() => {
  const w = moneyWorld.value, net = networkWorld.value;
  // (a load's focus figures come only while its whole solve runs; T-2533 can keep the pool's zone after it, a hair off)
  if (!w || demandUpdating.value || demandHeld.value || loadProgress.value || net < 0 || finalWorld.value < net) return null;
  const running = w.save.lines.filter((l) => w.lineStats[l.id]?.status === "running");
  if (!running.length) return "idle";
  const dv = mainDemandByDay.value[0]?.view;
  if (!dv?.final) return null;
  // every running line solved on its stops as they are (editNote's `solvedForNow`, and none missing)
  for (const l of running) {
    const d = dv.lines.get(l.id);
    if (!d || (d.stops && (d.stops.length !== l.stops.length || d.stops.some((s, k) => s !== l.stops[k])))) return null;
  }
  return "solved";
});

const lastFinal = signal<Map<string, number> | null>(null);
effect(() => {
  if (scoreSettled.value) lastFinal.value = pointsScore.peek();
  else if (loadProgress.value) lastFinal.value = null; // another game's figures are not this one's
});
/** The scores on screen: the newest whole final's, kept through an edit's solve (the board holds it too), and null (a
 * dash, hover `pointsPending`) from a load's start until its first final. */
export const pointsShown = computed<Map<string, number> | null>(() => (scoreSettled.value ? pointsScore.value : lastFinal.value));
export const pointsText = (n: number): string => (pointsShown.value ? pointsShort(n) : "–");
export const pointsPending = () => t("lineFigures.pendingNew");
