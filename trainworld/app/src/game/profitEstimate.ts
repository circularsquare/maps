// T-2626 (design in notes/T-2604.md): the network's profit change a day from a trains, headway or cars
// edit, before demand has solved it (the edit note's estimating state, game/editNote.ts). Running cost is
// exact: the lines' running cost a day now, against the day's at the last settled state. Fares move
// by the wait term: each boarding waits half the headway, so a period's riders change by
// `boardings x (exp(e x dWait) - 1)`, e the per-minute value of `DemandView.fareSense.local` over the
// rail trips (the mode choice's own sensitivity, as game/fareEstimate.ts uses for a fare edit), and each
// trip gained or lost pays the network's mean fare a trip. Each line's boardings gained or lost move the upkeep by
// what its riders add to it a boarding, and the trains' own part of it is exact, as running cost is. A cars edit moves no
// wait, so it is running cost alone. Everything is read against the last settled state (`EstimateBase`), so several edits add up
// and a line's early local result does not move the figure. Fares sum to the shown day's.

import type { DemandView } from "./demand";
import { faresIn } from "./fareDefault";
import { fareScale, fareWeight } from "./income";
import { lineCountry } from "./holidays";
import { aDay, stationCity, type Income } from "./money";
import { stopsById } from "./world";
import { PERIODS } from "./periods";
import { lineRunFactor, lineShares, lineUpkeepFactor, upkeepShares } from "./regionMoney";
import { wearShare, weekdayCost } from "./runningCost";
import type { LineInput, LineStats, WorldView } from "./types";
import type { MoneyState } from "../workers/protocol";

/** What the last settled state gives the estimate. */
export interface EstimateBase {
  /** running cost a day then, US$ */
  running: number;
  /** what the trains paid towards the track's upkeep a day then, US$ */
  wear: number;
  /** per line id: the trains an hour (in each period, T-3542) its riders were solved with, its boardings per
   * period and the upkeep its riders add a boarding, US$ */
  lines: Map<string, { tph: number[]; board: number[]; use: number }>;
  /** per perceived minute added to every rail trip: the share of rail trips lost (negative) */
  perMinute: number;
  /** fare income a trip, US$ */
  farePerTrip: number;
}

/** A line's running cost a weekday, US$, from the rates the clock charges (`LineInput.runCost`; 0 while it is not
 * running), at its countries' prices (T-2669). `held`: a demand result's rates in place of the line's now. A full 24
 * hours always includes each period exactly once. Splitting at the current time makes rounding drift as the clock runs,
 * invalidating otherwise unchanged list rows. */
export function lineRunningADay(l: LineInput, held?: readonly number[]): number {
  return weekdayCost(held ?? l.runCost, lineRunFactor(l.num));
}

/** The network's running cost a weekday, US$: its lines' added up. */
export const runningADay = (w: WorldView): number => w.save.lines.reduce((a, l) => a + lineRunningADay(l), 0);

/** What a line's trains pay towards the track's upkeep a weekday, US$ (`wearShare`), at its countries' upkeep prices, as the
 * clock charges it; 0 while it is not running. On top of the flat upkeep, which has none of it. */
export const lineWearADay = (l: LineInput, st: LineStats | undefined): number =>
  st ? weekdayCost(l.runCost, lineUpkeepFactor(l.num)) * wearShare(st.type, st.cars, st.saving) : 0;
/** The network's: its lines' added up. */
const wearADay = (w: WorldView): number => w.save.lines.reduce((a, l) => a + lineWearADay(l, w.lineStats[l.id]), 0);

/** The network's profit a day, US$: one kind of day's fare income (`inc`) minus the running cost and the upkeep, leaving
 * out new trains, construction and the loan (as Cities' `net`). The edit note's profit and, on the weekday's income, the
 * profit leaderboard's figure (T-3879). */
export function dayProfit(w: WorldView, inc: Income, m: MoneyState): number {
  return aDay(inc.perHour) - runningADay(w) - m.upkeep.total * 1e6 - wearADay(w) - aDay(inc.use);
}

/** T-3885: `dayProfit` by region (a zone id; "" outside every zone), US$, split as the region ledgers are
 * (regionMoney.ts): each running line's fares by its fare shares, its running cost and its trains' upkeep by its route km, its riders' upkeep by
 * where they board, and the flat upkeep by where the track and stations are. Adds up to `dayProfit`. */
export function dayProfitByRegion(w: WorldView, inc: Income, m: MoneyState): Map<string, number> {
  const out = new Map<string, number>();
  const add = (k: string, v: number) => out.set(k, (out.get(k) ?? 0) + v);
  const shares = lineShares.peek();
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    if (!st || st.status !== "running") continue;
    const sh = shares.get(l.num);
    const lm = inc.lines.get(l.id), f = aDay(lm?.perHour), use = aDay(lm?.use);
    if (use) for (const [z, s] of sh?.ride.length ? sh.ride : [["", 1] as [string, number]]) add(z, -use * s);
    for (const [z, s] of sh?.fare.length ? sh.fare : [["", 1] as [string, number]]) add(z, f * s);
    const r = lineRunningADay(l) + lineWearADay(l, st);
    for (const [z, s] of sh?.run.length ? sh.run : [["", 1] as [string, number]]) add(z, -r * s);
  }
  const up = upkeepShares.peek(), upkeep = m.upkeep.total * 1e6;
  for (const [z, s] of up.length ? up : [["", 1] as [string, number]]) add(z, -upkeep * s);
  // what the splits leave over (fares of a line not running, rounding) is outside every zone
  let sum = 0;
  for (const v of out.values()) sum += v;
  add("", dayProfit(w, inc, m) - sum);
  return out;
}

/** The base from the settled demand `dv` and its income `inc`; fares are left out (sensitivity 0) where
 * demand carries no fare sensitivity. */
export function estimateBase(w: WorldView, dv: DemandView, inc: Income, m: MoneyState): EstimateBase {
  const lines: EstimateBase["lines"] = new Map();
  const byId = stopsById(w);
  let boardings = 0, minutes = 0;
  for (const l of w.save.lines) {
    const ld = dv.lines.get(l.id);
    if (!ld || w.lineStats[l.id]?.status !== "running") continue;
    const board = PERIODS.map((_, p) => { const b = ld.board?.[p]; let s = 0; if (b) for (let k = 0; k < b.length; k++) s += b[k]; return s; });
    const b = board.reduce((a, v) => a + v, 0);
    lines.set(l.id, { tph: ld.tph ?? l.tphP, board, use: b > 0 ? aDay(inc.lines.get(l.id)?.use) / b : 0 });
    // the minutes a curve dollar costs, by the country the line is in, as the solve's sensitivity weighed it
    const c = lineCountry(l.stops) ?? undefined;
    // T-3766: with fares by city, its first stop's city's
    const first = m.fares.byCity ? byId.get(l.stops[0]) : undefined;
    boardings += b;
    minutes += b * fareWeight(c) * fareScale(c, faresIn(m.fares, first ? stationCity(first) : null).scales);
  }
  const fares = aDay(inc.perHour);
  const rail = dv.railTripsPerDay, local = dv.fareSense?.local ?? 0;
  const perMinute = boardings > 0 && rail > 0 && Number.isFinite(local) ? local / (minutes / boardings) / rail : 0;
  return { running: runningADay(w), wear: wearADay(w), lines, perMinute, farePerTrip: rail > 0 ? fares / rail : 0 };
}

export interface ProfitEstimate {
  /** running cost a day, US$, added (negative: saved) */
  running: number;
  /** fare income a day, US$, added */
  fares: number;
  /** upkeep a day, US$, added by the trains run and the riders boarding and disembarking */
  upkeep: number;
}

/** The change against `b` with the network as `w` has it now. */
export function estimateChange(b: EstimateBase, w: WorldView): ProfitEstimate {
  let trips = 0, upkeep = 0;
  for (const l of w.save.lines) {
    const was = b.lines.get(l.id);
    if (!was || w.lineStats[l.id]?.status !== "running") continue;
    const now = l.tphP;
    for (let p = 0; p < PERIODS.length; p++) {
      const t0 = was.tph[p], t1 = now[p];
      if (!(t0 > 0) || t1 === t0 || !(was.board[p] > 0)) continue;
      // a line with no trains left loses all its riders
      const more = was.board[p] * (t1 > 0 ? Math.exp(b.perMinute * 0.5 * (60 / t1 - 60 / t0)) - 1 : -1);
      trips += more;
      upkeep += more * was.use;
    }
  }
  return { running: runningADay(w) - b.running, fares: trips * b.farePerTrip, upkeep: upkeep + wearADay(w) - b.wear };
}
