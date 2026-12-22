// What a line's running costs: a km of its vehicles, and an hour of its timetable on its own calendar. The network's
// running cost is the sum of its lines' hours, so no total can count a day another way than its lines do. Plain
// functions: the clock worker imports them.

import { boatOf, boatRunKm, type Boat } from "./boats";
import { busRunKm, busSizeOf, type BusSize } from "./buses";
import type { DayRow } from "./holidayCalendar";
import { lagged, type PerHour } from "./moneyTiming";
import { PERIODS } from "./periods";
import type { MoneyState } from "../workers/protocol";

export type RunPrices = Pick<MoneyState, "runCostTrainKm" | "runCostCarKm" | "hsRunCostTrainKm" | "hsRunCostCarKm" | "runCostBusKm" | "runCostArtBusKm" | "runCostBoatKm" | "runCostSmallBoatKm" | "runCostLargeBoatKm" | "economy">;

/** Running cost of a km of a line's train, bus or boat, real US$ (sim `FLEET_ROWS`). */
export function runPerKm(m: Omit<RunPrices, "economy">, v: { fast?: boolean; bus?: { size?: BusSize; ferry?: { boat?: Boat } } }, cars: number): number {
  if (v.bus?.ferry) return boatRunKm(m, boatOf(v.bus));
  if (v.bus) return busRunKm(m, busSizeOf(v.bus));
  return v.fast ? m.hsRunCostTrainKm + cars * m.hsRunCostCarKm : m.runCostTrainKm + cars * m.runCostCarKm;
}

/** A line's running cost, or several lines' of one local time and calendar added up (`byCalendar`), US$M. */
export interface HourlyCost {
  /** seconds its local time runs ahead of the clock */
  shift: number;
  /** per hour by period on weekdays, then on weekends (`TrackApi.running_cost_period`) */
  run: number[];
  /** T-835: per kind of day and period, what a day adds by trains running to the period's own end before no service */
  tail: number[][];
  /** the kind of each local day, by its country's holidays (`rowOfIn`) */
  rowOf: (day: number) => DayRow;
}

/** Running cost over the clock hour starting at `t`, US$M. T-835: trains run from half a run before their period to
 * half a run into it (`lag`: a run, s). */
export const costHour = (c: HourlyCost, t: number, lag: number): number => lagged(((r, p) =>
  c.run[r * PERIODS.length + p] + c.tail[r][p] / (PERIODS[p].to - PERIODS[p].from)) as PerHour, null, t + c.shift, lag, lag / 2, c.rowOf);

/** The lines' costs added up per local time and calendar: `costHour` over these adds up to the lines' own, for sums over
 * a long time (`rowOfIn` gives a country's lines one function). */
export function byCalendar(lines: readonly HourlyCost[]): HourlyCost[] {
  const out: HourlyCost[] = [];
  for (const c of lines) {
    const g = out.find((x) => x.shift === c.shift && x.rowOf === c.rowOf);
    if (!g) { out.push({ shift: c.shift, run: [...c.run], tail: c.tail.map((row) => [...row]), rowOf: c.rowOf }); continue; }
    c.run.forEach((v, k) => { g.run[k] += v; });
    c.tail.forEach((row, r) => row.forEach((v, p) => { g.tail[r][p] += v; }));
  }
  return out;
}
