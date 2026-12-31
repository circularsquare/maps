// What a line's trains cost to run: a weekday, and an hour of its timetable on its own calendar. The network's
// running cost is the sum of its lines' hours, so no total can count a day another way than its lines do. Plain
// functions: the clock worker imports them.

import type { DayRow } from "./holidayCalendar";
import { lagged } from "./moneyTiming";
import { PERIOD_HOURS, PERIODS } from "./periods";
import { TRAIN_TYPES } from "./trackSpecs";
import type { TrainType } from "./trainTypes";

/** A line's running cost a weekday, US$: its weekday rates (`LineInput.runCost`) over each period's hours, at its
 * countries' prices (`factor`, `runFactorOf`). */
export const weekdayCost = (rates: readonly number[], factor: number): number => rates.reduce((a, v, p) => a + v * PERIOD_HOURS[p], 0) * factor;

/** What a line's trains pay towards the track's upkeep over their running cost, both at world prices: a train-km's
 * (`wearTrainKm`) over what a train-km of `cars` cars (the ones it runs) costs. 0 for a bus or a boat, whose `type` is none. */
export function wearShare(type: TrainType | undefined, cars: number, saving = 0): number {
  if (!type) return 0;
  const s = TRAIN_TYPES[type];
  // A lower speed limit reduces running cost but leaves wear per train-km unchanged.
  return s.wearTrainKm / ((s.runTrainKm + cars * s.runCarKm) * (1 - saving));
}

/** A line's running cost, or several lines' of one local time and calendar added up (`byCalendar`), US$M. */
export interface HourlyCost {
  /** seconds its local time runs ahead of the clock */
  shift: number;
  /** per hour by period on weekdays, then on weekends (`TrackApi.line_run_rates`) */
  run: number[];
  /** the kind of each local day, by its country's holidays (`rowOfIn`) */
  rowOf: (day: number) => DayRow;
}

/** Running cost over the clock hour starting at `t`, US$M. T-835: trains run from half a run before their period to
 * half a run into it (`lag`: a run, s). */
export const costHour = (c: HourlyCost, t: number, lag: number): number => lagged((r, p) => c.run[r * PERIODS.length + p], null, t + c.shift, lag, lag / 2, c.rowOf);

/** The lines' costs added up per local time and calendar: `costHour` over these adds up to the lines' own, for sums over
 * a long time (`rowOfIn` gives a country's lines one function). */
export function byCalendar(lines: readonly HourlyCost[]): HourlyCost[] {
  const out: HourlyCost[] = [];
  for (const c of lines) {
    const g = out.find((x) => x.shift === c.shift && x.rowOf === c.rowOf);
    if (!g) { out.push({ shift: c.shift, run: [...c.run], rowOf: c.rowOf }); continue; }
    c.run.forEach((v, k) => { g.run[k] += v; });
  }
  return out;
}
