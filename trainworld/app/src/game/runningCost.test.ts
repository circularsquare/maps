// A line's running cost on its country's holiday, and the lines' costs against the same added up per calendar.
// docs/track-and-service.md "Fares and the ledgers"
// Run with: npm run test:ts --prefix trainworld/app src/game/runningCost.test.ts
import { rowOfDay, rowOfIn, type HolidayData } from "./holidayCalendar";
import { dayOfYear, newYearWeekday } from "./days";
import { PERIODS } from "./periods";
import { byCalendar, costHour, runPerKm, type HourlyCost, type RunPrices } from "./runningCost";

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const near = (a: number, b: number) => Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a), Math.abs(b));

// a Wednesday-like day (weekday, weekdays either side) that is a holiday in AA only
let day = 700;
while ([-1, 0, 1].some((d) => rowOfDay(day + d) !== 0)) day++;
const holidays: HolidayData = {
  names: ["Holiday"],
  countries: { AA: { [String(newYearWeekday(day))]: [[dayOfYear(day), 0]] }, BB: {} },
};
const LAG = 1800;
// weekend trains cost half the weekday's
const line = (country: string | null, shift: number, perHour: number): HourlyCost => ({
  shift, rowOf: rowOfIn(holidays, country),
  run: [...PERIODS.map(() => perHour), ...PERIODS.map(() => perHour / 2)],
  tail: [PERIODS.map((_, p) => (p === 0 ? perHour : 0)), PERIODS.map(() => 0)],
});
const lines = [line("AA", 0, 1), line("AA", 0, 3), line("AA", 3600, 5), line("BB", 0, 7), line(null, 0, 11)];
const dayCost = (c: HourlyCost, d: number) => { let s = 0; for (let h = 0; h < 24; h++) s += costHour(c, (d * 24 + h) * 3600, LAG); return s; };

assert(dayCost(lines[0], day) < 0.6 * dayCost(lines[0], day - 7), "a holiday runs the weekend's trains");
assert(near(dayCost(lines[3], day), dayCost(lines[3], day - 7)), "another country's holiday leaves a line's cost alone");

const groups = byCalendar(lines);
assert(groups.length === 4, `one group per local time and calendar, got ${groups.length}`);
for (const d of [day - 1, day, day + 1]) {
  const own = lines.reduce((s, c) => s + dayCost(c, d), 0), total = groups.reduce((s, c) => s + dayCost(c, d), 0);
  assert(near(own, total), `day ${d - day} from the holiday: the lines add up to ${own}, the total is ${total}`);
}
assert(lines[0].run[0] === 1, "adding up leaves the lines' own figures alone");

const m: RunPrices = { economy: 100, runCostTrainKm: 4, runCostCarKm: 2, hsRunCostTrainKm: 5, hsRunCostCarKm: 3, runCostBusKm: 6, runCostArtBusKm: 8, runCostBoatKm: 20, runCostSmallBoatKm: 10, runCostLargeBoatKm: 40 };
const rates = [runPerKm(m, {}, 8), runPerKm(m, { fast: true }, 8), runPerKm(m, { bus: {} }, 1), runPerKm(m, { bus: { size: 1 } }, 1), runPerKm(m, { bus: { ferry: {} } }, 1), runPerKm(m, { bus: { ferry: { boat: 2 } } }, 1)];
assert(rates.join() === "20,29,6,8,20,40", `each vehicle at its own rate: ${rates}`);

console.log("runningCost.test: ok");
