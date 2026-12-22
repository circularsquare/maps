// docs/zones.md "Totals by purpose". On a weekend, trips with no way and each place's outings follow their own purposes.
import type { DayInput, DayResult } from "./demandSums";

(globalThis as { location?: unknown }).location ??= { search: "", hash: "" };
const { dayViews } = await import("./demandSums");
const { DEMAND_DAYS } = await import("../game/days");
const { PURPOSE_KEYS } = await import("../game/purposeTable");
const { PERIODS } = await import("../game/periods");

const FACTOR: Record<string, number> = { work: 0.3, school: 0.1, errands: 1.5 };
const dayTable = DEMAND_DAYS.flatMap((day) => PURPOSE_KEYS.flatMap((key) => PERIODS.map(() => (day === 0 ? 1 : FACTOR[key] ?? 1))));
const at = (key: string) => PURPOSE_KEYS.findIndex((k) => k === key);
const rowsOf = (rows: Record<string, number[]>) => PURPOSE_KEYS.flatMap((key) => rows[key] ?? [0, 0, 0, 0]);
const summaryOf = (rows: number[]) => { const s = new Array(14).fill(0); rows.forEach((v, i) => { s[[1, 2, 3, 13][i % 4]] += v; }); return s; };

const pupils = rowsOf({ work: [900, 90, 9, 0], school: [100, 0, 0, 100] }), shoppers = rowsOf({ work: [900, 90, 9, 0], errands: [100, 0, 0, 100] });
const market = rowsOf({ work: [50, 5, 0, 0], school: [40, 4, 8, 0], errands: [60, 6, 12, 0] });
const none = new Float32Array(0);
const res = {
  summary: [3, 0, 0, 0, 0, 0], citySummary: { pupils: summaryOf(pupils), shoppers: summaryOf(shoppers) }, cityParts: { pupils, shoppers }, intercitySummary: summaryOf(market), intercityParts: market,
  everydayPlaces: [0, at("school"), 40, 4, 8, 20, 1, at("errands"), 60, 6, 12, 30], seg: none, board: none, alight: none, loadOfCrush: none, parts: { keys: PURPOSE_KEYS, seg: none, board: none, alight: none },
} as unknown as DayResult;
const input: DayInput = { version: 1, round: 3, final: false, layout: [], res: [res], dayTable, peakHourFactor: [1], solved: ["pupils", "shoppers"] as unknown as DayInput["solved"], places: 2, days: DEMAND_DAYS, noCorridors: true };

function same(got: number[], want: number[], what: string) {
  if (got.length !== want.length || got.some((v, i) => Math.abs(v - want[i]) > 1e-9 * Math.max(1, want[i]))) throw new Error(`${what}: ${got} where ${want} are due`);
}
dayViews(input).forEach(({ cities, intercity }, i) => {
  const f = (key: string) => (DEMAND_DAYS[i] === 0 ? 1 : FACTOR[key]), day = `day ${DEMAND_DAYS[i]}`;
  const noWay = [...cities.values()].map((v) => (v.split.none! * v.tripsPerDay) / 100);
  same(noWay, [100 * f("school"), 100 * f("errands")], `${day}, trips with no way`);
  same(intercity.everyday!, [0, ...[40, 4, 8, 20].map((v) => v * f("school")), 1, ...[60, 6, 12, 30].map((v) => v * f("errands"))], `${day}, outings by place`);
  same([intercity.tripsPerDay - intercity.commuteTripsPerDay!], [intercity.everyday![1] + intercity.everyday![6]], `${day}, the market's outings`);
});
