// docs/track-and-service.md "Station upkeep by riders": what the clock charges for upkeep over a day is the
// flat part plus what the lines' riders add, and a load whose clock is behind its ledgers gives back what they hold (under
// the published rules, the flat part worked out again over the same time).
// Run with: npm run test:ts --prefix trainworld/app src/workers/clockMoney.test.ts
import type { TrackApi } from "../wasm/track/sim";

import "../game/testBrowser";

const { PERIOD_HOURS } = await import("../game/periods");
const { DAY_KINDS } = await import("../game/days");
const { setChannel } = await import("../game/trackBuild");
const { cs } = await import("./clockState");
const { saves } = await import("./slots");
const { ledgerDays, ledgerRegions, replaceLedgers } = await import("./ledgerStore");
const { settle, unsettleAfter } = await import("./clockMoney");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;

const FLAT = 24, LINE = 7, DAY0 = 10 * 86400;
let cash = 0;
cs.api = {
  cash: () => cash,
  set_cash: (v: number) => { cash = v; },
  upkeep: () => [FLAT],
  lines_info: () => new Float64Array(0),
  line_shift: () => 0,
} as unknown as TrackApi;
saves.initDone = true;
const everyDay = (per: number[]) => DAY_KINDS.map(() => per);
const perDay = (per: number[]) => per.reduce((s, v, p) => s + v * PERIOD_HOURS[p], 0);
const fares = [1, 3, 2, 3, 1], riders = [0.1, 0.5, 0.25, 0.4, 0.05];
cs.lineShares.set(LINE, { fare: [["a", 1]], ride: [["a", 0.25], ["b", 0.75]], run: [["a", 1]] });
cs.upkeep = [["a", 1]];
const to = (t: number) => { cs.clk = { ...cs.clk, t }; settle(); return cash; };

for (const channel of ["live", "next"] as const) {
  setChannel(channel);
  const use = channel === "next" ? riders : riders.map(() => 0);
  cs.lineIncome = new Map([[LINE, everyDay(fares)]]);
  cs.lineUse = new Map([[LINE, everyDay(use)]]);
  replaceLedgers([], [], new Map());
  cash = 0;
  cs.settledT = DAY0;
  cs.partHour = DAY0 / 3600;
  cs.partFare = cs.partCost = 0;

  to(DAY0 + 86400);
  const day = ledgerDays().find((d) => d.day === 10)!;
  assert(near(day.upkeep!, FLAT + perDay(use)), `${channel}: a day's upkeep is ${day.upkeep}, want ${FLAT + perDay(use)}`);
  assert(near(cash, perDay(fares) - day.upkeep!), `${channel}: the cash moved by ${cash}`);
  const region = (z: string) => ledgerRegions().get(z)?.days.find((d) => d.day === 10)?.upkeep ?? 0;
  assert(near(region("a"), FLAT + 0.25 * perDay(use)) && near(region("b"), 0.75 * perDay(use)), `${channel}: by region ${region("a")}, ${region("b")}`);

  // the ledgers run on from 20:00 to 05:30 the day after; a load at 19:59:59 gives all of it back
  const at = DAY0 + 86400 + 20 * 3600, end = DAY0 + 2 * 86400 + 5.5 * 3600;
  const before = to(at), after = to(end), back = unsettleAfter(at - 1);
  // (the published rules count the clock's own second too)
  const want = before - after + (channel === "live" ? FLAT / 86400 : 0);
  assert(near(back, want), `${channel}: a load gives back ${back}, want ${want}`);
}
console.log("clockMoney.test: ok");
