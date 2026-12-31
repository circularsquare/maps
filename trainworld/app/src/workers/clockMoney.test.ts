// docs/track-and-service.md "Station upkeep by riders": what the clock charges for upkeep over a day is the
// flat part plus what the lines' riders and ("Track upkeep by trains") their trains add, and a load whose clock is behind its ledgers gives back what they hold.
// Run with: npm run test:ts --prefix trainworld/app src/workers/clockMoney.test.ts
import type { TrackApi } from "../wasm/track/sim";

import "../game/testBrowser";

const { PERIOD_HOURS } = await import("../game/periods");
const { DAY_KINDS } = await import("../game/days");
const { cs } = await import("./clockState");
const { saves } = await import("./slots");
const { ledgerDays, ledgerRegions, replaceLedgers } = await import("./ledgerStore");
const { LINE_COL, LINE_INFO_STRIDE } = await import("./infoRows");
const { trainTypeCode } = await import("../game/trainTypes");
const { loadLineDays, savedLineDays, settle, unsettleAfter } = await import("./clockMoney");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}
const near = (a: number, b: number) => Math.abs(a - b) < 1e-9;

const FLAT = 24, LINE = 7, BUS = 8, DAY0 = 10 * 86400;
// a line set to 4 cars that runs 8, $24 a train-km, and a bus line, each US$2M a game hour all day
const HOUR = 2, RUN = 2 * 24 * HOUR;
const info = new Float64Array(2 * LINE_INFO_STRIDE);
[LINE, BUS].forEach((id, k) => {
  info[k * LINE_INFO_STRIDE] = id;
  info[k * LINE_INFO_STRIDE + LINE_COL.running] = 1;
  info[k * LINE_INFO_STRIDE + LINE_COL.cars] = 4;
  info[k * LINE_INFO_STRIDE + LINE_COL.carsFit] = 8;
});
let cash = 0;
cs.api = {
  cash: () => cash,
  set_cash: (v: number) => { cash = v; },
  upkeep: () => [FLAT],
  lines_info: () => info,
  line_type: (id: number) => (id === LINE ? trainTypeCode("train") : 255),
  line_run_rates: (id: number) => new Float64Array(2 * PERIOD_HOURS.length).fill(HOUR * 1e6 * (id === LINE ? 1 - info[LINE_COL.saving] : 1)),
  line_shift: () => 0,
} as unknown as TrackApi;
saves.initDone = true;
const everyDay = (per: number[]) => DAY_KINDS.map(() => per);
const perDay = (per: number[]) => per.reduce((s, v, p) => s + v * PERIOD_HOURS[p], 0);
const fares = [1, 3, 2, 3, 1], riders = [0.1, 0.5, 0.25, 0.4, 0.05];
cs.lineShares.set(LINE, { fare: [["a", 1]], ride: [["a", 0.25], ["b", 0.75]], run: [["a", 1]] });
cs.upkeep = [["a", 1]];
const to = (t: number) => { cs.clk = { ...cs.clk, t }; settle(); return cash; };

// of a train-km's $24 of running cost, $0.50 more is the track's
const wear = 24 * HOUR * 0.5 / 24;
cs.lineIncome = new Map([[LINE, everyDay(fares)]]);
cs.lineUse = new Map([[LINE, everyDay(riders)]]);
replaceLedgers([], [], new Map());
loadLineDays({}, 0);
cs.settledT = DAY0;
cs.partHour = DAY0 / 3600;
cs.partFare = cs.partCost = 0;

to(DAY0 + 86400);
const day = ledgerDays().find((d) => d.day === 10)!;
assert(near(day.upkeep!, FLAT + wear + perDay(riders)), `a day's upkeep is ${day.upkeep}, want ${FLAT + wear + perDay(riders)}`);
assert(near(day.running, RUN), `a day's running cost is ${day.running}, want ${RUN}`);
assert(near(cash, perDay(fares) - RUN - day.upkeep!), `the cash moved by ${cash}`);
const region = (z: string) => ledgerRegions().get(z)?.days.find((d) => d.day === 10)?.upkeep ?? 0;
assert(near(region("a"), FLAT + wear + 0.25 * perDay(riders)) && near(region("b"), 0.75 * perDay(riders)), `by region ${region("a")}, ${region("b")}`);
assert(near(savedLineDays()[LINE][2], RUN / 2), "a line's own day keeps its running cost alone");

// the ledgers run on from 20:00 to 05:30 the day after; a load at 19:59:59 gives all of it back
const at = DAY0 + 86400 + 20 * 3600, end = DAY0 + 2 * 86400 + 5.5 * 3600;
const before = to(at), after = to(end), back = unsettleAfter(at - 1);
// (the running cost counts the clock's own second too)
const want = before - after + RUN / 86400;
assert(near(back, want), `a load gives back ${back}, want ${want}`);
info[LINE_COL.saving] = 0.1;
to(DAY0 + 4 * 86400);
const limited = ledgerDays().find((d) => d.day === 13)!;
assert(near(limited.running, RUN * 0.95), "only the train line saves 10%");
assert(near(limited.upkeep!, day.upkeep!), "the speed limit leaves the clock's upkeep unchanged");

// "Fares and the ledgers": what runs or stands in a city whose data is missing neither pays nor earns
{
  info[LINE_COL.saving] = 0;
  cs.lineIncome = new Map([[LINE, everyDay(fares)], [BUS, everyDay(fares)]]);
  cs.lineUse = new Map([[LINE, everyDay(riders)], [BUS, everyDay(riders)]]);
  cs.lineShares = new Map([
    [LINE, { fare: [["a", 0.75], ["gone", 0.25]], ride: [["gone", 1]], run: [["a", 0.5], ["gone", 0.5]] }],
    [BUS, { fare: [["gone", 1]], ride: [["gone", 1]], run: [["gone", 1]] }],
  ]);
  cs.upkeep = [["a", 0.75], ["gone", 0.25]];
  let from = DAY0 + 10 * 86400;
  /** a day with these cities missing: its ledger, the cash it moved, and a region's entry */
  const dayWith = (...missing: string[]) => {
    cs.missing = new Set(missing);
    replaceLedgers([], [], new Map());
    loadLineDays({}, 0);
    cs.settledT = from;
    cs.partHour = from / 3600;
    cs.partFare = cs.partCost = 0;
    const was = cash;
    to(from += 86400);
    const n = from / 86400 - 1, of = (z: string) => ledgerRegions().get(z)?.days.find((d) => d.day === n);
    return { net: ledgerDays().find((d) => d.day === n)!, moved: cash - was, a: of("a"), gone: of("gone"), lines: savedLineDays() };
  };
  const whole = dayWith(), use = perDay(riders), fare = perDay(fares);
  assert(near(whole.net.running, RUN) && near(whole.net.upkeep!, FLAT + wear + 2 * use) && near(whole.net.fares, 2 * fare), "with nothing missing all of it counts");
  assert(near(whole.gone!.running, 0.75 * RUN) && near(whole.gone!.upkeep!, 0.25 * FLAT + wear / 2 + 2 * use) && near(whole.gone!.fares, 1.25 * fare), "each city's own part");
  const part = dayWith("gone");
  assert(near(part.net.running, RUN / 4) && near(part.lines[LINE][2], RUN / 4) && !part.lines[BUS], "a line half there pays half its running cost, one wholly there none");
  assert(near(part.net.upkeep!, 0.75 * FLAT + wear / 2 + use / 2), "the flat upkeep there and the trains' and riders' parts are left out");
  assert(near(part.net.fares, fare / 2) && near(part.lines[LINE][1], fare / 2), "a line half there earns half its fares, one wholly there none");
  assert(near(part.moved, part.net.fares - part.net.running - part.net.upkeep!), "the cash follows the ledger");
  assert(!part.gone && near(part.a!.fares, part.net.fares) && near(part.a!.running, part.net.running) && near(part.a!.upkeep!, part.net.upkeep!), "the missing city has no entry, the other has all that counts");
  const none = dayWith("a", "gone");
  assert(near(none.moved, 0) && near(none.net.fares, 0) && near(none.net.running, 0) && near(none.net.upkeep!, 0), "with every city missing the cash holds still");
  const back = dayWith("elsewhere");
  assert(back.moved === whole.moved && back.net.running === whole.net.running, "a city the network has nothing in changes nothing");
}
console.log("clockMoney.test: ok");
