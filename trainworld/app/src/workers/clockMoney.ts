// Money and the ledger: the day and hour entries, regions, settling, and what the Money panel reads (T-2374).

import type { TrackApi } from "../wasm/track/sim";
import { PERIODS } from "../game/periods";
import { boardedBy, QUEUE_STRIDE, readBoardHour } from "../game/boarding";
import { loanDrain } from "../game/loan";
import { type KindOf } from "../game/moneyTiming";
import { byCalendar, costHour, wearShare, type HourlyCost } from "../game/runningCost";
import { trainTypeOf } from "../game/trainTypes";
import { lineRunFactorOf } from "../game/income";
import { upkeepFactorOver } from "../game/regionRules";
import { zoneCountry } from "../game/cities";
import type { Vehicle } from "../game/vehicle";
import { newDay, newHour, addEntry, type DayLedger, type HourLedger, type SaveHeader } from "./saveFile";
import type { MoneyBody, RegionNow, VehiclePurchase } from "./protocol";
import { dayEntry, entryIn, hourEntry, ledgerDays, ledgerHours, ledgerRegions, LEDGER_HOURS, regionEntries, replaceLedgers } from "./ledgerStore";
import { saves } from "./slots";
import { followUpState } from "./clockFollowUp";
import { game } from "./clockMain";
import { kept } from "./clockPanic";
import { moneyPost, postCfg } from "./clockPost";
import { workedInputs } from "./clockWorked";
import { copyOf, cs, dayShift, fareHour, gameNow, hourShape, kindOfLine, ledgerDay, mode, moneyNow, peakC, rideHour, rowOfLine, send, syncHolidays } from "./clockState";
import { LINE_COL, LINE_INFO_STRIDE } from "./infoRows";
import { sameNumbers } from "../same";

export { gameNow, moneyNow };

/** the cash and today's fares last sent in a "cash" message */
let sentCash = NaN, sentFares = NaN;

// ---------------------------------------------------------------- money (T-028)

/** T-1071: wall seconds after the clock a train count or headway edit takes effect: room for this
 * worker's own time on it, twice over, and the main thread's frame, so its new trips are on screen
 * before anything they change is drawn. */
export function serviceLeadS(): number {
  return Math.min(2, 0.25 + (2 * followUpState.serviceEditMs) / 1000);
}

/** T-4272: the trains bought once what answered edits owed was worked out (`TrackApi::take_trains_bought`: line and US$M
 * each, line -1 for none), on the ledger now: each line's in the regions its trains run in (`lineShares`), the rest in "".
 * A caller that says it itself (`handBack`) gets the purchase back: a construction, in its own notice so the two cannot
 * replace each other; a game just opened, once the player can see it. */
export function bookTrains(bought: ArrayLike<number>, handBack = false): VehiclePurchase | undefined {
  const vehicle = BOUGHT_VEHICLE[cs.api!.take_bought_vehicle()] ?? "train";
  if (!bought.length) return undefined;
  const d = dayEntry(ledgerDay(moneyNow())), e = hourEntry(Math.floor(moneyNow() / 3600));
  let cost = 0;
  for (let i = 0; i + 1 < bought.length; i += 2) {
    const v = bought[i + 1], shares = bought[i] >= 0 ? cs.lineShares.get(bought[i])?.run : undefined;
    cost += v;
    d.trains += v;
    e.trains += v;
    if (shares?.length) for (const [z, s] of shares) for (const x of regionEntries(z, d.day, e.hour)) x.trains += v * s;
    else for (const x of regionEntries("", d.day, e.hour)) x.trains += v;
  }
  if (cost <= 0) return undefined;
  if (handBack) return { cost, vehicle };
  send({ kind: "trainsBought", cost, vehicle });
  return undefined;
}
/** `TrackApi::take_bought_vehicle`'s codes */
const BOUGHT_VEHICLE: readonly (Vehicle | undefined)[] = [undefined, "train", "tram", "bus", "boat", "cabin"];

/** T-2787: each line's recent days of money, US$M: [day, fares, running cost] per day, oldest first,
 * the day now last. A forecast is not kept, these are what settling paid. Saved in `SaveHeader.lineDays`. */
export let lineDays = new Map<number, [number, number, number][]>();
/** Days kept per line: 30 closed days and the day now (T-3566: the line panel's chart is the Money tab's 30 days). */
const LINE_DAYS = 31;

function lineDayEntry(id: number, day: number): [number, number, number] {
  let l = lineDays.get(id);
  if (!l) lineDays.set(id, (l = []));
  let i = l.length;
  while (i > 0 && l[i - 1][0] > day) i--;
  if (i > 0 && l[i - 1][0] === day) return l[i - 1];
  const e: [number, number, number] = [day, 0, 0];
  l.splice(i, 0, e);
  if (l.length > LINE_DAYS) l.splice(0, l.length - LINE_DAYS);
  return e;
}

/** The lines' days as the save and the panels read them: per line id, [day, fares, running] flattened;
 * `round` keeps $100 (the charts cannot tell). */
export function savedLineDays(round = false): Record<string, number[]> {
  const r = (v: number) => (round ? Math.round(v * 1e4) / 1e4 : v);
  return Object.fromEntries([...lineDays].filter(([, l]) => l.length).map(([id, l]) => [id, l.flatMap(([d, f, c]) => [d, r(f), r(c)])]));
}

/** T-4764: a recovery's model numbers its lines densely (`ids`: old id to new); each line's days follow, a gone line's go */
export function renumberLineDays(ids: ReadonlyMap<string, string>) {
  lineDays = new Map([...lineDays].flatMap(([id, l]) => { const to = ids.get(String(id)); return to === undefined ? [] : [[Number(to), l] as const]; }));
}

/** Days after `last` are the ones settling pays again on a load. */
export function loadLineDays(saved: SaveHeader["lineDays"], last: number) {
  lineDays = new Map();
  for (const [id, v] of Object.entries(saved ?? {})) {
    const l: [number, number, number][] = [];
    for (let i = 0; i + 2 < v.length; i += 3) if (v[i] <= last) l.push([v[i], v[i + 1], v[i + 2]]);
    if (l.length) lineDays.set(Number(id), l.slice(-LINE_DAYS));
  }
  dropOldLineDays(last);
}

/** A line's days older than the month kept go, also those of a line that has made none since (T-3771). */
function dropOldLineDays(today: number) {
  for (const [id, l] of lineDays) {
    const n = l.findIndex((e) => e[0] > today - LINE_DAYS);
    if (n === 0) continue;
    if (n < 0) lineDays.delete(id);
    else l.splice(0, n);
  }
}

/** T-531: every region's today and this hour that has an entry today. */
function regionNow(): RegionNow {
  const day = ledgerDay(moneyNow()), hour = Math.floor(moneyNow() / 3600), out: RegionNow = {};
  for (const [k, r] of ledgerRegions()) {
    const d = r.days[r.days.length - 1], h = r.hours[r.hours.length - 1];
    if (d?.day === day) out[k] = { today: { ...d }, hour: h?.hour === hour ? { ...h } : newHour(hour) };
  }
  return out;
}

/** What of a sum split by `shares` counts: nothing in the cities whose data is missing (`cs.missing`). `part`: how much of
 * the whole that is, split by `shares`. A line's fares count by the `part` of its running cost: were they paid in full, a
 * player would gain by blocking a city's file. */
function charged(shares: [string, number][]): { shares: [string, number][]; part: number } {
  if (!cs.missing.size || !shares.some(([z]) => cs.missing.has(z))) return { shares, part: 1 };
  const left = shares.filter(([z]) => !cs.missing.has(z)), part = left.reduce((s, [, v]) => s + v, 0);
  return part > 0 ? { shares: left.map(([z, v]) => [z, v / part]), part } : { shares: [], part: 0 };
}

/** T-531: the running lines' money for settling: each line's fare income tables and its running cost, with its local
 * time and calendar; `part`: how much of its fares and riders' upkeep counts (`charged`); `wear`: what its trains pay towards the track's upkeep over that running cost, each at its own prices. */
function regionLines() {
  const a = cs.api!, li = a.lines_info();
  const costs: (HourlyCost & { id: number; shares: [string, number][]; wear: number })[] = [];
  for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) {
    if (li[i + LINE_COL.running] !== 1) continue;
    const id = li[i], { shares, part } = charged(cs.lineShares.get(id)?.run ?? []);
    if (!part) continue;
    const type = trainTypeOf(a.line_type(id)), f = lineRunFactorOf(type, shares, zoneCountry);
    // as the page's `lineWearADay`: the running cost at world prices times this share, at upkeep's prices
    const wear = wearShare(type, li[i + LINE_COL.carsFit] || li[i + LINE_COL.cars], li[i + LINE_COL.saving]) * upkeepFactorOver(shares) / f;
    costs.push({ id, shift: a.line_shift(id), run: Array.from(a.line_run_rates(id), (v) => v * (f * part / 1e6)), rowOf: rowOfLine(id), shares, wear });
  }
  const paid = [...cs.lineIncome].map(([id, fares]) => {
    const sh = cs.lineShares.get(id), { shares, part } = charged(sh?.run ?? []);
    // (a line whose fares are all from the missing cities books what it keeps where its trains run)
    const at = (of: [string, number][]) => { const left = charged(of); return left.part ? left.shares : shares; };
    return { id, part, shift: a.line_shift(id), kindOf: kindOfLine(id), fares, rides: cs.lineRides.get(id), use: cs.lineUse.get(id), fareShares: at(sh?.fare ?? []), rideShares: sh?.ride ?? [], useShares: at(sh?.ride ?? []) };
  });
  return { costs, paid };
}

/** T-531: an hour's fares (US$M), running cost (US$M), train rides (T-565), riders' upkeep (US$M, by where they board) and
 * trains' upkeep (US$M, by where they run) in each region, from each line's own (`fares`, `rides` and `uses` in `rl.paid`'s
 * order, `costs` and `wears` in `rl.costs`'). A line not yet placed counts under "". */
function regionHour(rl: ReturnType<typeof regionLines>, fares: number[], rides: number[], uses: number[], costs: number[], wears: number[]): Map<string, [number, number, number, number, number]> {
  const out = new Map<string, [number, number, number, number, number]>();
  const spread = (shares: [string, number][], v: number, k: 0 | 1 | 2 | 3 | 4) => {
    if (!v) return;
    for (const [z, s] of shares.length ? shares : [["", 1] as [string, number]]) {
      let e = out.get(z);
      if (!e) out.set(z, (e = [0, 0, 0, 0, 0]));
      e[k] += v * s;
    }
  };
  rl.paid.forEach((l, i) => { spread(l.fareShares, fares[i], 0); spread(l.rideShares, rides[i], 2); spread(l.useShares, uses[i], 3); });
  rl.costs.forEach((c, i) => { spread(c.shares, costs[i], 1); spread(c.shares, wears[i], 4); });
  return out;
}

/** An entry as the save keeps it (T-567): money to the dollar and rides to a tenth, which the
 * charts cannot tell from the full figures and which gzips to about 60% of them. */
export function rounded<T extends object>(e: T): T {
  const out: Record<string, number> = { ...e } as Record<string, number>;
  for (const k of ["fares", "running", "upkeep", "loan", "trains", "build"]) if (typeof out[k] === "number") out[k] = Math.round(out[k] * 1e6) / 1e6;
  if (typeof out.rides === "number") out.rides = Math.round(out.rides * 10) / 10;
  if (typeof out.points === "number") out.points = Math.round(out.points);
  return out as T;
}

/** A load settles again from the save's clock, so what the loaded ledgers hold after it leaves them
 * and its net comes back into the cash; edits' charges stay, on the clock's day and hour. Such
 * entries come from a clock pulled back (T-488, minutes) or, before T-715, a clock of the game open
 * before (up to a year of running costs with no fares, charged again by each such load). The running
 * cost is worked out again on the loaded network up to where the hour ledger ends, times the whole
 * days kept over the same worked out again; the upkeep is what those entries hold, as the fares are, since its riders'
 * part does not drain evenly and its trains' part follows the hour. Returns US$M. */
export function unsettleAfter(clockT: number): number {
  const D = ledgerDay(clockT), H = Math.floor(clockT / 3600);
  const netDays = ledgerDays(), netHours = ledgerHours();
  const last = netHours[netHours.length - 1];
  if (!last || last.hour <= H) return 0;
  const costs = byCalendar(regionLines().costs);
  const costAt = (h: number) => costs.reduce((s, c) => s + costHour(c, h * 3600, cs.moneyLag), 0);
  const replay = (from: number, to: number) => {
    let c = 0;
    for (let t = from; t < to;) {
      const h = Math.floor(t / 3600), e = Math.min(to, (h + 1) * 3600);
      c += costAt(h) * (e - t) / 3600;
      t = e;
    }
    return c;
  };
  const whole = netDays.filter((d) => d.day > D && d.day < ledgerDay(last.hour * 3600));
  const kept = whole.reduce((s, d) => s + d.running, 0), again = whole.reduce((s, d) => s + replay(d.day * 86400 - dayShift, (d.day + 1) * 86400 - dayShift), 0);
  const times = kept > 0 && again > 0 ? kept / again : 1;
  const full = costAt(last.hour) * times;
  const end = last.hour * 3600 + 3600 * (full > 0 ? Math.min(1, last.running / full) : 1);
  const back = times * replay(Math.max(clockT, end - 86400 * 366), end); // settle's year at most
  const trim = (days: readonly DayLedger[], hours: readonly HourLedger[]) => {
    const later = days.filter((d) => d.day > D), laterH = hours.filter((e) => e.hour > H);
    const today = laterH.filter((e) => ledgerDay(e.hour * 3600) === D);
    const fares = [...later, ...today].reduce((s, e) => s + e.fares, 0), upkeep = [...later, ...today].reduce((s, e) => s + (e.upkeep ?? 0), 0);
    const keep = { days: days.filter((d) => d.day <= D), hours: hours.filter((e) => e.hour <= H) };
    const d = keep.days.find((x) => x.day === D);
    if (d) for (const e of today) addEntry(d, e, -1);
    const carry = <T extends DayLedger | HourLedger>(list: T[], from: T[], at: (e: T) => number, key: number, make: () => T, cap: number) => {
      const trains = from.reduce((s, e) => s + e.trains, 0), build = from.reduce((s, e) => s + e.build, 0);
      if (trains || build) { const e = entryIn(list, at, key, make, cap); e.trains += trains; e.build += build; }
    };
    carry(keep.days, later, (x) => x.day, D, () => newDay(D), Infinity);
    carry(keep.hours, laterH, (x) => x.hour, H, () => newHour(H), LEDGER_HOURS);
    return { ...keep, fares, upkeep };
  };
  const net = trim(netDays, netHours);
  const nextRegions = new Map<string, { days: DayLedger[]; hours: HourLedger[] }>();
  for (const [k, r] of ledgerRegions()) { const t = trim(r.days, r.hours); nextRegions.set(k, { days: t.days, hours: t.hours }); }
  replaceLedgers(net.days, net.hours, nextRegions);
  return back + net.upkeep - net.fares;
}

/** The network's flat upkeep a game day, US$M: the track model's, which knows no countries, at its countries' prices. */
const upkeepPerDay = (): number => (cs.api?.upkeep()[0] ?? 0) * cs.upkeepFactor;
/** T-867: the flat upkeep charged, US$M a game hour: it drains evenly through the day, trains or none. */
const upkeepPerHour = (): number => upkeepPerDay() / 24;

export function moneyState(): MoneyBody {
  const a = cs.api!;
  dayEntry(ledgerDay(moneyNow()));
  hourEntry(Math.floor(moneyNow() / 3600));
  return {
    cash: a.cash(),
    dayShift,
    mode,
    ...(copyOf ? { copy: true } : {}),
    inputs: workedInputs(),
    ...(cs.modded?.length ? { modded: cs.modded } : {}),
    ...(Object.keys(cs.borders).length ? { borders: { ...cs.borders } } : {}),
    game,
    fleets: Array.from(a.fleets()), fleetsNeeded: Array.from(a.fleet_needed()),
    ...cs.prices,
    upkeep: { total: upkeepPerDay() },
    loan: cs.loan && { ...cs.loan },
    fares: { ...cs.fares },
    lineDays: savedLineDays(),
    stars: Object.fromEntries(cs.stars),
    goals: Object.fromEntries(cs.goals),
    notes: Object.fromEntries(cs.lineNotes),
    ...(cs.guide ? { guide: cs.guide } : {}),
    ...(mode !== "sandbox" && cs.bought.size ? { bought: [...cs.bought] } : {}),
    ...(cs.achievements ? { achievements: Object.fromEntries(cs.achievements) } : {}),
  };
}

export function sendMoney() {
  const m = moneyState();
  const days = ledgerDays();
  sentCash = m.cash;
  sentFares = days[days.length - 1]?.fares ?? NaN;
  send({ kind: "money", ...moneyPost(m) });
}

/** T-284: the cash and today's ledger, if either moved since last sent. */
export function sendCash() {
  const cash = cs.api!.cash(), today = dayEntry(ledgerDay(moneyNow())), hour = hourEntry(Math.floor(moneyNow() / 3600));
  if (cash === sentCash && today.fares === sentFares) return;
  sentCash = cash;
  sentFares = today.fares;
  send({ kind: "cash", cash, today: { ...today }, hour: { ...hour }, regions: regionNow() });
}

/** A whole game is in the model: not one still opening or being rebuilt. */
export const canSettle = () => !!cs.api && saves.initDone && !cs.midLoad && !saves.rebuilding;

/** Fares in and running costs out up to the page's clock as last reported (T-284: to the game second, not the whole
 * hour). Never `gameNow()`, which runs on at the old speed while a pause or slow-down waits to be read: money paid past
 * the page's clock stands still until the clock gets there (T-5630). An
 * hour's fare (`fareHour`: the period's income shaped as the riders arrive, landing as rides end)
 * is paid as its trains pick up riders (`hourShape`), with the riders' upkeep, its running cost (`costHour`) and its trains' upkeep evenly; by the
 * hour's end both are paid in full. Returns whether an hour ended. */
export function settle(): boolean {
  if (!canSettle()) return false;
  const a = cs.api!, now = cs.clk.t;
  if (now - cs.settledT > 86400 * 366) { // a year at most in one go
    cs.settledT = Math.floor((now - 86400 * 366) / 3600) * 3600;
    cs.partHour = cs.settledT / 3600;
    cs.partFare = cs.partCost = 0;
  }
  if (now <= cs.settledT) return false;
  saves.dirty = true; // the date moved, whether or not money does
  // T-3851: with trips off the trains run empty, so nothing is settled: the clock moves past, cash and ledgers stay
  if (cs.moneyFrozen) {
    const ended = Math.floor(now / 3600) > Math.floor(cs.settledT / 3600);
    cs.settledT = now;
    cs.partHour = Math.floor(now / 3600); cs.partCost = 0; cs.partFare = 0;
    return ended;
  }
  const rl = regionLines(), sum = (v: number[]) => v.reduce((s, x) => s + x, 0);
  const { shares: upShares, part } = charged(cs.upkeep.length ? cs.upkeep : [["", 1]]), up = upkeepPerHour() * part;
  const pl = [...cs.linePoints].map(([id, regs]) => ({ shift: a.line_shift(id), kindOf: kindOfLine(id), regs }));
  let cash = a.cash(), ended = false;
  while (cs.settledT < now) {
    const h = Math.floor(cs.settledT / 3600);
    if (h !== cs.partHour) { cs.partHour = h; cs.partFare = cs.partCost = 0; }
    const t = h * 3600, end = Math.min(now, t + 3600), full = end >= t + 3600;
    // each line's once an hour, at its own local period and kind of day (T-309, T-872): the total paid, the regions and
    // the line's own days all add up from these
    const fares = rl.paid.map((l) => l.part * fareHour(l.fares, t + l.shift, l.kindOf)), fare = sum(fares);
    const lineRides = rl.paid.map((l) => rideHour(l.rides, t + l.shift, l.kindOf)), rides = sum(lineRides);
    const uses = rl.paid.map((l) => l.part * fareHour(l.use, t + l.shift, l.kindOf)), use = sum(uses);
    const costs = rl.costs.map((c) => costHour(c, t, cs.moneyLag)), cost = sum(costs);
    const wears = costs.map((v, i) => v * rl.costs[i].wear), wear = sum(wears);
    const wf = full ? 1 : shareAt(h, end - t), wc = full ? 1 : (end - t) / 3600;
    const df = Math.max(0, wf - cs.partFare), dc = Math.max(0, wc - cs.partCost);
    cs.partFare = Math.max(cs.partFare, wf);
    cs.partCost = Math.max(cs.partCost, wc);
    const owed = cs.loan ? loanDrain(cs.loan, dc / 24) : 0;
    if (cs.loan && cs.loan.days <= 0) cs.loan = null;
    cash += fare * df - (cost + up + wear) * dc - owed - use * df;
    const d = dayEntry(ledgerDay(t));
    d.fares += fare * df;
    d.running += cost * dc;
    d.upkeep = (d.upkeep ?? 0) + (up + wear) * dc + use * df;
    d.rides = (d.rides ?? 0) + rides * df;
    const e = hourEntry(h);
    e.fares += fare * df;
    e.running += cost * dc;
    e.upkeep = (e.upkeep ?? 0) + (up + wear) * dc + use * df;
    e.rides = (e.rides ?? 0) + rides * df;
    if (owed > 0) {
      d.loan = (d.loan ?? 0) + owed;
      e.loan = (e.loan ?? 0) + owed;
    }
    for (const [z, [f, c, n, u, w]] of regionHour(rl, fares, lineRides, uses, costs, wears)) {
      for (const r of regionEntries(z, d.day, h)) { r.fares += f * df; r.running += c * dc; r.rides = (r.rides ?? 0) + n * df; if (u || w) r.upkeep = (r.upkeep ?? 0) + u * df + w * dc; }
    }
    if (d.day > ledgerDay(now) - LINE_DAYS) { // T-2787: each line's own, for its panel's history
      rl.paid.forEach((l, i) => { const v = fares[i] * df; if (v) lineDayEntry(l.id, d.day)[1] += v; });
      rl.costs.forEach((c, i) => { const v = costs[i] * dc; if (v) lineDayEntry(c.id, d.day)[2] += v; });
    }
    if (up * dc > 0) for (const [z, s] of upShares) {
      for (const r of regionEntries(z, d.day, h)) r.upkeep = (r.upkeep ?? 0) + up * dc * s;
    }
    // T-684: points land as fares do, each line's at its own local period and kind of day
    if (df > 0) for (const { shift, kindOf, regs } of pl) {
      for (const [z, per] of regs) {
        const v = fareHour(per, t + shift, kindOf) * df;
        if (!(v > 0)) continue;
        d.points = (d.points ?? 0) + v;
        e.points = (e.points ?? 0) + v;
        for (const r of regionEntries(z, d.day, h)) r.points = (r.points ?? 0) + v;
      }
    }
    cs.settledT = full ? t + 3600 : end;
    if (full) { ended = true; hourShape.delete(h); }
  }
  if (ended && lineDays.size) { // T-2787: a deleted line's days go with it
    dropOldLineDays(ledgerDay(now));
    const li = a.lines_info(), have = new Set<number>();
    for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) have.add(li[i]);
    for (const id of [...lineDays.keys()]) if (!have.has(id)) lineDays.delete(id);
  }
  a.set_cash(cash);
  if (kept) kept.cash = cash;
  return ended;
}

/** the line's load by hour that ends `line_periods` (T-2337; `HOURS` in game/today.ts, which a worker doesn't import) */
const HOURS = 24;
/** T-1677, T-2236: the per-period crowding numbers (the first `PERIODS * PERIOD_STRIDE` of
 * `line_periods`), the busiest hour's load per period and stretch, and the load by hour (T-2337) of each line in
 * `lines`, each line's as its count of numbers and then them (none for a line with no account). */
export function linesPeriods(a: TrackApi, lines: number[], day: number): Float64Array {
  const P = PERIODS.length, block = P * 11;
  const per = lines.map((n) => {
    const v = a.line_periods(n, day);
    // T-4149: kept in the track model per line while its account stands
    if (postCfg.patchMode === "check" && !sameNumbers(v, a.line_periods_whole(n, day))) console.error(`T-4149 check: line ${n}'s periods read from the kept ones differ from a whole read`);
    // per period: 11 numbers, 2 per stop, 3 per stretch (stops - 1): 5 * stops + 8; then the 24 hours' loads (T-2337)
    const stops = ((v.length - HOURS) / P - 8) / 5, tail = Number.isInteger(stops) && stops > 1 ? P * (stops - 1) : 0;
    if (v.length < block + HOURS) return v;
    const out = new Float64Array(block + tail + HOURS);
    out.set(v.subarray(0, block));
    if (tail) out.set(v.subarray(v.length - HOURS - tail, v.length - HOURS), block);
    out.set(v.subarray(v.length - HOURS), block + tail);
    return out;
  });
  const out = new Float64Array(per.reduce((s, v) => s + 1 + v.length, 0));
  let i = 0;
  for (const v of per) { out[i++] = v.length; out.set(v, i); i += v.length; }
  return out;
}

/** T-446: every line's past 24 hours (`TrackApi.past_day`, `today`'s layout), then each listed
 * line's fares taken in them, US$M, in the same order: the hour now by the share already paid, as
 * `settle` pays the network's, and the hour a day ago by the rest; then each one's fares for the
 * whole of its local day now (T-2475), and each one's riders' upkeep for the same day. */
export function today(): Float64Array {
  if (settle()) sendMoney();
  const now = Math.min(gameNow(), cs.settledT);
  // T-1815: `past_day` takes ~40-50 ms on shared New York, and the panels ask several times over
  // while a solve publishes; the same question with nothing changed since gets the last answer
  const key = `${todayState.todayGen}|${now}|${cs.partHour}|${cs.partFare}`;
  if (todayState.todayLast?.key === key) return todayState.todayLast.data.slice();
  // T-2793: while the account works through new riders a line can have a new account for one kind of day and none yet
  // for yesterday's, and its past 24 hours would read only today so far: the last answer stands until it has finished
  if (todayState.todayLast && cs.api!.boarding_step(0)) return todayState.todayLast.data.slice();
  const data = packDays(pastDays(now));
  todayState.todayLast = { key, data };
  return data.slice();
}
/** T-1815: moved on by every message and task that can change what `today` reads (the account,
 * the network, the fares); previews and queries leave it */
export const todayState = { todayGen: 0, todayLast: null as { key: string; data: Float64Array } | null };

/** One line's day, in `TrackApi.past_day`'s per-line layout, with its fares and its riders' upkeep (US$M). */
interface LineDay { id: number; block: ArrayLike<number>; fare: number; day: number; use: number }

/** Every line's block of `TrackApi.past_day(now)` with its fares taken: each hour at the line's
 * local period and day (T-309), the hour now by the share already paid and the hour a day ago by
 * the rest; and (T-2475) its fares and its riders' upkeep for the whole of its local day now, every hour
 * on its own kind of day. */
function pastDays(now: number): LineDay[] {
  const a = cs.api!;
  syncHolidays();
  const v = a.past_day(now), count = v[0];
  // T-4149: each line's block is kept in the track model while what it reads stands
  if (postCfg.patchMode === "check" && !sameNumbers(v, a.past_day_whole(now))) console.error("T-4149 check: the past day read from kept lines differs from a whole read");
  const out: LineDay[] = [];
  let i = 1;
  for (let k = 0; k < count; k++) {
    const id = v[i], n = v[i + 1], spans = v[i + 6], len = 15 + 2 * spans + n;
    const per = cs.lineIncome.get(id);
    out.push({ id, block: v.subarray(i, i + len), ...(per ? pastFare(id, per, now) : { fare: 0, day: 0, use: 0 }) });
    i += len;
  }
  return out;
}

/** One line's fares over the past 24 hours and over its whole local day now, and its riders' upkeep over that day, US$M. */
function pastFare(id: number, per: number[][], now: number): { fare: number; day: number; use: number } {
  const hNow = Math.floor(now / 3600), h0 = hNow - 24, wNow = hNow === cs.partHour ? cs.partFare : 0, sh = cs.api!.line_shift(id);
  const kf = lineFares(id, per, sh, hNow, Math.floor((now + sh) / 86400));
  let fare = 0;
  for (let h = h0; h <= hNow; h++) fare += kf.hours[h - h0] * (h === hNow ? wNow : h === h0 ? 1 - wNow : 1);
  return { fare, day: kf.day, use: kf.use };
}

/** Each line's number and its fares over the past 24 hours, US$M. Unlike `today`, whose last answer stands while the
 * boarding account works through new riders, always from the fares paid now. */
export function pastFares(): Float64Array {
  if (settle()) sendMoney();
  syncHolidays();
  const now = Math.min(gameNow(), cs.settledT);
  return Float64Array.from([...cs.lineIncome].flatMap(([id, per]) => [id, pastFare(id, per, now).fare]));
}

/** T-4281: per line, its fares in each hour of the past 24 (`fareHour`) and over its local day, and its riders' upkeep over
 * that day, kept while the hour, the local day and all `fareHour` reads for the line stand (its income, which its upkeep
 * is always set with, its kind of each day, the shapes, the lag): a
 * `today` question while the clock runs otherwise works out every line's 49 hours again, about as long as the track
 * model's part once that was kept. */
const faresKept = new Map<number, { h: number; d: number; sh: number; per: number[][]; kindOf: KindOf; peak: number[][]; lag: number; hours: number[]; day: number; use: number }>();
function lineFares(id: number, per: number[][], sh: number, hNow: number, dNow: number) {
  const kindOf = kindOfLine(id), use = cs.lineUse.get(id);
  const k = faresKept.get(id);
  if (k && k.h === hNow && k.d === dNow && k.sh === sh && k.per === per && k.kindOf === kindOf && k.lag === cs.moneyLag && k.peak.every((row, i) => row === peakC[i])) {
    if (postCfg.patchMode === "check") {
      const w = faresOf(per, use, sh, hNow, dNow, kindOf);
      if (!sameNumbers(w.hours, k.hours) || !Object.is(w.day, k.day) || !Object.is(w.use, k.use))console.error(`T-4281 check: line ${id}'s kept fares differ from a whole read`);
    }
    return k;
  }
  if (faresKept.size > cs.lineIncome.size) for (const x of faresKept.keys()) if (!cs.lineIncome.has(x)) faresKept.delete(x);
  const kept = { h: hNow, d: dNow, sh, per, kindOf, peak: [...peakC], lag: cs.moneyLag, ...faresOf(per, use, sh, hNow, dNow, kindOf) };
  faresKept.set(id, kept);
  return kept;
}
function faresOf(per: number[][], uses: number[][] | undefined, sh: number, hNow: number, dNow: number, kindOf: KindOf) {
  const hours: number[] = [];
  for (let h = hNow - 24; h <= hNow; h++) hours.push(fareHour(per, h * 3600 + sh, kindOf));
  let day = 0, use = 0;
  for (let h = dNow * 24 - sh / 3600, e = h + 24; h < e; h++) { day += fareHour(per, h * 3600 + sh, kindOf); use += fareHour(uses, h * 3600 + sh, kindOf); }
  return { hours, day, use };
}

/** The flat array the panels read (game/today.ts `readToday`): the line count, each line's block,
 * then each line's fares, then each line's fares for its whole day now (T-2475), then each line's riders' upkeep for it. */
function packDays(items: LineDay[]): Float64Array {
  const len = items.reduce((s, d) => s + d.block.length, 1);
  const out = new Float64Array(len + 3 * items.length);
  out[0] = items.length;
  let i = 1;
  for (const d of items) { out.set(d.block, i); i += d.block.length; }
  items.forEach((d, k) => { out[i + k] = d.fare; out[i + items.length + k] = d.day; out[i + 2 * items.length + k] = d.use; });
  return out;
}

/** The share of hour `h`'s fares paid by `s` seconds into it (T-284). */
function shareAt(h: number, s: number): number {
  const c = hourShape.get(h);
  if (!c) return s / 3600;
  return c[Math.max(0, Math.min(3600, Math.floor(s)))];
}

/** T-284: when hour `epoch`'s fares are paid, from its slice of the boarding account: each train
 * leaving a platform in the hour takes the riders the map draws it taking (game/boarding.ts
 * `boardedBy`), and the hour's fares are paid in proportion as they board. Only the timing within
 * the hour comes from here. */
export function shapeHour(epoch: number, b: Float32Array) {
  const h = Math.round(epoch / 3600);
  for (const k of hourShape.keys()) if (k < cs.partHour - 1) hourShape.delete(k);
  const hb = readBoardHour(epoch, b);
  const bins = new Float64Array(3600);
  let total = 0;
  for (let q = 0; q < hb.queueCount; q++) {
    const first = hb.queues[q * QUEUE_STRIDE + 8], end = first + hb.queues[q * QUEUE_STRIDE + 9];
    for (let e = first + 1; e < end; e++) {
      const t = hb.events[e * 2];
      if (!(t >= 0 && t < 3600)) continue;
      const w = boardedBy(hb, q, e);
      bins[Math.floor(t)] += w;
      total += w;
    }
  }
  if (!(total > 0)) { hourShape.delete(h); return; }
  const c = new Float32Array(3601);
  let acc = 0;
  for (let s = 0; s < 3600; s++) { c[s] = acc / total; acc += bins[s]; }
  c[3600] = 1;
  hourShape.set(h, c);
}
