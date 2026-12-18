// Points' rules (T-684; SPEC 6), with no signal (T-5494): the clock worker works the points out with them
// (workers/clockWorked.ts). What they read of the zone boundaries is this thread's (`zonesIn`).

import { atStop, figuresFit, runsFit } from "./lineRuns";
import { CITIES, zoneCountry, type CityId } from "./cities";
import { DAY_KINDS } from "./days";
import type { DayDemand, DemandView, LineDemand } from "./demand";
import { freshNow, perLineOf, type PerLine } from "./worldDiff";
import { boatOf, boatRunKm } from "./boats";
import { busRunKm, busSizeOf } from "./buses";
import { lineGeo, type Income, type LineMoney } from "./moneyRules";
import { PERIODS } from "./periods";
import type { Shares } from "./regionRules";
import { runFactorOf } from "./income";
import { stopsById } from "./stops";
import { zonesIn } from "./zonePlace";
import type { LineInput, LineStats, WorldView } from "./types";
import type { MoneyState } from "../workers/protocol";

export const POINTS_PER_TRIP = 20;
export const POINTS_PER_KM = 1;
const PERIOD_HOURS = PERIODS.map((p) => p.to - p.from);
const add = (m: Map<string, number>, k: string, v: number) => m.set(k, (m.get(k) ?? 0) + v);
const tripsMemo = new WeakMap<object, { intercity: DayDemand["intercity"]; out: Map<string, number> }>();
/** Each region's rail trips a day: its own demand's, and the regional corridors' half at each end
 * (a corridor counts both ways; one within a place counts all to it). Kept per day's figures (T-4150). */
export function railTripsByRegion(d: DayDemand): Map<string, number> {
  const had = tripsMemo.get(d.cities);
  if (had && had.intercity === d.intercity && !freshNow()) return had.out;
  const out = railTripsOf(d);
  tripsMemo.set(d.cities, { intercity: d.intercity, out });
  return out;
}
function railTripsOf(d: DayDemand): Map<string, number> {
  const out = new Map<string, number>();
  for (const [id, v] of d.cities) add(out, id, v.railTripsPerDay);
  const byPlace = new Map<number, CityId[]>();
  for (const c of CITIES) { const l = byPlace.get(c.place); if (l) l.push(c.id); else byPlace.set(c.place, [c.id]); }
  const give = (place: number, v: number) => {
    const ids = byPlace.get(place);
    if (ids) for (const id of ids) add(out, id, v / ids.length);
  };
  const c = d.intercity?.corridors;
  for (let k = 0; c && k < c.railAt.length; k++) {
    const rail = c.longerRail[k] + c.commuteRail[k], from = c.railFrom[k], to = c.railTo[k];
    if (!(rail > 0)) continue;
    if (from === to) give(from, rail);
    else { give(from, rail / 2); give(to, rail / 2); }
  }
  return out;
}

/** T-4284: what a running line gives one kind of day's points before its regions' trips a boarding, kept per line from the
 * world last read (`PerLine`, one per demand view): its boardings a day by region (each summed in stop order, the regions
 * as first met), and with both runs' stop positions its boardings by region (as first met with any) and period and each
 * period's passenger-km a boarding (`local`; null: it earns none). `pbs` and `regs`: the trips a boarding of each of
 * `local`'s regions its points were last made at, and those points. */
type PointsLine = { board: [string, number][]; local: { zones: string[]; at: number[][]; kmEach: number[] } | null; pbs: number[]; regs: Map<string, number[]> | null };
const pointsLinesBy = new Map<unknown, PerLine<PointsLine | null>>();

/** Points per game hour of each running line on one kind of day, by region and period: each line's own terms, kept while
 * the edit leaves it alone, and the trips a boarding of each region (its trips spread over its boardings), which any line's
 * boardings move, applied to them in a second step. `trips`: each region's rail trips a day (`railTripsByRegion`). */
export function dayPoints(w: WorldView, dv: DemandView | null, trips: ReadonlyMap<string, number>, kind: number): Map<number, Map<string, number[]>> {
  const out = new Map<number, Map<string, number[]>>();
  if (!dv) return out;
  const kept = perLineOf(pointsLinesBy, kind);
  kept.start(w, [zonesIn()]);
  const running: PointsLine[] = [], nums: number[] = [];
  // boardings a day at each region's stations, to spread its trips over
  const board = new Map<string, number>();
  for (const l of w.save.lines) {
    const dm = dv.lines.get(l.id);
    let e = kept.kept(l.id, dm);
    if (e === undefined) e = kept.put(l.id, pointsLine(w, l, dv), dm);
    if (!e) continue;
    for (const [z, v] of e.board) add(board, z, v);
    running.push(e);
    nums.push(l.num);
  }
  kept.end();
  const perBoarding = new Map<string, number>();
  for (const [z, b] of board) if (b > 0) perBoarding.set(z, (trips.get(z) ?? 0) / b);
  for (let i = 0; i < running.length; i++) {
    const e = running[i], loc = e.local;
    if (!loc) continue;
    let same = !!e.regs && !freshNow();
    for (let j = 0; same && j < loc.zones.length; j++) if (e.pbs[j] !== (perBoarding.get(loc.zones[j]) ?? 0)) same = false;
    if (!same) {
      e.pbs = loc.zones.map((z) => perBoarding.get(z) ?? 0);
      e.regs = regsOf(loc, e.pbs);
    }
    if (e.regs!.size) out.set(nums[i], e.regs!);
  }
  return out;
}

/** One running line's own terms in a kind of day's points (null: not running, or no figures). */
function pointsLine(w: WorldView, l: LineInput, dv: DemandView): PointsLine | null {
  const st = w.lineStats[l.id], dm = dv.lines.get(l.id), n = l.stops.length;
  if (st?.status !== "running" || n < 2 || !dm) return null;
  const g = lineGeo(w, l, stopsById(w)), z = g.zones, b = dm.boardings;
  const board: [string, number][] = [];
  for (let k = 0; k < b.length; k++) {
    const zone = z[k] ?? "";
    let e = board.find((x) => x[0] === zone);
    if (!e) board.push((e = [zone, 0]));
    e[1] += b[k];
  }
  if (!runsFit(n, st) || !figuresFit(dm.loads, n, st.backRun?.length, dm)) return { board, local: null, pbs: [], regs: null };
  const km = g.kmAbs;
  const pkm: number[] = [];
  for (const seg of dm.loads) {
    let a = 0;
    if (seg.length === km.length) for (let k = 0; k < seg.length; k++) a += seg[k] * km[k];
    pkm.push(a);
  }
  let pkmAll = 0;
  for (const v of pkm) pkmAll += v;
  const zones: string[] = [], at: number[][] = [], kmEach = PERIODS.map(() => 0), here: number[] = [];
  for (let p = 0; p < PERIODS.length; p++) {
    // boardings at each stop in the period: both runs' (stop k is node k on run 0, 2n - 1 - k on
    // run 1), or the day's spread by the period's passenger-km when the solve kept no periods
    const bp = dm.board?.[p], both = !!bp && bp.length === n + st.stopS[1].length;
    let all = 0;
    for (let k = 0; k < z.length; k++) {
      here[k] = both ? atStop(bp!, k, !!st.backRun) : pkmAll > 0 ? dm.boardings[k] * pkm[p] / pkmAll : 0;
      all += here[k];
    }
    if (!(all > 0)) continue;
    kmEach[p] = (pkm[p] ?? 0) / all;
    for (let k = 0; k < z.length; k++) {
      if (!(here[k] > 0)) continue;
      let j = zones.indexOf(z[k]);
      if (j < 0) { j = zones.push(z[k]) - 1; at.push(PERIODS.map(() => 0)); }
      at[j][p] += here[k];
    }
  }
  return { board, local: { zones, at, kmEach }, pbs: [], regs: null };
}
/** A line's points per game hour by region and period from its own terms and its regions' trips a boarding (`pbs`). */
function regsOf(loc: NonNullable<PointsLine["local"]>, pbs: number[]): Map<string, number[]> {
  const regs = new Map<string, number[]>();
  loc.zones.forEach((z, j) => {
    const at = loc.at[j];
    regs.set(z, PERIODS.map((_, p) => (at[p] > 0 ? at[p] * (POINTS_PER_TRIP * pbs[j] + POINTS_PER_KM * loc.kmEach[p]) / PERIOD_HOURS[p] : 0)));
  });
  return regs;
}
export type RunPrices = Pick<MoneyState, "runCostTrainKm" | "runCostCarKm" | "hsRunCostTrainKm" | "hsRunCostCarKm" | "runCostBusKm" | "runCostArtBusKm" | "runCostBoatKm" | "runCostSmallBoatKm" | "runCostLargeBoatKm" | "economy">;
export const runPricesOf = (m: RunPrices): RunPrices => ({ runCostTrainKm: m.runCostTrainKm, runCostCarKm: m.runCostCarKm, hsRunCostTrainKm: m.hsRunCostTrainKm, hsRunCostCarKm: m.hsRunCostCarKm, runCostBusKm: m.runCostBusKm, runCostArtBusKm: m.runCostArtBusKm, runCostBoatKm: m.runCostBoatKm, runCostSmallBoatKm: m.runCostSmallBoatKm, runCostLargeBoatKm: m.runCostLargeBoatKm, economy: m.economy });
/** T-3657: each running line's cover, by line number: its fare income on the forecast weekday over its running cost
 * that day, at the trains and cars its riders were solved with (the running cost the line's money chart counts, no
 * upkeep), at most 1; 1 with no running cost. A line run on parallel tracks and its shares share one,
 * from the two together. Those of a line kept (`last`) while what they read is the same objects (T-4284). */
export function coverFor(w: WorldView, r: RunPrices, inc: Income, dv: DemandView | null | undefined, shares: ReadonlyMap<number, { run: Shares }>, last: ReadonlyMap<string, CoverLine> | null) {
  const cover = new Map<number, number>();
  const pair = new Map<string, { fares: number; run: number; nums: number[] }>();
  const next = new Map<string, CoverLine>();
  for (const l of w.save.lines) {
    const st = w.lineStats[l.id];
    if (!st || st.status !== "running") continue;
    const money = inc.lines.get(l.id), dm = dv?.lines.get(l.id), runShares = shares.get(l.num)?.run;
    let e = last?.get(l.id);
    if (!e || e.money !== money || e.dm !== dm || e.st !== st || e.l !== l || e.runShares !== runShares || e.r !== r) e = coverLine(l, st, money, dm, runShares, r);
    next.set(l.id, e);
    const key = l.id;
    let p = pair.get(key);
    if (!p) pair.set(key, (p = { fares: 0, run: 0, nums: [] }));
    p.fares += e.fares; p.run += e.run; p.nums.push(l.num);
  }
  for (const { fares, run, nums } of pair.values()) {
    const c = run > 0 ? Math.max(0, Math.min(1, fares / run)) : 1;
    for (const n of nums) cover.set(n, c);
  }
  return { cover, next };
}
export type CoverLine = { l: LineInput; st: LineStats; money: LineMoney | undefined; dm: LineDemand | undefined; runShares: Shares | undefined; r: RunPrices; fares: number; run: number };
/** One running line's fare income and running cost on the forecast weekday (`coverFor`). */
function coverLine(l: LineInput, st: LineStats, money: LineMoney | undefined, dm: LineDemand | undefined, runShares: Shares | undefined, r: RunPrices): CoverLine {
  let fares = 0;
  money?.perHour.forEach((v, p) => { fares += v * PERIOD_HOURS[p] * 1e6; });
  const tph = dm?.tph ?? l.tphP, cars = dm?.cars ?? st.cars;
  const [train, car] = st.fast ? [r.hsRunCostTrainKm, r.hsRunCostCarKm] : [r.runCostTrainKm, r.runCostCarKm];
  const perKm = st.bus?.ferry ? boatRunKm(r, boatOf(st.bus)) : st.bus ? busRunKm(r, busSizeOf(st.bus)) : train + cars * car;
  let run = 0;
  PERIODS.forEach((_, i) => { run += tph[i] * st.lapKm * perKm * r.economy * PERIOD_HOURS[i]; });
  run *= runFactorOf(runShares, zoneCountry); // T-2669, as `lineRunFactor`
  return { l, st, money, dm, runShares, r, fares, run };
}

/** Every running line's points per game hour, `[region, perHour[dayKind][period]]` by line number. */
export type LinePoints = { line: number; regions: [string, number[][]][] }[];
let coveredLast = new Map<number, { x: LinePoints[number]; c: number; out: LinePoints[number] }>();
/** Each line's points times its cover (`coverFor`, the weekday's on every kind of day). */
export function covered(full: LinePoints, cover: ReadonlyMap<number, number>): LinePoints {
  const next = new Map<number, { x: LinePoints[number]; c: number; out: LinePoints[number] }>();
  const out = full.map((x) => {
    const c = cover.get(x.line) ?? 1;
    // T-4150: a line's entry kept while its points and cover are the same
    let e = coveredLast.get(x.line);
    if (!e || e.x !== x || e.c !== c) e = { x, c, out: c === 1 ? { line: x.line, regions: x.regions } : { line: x.line, regions: x.regions.map(([z, per]): [string, number[][]] => [z, per.map((d) => d.map((v) => v * c))]) } };
    next.set(x.line, e);
    return e.out;
  });
  coveredLast = next;
  return out;
}
/** T-4150: each line's entry, kept while its days' points are the same objects (T-4284: compared one by one) */
let assembledLast = new Map<number, { base: number; has: boolean[]; per: (Map<string, number[]> | undefined)[]; out: LinePoints[number] }>();
/** as `forgetIncomeLines` */
export function forgetPointLines() { pointsLinesBy.clear(); coveredLast = new Map(); assembledLast = new Map(); }
/** Each line's entry from each kind of day's points (`per`); a kind of day with no figures yet takes day `base`'s. */
export function assemble(days: readonly { view: unknown }[], per: Map<number, Map<string, number[]>>[], base: number): LinePoints {
  const lines = new Set<number>();
  for (const m of per) for (const line of m.keys()) lines.add(line);
  const has = DAY_KINDS.map((k) => !!days[k].view);
  const fresh = freshNow(), next: typeof assembledLast = new Map(), out: LinePoints = [];
  for (const line of lines) {
    let e = fresh ? undefined : assembledLast.get(line);
    let same = !!e && e.base === base;
    for (let k = 0; same && k < per.length; k++) if (e!.per[k] !== per[k].get(line) || e!.has[k] !== has[k]) same = false;
    if (!same) {
      const zones = new Set(per.flatMap((m) => [...(m.get(line)?.keys() ?? [])]));
      const zero = PERIODS.map(() => 0);
      e = { base, has, per: per.map((m) => m.get(line)), out: { line, regions: [...zones].map((z): [string, number[][]] => [z, DAY_KINDS.map((k) => (days[k].view ? per[k] : per[base]).get(line)?.get(z) ?? zero)]) } };
    }
    next.set(line, e!);
    out.push(e!.out);
  }
  if (!fresh) assembledLast = next;
  return out;
}
