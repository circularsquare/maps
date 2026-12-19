// Day ledgers (the network's and each region's) keep every day within DAYS_KEPT for the 30-day chart, the loan's
// week, and yesterday's figures. Older days fold into one entry per Monday week cut at month starts while the ledger
// spans at most HISTORY_COLS weeks, and into one entry per calendar month after. Every folded entry lies inside one
// chart week and one chart month, so the History chart's sums come out identical while a ledger stays compact.

import { dateOf, DAY1_OF_YEAR, weekdayOf } from "../game/days";
import type { DayLedger } from "./saveFile";

/** The History chart's most columns of days; past it a column is a week, then a month, then several months. */
export const HISTORY_COLS = 90;
/** Days kept one by one, the day now among them: the 30-day chart, the loan's week and yesterday's figures read them. */
export const DAYS_KEPT = 120;

/** The month count of game day `d` since the calendar's start (365-day years). */
export const monthIndex = (d: number): number => Math.floor((d - 1 + DAY1_OF_YEAR) / 365) * 12 + dateOf(d).month;

/** Monday-to-Sunday weeks from game day `first` to `last`, both counted. */
export const weeksSpanned = (first: number, last: number): number => Math.floor((last - weekdayOf(last) - (first - weekdayOf(first))) / 7) + 1;

export interface Folded {
  grown: number[];
  removed: number[];
}

/** Fold `list`'s days before `today - DAYS_KEPT` in place (never the last entry, so a quiet region keeps where its
 * chart ends): into one entry per (Monday week, month) while `list` spans at most `HISTORY_COLS` weeks, and one entry
 * per calendar month once it spans more. Each folded entry keeps its bucket's earliest day, so the chart's first day
 * stays. Returns the days grown and removed, or null when nothing folded. */
export function foldLedger(list: DayLedger[], today: number): Folded | null {
  if (list.length < 2) return null;
  const cut = today - DAYS_KEPT;
  const byMonth = weeksSpanned(list[0].day, list[list.length - 1].day) > HISTORY_COLS;
  const sameBucket = byMonth
    ? (a: number, b: number) => monthIndex(a) === monthIndex(b)
    : (a: number, b: number) => a - weekdayOf(a) === b - weekdayOf(b) && monthIndex(a) === monthIndex(b);
  const out: DayLedger[] = [];
  let grown: number[] | null = null, removed: number[] | null = null;
  let i = 0;
  // (never the last entry: a region quiet since keeps where its chart ends)
  for (; i < list.length - 1 && list[i].day < cut; i++) {
    const e = list[i], into = out[out.length - 1];
    if (into && sameBucket(into.day, e.day)) {
      addFolded(into, e);
      (removed ??= []).push(e.day);
      if (!grown || grown[grown.length - 1] !== into.day) (grown ??= []).push(into.day);
    } else out.push(e);
  }
  if (out.length < i) {
    list.splice(0, i, ...out);
    return { grown: grown!, removed: removed! };
  }
  return null;
}

function addFolded(to: DayLedger, e: DayLedger) {
  to.fares += e.fares;
  to.running += e.running;
  to.trains += e.trains;
  to.build += e.build;
  if (e.upkeep) to.upkeep = (to.upkeep ?? 0) + e.upkeep;
  if (e.loan) to.loan = (to.loan ?? 0) + e.loan;
  if (e.rides) to.rides = (to.rides ?? 0) + e.rides;
  if (e.points) to.points = (to.points ?? 0) + e.points;
}
