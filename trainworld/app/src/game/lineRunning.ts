// T-1792: whether a line carries trains at the demand level in force on its own clock. Every line
// bullet reads this (ui/widgets.tsx's Chip, map/trackTagRows.ts's lineBullet) and draws dimmed
// where a line is not running, so a line left without trains is not forgotten; the line panel reads
// `idleWhy` too so it names the same reason.

import { effect } from "@preact/signals";
import { t } from "../i18n";
import { computed } from "@preact/signals";
import { lineSeconds } from "./clock";
import { lineCountry, rowIn } from "./holidays";
import type { LineStats } from "./types";
import { linesById, rowHeadwayShown, rowTrainsShown, rowWeekendShown, world } from "./world";
import { CUTS_DEFAULT, rowAt } from "./periods";

/** T-3542: the row in force on a line now, by its hours in its own local time. */
const rowInForce = (st: LineStats): number => rowAt(st.hours ?? CUTS_DEFAULT, st.periods, lineSeconds(st));

/** T-3521: a line's trains in its row now on its kind of day now in its own local time (weekdays or
 * weekends, by its country's calendar). */
export function trainsNowAt(id: string): number {
  const day = rowNow(id), st = world.value?.lineStats[id];
  if (day === null || !st) return 0;
  return (day === 0 ? rowTrainsShown(id) : rowWeekendShown(id)?.counts)?.[rowInForce(st)] ?? 0;
}

/** A line's kind of day now in its own local time (0 weekdays, 1 weekends), by its country's
 * calendar; null without figures. */
function rowNow(id: string): number | null {
  const w = world.value, st = w?.lineStats[id], l = w ? linesById(w).get(id) : undefined;
  return st && l ? rowIn(lineCountry(l.stops), Math.floor(lineSeconds(st) / 86400)) : null;
}

/** Whether line `id` has vehicles running in `row` on `day` (0 weekdays, 1 weekends/holidays). */
export function rowRuns(id: string, day: number, row: number): boolean {
  const n = (day === 0 ? rowTrainsShown(id) : rowWeekendShown(id)?.counts)?.[row] ?? 0;
  // a headway is the weekdays' alone: a weekend or holiday count runs whatever it says
  return n > 0 && !(day === 0 && (rowHeadwayShown(id)?.[row] ?? 1) <= 0);
}

export type IdleWhy =
  | { kind: "stops" }
  | { kind: "broken" }
  | { kind: "notBuilt" }
  | { kind: "trains"; row: number; weekend: boolean };

/** Why line `id` is not running now (null when it is running with trains, or has no figures yet).
 * Counts typed but not yet applied are counted (`rowTrainsShown`). */
export function idleWhy(id: string): IdleWhy | null {
  const w = world.value, st = w?.lineStats[id], l = w ? linesById(w).get(id) : undefined;
  if (!st || !l) return null;
  if (l.stops.length < 2) return { kind: "stops" };
  if (st.status === "broken") return { kind: "broken" };
  if (st.status === "planned") return { kind: "notBuilt" };
  const row = rowInForce(st);
  const day = rowNow(id);
  // a line whose weekend count is 0 is idle on a Saturday though its weekday count is not
  if (day === null || !rowRuns(id, day, row)) return { kind: "trains", row, weekend: day === 1 };
  return null;
}

/** The ids of the lines `idleWhy` finds not running. A line without figures yet is not listed. */
let last: ReadonlySet<string> = new Set();
export const idleLines = computed<ReadonlySet<string>>(() => {
  const w = world.value;
  const out = new Set<string>();
  if (w) {
    for (const id in w.lineStats) if (idleWhy(id)) out.add(id);
  }
  // the same ids keep the same set, so a bullet is drawn again only when its line changes
  if (last.size !== out.size || ![...out].every((id) => last.has(id))) last = out;
  return last;
});

/** Whether line `id` has no trains now. Read in a component, it draws again when that changes. */
export const isIdleLine = (id: string): boolean => idleLines.value.has(id);

/** The hover line a dimmed bullet adds. */
export let IDLE_TIP = "";
effect(() => { IDLE_TIP = t("lineRunning.idle"); });
