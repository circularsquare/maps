// T-1792: whether a line carries trains at the demand level in force on its own clock. Every line
// bullet reads this (ui/widgets.tsx's Chip, map/trackTagRows.ts's lineBullet) and draws dimmed
// where a line is not running, so a line left without trains is not forgotten.

import { effect } from "@preact/signals";
import { t } from "../i18n";
import { computed } from "@preact/signals";
import { lineSeconds } from "./clock";
import { FLEETS, fleetKind, type Fleet } from "./fleets";
import { lineCountry, rowIn } from "./holidays";
import type { LineInput, LineStats, WorldView } from "./types";
import { linesById, rowHeadwayShown, rowTrainsShown, rowWeekendShown, stopsById, world } from "./world";
import { cityById, type CityId } from "./cities";
import { isInactive } from "./inactiveCities";
import { trackCities } from "./regionRules";
import { piecesReached } from "../map/runRows";
import { stationZone } from "./zonePlace";
import { tPlace } from "../i18n/places";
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
export function rowNow(id: string): number | null {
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
  | { kind: "owed" }
  | { kind: "notBuilt" }
  | { kind: "inactive" }
  | { kind: "trains"; row: number; weekend: boolean };

/** Why line `id` is not running now (null when it is running with trains, or has no figures yet).
 * Counts typed but not yet applied are counted (`rowTrainsShown`). */
export function idleWhy(id: string): IdleWhy | null {
  const w = world.value, st = w?.lineStats[id], l = w ? linesById(w).get(id) : undefined;
  if (!st || !l) return null;
  if (l.stops.length < 2) return { kind: "stops" };
  if (st.status === "broken" || st.status === "owed") return { kind: st.status };
  if (st.status === "planned") return { kind: "notBuilt" };
  if (st.status === "inactive") return { kind: "inactive" };
  const row = rowInForce(st);
  const day = rowNow(id);
  // a line whose weekend count is 0 is idle on a Saturday though its weekday count is not
  if (day === null || !rowRuns(id, day, row)) return { kind: "trains", row, weekend: day === 1 };
  return null;
}

/** T-7505: the cities a built line stops in, either way, and `all` with those it has track in too (sim `line_inactive`):
 * it is inactive while any of `all` is. */
export function lineCities(w: WorldView, l: LineInput): { stops: Set<CityId>; all: Set<CityId> } {
  const st = w.lineStats[l.id], at = stopsById(w), stops = new Set<CityId>();
  for (const id of [...l.stops, ...(st?.backStops ?? []), ...(st?.backRun ?? [])]) {
    const s = at.get(id), city = s && stationZone(s);
    if (city) stops.add(city);
  }
  const all = new Set(stops), track = trackCities(w);
  for (const piece of [...piecesReached(st?.runRows), ...(st?.bus?.busways ?? [])]) {
    const city = track.get(piece);
    if (city) all.add(city);
  }
  return { stops, all };
}
/** The name of the first inactive city line `l` runs through ("" where none is found). */
function inactiveCity(w: WorldView, l: LineInput): string {
  const id = [...lineCities(w, l).all].find(isInactive);
  return id ? tPlace(id, cityById(id).name) : "";
}
/** Why an inactive line is, for its panel and hover. */
export function inactiveText(w: WorldView, l: LineInput): string {
  const city = inactiveCity(w, l);
  return city ? t("lineRunning.inactive", { city }) : t("linesTab.inactive");
}
/** What the player is told when an edit makes a line inactive; null while the page can't tell which city it is (an outline
 * not loaded yet), and the line's own panel says it is inactive. */
export function nowInactiveText(w: WorldView, l: LineInput): string | null {
  const city = inactiveCity(w, l);
  return city ? t("lineRunning.nowInactive", { line: l.name, city }) : null;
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

let lastInUse = {} as Record<Fleet, number>;
/** Vehicles running now, by fleet: each line's at the demand level in force on its own clock (a rail line's cars), none
 * for a line that is not running. */
export const vehiclesInUse = computed<Record<Fleet, number>>(() => {
  const w = world.value, idle = idleLines.value;
  const out = Object.fromEntries(FLEETS.map((f) => [f, 0])) as Record<Fleet, number>;
  if (w) {
    for (const id in w.lineStats) {
      const st = w.lineStats[id];
      if (!idle.has(id)) out[fleetKind(st)] += trainsNowAt(id) * (st.bus ? 1 : st.cars);
    }
  }
  // the same counts keep the same object, so the clock's ticks redraw nothing
  if (FLEETS.some((f) => out[f] !== lastInUse[f])) lastInUse = out;
  return lastInUse;
});

/** The hover line a dimmed bullet adds. */
export let IDLE_TIP = "";
effect(() => { IDLE_TIP = t("lineRunning.idle"); });
