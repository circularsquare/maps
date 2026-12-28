// T-5703: the order of the lines at a place (station, stop, track, junction). Every list of them is built in its own
// order and passed through here, which leaves it be on Default; a picked order's ties keep the list's own.

import { LINE_TYPE_RANK, LINE_TYPES } from "./modes";
import { lineBoardingsAt, today } from "./today";
import type { LineInput, LineStats, WorldView } from "./types";
import { display } from "./ui";
import { lineTypeOf } from "./vehicle";
import { lineIndicesAt, world } from "./world";

/** Line names in natural order ("2" before "10"). One collator for every comparison: localeCompare
 * with options builds one per call (T-348). */
export const natural = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" }).compare;

/** T-3798, T-4479: a line's place in the order of line types (game/modes.ts); a train's until it has figures */
export const lineTypeRank = (st: LineStats | undefined) => LINE_TYPE_RANK[st ? lineTypeOf(st) : "train"];

/** T-3798: a group goes with the type most of its lines are, the earlier type on a tie */
export function typeOfLines(ls: readonly LineInput[], lineStats: WorldView["lineStats"]): number {
  if (!ls.length) return LINE_TYPE_RANK.train;
  const n = LINE_TYPES.map(() => 0);
  for (const l of ls) n[lineTypeRank(lineStats[l.id])]++;
  return n.indexOf(Math.max(...n));
}

/** `riders` is the count the list shows or sorts by for a line at this place; else the line's own past 24 hours. */
export function sortByLine<T>(items: readonly T[], lineOf: (x: T) => LineInput, riders?: (x: T) => number): T[] {
  const by = display.value.placeLineOrder, out = [...items];
  if (by === "default") return out;
  if (by === "riders") {
    const count = riders ?? ((x: T) => today.value.get(lineOf(x).id)?.riders ?? 0);
    return out.sort((a, b) => count(b) - count(a));
  }
  const stats = world.value?.lineStats;
  const lead = (a: LineInput, b: LineInput) =>
    by === "bullet" ? natural(a.letter, b.letter) : by === "mode" ? lineTypeRank(stats?.[a.id]) - lineTypeRank(stats?.[b.id]) : 0;
  return out.sort((x, y) => {
    const a = lineOf(x), b = lineOf(y);
    return lead(a, b) || natural(a.name, b.name);
  });
}

export const sortLines = (lines: readonly LineInput[], riders?: (l: LineInput) => number): LineInput[] => sortByLine(lines, (l) => l, riders);

/** The lines `keep` takes that stop at any of `stations` either way, on Default busiest there first by their boardings
 * in the past 24 hours, a tie in the save's order. */
export function linesStoppingAt(w: WorldView, stations: Iterable<string>, keep: (l: LineInput) => boolean): LineInput[] {
  const at = lineIndicesAt(w), day = today.value, n = new Map<number, number>();
  for (const s of new Set(stations)) for (const k of at.get(s) ?? []) n.set(k, (n.get(k) ?? 0) + lineBoardingsAt(day.get(w.save.lines[k].id), s));
  const busiest = [...n].map(([k, boardings]) => ({ l: w.save.lines[k], k, boardings })).filter((x) => keep(x.l)).sort((a, b) => b.boardings - a.boardings || a.k - b.k);
  return sortByLine(busiest, (x) => x.l, (x) => x.boardings).map((x) => x.l);
}
