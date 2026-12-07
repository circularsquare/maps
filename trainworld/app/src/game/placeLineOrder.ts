// T-5703: the order of the lines at a place (station, stop, track, junction). Every list of them is built in its own
// order and passed through here, which leaves it be on Default; a picked order's ties keep the list's own.

import { MODE_RANK } from "./modes";
import { today } from "./today";
import type { LineInput, LineStats } from "./types";
import { display } from "./ui";
import { modeOf } from "./vehicle";
import { world } from "./world";

/** Line names in natural order ("2" before "10"). One collator for every comparison: localeCompare
 * with options builds one per call (T-348). */
export const natural = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" }).compare;

/** T-3798, T-4479: a line's place in the order of modes (game/modes.ts) */
export const lineTypeRank = (st: LineStats | undefined) => (st ? MODE_RANK[modeOf(st)] : 0);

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
