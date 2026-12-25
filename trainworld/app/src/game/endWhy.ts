// Why a line's end uses one of its platforms. The sim decides it (`EndWhy` in sim/src/track/net/turn_end.rs); every
// text about it reads it from here.

import { t } from "../i18n";
import { runStops } from "./lineRuns";
import type { LineInput, LineStats } from "./types";
import type { Vehicle } from "./vehicle";

/** `EndWhy`'s numbers; 0 is no reason. */
export const END_WHY = { past: 1, noTerminal: 2, set: 3, missingCrossover: 4 } as const;

export function endWhyText(why: number, vehicle: Vehicle): string | undefined {
  switch (why) {
    case END_WHY.past: return t("endWhy.past", { vehicle });
    case END_WHY.noTerminal: return t("endWhy.noTerminal");
    case END_WHY.set: return t("endWhy.set");
    case END_WHY.missingCrossover: return t("upgrades.terminalMissingCrossover");
    default: return undefined;
  }
}

/** The reason with what to do about it, for a full turning resource's advice; none where the kind's own advice is the better one. */
export function endWhyAdvice(why: number, vehicle: Vehicle): string | undefined {
  if (why === END_WHY.set) return endWhyText(why, vehicle);
  if (why === END_WHY.missingCrossover) return `${endWhyText(why, vehicle)} ${t("endWhy.addCrossover")}`;
  return undefined;
}

/** What an end left open to any platform says of trains that still use one; none for a set end, which A opens. */
export function openEndText(line: LineInput, stats: LineStats | undefined, ids: readonly string[]): string | undefined {
  const why = endWhyAt(line, stats, ids);
  return why === END_WHY.set ? undefined : endWhyText(why, stats?.tram ? "tram" : "train");
}

/** The reason of `line`'s end at the station with stop nodes `ids`, 0 where it has none or ends elsewhere. */
export function endWhyAt(line: LineInput, stats: LineStats | undefined, ids: readonly string[]): number {
  const why = stats?.runRows?.why ?? [];
  return Math.max(0, ...why.filter((_, run) => ids.includes(runStops(line.stops, stats?.backRun, run).at(-1) ?? "")));
}
