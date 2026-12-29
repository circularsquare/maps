// Why a line's end uses one of its platforms. The sim decides it (`EndWhy` in sim/src/track/net/turn_end.rs); every
// text about it reads it from here.

import { t } from "../i18n";
import { runStops } from "./lineRuns";
import type { LineInput, LineStats } from "./types";
import { vehicleOf, type Vehicle } from "./vehicle";

/** `EndWhy`'s numbers; 0 is no reason. */
export const END_WHY = { past: 1, noTerminal: 2, set: 3, missingCrossover: 4, noRoom: 5 } as const;

export function endWhyText(why: number, vehicle: Vehicle): string | undefined {
  switch (why) {
    case END_WHY.past: return t("endWhy.past", { vehicle });
    case END_WHY.noTerminal: return t("endWhy.noTerminal", { vehicle });
    case END_WHY.set: return t("endWhy.set", { vehicle });
    case END_WHY.missingCrossover: return t("upgrades.terminalMissingCrossover", { vehicle });
    case END_WHY.noRoom: return t("endWhy.noRoom", { vehicle });
    default: return undefined;
  }
}

/** The reason, as a full turning resource's advice; none where the kind's own advice is the better one. */
export function endWhyAdvice(why: number, vehicle: Vehicle): string | undefined {
  return why === END_WHY.set || why === END_WHY.missingCrossover ? endWhyText(why, vehicle) : undefined;
}

/** What an end left open to any platform says of trains that still use one; none for a set end, which A opens. */
export function openEndText(line: LineInput, stats: LineStats | undefined, ids: readonly string[]): string | undefined {
  const why = endWhyAt(line, stats, ids);
  return why === END_WHY.set ? undefined : endWhyText(why, stats ? vehicleOf(stats) : "train");
}

export function endingRuns(line: LineInput, stats: LineStats | undefined, ids: readonly string[]): number[] {
  if (stats?.loop === "circle") return [];
  return (stats?.oneWay ? [0] : [0, 1]).filter((run) => ids.includes(runStops(line.stops, stats?.backRun, run).at(-1) ?? ""));
}

/** The reason of each of `line`'s ends at the station with stop nodes `ids`, 0 for none. */
export function endWhys(line: LineInput, stats: LineStats | undefined, ids: readonly string[], why: ArrayLike<number> = stats?.runRows?.why ?? []): number[] {
  return endingRuns(line, stats, ids).filter((run) => run < why.length).map((run) => why[run]);
}

/** The highest of `endWhys`, 0 where `line` has no reason there or ends elsewhere. */
export function endWhyAt(line: LineInput, stats: LineStats | undefined, ids: readonly string[]): number {
  return Math.max(0, ...endWhys(line, stats, ids));
}
