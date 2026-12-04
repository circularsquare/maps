// T-3165: a game that has just loaded has any hand-set train or bus count above the panel's cap
// (the whole trains the track runs plus one, `trainCap`) lowered to it. Once per load; a cap that
// falls later, from a track edit, leaves counts alone until the player edits the count.
// T-5433: the clock worker lowers them in `restart` (workers/clockMain.ts), before the load's snapshot goes to demand:
// a cap comes from the track alone (round trips, `line_held`'s limits), and a count edited after the snapshot started
// the load's solve over.

import type { TrackApi } from "../wasm/track/sim";
import { LINE_INFO_STRIDE } from "../workers/infoRows";
import { trainCap, type LineStats } from "./types";

/** A hand-set line's counts lowered to their caps, from `held` (`TrackApi.line_held`, asked only for a line of more
 * than one train) and each level's round trip; null where none is over. */
export function loweredCounts(st: Pick<LineStats, "loop" | "oneWay">, trains: readonly number[], tripS: readonly number[], held: () => ArrayLike<number>): [number, number, number] | null {
  if (trains.every((n) => n <= 1)) return null;
  const d = held();
  const to = trains.map((n, lev) => {
    // T-3526: the headway the count is capped by, else (an older answer) the line's limit
    const s = d[36 + lev] > 0 ? d[36 + lev] : d[21 + 5 * lev];
    return s > 0 ? Math.min(n, trainCap(st, tripS[lev], s)) : n;
  }) as [number, number, number];
  return to.some((n, lev) => n !== trains[lev]) ? to : null;
}

export type CapApi = Pick<TrackApi, "lines_info" | "line_share_of" | "line_period_count" | "line_auto" | "line_totals" | "line_loop" | "line_one_way" | "line_held" | "set_train_counts_unrecorded">;

/** Every hand-set count over its cap lowered, off the undo history; true if any was. Lines go in `lines_info` order,
 * each `line_held` read after the lowerings before it. */
export function lowerOverCap(a: CapApi): boolean {
  const li = a.lines_info();
  let lowered = false;
  for (let i = 0; i < li.length; i += LINE_INFO_STRIDE) {
    const id = li[i];
    // a pair's derived share runs on its whole line's counts, lowered with that line
    if (a.line_share_of(id) >= 0) continue;
    // T-3542: a line of four or five rows keeps its counts (a three-row edit would set its midday and afternoon to the
    // morning's); a headway line is capped by the sim (`auto_counts`/`trim_auto`), never switched off headways
    if (a.line_period_count(id) > 3 || a.line_auto(id).length === 3) continue;
    // (T-5001: a line on both pairs counts its whole line's trains)
    const totals = a.line_totals(id), trains = totals.length === 6 ? [totals[0], totals[1], totals[2]] : [li[i + 13], li[i + 14], li[i + 15]];
    const loopKind = a.line_loop(id);
    const loop = loopKind === 1 ? "circle" : loopKind === 2 ? "balloon" : null; // i18n-ignore
    const to = loweredCounts({ loop, oneWay: a.line_one_way(id) }, trains, [li[i + 10], li[i + 11], li[i + 12]], () => a.line_held(id));
    if (to && a.set_train_counts_unrecorded(id, ...to) === 0) lowered = true;
  }
  return lowered;
}
