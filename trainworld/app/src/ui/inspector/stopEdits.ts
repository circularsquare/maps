// The Line Inspector's stop edits, keyed by stop ref so queued edits follow their stop across changes.
import type { LineStats } from "../../game/types";
import type { EditOp } from "../../workers/protocol";

/** A stop named by its station and which visit of it (a loop passes some twice), so an edit still points at it after
 * the edits queued before it changed the list. */
export type StopRef = { s: string; n: number };
export const refAt = (stops: readonly string[], i: number): StopRef => ({ s: stops[i], n: stops.slice(0, i).filter((x) => x === stops[i]).length });
export const indexOfRef = (stops: readonly string[], r: StopRef): number => {
  let seen = 0;
  for (let k = 0; k < stops.length; k++) if (stops[k] === r.s && seen++ === r.n) return k;
  return -1;
};


type Turns = Pick<LineStats, "loop" | "reversals">;
/** Whether a click on the dot of the stop at `at` takes it off the line, in the line panel and a group's view: null where the
 * line needs it, being one of its last two, a loop's end or one of its last three, or where trains turn back. `ends`: a
 * Shift-click ends the line there. A line `turned` round a loop has one dot for all visits of a station. */
export function stopDot(stops: readonly string[], st: Turns, at: readonly number[], turned = false): { ends: boolean } | null {
  if (!at.length || at.some((i) => st.reversals?.includes(i))) return null;
  if (turned) return new Set(stops).size > 2 ? { ends: false } : null;
  const n = stops.length, end = at[0] === 0 || at[0] === n - 1;
  if (n <= 2 || (st.loop && (end || n <= 3))) return null;
  return { ends: !end && !st.loop };
}

/** The edit of such a click, asked for at its turn: null if the stop has gone since, or the line needs it now. */
export const dotEdit = (line: number, at: StopRef, ends: boolean, turned = false) => (cur: readonly string[], st: Turns): EditOp | null => {
  const i = indexOfRef(cur, at);
  const dot = i < 0 ? null : stopDot(cur, st, turned ? cur.flatMap((s, k) => (s === at.s ? [k] : [])) : [i], turned);
  if (!dot || (ends && !dot.ends)) return null;
  return ends ? { op: "endLineAt", line, index: i } : { op: "dropStop", line, station: Number(at.s) };
};
