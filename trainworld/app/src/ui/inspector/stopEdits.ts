// The Line Inspector's stop edits on the line's plan (`planStopsOf`), the stops the core edits and the map draws, so a
// partly built line (T-3474, T-5448) is edited like any other: its trains' part (`l.stops`) is never the list edited.

/** A stop named by its station and which visit of it (a loop passes some twice), so an edit still points at it after
 * the edits queued before it changed the list. */
export type StopRef = { s: string; n: number };
export const refAt = (stops: readonly string[], i: number): StopRef => ({ s: stops[i], n: stops.slice(0, i).filter((x) => x === stops[i]).length });
export const indexOfRef = (stops: readonly string[], r: StopRef): number => {
  let seen = 0;
  for (let k = 0; k < stops.length; k++) if (stops[k] === r.s && seen++ === r.n) return k;
  return -1;
};

/** `cur` (the plan as it now is) without the stop `at` points at, or null where it is gone. A loop stops at every pass
 * of a station (T-3122), so all its visits go, and the line closes again on its new first stop (T-3050). */
export function withoutStop(cur: readonly string[], at: StopRef, loop: boolean): number[] | null {
  if (!loop) { const k = indexOfRef(cur, at); return k < 0 ? null : cur.filter((_, j) => j !== k).map(Number); }
  const left = cur.filter((s) => s !== at.s);
  if (left.length && left[0] !== left[left.length - 1]) left.push(left[0]);
  return left.map(Number);
}
