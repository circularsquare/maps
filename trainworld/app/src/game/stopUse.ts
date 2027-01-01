// T-8686: a stop set to boarding only or disembarking only that no rider can use in that direction.
import { ridesOn, runStops } from "./lineRuns";
import { ALIGHT_ONLY, BOARD_ONLY, onlyFor, type LineStats } from "./types";

/** `run` is the one direction the stop can't be used in, null for every direction that stops there. */
export type UselessStop = { station: string; run: 0 | 1 | null };

export function uselessStops(stops: readonly string[], st: LineStats): UselessStop[] {
  const only = st.stopOnly;
  if (!only) return [];
  const runs: (0 | 1)[] = st.oneWay ? [0] : [0, 1];
  const calls = runs.map((r) => runStops(stops, st.backRun, r).filter((s) => (((st.stopRuns?.[s] ?? 3) >> r) & 1) !== 0));
  const kind = (s: string, r: 0 | 1) => onlyFor(only[s], r);
  // a run's last stop is never one to board at: boarding there belongs to the run its trains carry on into
  const boardable = (r: 0 | 1, end = -1) => calls[r].slice(0, end).filter((s) => kind(s, r) !== ALIGHT_ONLY);
  const leavable = (r: 0 | 1, from = 0) => calls[r].slice(from).filter((s) => kind(s, r) !== BOARD_ONLY);
  const carries = (from: 0 | 1, to: 0 | 1) => ridesOn(st, from) && st.runsOn![from] === to;

  const useless = new Map<string, (0 | 1)[]>();
  for (const r of runs) {
    const later = runs.filter((q) => carries(r, q)).flatMap((q) => leavable(q));
    const earlier = runs.filter((p) => carries(p, r)).flatMap((p) => boardable(p));
    const used = new Map<string, boolean>();
    calls[r].forEach((s, i) => {
      const k = kind(s, r);
      if (!k) return;
      const other = (t: string) => t !== s;
      const use = k === BOARD_ONLY
        ? i < calls[r].length - 1 && (leavable(r, i + 1).some(other) || later.some(other))
        : boardable(r, i).some(other) || earlier.some(other);
      used.set(s, use || !!used.get(s));
    });
    for (const [s, use] of used) if (!use) useless.set(s, [...(useless.get(s) ?? []), r]);
  }
  return [...useless].map(([station, bad]) => ({ station, run: bad.length < runs.filter((r) => calls[r].includes(station)).length ? bad[0] : null }));
}
