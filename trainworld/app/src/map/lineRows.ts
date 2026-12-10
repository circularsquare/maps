import { ROW, type RunRows } from "./runRows";

/**
 * Per-entry run-0 windows derived from `ClockLine.runRows` (`runRows.ts`), for readers that only need run 0's piece
 * windows (schematic cut and graph).
 */

/** per entry of `path[from..to)`, the index of its first row among `rows` (and the end of the last), or null where the
 * rows do not follow the path piece by piece and way by way */
function matchRows(rows: readonly number[], path: readonly number[], from: number, to: number): Int32Array | null {
  const n = rows.length / ROW, first = new Int32Array(to - from + 1);
  let r = 0;
  for (let k = from; k < to; k++) {
    first[k - from] = r;
    const p = path[k], piece = p >> 1, dir = p & 1, again = k + 1 < to && path[k + 1] === p;
    let took = 0;
    while (r < n && rows[r * ROW] === piece && rows[r * ROW + 4] === dir && !(again && took)) {
      r++;
      took++;
    }
    if (!took) return null;
  }
  first[to - from] = r;
  return r === n ? first : null;
}

/** T-4814: per entry of run 0's `path`, its window `[lo, hi]` from `rr.own`, or empty where every entry runs its whole piece
 * (for readers that only need run 0's windows, such as the schematic cut and graph). */
export function runWindowsOf(rr: RunRows | undefined, path: readonly number[]): number[] {
  if (!rr || !rr.own.length || !path.length) return [];
  const f = matchRows(rr.own, path, 0, path.length);
  if (!f) return [];
  const out: number[] = [];
  let any = false;
  for (let k = 0; k < path.length; k++) {
    let lo = 1, hi = 0;
    for (let r = f[k]; r < f[k + 1]; r++) {
      lo = Math.min(lo, rr.own[r * ROW + 2]);
      hi = Math.max(hi, rr.own[r * ROW + 3]);
    }
    if (lo > 0 || hi < 1) any = true;
    out.push(lo, hi);
  }
  return any ? out : [];
}
