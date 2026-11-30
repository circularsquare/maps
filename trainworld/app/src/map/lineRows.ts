import { ROW, type RunRows } from "./runRows";

/**
 * T-4812 (stage 2 of T-4809): what a line's strokes are drawn from, worked out from the rows of each run the sim sends
 * (`ClockLine.runRows`, `runRows.ts`): per entry of the line's path, the window of its piece it runs, its track, the stops
 * it passes inside it (where its stroke is cut, and the stretch each part is in), and which tracks of its piece some run
 * takes (whether a double is drawn as one stroke).
 */

/** One entry of a path as its rows tell it */
export interface EntryRow {
  /** window of the piece, fractions from its end a */
  lo: number;
  hi: number;
  track: number;
  /** the lower track index of the pair the piece draws as one, -1 for none */
  pair: number;
  /** where a stop inside the window cuts it, as fractions of the window along the entry's own direction; null for none */
  cuts: number[] | null;
  /** the stretch of each part (one more than the cuts), counted from the run's first stop */
  stretch: number[];
  /** the entry's rows, from and to (not included) among the run's */
  from: number;
  to: number;
}

/** per entry of `path[from..to)`, the index of its first row among `rows` (and the end of the last), or null where the
 * rows do not follow the path piece by piece and way by way (the line then falls back to whole pieces) */
export function matchRows(rows: readonly number[], path: readonly number[], from: number, to: number): Int32Array | null {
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

/** entry `k` of a run (its rows `first[k]` to `first[k + 1]`) */
export function entryOf(rows: readonly number[], first: Int32Array, k: number): EntryRow {
  const from = first[k], to = first[k + 1], dir = rows[from * ROW + 4];
  let lo = 1, hi = 0;
  for (let r = from; r < to; r++) {
    lo = Math.min(lo, rows[r * ROW + 2]);
    hi = Math.max(hi, rows[r * ROW + 3]);
  }
  const span = hi - lo, cuts: number[] = [], stretch = [rows[from * ROW + 5]];
  for (let r = from + 1; r < to; r++) {
    // (rows run in the entry's own direction: a part ends where the next begins)
    cuts.push(dir === 0 ? (rows[r * ROW + 2] - lo) / span : (hi - rows[r * ROW + 3]) / span);
    stretch.push(rows[r * ROW + 5]);
  }
  return { lo, hi, track: rows[from * ROW + 1], pair: rows[from * ROW + 6], cuts: cuts.length ? cuts : null, stretch, from, to };
}

/** a line's runs as its rows follow its path */
export interface LineRows {
  /** per entry of the plan's path: the rows of the part its trains run, else of the plan outside it (faded) */
  entries: EntryRow[];
  /** per entry of the return run's own path (`ClockLine.back`) */
  back: EntryRow[];
  /** per entry of the plan's path, its window (`ClockLine.windows`' format: from, to; empty where every entry runs its whole piece) */
  windows: number[];
  /** the tracks some run takes, each way: `(piece * 64 + track) * 2 + dir` */
  taken: Set<number>;
  /** the rows, as a cache key: both runs' and the faded plan's, with -1 between */
  key: number[];
}

/** The rows of a line against its plan's path (`runStart`, `runEnd` the part its trains run) and return run; null where
 * the line has none, or they do not follow the path */
export function lineRows(rr: RunRows | undefined, planPath: readonly number[], runStart: number, runEnd: number, back: readonly number[]): LineRows | null {
  if (!rr) return null;
  const f0 = matchRows(rr.own, planPath, runStart, runEnd);
  // (the plan outside the part its trains run, before and after, as one path)
  const out = [...planPath.slice(0, runStart), ...planPath.slice(runEnd)];
  const ff = matchRows(rr.faded, out, 0, out.length);
  const f1 = rr.back.length ? matchRows(rr.back, back, 0, back.length) : null;
  if (!f0 || !ff || (rr.back.length && !f1) || (!rr.back.length && back.length)) return null;
  const entries: EntryRow[] = [];
  for (let k = 0; k < planPath.length; k++) entries.push(k >= runStart && k < runEnd ? entryOf(rr.own, f0, k - runStart) : entryOf(rr.faded, ff, k < runStart ? k : k - (runEnd - runStart)));
  const backE: EntryRow[] = f1 ? back.map((_, j) => entryOf(rr.back, f1, j)) : [];
  const taken = new Set<number>();
  for (const rows of [rr.own, rr.back]) for (let i = 0; i < rows.length; i += ROW) taken.add((rows[i] * 64 + rows[i + 1]) * 2 + rows[i + 4]);
  const windows = entries.some((e) => e.lo > 0 || e.hi < 1) ? entries.flatMap((e) => [e.lo, e.hi]) : [];
  return { entries, back: backE, taken, windows, key: [...rr.own, -1, ...rr.back, -1, ...rr.faded] };
}
