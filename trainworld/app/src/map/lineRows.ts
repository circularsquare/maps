import { ROW, type RunRows } from "./runRows";

/**
 * T-4812 (stage 2 of T-4809): the rows of each run the sim sends (`ClockLine.runRows`, `runRows.ts`) against the line's
 * path: per entry, the window of its piece it runs, its track, and the stops it passes inside it. (T-5854: line strokes
 * are drawn from `ClockRender.lineRails`; the marks' path tables read these until T-5855.)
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
  /** T-5349: per part, the track index when consecutive rows on the same (piece, dir) switch tracks; null when all parts use `track` */
  tracks: number[] | null;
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
  const track0 = rows[from * ROW + 1], tracks = [track0];
  let multiTrack = false;
  for (let r = from + 1; r < to; r++) {
    // (rows run in the entry's own direction: a part ends where the next begins)
    cuts.push(span > 0 ? (dir === 0 ? (rows[r * ROW + 2] - lo) / span : (hi - rows[r * ROW + 3]) / span) : 0);
    stretch.push(rows[r * ROW + 5]);
    const tr = rows[r * ROW + 1];
    tracks.push(tr);
    if (tr !== track0) multiTrack = true;
  }
  return { lo, hi, track: track0, pair: rows[from * ROW + 6], cuts: cuts.length ? cuts : null, stretch, tracks: multiTrack ? tracks : null, from, to };
}

/** a line's runs as its rows follow its path (until T-5855, for the marks' path tables alone) */
export interface LineRows {
  /** per entry of the plan's path: the rows of the part its trains run, else of the plan outside it (faded) */
  entries: EntryRow[];
  /** per entry of the return run's own path (`ClockLine.back`) */
  back: EntryRow[];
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
  return { entries, back: backE };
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
