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
  return { entries, back: backE, taken, windows, key: [...rr.own, -1, ...rr.back, -1, ...rr.faded, -1, rr.mirror ? 1 : 0] };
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

/** T-4813: a part of a piece's window (fractions from its end a) and the stroke segment that draws it */
export interface Cover {
  lo: number;
  hi: number;
  stroke: number;
}

const COVER_EPS = 1e-3;

/** The window `a`..`b` of an entry whose first stroke is `first`, as its strokes cover it: one, or one per part where
 * stops cut it (`cuts`, fractions of the window along the entry's travel direction; `strokes` one more than they are) */
export function entryCover(a: number, b: number, rev: boolean, cuts: readonly number[] | null, strokes: readonly number[] | null, first: number): Cover[] {
  if (!cuts || !strokes) return [{ lo: a, hi: b, stroke: first }];
  const f = [0, ...cuts, 1], span = b - a, out: Cover[] = [];
  for (let i = 0; i + 1 < f.length; i++) out.push({ lo: rev ? b - f[i + 1] * span : a + f[i] * span, hi: rev ? b - f[i] * span : a + f[i + 1] * span, stroke: strokes[i] });
  return out;
}

/** The strokes under a run's entry over the window `a`..`b` of its piece, in its travel direction: `stroke` per part and the
 * fractions along the window where it changes (`at`, one fewer). A part no stroke covers takes `fallback`. */
export function strokesAlong(cover: readonly Cover[], a: number, b: number, rev: boolean, fallback: number): { at: number[]; stroke: number[] } {
  const span = b - a;
  if (!(span > 0)) return { at: [], stroke: [fallback] };
  const inner: number[] = [];
  for (const c of cover) for (const x of [c.lo, c.hi]) if (x > a + COVER_EPS && x < b - COVER_EPS) inner.push(x);
  inner.sort((x, y) => x - y);
  const marks = [a];
  for (const x of inner) if (x - marks[marks.length - 1] > COVER_EPS) marks.push(x);
  marks.push(b);
  const stroke: number[] = [], change: number[] = [];
  for (let i = 0; i + 1 < marks.length; i++) {
    const mid = (marks[i] + marks[i + 1]) / 2, c = cover.find((v) => v.lo - COVER_EPS <= mid && mid <= v.hi + COVER_EPS), s = c ? c.stroke : fallback;
    if (stroke.length && stroke[stroke.length - 1] === s) continue;
    if (stroke.length) change.push(marks[i]);
    stroke.push(s);
  }
  if (!rev) return { at: change.map((x) => (x - a) / span), stroke };
  return { at: change.map((x) => (b - x) / span).reverse(), stroke: stroke.reverse() };
}
