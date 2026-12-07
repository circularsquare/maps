/**
 * T-4811 (stage 1 of T-4809): where each run of a line's trains runs, as the sim sends it (`TrackApi.line_run_rows`).
 * A row is one track's stretch of one piece between two stops: `[piece, track, w0, w1, dir, stretch, pair]`, `ROW` numbers.
 * `track` is the track's index in its piece's `ClockEdge.offsets`; `w0`, `w1` the window of the piece it runs over as
 * fractions from its end a; `dir` 0 a to b; `stretch` the stops passed since the run began (0 from the first to the second);
 * `pair` the lower track index of the pair of tracks the piece draws as one (two tracks keeping to their sides), -1 for a
 * track drawn alone.
 */
export const ROW = 7;

export interface RunRows {
  /** run 1 is run 0 backward, each row on its track's partner (or the same two-way track) over the same window: `back` is empty */
  mirror: boolean;
  /** trains carry on forward into the other run at the end of run 0 / run 1, instead of reversing there */
  runsOn: [boolean, boolean];
  /** run 0's rows, and run 1's where it is not a mirror (nor the one run of a line run one way round) */
  own: number[];
  back: number[];
  /** the plan a partly built line does not run yet (T-3474), before and after the part it runs */
  faded: number[];
  /** T-5350: alternate platform & opposing crossover leg rows at 2-platform Terminal scissors termini */
  extra?: number[];
}

/** `TrackApi.line_run_rows`: `[flags, n0, rows0, n1, rows1, nf, rowsf, (ne, rowse)?]`, flags 1 mirror, 2 and 4 runs on at the end of run 0 and run 1; undefined for none */
export function runRowsOf(v: ArrayLike<number>): RunRows | undefined {
  if (!v.length) return undefined;
  let at = 1;
  const block = () => {
    const n = v[at] * ROW, out = Array.from({ length: n }, (_, i) => v[at + 1 + i]);
    at += 1 + n;
    return out;
  };
  const [own, back, faded] = [block(), block(), block()];
  const extra = at < v.length ? block() : undefined;
  return { mirror: (v[0] & 1) !== 0, runsOn: [(v[0] & 2) !== 0, (v[0] & 4) !== 0], own, back, faded, ...(extra?.length ? { extra } : {}) };
}

const NO_BACK: number[] = [];
const backPaths = new WeakMap<RunRows, number[]>();

/** T-4814: the return run's piece path (`edge << 1 | dir`, consecutive entries on one piece and way folded into one,
 * matching `app_path`) derived from `rr.back`, empty when `rr` is absent or mirrored. Cached by `rr` so callers keep
 * reference equality across builds. */
export function backPathOf(rr: RunRows | undefined): number[] {
  if (!rr || !rr.back.length) return NO_BACK;
  let out = backPaths.get(rr);
  if (out) return out;
  out = [];
  for (let i = 0; i < rr.back.length; i += ROW) {
    const p = (rr.back[i] << 1) | rr.back[i + 4];
    if (!out.length || out[out.length - 1] !== p) out.push(p);
  }
  backPaths.set(rr, out);
  return out;
}

/** Whether the line's trains run on track `track` of `piece`, over its built run and the plan it does not run yet. A
 * mirrored run's rows back, and the plan's, are not sent: on a pair drawn as one they take the other track. */
export function runsOnTrack(rr: RunRows, piece: number, track: number): boolean {
  const on = (rows: readonly number[], partner: boolean) => {
    for (let i = 0; i < rows.length; i += ROW) if (rows[i] === piece && (rows[i + 1] === track || (partner && rows[i + 6] >= 0))) return true;
    return false;
  };
  return on(rr.own, rr.mirror) || on(rr.back, false) || on(rr.faded, true) || on(rr.extra ?? [], false);
}

/** A stretch of a piece run 1 runs that run 0's strokes do not draw (window `lo`..`hi` from end a) */
export interface RowLeft {
  piece: number;
  track: number;
  lo: number;
  hi: number;
  reversed: boolean;
  stretch: number;
}

/** The sub-intervals of `[lo, hi]` not covered by any `[a, b]` pair in `have`, in ascending order. */
export function uncoveredSpans(have: readonly number[] | undefined, lo: number, hi: number): [number, number][] {
  if (!(hi > lo + EPS)) return [];
  if (!have?.length) return [[lo, hi]];
  const spans: [number, number][] = [];
  for (let j = 0; j < have.length; j += 2) spans.push([have[j], have[j + 1]]);
  spans.sort((a, b) => a[0] - b[0]);
  const gaps: [number, number][] = [];
  let at = lo;
  for (const [a, b] of spans) {
    if (b <= at + EPS) continue;
    if (a >= hi - EPS) break;
    if (a > at + EPS) gaps.push([at, a]);
    at = Math.max(at, b);
  }
  if (hi > at + EPS) gaps.push([at, hi]);
  return gaps;
}

/** T-4812: the parts of run 1's rows that run 0's rows do not cover, in run 1's order, by what its stroke is told apart by
 * (`key` of a row's piece and track): a double drawn as one stroke is covered by either of its tracks. A part run 1 passes
 * twice is left once. */
export function rowsLeft(rr: RunRows, key: (piece: number, track: number) => number | string): Map<number | string, RowLeft[]> {
  const cover = new Map<number | string, number[]>(), out = new Map<number | string, RowLeft[]>();
  const add = (k: number | string, lo: number, hi: number) => {
    const v = cover.get(k);
    if (v) v.push(lo, hi);
    else cover.set(k, [lo, hi]);
  };
  for (let i = 0; i < rr.own.length; i += ROW) add(key(rr.own[i], rr.own[i + 1]), rr.own[i + 2], rr.own[i + 3]);
  for (let i = 0; i < rr.back.length; i += ROW) {
    const piece = rr.back[i], track = rr.back[i + 1], k = key(piece, track);
    for (const [glo, ghi] of uncoveredSpans(cover.get(k), rr.back[i + 2], rr.back[i + 3])) {
      const left: RowLeft = { piece, track, lo: glo, hi: ghi, reversed: rr.back[i + 4] === 1, stretch: rr.back[i + 5] };
      const v = out.get(k);
      if (v) v.push(left);
      else out.set(k, [left]);
      add(k, left.lo, left.hi);
    }
  }
  return out;
}

const EPS = 1e-3;
