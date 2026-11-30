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
}

/** `TrackApi.line_run_rows`: `[flags, n0, rows0, n1, rows1, nf, rowsf]`, flags 1 mirror, 2 and 4 runs on at the end of run 0 and run 1; undefined for none */
export function runRowsOf(v: ArrayLike<number>): RunRows | undefined {
  if (!v.length) return undefined;
  let at = 1;
  const block = () => {
    const n = v[at] * ROW, out = Array.from({ length: n }, (_, i) => v[at + 1 + i]);
    at += 1 + n;
    return out;
  };
  const [own, back, faded] = [block(), block(), block()];
  return { mirror: (v[0] & 1) !== 0, runsOn: [(v[0] & 2) !== 0, (v[0] & 4) !== 0], own, back, faded };
}
