/**
 * T-4811 (stage 1 of T-4809): where each run of a line's trains runs, as the sim sends it (`TrackApi.line_run_rows`).
 * A row is one track's stretch of one piece between two stops: `[piece, track, w0, w1, dir, stretch, pair]`, `ROW` numbers.
 * `track` is the track's index in its piece's `ClockEdge.offsets`; `w0`, `w1` the window of the piece it runs over as
 * fractions from its end a; `dir` 0 a to b; `stretch` the stops passed since the run began (0 from the first to the second);
 * `pair` the lower track index of the pair of tracks the piece draws as one (two tracks keeping to their sides), -1 for a
 * track drawn alone.
 */
export const ROW = 7;

/** Partner-platform way or past-stop platform walk, in plane coordinates (as `run_samples`). */
export interface WayPts {
  /** Which run the trip is on (0 or 1). */
  run: 0 | 1;
  /** Which end of that run (0 start, 1 end). */
  end: 0 | 1;
  /** Platform for a walk (0 own, 1 other); undefined for a partner way. */
  place?: 0 | 1;
  /** Distance window along `run` (m) that this way or walk covers. */
  s0: number;
  s1: number;
  /** Flat `[x0, y0, ...]` plane coordinates, uniformly spaced over `[s0, s1]`. */
  pts: number[];
}

export interface RunRows {
  /** run 1 is run 0 backward, each row on its track's partner (or the same two-way track) over the same window: `back` is empty */
  mirror: boolean;
  /** trains carry on forward into the other run at the end of run 0 / run 1, instead of reversing there */
  runsOn: [boolean, boolean];
  /** the end of run 0 / run 1 spreads its turn across its Terminal's platforms (`LineSvc::ends`) */
  spreads: [boolean, boolean];
  /** why the end of run 0 / run 1 uses one platform (`END_WHY`), 0 for no reason */
  why?: [number, number];
  /** run 0's rows, and run 1's where it is not a mirror (nor the one run of a line run one way round) */
  own: number[];
  back: number[];
  /** Per sent run, ranges of [folded entry, spine 0/1 or turn 2/3, raw entry, count]. */
  drawing?: number[][];
  /** throat length (m) from each run's last stop back to the outermost divergence/join node; 0 where not turning */
  throat: [number, number];
  /** partner-platform ways for spreading ends (`line_run_rows`) */
  alt: WayPts[];
  /** platform walks past each turning stop (`line_run_rows`) */
  walks: WayPts[];
}

/** `TrackApi.line_run_rows`: `[flags, n0, rows0, n1, rows1, throat0, throat1, nWays, ...ways, nWalks, ...walks, ...drawing]`.
 * Flags: 1 mirror, 2/4 runs on, 8/16 spreads, then 3 bits each from 32 and 256 for `why` at the end of run 0/1; undefined
 * for none. */
export function runRowsOf(v: ArrayLike<number>): RunRows | undefined {
  if (!v.length) return undefined;
  let at = 1;
  const block = () => {
    const n = v[at] * ROW, out = Array.from({ length: n }, (_, i) => v[at + 1 + i]);
    at += 1 + n;
    return out;
  };
  const [own, back] = [block(), block()];
  const throat: [number, number] = at + 2 <= v.length ? [v[at], v[at + 1]] : [0, 0];
  at += 2;
  const alt: WayPts[] = [];
  if (at < v.length) {
    const nWays = v[at++];
    for (let w = 0; w < nWays; w++) {
      const run = v[at++] as 0 | 1, end = v[at++] as 0 | 1, s0 = v[at++], s1 = v[at++], n = v[at++];
      const pts = Array.from({ length: n * 2 }, (_, i) => v[at + i]);
      at += n * 2;
      alt.push({ run, end, s0, s1, pts });
    }
  }
  const walks: WayPts[] = [];
  if (at < v.length) {
    const nWalks = v[at++];
    for (let w = 0; w < nWalks; w++) {
      const run = v[at++] as 0 | 1, end = v[at++] as 0 | 1, place = v[at++] as 0 | 1, s0 = v[at++], s1 = v[at++], n = v[at++];
      const pts = Array.from({ length: n * 2 }, (_, i) => v[at + i]);
      at += n * 2;
      walks.push({ run, end, place, s0, s1, pts });
    }
  }
  const drawing: number[][] = [];
  while (at < v.length) {
    const n = v[at++] * 4;
    drawing.push(Array.from({ length: n }, () => v[at++]));
  }
  return {
    mirror: (v[0] & 1) !== 0,
    runsOn: [(v[0] & 2) !== 0, (v[0] & 4) !== 0],
    spreads: [(v[0] & 8) !== 0, (v[0] & 16) !== 0],
    why: [(v[0] >> 5) & 7, (v[0] >> 8) & 7],
    own, back, throat, alt, walks, drawing,
  };
}

const NO_PATH: number[] = [];
const ownPaths = new WeakMap<RunRows, number[]>();
const backPaths = new WeakMap<RunRows, number[]>();

function foldPath(rows: readonly number[], cache: WeakMap<RunRows, number[]>, rr: RunRows): number[] {
  let out = cache.get(rr);
  if (out) return out;
  out = [];
  for (let i = 0; i < rows.length; i += ROW) {
    const p = (rows[i] << 1) | rows[i + 4];
    if (!out.length || out[out.length - 1] !== p) out.push(p);
  }
  cache.set(rr, out);
  return out;
}

/** Run 0's piece path (`edge << 1 | dir`, consecutive entries on one piece and way folded into one, matching `app_path`)
 * derived from `rr.own`, empty when `rr` is absent or empty. Cached by `rr` so callers keep reference equality across builds. */
export function ownPathOf(rr: RunRows | undefined): number[] {
  return rr && rr.own.length ? foldPath(rr.own, ownPaths, rr) : NO_PATH;
}

/** The path a drawn train follows for run 0: `ownPathOf(l.runRows)` for a rail line with rows, else `l.path` (a bus,
 * ferry, or a line with no running service). */
export function runPathOf(l: { bus?: unknown; path: number[]; runRows?: RunRows }): number[] {
  return !l.bus && l.runRows?.own.length ? ownPathOf(l.runRows) : l.path;
}

/** Per folded entry of `rows` (`rr.own` or `rr.back`, matching `ownPathOf`/`backPathOf`), its `[min(w0), max(w1)]` window. */
export function foldedRowWindows(rows: readonly number[]): number[] {
  const out: number[] = [];
  let last = -1;
  for (let i = 0; i < rows.length; i += ROW) {
    const p = (rows[i] << 1) | rows[i + 4], w0 = rows[i + 2], w1 = rows[i + 3];
    if (p !== last) {
      out.push(w0, w1);
      last = p;
    } else {
      const k = out.length - 2;
      if (w0 < out[k]) out[k] = w0;
      if (w1 > out[k + 1]) out[k + 1] = w1;
    }
  }
  return out;
}

/** T-4814: the return run's piece path (`edge << 1 | dir`, consecutive entries on one piece and way folded into one,
 * matching `app_path`) derived from `rr.back`, empty when `rr` is absent or mirrored. Cached by `rr` so callers keep
 * reference equality across builds. */
export function backPathOf(rr: RunRows | undefined): number[] {
  return rr && rr.back.length ? foldPath(rr.back, backPaths, rr) : NO_PATH;
}

/** Where a line's two runs go on one piece: per run, flat `[track, w0, w1, dir]`; `key` the same as text */
export interface PieceTracks { runs: [number[], number[]]; key: string }
const pieceTracks = new WeakMap<RunRows, Map<number, PieceTracks>>();

/** The tracks a line's runs use, by piece, undefined without rows. Cached by `rr`. */
export function runTracks(rr: RunRows | undefined): Map<number, PieceTracks> | undefined {
  if (!rr?.own.length) return undefined;
  let out = pieceTracks.get(rr);
  if (out) return out;
  out = new Map();
  for (const run of [0, 1]) {
    const partner = run === 1 && rr.mirror, rows = run === 0 || partner ? rr.own : rr.back;
    for (let i = 0; i < rows.length; i += ROW) {
      let q = out.get(rows[i]);
      if (!q) out.set(rows[i], (q = { runs: [[], []], key: "" }));
      q.runs[run].push(partner && rows[i + 6] >= 0 ? 1 - rows[i + 1] : rows[i + 1], rows[i + 2], rows[i + 3], partner ? 1 - rows[i + 4] : rows[i + 4]);
    }
  }
  for (const q of out.values()) q.key = q.runs.join("|");
  pieceTracks.set(rr, out);
  return out;
}

/** The pieces whose middle the line's trains reach, going either way: a line may turn on a piece short of it. A mirrored
 * run's rows back have the same windows. */
export function piecesReached(rr: RunRows | undefined): Set<number> {
  const out = new Set<number>();
  for (const rows of rr ? [rr.own, rr.back] : []) {
    for (let i = 0; i < rows.length; i += ROW) if (rows[i + 2] <= 0.5 && rows[i + 3] > 0.5) out.add(rows[i]);
  }
  return out;
}

/** Whether the line's trains run on track `track` of `piece`. A mirrored run's rows back are not sent: on a pair drawn
 * as one they take the other track. */
export function runsOnTrack(rr: RunRows, piece: number, track: number): boolean {
  const on = (rows: readonly number[], partner: boolean) => {
    for (let i = 0; i < rows.length; i += ROW) if (rows[i] === piece && (rows[i + 1] === track || (partner && rows[i + 6] >= 0))) return true;
    return false;
  };
  return on(rr.own, rr.mirror) || on(rr.back, false);
}
