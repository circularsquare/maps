import { run0Stretch, stretchIndex } from "../game/lineRuns";

/**
 * T-4811 (stage 1 of T-4809): where each run of a line's trains runs, as the sim sends it (`TrackApi.line_run_rows`).
 * A row is one track's stretch of one piece between two stops: `[piece, slot, w0, w1, dir, stretch, pair]`, `ROW` numbers.
 * `slot` counts from the left looking from a to b; `w0`, `w1` the window of the piece it runs over as
 * fractions from its end a; `dir` 0 a to b; `stretch` the stops passed since the run began (0 from the first to the second);
 * `pair` the lower slot of the pair of tracks the piece draws as one (two tracks keeping to their sides), -1 for a
 * track drawn alone.
 */
export const ROW = 7;

/** Alternate-platform way or past-stop platform walk, in plane coordinates (as `run_samples`). */
export interface WayPts {
  /** Which run the trip is on (0 or 1). */
  run: 0 | 1;
  /** Which end of that run (0 start, 1 end). */
  end: 0 | 1;
  /** Platform track key (0..15). */
  place: number;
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
  /** Platform track keys each run's turning end uses, own platform first; empty where not turning. */
  places: [number[], number[]];
  /** why the end of run 0 / run 1 uses one platform (`END_WHY`), 0 for no reason */
  why?: [number, number];
  /** run 0's rows, and run 1's where it is not a mirror (nor the one run of a line run one way round) */
  own: number[];
  back: number[];
  /** Per sent run, ranges of [folded entry, spine 0/1 or turn 2/3, raw entry, count]. */
  drawing?: number[][];
  /** [piece, slot, w0, w1] windows against the track's direction across all platforms. */
  against?: number[];
  /** throat length (m) from each run's last stop back to the outermost divergence/join node; 0 where not turning */
  throat: [number, number];
  /** alternate-platform ways for turning ends (`line_run_rows`) */
  alt: WayPts[];
  /** platform walks past each turning stop (`line_run_rows`) */
  walks: WayPts[];
}

/** `TrackApi.line_run_rows`: `[flags, n0, rows0, n1, rows1, throat0, throat1, nPlaces0, ...places0, nPlaces1, ...places1,
 * nWays, ...ways, nWalks, ...walks, ...drawing, nAgainst, ...against]`. Flags: 1 mirror, 2/4 runs on, then 3 bits each from 32 and 256 for
 * `why` at the end of run 0/1; undefined for none. */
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
  const readPlaces = () => {
    if (at >= v.length) return [];
    const n = v[at++];
    const out = Array.from({ length: n }, (_, i) => v[at + i]);
    at += n;
    return out;
  };
  const places: [number[], number[]] = [readPlaces(), readPlaces()];
  const readWays = () => {
    const out: WayPts[] = [];
    if (at >= v.length) return out;
    const count = v[at++];
    for (let w = 0; w < count; w++) {
      const run = v[at++] as 0 | 1, end = v[at++] as 0 | 1, place = v[at++], s0 = v[at++], s1 = v[at++], n = v[at++];
      const pts = Array.from({ length: n * 2 }, (_, i) => v[at + i]);
      at += n * 2;
      out.push({ run, end, place, s0, s1, pts });
    }
    return out;
  };
  const alt = readWays();
  const walks = readWays();
  const drawing: number[][] = [];
  while (at < v.length && drawing.length < (back.length ? 2 : 1)) {
    const n = v[at++] * 4;
    drawing.push(Array.from({ length: n }, () => v[at++]));
  }
  return {
    mirror: (v[0] & 1) !== 0,
    runsOn: [(v[0] & 2) !== 0, (v[0] & 4) !== 0],
    places,
    why: [(v[0] >> 5) & 7, (v[0] >> 8) & 7],
    own, back, throat, alt, walks, drawing,
    ...(at < v.length ? { against: Array.from({ length: v[at++] * 4 }, () => v[at++]) } : {}),
  };
}

/** `rr` with the way back `back` (`app_path` entries, `TrackApi.line_back_path`): what a line owed its timetable is known
 * to run, in the page's patch and in the rows state alike. Alternate ways and walks of the old way back go. */
export function withWayBack(rr: RunRows | undefined, back: ArrayLike<number>): RunRows | undefined {
  if (!rr && !back.length) return undefined;
  const rows = Array.from(back).flatMap((p) => [p >> 1, 0, 0, 1, p & 1, 0, -1]);
  return rr ? { ...rr, back: rows, alt: rr.alt.filter((w) => w.run !== 1), walks: rr.walks.filter((w) => w.run !== 1) }
    : { mirror: false, runsOn: [false, false], places: [[], []], own: [], back: rows, throat: [0, 0], alt: [], walks: [] };
}

export type Against = Map<number, Map<number, number[]>>;

export function againstTracks(lines: Iterable<{ runRows?: RunRows }>): Against {
  const result: Against = new Map();
  for (const { runRows } of lines) {
    const a = runRows?.against;
    if (!a) continue;
    for (let i = 0; i < a.length; i += 4) {
      const piece = a[i], slot = a[i + 1];
      let tracks = result.get(piece);
      if (!tracks) result.set(piece, tracks = new Map());
      let spans = tracks.get(slot);
      if (!spans) tracks.set(slot, spans = []);
      let lo = a[i + 2], hi = a[i + 3], j = 0;
      while (j < spans.length && spans[j + 1] < lo) j += 2;
      let end = j;
      while (end < spans.length && spans[end] <= hi) {
        lo = Math.min(lo, spans[end]);
        hi = Math.max(hi, spans[end + 1]);
        end += 2;
      }
      spans.splice(j, end - j, lo, hi);
    }
  }
  return result;
}

export function againstIndex(spans: readonly number[], fraction: number): number {
  for (let i = 0; i < spans.length; i += 2) {
    if (fraction >= spans[i] && fraction <= spans[i + 1]) return i;
  }
  return -1;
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

/** Where a line's two runs go on one piece: per run, flat `[slot, w0, w1, dir]`; `key` the same as text */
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

function covers(rows: number[], i: number, fraction: number): boolean {
  const lo = rows[i + 2], hi = rows[i + 3];
  return lo < hi && lo <= fraction && (fraction < hi || hi === 1);
}

/** The pieces whose middle the line's trains reach, going either way: a line may turn on a piece short of it. A mirrored
 * run's rows back have the same windows. */
export function piecesReached(rr: RunRows | undefined): Set<number> {
  const out = new Set<number>();
  for (const rows of rr ? [rr.own, rr.back] : []) {
    for (let i = 0; i < rows.length; i += ROW) if (covers(rows, i, 0.5)) out.add(rows[i]);
  }
  return out;
}

/** A single stretch uses the usual both-ways figure. Where different stretches
 * overlap, only the directions actually passing here belong in the total.
 * -1 means no covered stretch. */
export function stretchOnEdge(stops: readonly string[], rr: RunRows | undefined, backRun: readonly string[] | undefined, edge: number, fraction = 0.5): number | Set<number> {
  if (!rr || stops.length < 2) return -1;
  let stretch: number | Set<number> | undefined;
  const passes = new Set<number>();
  for (let run = 0; run < 2; run++) {
    const rows = run ? rr.back : rr.own;
    const last = (run && backRun ? backRun : stops).length - 2;
    const before = passes.size;
    for (let i = 0; i < rows.length; i += ROW) {
      if (rows[i] !== edge || !covers(rows, i, fraction)) continue;
      // Turnbacks beyond a terminus still belong to the last stretch.
      const j = Math.min(rows[i + 5], last);
      const k = run0Stretch(stops, backRun, run, j);
      if (k < 0) continue;
      passes.add(stretchIndex(stops.length, run, j));
      // Two different return intervals can project onto the same outward one.
      stretch ??= k;
      if (stretch !== k || (run === 1 && passes.size - before > 1)) stretch = passes;
      if (rr.mirror) passes.add(stretchIndex(stops.length, 1, stops.length - 2 - j));
    }
  }
  return stretch ?? -1;
}

export function runsOnTrack(rr: RunRows, piece: number, slot: number): boolean {
  return runTracks(rr)?.get(piece)?.runs.some((run) => run.some((value, i) => i % 4 === 0 && value === slot)) ?? false;
}
