// The runs a line is laid out as for `lineBands` (T-4814, T-5464), and cutting a chained run's profile back into them.

import { KNOT, type BandEdge, type BandProfile } from "./bandConstants";

/** `tracks` (T-4034): per path entry, the offset (m, left looking a to b) of the track it runs on where its piece is
 * drawn track by track, else NaN; absent for none. `back` / `backTracks` (T-4814): the return run's path and track
 * offsets where it uses edges `path` does not. */
export interface BandLine { id: number; ok: boolean; path: number[]; bus?: unknown; tracks?: ArrayLike<number>; back?: number[]; backTracks?: ArrayLike<number> }
/** T-4814: one run inside `lineBands`: `key` is `id` for run 0 and `BACK_KEY + id` for a return run with its own legs,
 * while `id` is always the real line id (so `order`, ribbons, and Traffic records stay keyed by the real line). T-5464:
 * `cut`, a line's two runs laid out as one: where its first run's entries start in `path` and how many, then its return run's. */
export const BACK_KEY = 1_000_000_000;
export interface BandRun { key: number; id: number; ok: boolean; path: number[]; bus?: unknown; tracks?: ArrayLike<number>; cut?: readonly number[] }

/** T-4814: expand rail lines into runs for `lineBands`: run 0 (`key = id`) and, where `back` uses an edge `path` does not,
 * run 1 (`key = BACK_KEY + id`). T-5464: where one of the two carries on into the other (a loop or balloon terminal), the
 * line is one run, so its order and bands are worked out round the loop as its trains run it (`cut`). */
export function expandRuns(lines: readonly BandLine[], ends: ReadonlyMap<number, BandEdge>): BandRun[] {
  // how run a carries on into run b: 2 on the same entry (cut at a stop mid-piece), 1 from its last node along another
  // edge, 0 not (a turnback)
  const into = (a: number[], b: number[]) => {
    const p = a[a.length - 1], q = b[0], ep = ends.get(p >> 1), eq = ends.get(q >> 1);
    return q === p ? 2 : (q >> 1) !== (p >> 1) && ep && eq && (p & 1 ? ep.a : ep.b) === (q & 1 ? eq.b : eq.a) ? 1 : 0;
  };
  const out: BandRun[] = [];
  for (const l of lines) {
    if (!l.ok || l.bus || !l.path.length) continue;
    const back = l.back ?? [];
    let pb = -1;
    if (back.length) {
      const fwd = new Set(l.path.map((p) => p >> 1));
      if (back.some((p) => !fwd.has(p >> 1))) pb = into(l.path, back);
    }
    const bp = pb < 0 ? 0 : into(back, l.path);
    if (pb <= 0 && bp <= 0) {
      out.push({ key: l.id, id: l.id, ok: true, path: l.path, tracks: l.tracks });
      if (pb === 0) out.push({ key: BACK_KEY + l.id, id: l.id, ok: true, path: back, tracks: l.backTracks });
      continue;
    }
    let run = chained.get(l);
    if (!run || run.pb !== pb || run.bp !== bp) {
      // (the surer join inside, the other the run's ends: a loop's lines cut at their stop on it are laid out round it whole)
      const first = pb >= bp, [a, ta, b, tb] = first ? [l.path, l.tracks, back, l.backTracks] : [back, l.backTracks, l.path, l.tracks];
      const d = (first ? pb : bp) === 2 ? 1 : 0, n = a.length + b.length - d, at = a.length - d;
      const tracks = ta || tb ? Float64Array.from({ length: n }, (_, k) => (k < at ? ta?.[k] : (k < a.length ? ta?.[k] : undefined) ?? tb?.[k - at]) ?? NaN) : undefined;
      const cut = first ? [0, a.length, at, b.length] : [at, b.length, 0, a.length];
      chained.set(l, (run = { pb, bp, run: { key: l.id, id: l.id, ok: true, path: [...a, ...b.slice(d)], tracks, cut } }));
    }
    out.push(run.run);
  }
  return out;
}
/** T-5464: each chained line's run, kept while its line is, so a kept line is the same run */
const chained = new WeakMap<BandLine, { pb: number; bp: number; run: BandRun }>();

/** entries [a, a + n) of profile p as one of their own; null where none of them is other than none (`nz`) */
export function entriesOf(p: BandProfile, a: number, n: number, nz: Uint8Array | undefined): BandProfile | null {
  if (nz && !nz.subarray(a, a + n).includes(1)) return null;
  const k0 = p[1 + a], k1 = p[1 + a + n], out = new Float32Array(2 + n + (k1 - k0) * KNOT);
  out[0] = n;
  for (let k = 0; k <= n; k++) out[1 + k] = p[1 + a + k] - k0;
  out.set(p.subarray(2 + p[0] + k0 * KNOT, 2 + p[0] + k1 * KNOT), 2 + n);
  return out;
}
