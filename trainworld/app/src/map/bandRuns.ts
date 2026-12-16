// The runs a line is laid out as for `lineBands` (T-4814, T-5464).

import type { BandEdge } from "./bandConstants";

/** Singles and doubles contribute to corridor order, but do not decide where two lines part. */
export const ordersByTrack = (count: number) => count > 2;

/** `tracks`: per path entry, mean offset of the line's tracks in metres left looking a to b,
 * NaN where unknown. `back` / `backTracks`: the return run's path and track
 * offsets where it uses edges `path` does not. */
export interface BandLine { id: number; ok: boolean; path: number[]; bus?: unknown; tracks?: ArrayLike<number>; back?: number[]; backTracks?: ArrayLike<number> }
/** T-4814: one run inside `lineBands`: `key` is `id` for run 0 and `BACK_KEY + id` for a return run with its own legs,
 * while `id` is always the real line id (so `order` and ribbons stay keyed by the real line). */
export const BACK_KEY = 1_000_000_000;
/** `retrace` (T-6117): a chained run's entries [from, to) on which its return leg comes back the way it went out */
export interface BandRun { key: number; id: number; ok: boolean; path: number[]; bus?: unknown; tracks?: ArrayLike<number>; retrace?: readonly [number, number] }

/** T-6117: whether run `r`'s entry k is its line's return leg coming back the way it went out: all of a return run, a
 * chained run's `retrace` */
export const turnedAt = (r: BandRun, k: number) => r.key >= BACK_KEY || (!!r.retrace && k >= r.retrace[0] && k < r.retrace[1]);
/** T-6117: +1 where run `r`'s line runs a to b along entry k on its way out, -1 b to a (its return leg turned), so left and
 * right are read one way along a stretch whichever of the line's runs or tracks is read there */
export const outWay = (r: BandRun, k: number): 1 | -1 => (((r.path[k] & 1) === 1) === turnedAt(r, k) ? 1 : -1);

/** T-4814: expand rail lines into runs for `lineBands`: run 0 (`key = id`) and, where `back` uses an edge `path` does not,
 * run 1 (`key = BACK_KEY + id`). T-5464: where one of the two carries on into the other (a loop or balloon terminal), the
 * line is one run, so its order is worked out round the loop as its trains run it. */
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
      const retrace = retraceOf(l.path, back, first, d, ends);
      chained.set(l, (run = { pb, bp, run: { key: l.id, id: l.id, ok: true, path: [...a, ...b.slice(d)], tracks, ...(retrace && { retrace }) } }));
    }
    out.push(run.run);
  }
  return out;
}

/** T-6117: of a chained run (its way out `out`, its return part `back`, `out` first or not, `d` entries shared at the
 * join), the entries on which it comes back the way it went out: going away from the join along `back`, from its first
 * entry at a node `out` passes on its own side of the join (the stem back), not the loop's far half before it, whose
 * trains go the same way round as on the near half */
function retraceOf(out: number[], back: number[], first: boolean, d: number, ends: ReadonlyMap<number, BandEdge>): [number, number] | undefined {
  // the node entry p leaves (`to` false) or reaches
  const node = (p: number, to: boolean) => { const e = ends.get(p >> 1); return e && (((p & 1) === 1) === to ? e.a : e.b); };
  // (out first: the nodes it leaves, before the join; out after: those it reaches)
  const passed = new Set(out.map((p) => node(p, !first)));
  passed.delete(undefined);
  if (first) {
    for (let j = d; j < back.length; j++) if (passed.has(node(back[j], false))) return [out.length + j - d, out.length + back.length - d];
  } else {
    for (let j = back.length - 1 - d; j >= 0; j--) if (passed.has(node(back[j], true))) return [0, j + 1];
  }
  return undefined;
}
/** T-5464: each chained line's run, kept while its line is, so a kept line is the same run */
const chained = new WeakMap<BandLine, { pb: number; bp: number; run: BandRun }>();
