// T-4608: a pick between stations. With stations placed on track without cutting it (anchors, T-4037), a piece runs
// junction to junction past them, so a click picks the part of it between the stations either side of the pointer (or
// a station and the piece's end): the track model's `part_at`, counted by the anchors before the point. The edits of a
// pick name each part with its piece (`parts[k]` for `edges[k]`), and the track model cuts the parts out in the same
// edit (T-4518). A part's number is only good in the network it was read in: after a change it is read again at the
// clicks that picked it.

import { queryClock } from "../workers/clockClient";
import { lngLatToPack } from "./coords";
import { toLngLat } from "../map/geo";

/** In an edit's `parts`, the whole piece (the track model's `WHOLE`). */
export const WHOLE_PIECE = 0xffffffff;

/** Parts `from` to `to` of picked piece `edge`, which has `n` stations on it (so parts 0 to n) and is `len` m long; the
 * picked stretch runs `s0` to `s1` m from its end a (station middles, or the piece's ends); `at` the world points of
 * the clicks that picked it. */
export interface PickPart { edge: number; from: number; to: number; n: number; s0: number; s1: number; len: number; at: [number, number][] }

/** The world point (track model metres) of local point `at`. */
export function worldAt(at: [number, number]): [number, number] {
  const q = lngLatToPack(...toLngLat(at[0], at[1]));
  return [q.x, q.y];
}

/** Piece `edge`'s parts `from` to `to` by its marks (`part_marks`: length, then the stations' middles), or null where
 * that is the whole piece. */
function partFrom(edge: number, marks: number[], from: number, to: number, at: [number, number][]): PickPart | null {
  const len = marks[0], n = marks.length - 1;
  if (!n || (from <= 0 && to >= n)) return null;
  return { edge, from, to, n, s0: from > 0 ? marks[from] : 0, s1: to < n ? marks[to + 1] : len, len, at };
}

/** Each of `edges`' part under world point `at` and its marks, from the track model; null without an answer. */
async function partsUnder(edges: number[], at: [number, number]): Promise<Map<number, { k: number; marks: number[] }> | null> {
  const d = await queryClock({ what: "partsAt", edges, x: at[0], y: at[1] });
  if (!d) return null;
  const out = new Map<number, { k: number; marks: number[] }>();
  for (let i = 0; i + 2 < d.length; ) {
    const m = d[i + 2];
    out.set(d[i], { k: d[i + 1], marks: Array.from(d.subarray(i + 3, i + 3 + m)) });
    i += 3 + m;
  }
  return out;
}

/** The parts of `edges` under world point `at`: one each for a piece with stations on it (a piece with none is picked
 * whole); null without an answer. */
export async function partsAt(edges: number[], at: [number, number]): Promise<PickPart[] | null> {
  const got = await partsUnder(edges, at);
  if (!got) return null;
  return edges.flatMap((e) => {
    const g = got.get(e);
    const p = g ? partFrom(e, g.marks, g.k, g.k, [at]) : null;
    return p ? [p] : [];
  });
}

/** Part `p` grown to the part under world point `at` and every part between (Shift+click); null for the whole piece,
 * undefined without an answer. */
export async function grownTo(p: PickPart, at: [number, number]): Promise<PickPart | null | undefined> {
  const g = (await partsUnder([p.edge], at))?.get(p.edge);
  if (!g) return undefined;
  return partFrom(p.edge, g.marks, Math.min(p.from, g.k), Math.max(p.to, g.k), [...p.at, at]);
}

/** `parts` read again in the network now, at the clicks that picked them: each the span of the parts under its clicks;
 * null without an answer. A piece no longer live, or with no station left on it, drops out (whole). */
export async function partsAgain(parts: readonly PickPart[]): Promise<PickPart[] | null> {
  const asks = parts.flatMap((p) => p.at.map((at) => partsUnder([p.edge], at)));
  const got = await Promise.all(asks);
  if (got.some((g) => !g)) return null;
  let i = 0;
  return parts.flatMap((p) => {
    const ks = p.at.map(() => got[i++]!.get(p.edge));
    const marks = ks[0]?.marks;
    if (!marks?.length) return [];
    const k = ks.map((x) => x?.k ?? 0);
    const q = partFrom(p.edge, marks, Math.min(...k), Math.max(...k), p.at);
    return q ? [q] : [];
  });
}

/** Whether two lists of parts are the same parts. */
export const sameParts = (a: readonly PickPart[] = [], b: readonly PickPart[] = []) =>
  a.length === b.length && a.every((p, i) => p.edge === b[i].edge && p.from === b[i].from && p.to === b[i].to && p.s0 === b[i].s0 && p.s1 === b[i].s1);

/** An edit's pieces with their parts (`parts[k]` for `edges[k]`, `WHOLE_PIECE` for a whole piece), one entry per part;
 * no `parts` when every piece is whole. */
export function partsOp(edges: readonly number[], parts: readonly PickPart[] | undefined): { edges: number[]; parts?: number[] } {
  if (!parts?.length) return { edges: [...edges] };
  const by = new Map(parts.map((p) => [p.edge, p]));
  const es: number[] = [], ks: number[] = [];
  for (const e of edges) {
    const p = by.get(e);
    if (!p) { es.push(e); ks.push(WHOLE_PIECE); continue; }
    for (let k = p.from; k <= p.to; k++) es.push(e), ks.push(k);
  }
  return { edges: es, parts: ks };
}

/** Parts `a` and `b` of one piece as one: the parts from the first to the last (the parts between them too); null
 * where that is the whole piece. */
export function joinedPart(a: PickPart, b: PickPart): PickPart | null {
  const [lo, hi] = [a.from <= b.from ? a : b, a.to >= b.to ? a : b];
  if (lo.from <= 0 && hi.to >= a.n) return null;
  return { ...a, from: lo.from, to: hi.to, s0: lo.s0, s1: hi.s1, at: [...a.at, ...b.at] };
}

/** Part `p` run out to its piece's end a (`end` 0) or b (1): Shift+click joining it to track there; null where that
 * is the whole piece. */
export function toEnd(p: PickPart, end: 0 | 1): PickPart | null {
  const from = end === 0 ? 0 : p.from, to = end === 1 ? p.n : p.to;
  if (from <= 0 && to >= p.n) return null;
  return { ...p, from, to, s0: end === 0 ? 0 : p.s0, s1: end === 1 ? p.len : p.s1 };
}
