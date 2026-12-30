// T-4896, T-5416, T-6207: a rail line's stops per run (`TrackApi::line_visits`) as the exact list's rows,
// `platNumbers` joining `TrackApi::line_platform_visits` onto those rows, and the stop count the panel and Edit stops banner share. No DOM, so the tests run in node.

import type { LineInput, LineStats, LineVia } from "./types";
import { hopRow, turnedLine, type TurnHop, type TurnRow } from "./turnedLine";

/** A row of the list: the run (0 out, 1 back), its place on the line (`PlaceRef`), every stored `(run, index)` stop
 * this row stands for (its own, plus any dropped closing copy or merged terminus), the stop's slot in the
 * line's per-stop counts (-1 when uncounted), the station, its platform `(side, platPlace)`,
 * whether the player chose that platform (`pin` 1 Pinned, 0 Auto), and `next`, the stop of its run that the hop after it leaves from */
export interface Visit { run: number; n: number; stops: [run: number, index: number][]; place: number; node: number; side: number; platPlace: number; pin: number; next: { run: number; hop: number; n: number } }

/** `line_visits` (seven numbers a visit: `[run, place, node, n, side, plat_place, pin]`) as the list's rows:
 * each shared terminus once, since the way back starts at the far terminus and ends back
 * at the first. When `flip` is true (matching simple mode's north/west-first orientation) and run 1 has stops, starts
 * the cycle with run 1 followed by run 0 so the displayed first terminus matches simple mode while keeping true `(run, index)`. */
export function exactRows(v: ArrayLike<number>, flip = false): Visit[] {
  const byRun: [Visit[], Visit[]] = [[], []];
  for (let k = 0; k + 6 < v.length; k += 7) {
    const run = v[k];
    if (run !== 0 && run !== 1) continue;
    const hop = byRun[run].length, n = v[k + 3];
    byRun[run].push({ run, n, stops: [[run, hop]], place: v[k + 1], node: v[k + 2], side: v[k + 4], platPlace: v[k + 5], pin: v[k + 6], next: { run, hop, n } });
  }
  const order: (0 | 1)[] = flip && byRun[1].length > 0 ? [1, 0] : [0, 1];
  const out: Visit[] = [];
  for (const run of order) {
    let rows = byRun[run];
    // (a lap ends at the stop it starts at)
    if (rows.length > 1 && rows[rows.length - 1].n === rows[0].n) {
      rows[0].stops.push(...rows[rows.length - 1].stops);
      rows = rows.slice(0, -1);
    }
    for (const row of rows) {
      const last = out[out.length - 1];
      if (last && last.run !== row.run && last.n === row.n) {
        last.next = row.next;
        last.stops.push(...row.stops);
        continue;
      }
      out.push(row);
    }
  }
  if (out.length > 1 && out[out.length - 1].n === out[0].n) {
    const popped = out.pop()!;
    out[0].stops.push(...popped.stops);
  }
  return out;
}

/** T-6207: for each `[node, side, place, run, index]` pair from `TrackApi::line_platform_visits`, the 1-based row
 * numbers of the stops lighting `${node}/${side}/${place}`, ascending and deduplicated. */
function platRows(rows: readonly Visit[], pairs: ArrayLike<number>): Map<string, number[]> {
  const rowOf = new Map<string, number>();
  for (let k = 0; k < rows.length; k++) {
    for (const [run, index] of rows[k].stops) rowOf.set(`${run}/${index}`, k + 1);
  }
  const perPlat = new Map<string, Set<number>>();
  for (let i = 0; i + 4 < pairs.length; i += 5) {
    const n = rowOf.get(`${pairs[i + 3]}/${pairs[i + 4]}`);
    if (n === undefined) continue;
    const key = `${pairs[i]}/${pairs[i + 1]}/${pairs[i + 2]}`;
    (perPlat.get(key) ?? perPlat.set(key, new Set()).get(key)!).add(n);
  }
  return new Map([...perPlat].map(([key, nums]) => [key, [...nums].sort((a, b) => a - b)]));
}

/** The numbers each platform circle shows, joined ", ". */
export function platNumbers(rows: readonly Visit[], pairs: ArrayLike<number>): Map<string, string> {
  return new Map([...platRows(rows, pairs)].map(([key, nums]) => [key, nums.join(", ")]));
}

/** T-7864: the row a click on circle `plat` takes off where it shows more than one number: the highest. */
export function lastRowAt(rows: readonly Visit[], pairs: ArrayLike<number>, plat: string): Visit | undefined {
  const nums = platRows(rows, pairs).get(plat) ?? [];
  return nums.length > 1 ? rows[nums[nums.length - 1] - 1] : undefined;
}

/** The stops and waypoints of a line, as `lineStats` or the map has them. */
type Places = Pick<LineStats, "visits" | "vias">;
/** A stop or waypoint as a click names it: its place on the line (`Visit.n`, `LineVia.n`) in the lists the player saw. */
export type PlaceRef = { n: number; seen: Places };

/** What stands at each place: a stop of one way at a platform (a line's end is one of both ways), or a waypoint at a share of a
 * way's track. */
function standing({ visits = [], vias = [] }: Places): { n: number; what: string; at: number }[] {
  const out = vias.map((v) => ({ n: v.n, what: `via/${v.run}/${v.edge}/${v.slot}`, at: v.at }));
  for (let k = 0; k + 6 < visits.length; k += 7) {
    const [run, , node, n, side, plat] = visits.slice(k, k + 7), what = `${run}/${node}/${side}/${plat}`;
    // (a lap's first stop is also its last)
    if (!out.some((x) => x.n === n && x.what === what)) out.push({ n, what, at: 0 });
  }
  return out;
}

/** The place now of the stop or waypoint `ref` names, which the edits sent before its own may have moved. Null where it is
 * gone, or where some of several alike are: a click never means another one. */
export function placeNow(st: Places | undefined, { n, seen }: PlaceRef): number | null {
  if (!st) return null;
  const was = standing(seen), now = st === seen ? was : standing(st);
  const found = new Set(was.filter((x) => x.n === n).flatMap((it) => {
    // (a waypoint the map has just moved is not yet on the sim's decimetre)
    const alike = (all: typeof was) => all.filter((x) => x.what === it.what && Math.abs(x.at - it.at) < 0.01).map((x) => x.n).sort((a, b) => a - b);
    const then = alike(was), left = alike(now);
    return left.length === then.length ? [left[then.indexOf(n)]] : [];
  }));
  return found.size === 1 ? [...found][0] : null;
}

export type Call = { number: number; visit: Visit };
export type GapPlace = Call | { via: LineVia; before: boolean };

export function listedRows(n: number, loop: boolean, flip: boolean) {
  const rows = Array.from({ length: loop ? n - 1 : n }, (_, i) => {
    const gap = flip ? i - 1 : i;
    return { i, occ: loop && !i ? [0, n - 1] : [i], gaps: gap >= 0 && gap < n - 1 ? [{ gap, reverse: flip }] : [] };
  });
  return flip ? rows.reverse() : rows;
}

export function plainWaypoints(hops: TurnHop[], vias: LineVia[], n: number): GapPlace[] {
  if (!vias.length) return [];
  return hops.flatMap(({ gap, reverse }) => {
    const way = (run: number, at: number, before: boolean) => {
      const held = vias.filter(v => v.run === run && v.gap === at).map(via => ({ via, before }));
      return before ? held.reverse() : held;
    };
    const out = way(0, gap, reverse), back = way(1, n - 2 - gap, !reverse);
    return reverse ? back.concat(out) : out.concat(back);
  });
}

/** Rows in display order. A visit can stand for two stored stops, so walk both runs by their
 * stored indices to keep the waypoints on either side of a shared end. */
export function exactPlaces(rows: Pick<TurnRow, "occ" | "arc">[], visits: number[], vias: LineVia[], flip: boolean) {
  const calls = rows.map((): Call[] => []);
  const after = rows.map((): GapPlace[] => []);
  const leading: GapPlace[] = [];
  const rowOf = new Map<number, number>();
  rows.forEach((row, k) => row.occ.forEach(i => rowOf.set(i, k)));
  const runs: Call[][] = [[], []];
  const numbered = exactRows(visits, flip);
  let count = rows.length;
  numbered.forEach((visit, i) => {
    const call = { number: i + 1, visit };
    const k = rowOf.get(visit.place);
    if (k === undefined) count++;
    else calls[k].push(call);
    for (const [run, index] of visit.stops) runs[run][index] = call;
  });
  const hops: LineVia[][][] = [[], []];
  for (const via of vias) (hops[via.run][via.gap] ??= []).push(via);
  for (const run of flip ? [1, 0] : [0, 1]) {
    const way = runs[run], up = (run === 1) !== flip;
    let prev: number | undefined;
    let pending: GapPlace[] = [];
    const flush = (next?: number) => {
      if (!pending.length) return;
      const closing = prev !== undefined && next !== undefined && rows.length > 1 &&
        way[0] === way[way.length - 1] && (up ? prev === 0 && next === rows.length - 1 : next === 0 && prev === rows.length - 1);
      const reverse = prev === undefined || next === undefined || closing ? up : prev > next;
      let gap: number;
      if (closing) gap = rows.length - 1;
      else if (prev === undefined) gap = next === undefined ? -1 : up ? next : next - 1;
      else if (next === undefined) gap = up ? prev - 1 : prev;
      else gap = run === 0 ? hopRow(rows, prev, next) : hopRow(rows, next, prev);
      (after[gap] ?? leading).push(...(reverse ? pending.reverse() : pending));
      pending = [];
    };
    way.forEach((call, index) => {
      const k = rowOf.get(call.visit.place);
      if (k !== undefined) {
        flush(k);
        prev = k;
      } else if (call.visit.run === run && call.visit.stops[0][1] === index) pending.push(call);
      for (const via of hops[run][index] ?? []) pending.push({ via, before: false });
    });
    flush();
  }
  return { calls, after, leading, count, total: numbered.length };
}

export function displayedStopCount(l: Pick<LineInput, "stops">, st: LineStats | undefined): number {
  const rows = (st && turnedLine(l.stops, st))?.rows ?? listedRows(l.stops.length, !!st?.loop, false);
  return st?.exact ? exactPlaces(rows, st.visits ?? [], [], false).count : rows.length;
}
