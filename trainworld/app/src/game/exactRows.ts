// T-4896, T-5416, T-6207: a rail line's stops per run (`TrackApi::line_visits`) as the exact list's rows,
// `platNumbers` joining `TrackApi::line_platform_visits` onto those rows, and the stop count the panel and Edit stops banner share. No DOM, so the tests run in node.

import type { LineInput, LineStats } from "./types";
import { turnedLine } from "./turnedLine";

/** A row of the list: the run (0 out, 1 back), its index in that run's stored stops, every stored `(run, runIdx)` stop
 * this row stands for (its own, plus any dropped closing copy or merged terminus), the stop's slot in the
 * line's per-stop counts (-1 when uncounted), the station, its platform `(side, platPlace)`,
 * whether the player chose that platform (`pin` 1 Pinned, 0 Auto, 2 Any), and the exact hop `(afterRun, afterHop, afterFrom, afterTo)` that follows it */
export interface Visit { run: number; runIdx: number; stops: [run: number, runIdx: number][]; place: number; node: number; side: number; platPlace: number; pin: number; afterRun: number; afterHop: number; afterFrom: number; afterTo: number }

function sameStop(a: Visit, b: Visit): boolean {
  if (a.node !== b.node) return false;
  if (a.side < 0 || b.side < 0) return true;
  return a.side === b.side && a.platPlace === b.platPlace;
}

/** `line_visits` (seven numbers a visit: `[run, place, node, stops_here, side, plat_place, pin]`) as the list's rows:
 * only where trains stop, and each shared terminus once, since the way back starts at the far terminus and ends back
 * at the first. When `flip` is true (matching simple mode's north/west-first orientation) and run 1 has stops, starts
 * the cycle with run 1 followed by run 0 so the displayed first terminus matches simple mode while keeping true `(run, runIdx)`. */
export function exactRows(v: ArrayLike<number>, flip = false): Visit[] {
  const byRun: [Visit[], Visit[]] = [[], []];
  const runStops: [number[], number[]] = [[], []];
  for (let k = 0; k + 6 < v.length; k += 7) {
    const run = v[k];
    if (run !== 0 && run !== 1) continue;
    const idx = runStops[run].length;
    const node = v[k + 2];
    runStops[run].push(node);
    if (v[k + 3] !== 1) continue;
    byRun[run].push({ run, runIdx: idx, stops: [[run, idx]], place: v[k + 1], node, side: v[k + 4], platPlace: v[k + 5], pin: v[k + 6], afterRun: run, afterHop: idx, afterFrom: node, afterTo: -1 });
  }
  const order: (0 | 1)[] = flip && byRun[1].length > 0 ? [1, 0] : [0, 1];
  const out: Visit[] = [];
  for (const run of order) {
    const closed = runStops[run].length >= 3 && runStops[run][0] === runStops[run][runStops[run].length - 1];
    let rows = byRun[run];
    if (closed && rows.length > 1 && rows[rows.length - 1].node === rows[0].node) {
      rows[0].stops.push(...rows[rows.length - 1].stops);
      rows = rows.slice(0, -1);
    }
    for (const row of rows) {
      const last = out[out.length - 1];
      if (last && last.run !== row.run && sameStop(last, row)) {
        last.afterRun = row.run;
        last.afterHop = row.runIdx;
        last.afterFrom = row.node;
        last.stops.push(...row.stops);
        continue;
      }
      out.push(row);
    }
  }
  if (out.length > 1 && sameStop(out[out.length - 1], out[0])) {
    const popped = out.pop()!;
    out[0].stops.push(...popped.stops);
  }
  for (const r of out) {
    const stops = runStops[r.afterRun];
    r.afterFrom = stops?.[r.afterHop] ?? r.node;
    r.afterTo = stops?.[r.afterHop + 1] ?? -1;
  }
  return out;
}

/** T-6207: for each `[node, side, place, run, runIdx]` pair from `TrackApi::line_platform_visits`, the 1-based row
 * numbers of the stops lighting `${node}/${side}/${place}`, ascending and deduplicated. */
function platRows(rows: readonly Visit[], pairs: ArrayLike<number>): Map<string, number[]> {
  const rowOf = new Map<string, number>();
  for (let k = 0; k < rows.length; k++) {
    for (const [run, runIdx] of rows[k].stops) rowOf.set(`${run}/${runIdx}`, k + 1);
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

/** Single stop-count rule shared by the line inspector panel and the Edit stops banner. Only an
 * exact line lists its runs' visits; a simple line's visits (T-5416) are its Pinned/Auto platforms, not rows. */
export function displayedStopCount(l: Pick<LineInput, "stops">, st: LineStats | undefined): number {
  if (st?.exact && st.visits?.length) return exactRows(st.visits).length;
  const turned = st ? turnedLine(l.stops, st) : null;
  return turned ? turned.rows.length : l.stops.length - (st?.loop ? 1 : 0);
}
