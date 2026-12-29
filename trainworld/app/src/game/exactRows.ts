// T-4896, T-5416, T-6207: a rail line's stops per run (`TrackApi::line_visits`) as the exact list's rows,
// `platNumbers` joining `TrackApi::line_platform_visits` onto those rows, and the stop count the panel and Edit stops banner share. No DOM, so the tests run in node.

import type { LineInput, LineStats } from "./types";
import { turnedLine } from "./turnedLine";

/** A row of the list: the run (0 out, 1 back), its place on the line (`PlaceRef`), every stored `(run, index)` stop
 * this row stands for (its own, plus any dropped closing copy or merged terminus), the stop's slot in the
 * line's per-stop counts (-1 when uncounted), the station, its platform `(side, platPlace)`,
 * whether the player chose that platform (`pin` 1 Pinned, 0 Auto, 2 Any), and `next`, the stop of its run that the hop after it leaves from */
export interface Visit { run: number; n: number; stops: [run: number, index: number][]; place: number; node: number; side: number; platPlace: number; pin: number; next: { run: number; hop: number; n: number } }

function sameStop(a: Visit, b: Visit): boolean {
  if (a.node !== b.node) return false;
  if (a.side < 0 || b.side < 0) return true;
  return a.side === b.side && a.platPlace === b.platPlace;
}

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
      if (last && last.run !== row.run && sameStop(last, row)) {
        last.next = row.next;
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

/** What stands at a place: a waypoint, or a stop of one way (a line's end is one of both), with its platform or its share of
 * the track. */
interface Stand { n: number; what: string; plat: string; at: number }
function standing({ visits = [], vias = [] }: Places): Stand[] {
  const out: Stand[] = vias.map((v) => ({ n: v.n, what: `via/${v.edge}/${v.slot}`, plat: String(v.run), at: v.at }));
  for (let k = 0; k + 6 < visits.length; k += 7) {
    const [run, , node, n, side, plat] = visits.slice(k, k + 7), what = `${run}/${node}`;
    // (a lap's first stop is also its last)
    if (!out.some((x) => x.n === n && x.what === what)) out.push({ n, what, plat: `${side}/${plat}`, at: 0 });
  }
  return out;
}

/** The place now of the stop or waypoint `ref` names, which the edits sent before its own may have moved. Null where it is
 * gone, or where some of several alike are: a click never means another one. */
export function placeNow(st: Places | undefined, { n, seen }: PlaceRef): number | null {
  if (!st) return null;
  const was = standing(seen), now = st === seen ? was : standing(st);
  const find = (it: Stand): number | null => {
    // (a waypoint the map has just moved is not yet on the sim's decimetre)
    const alike = (all: Stand[], anyPlat: boolean) => all.filter((x) => x.what === it.what && (anyPlat || x.plat === it.plat) && Math.abs(x.at - it.at) < 0.01).map((x) => x.n).sort((a, b) => a - b);
    const same = (anyPlat: boolean) => {
      const then = alike(was, anyPlat), left = alike(now, anyPlat);
      return left.length === then.length ? left[then.indexOf(it.n)] : null;
    };
    const own = same(false);
    if (own !== null) return own;
    // a stop that has become the line's end is one with the other way's, on the platform trains arrive at
    const end = same(true);
    return end !== null && now.filter((x) => x.n === end).length > 1 ? end : null;
  };
  const found = new Set(was.filter((x) => x.n === n).map(find));
  return found.size === 1 ? [...found][0] : null;
}

/** Single stop-count rule shared by the line inspector panel and the Edit stops banner. Only an
 * exact line lists its runs' visits; a simple line's visits (T-5416) are its Pinned/Auto platforms, not rows. */
export function displayedStopCount(l: Pick<LineInput, "stops">, st: LineStats | undefined): number {
  if (st?.exact && st.visits?.length) return exactRows(st.visits).length;
  const turned = st ? turnedLine(l.stops, st) : null;
  return turned ? turned.rows.length : l.stops.length - (st?.loop ? 1 : 0);
}
