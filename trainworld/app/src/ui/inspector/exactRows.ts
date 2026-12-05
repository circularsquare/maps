// T-4896, T-5416: a rail line's stops per run (`TrackApi::line_visits`) as the exact list's rows, the Pinned/Auto cue
// of a platform, and the stop count the panel and the Edit stops banner share. No DOM, so the tests run in node.

import { planStopsOf, type LineInput, type LineStats } from "../../game/types";
import { turnedLine } from "../../game/turnedLine";

/** A row of the list: the run (0 out, 1 back), its index in that run's stored stops, the stop's place in the
 * line's stops (-1 where the way back stops at other stations than the way out), the station, its platform `(side, platPlace)`,
 * whether the player chose that platform (`pin` 1 Pinned, 0 Auto), and the exact hop `(afterRun, afterHop, afterFrom, afterTo)` that follows it */
export interface Visit { run: number; runIdx: number; place: number; node: number; side: number; platPlace: number; pin: number; afterRun: number; afterHop: number; afterFrom: number; afterTo: number }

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
    byRun[run].push({ run, runIdx: idx, place: v[k + 1], node, side: v[k + 4], platPlace: v[k + 5], pin: v[k + 6], afterRun: run, afterHop: idx, afterFrom: node, afterTo: -1 });
  }
  const order: (0 | 1)[] = flip && byRun[1].length > 0 ? [1, 0] : [0, 1];
  const out: Visit[] = [];
  for (const run of order) {
    for (const row of byRun[run]) {
      const last = out[out.length - 1];
      if (last && last.run !== row.run && sameStop(last, row)) {
        last.afterRun = row.run;
        last.afterHop = row.runIdx;
        last.afterFrom = row.node;
        continue;
      }
      out.push(row);
    }
  }
  const loopClosed = out.length > 1 && out[0].run === 0 && out[out.length - 1].run === 0
    && runStops[0].length >= 3 && runStops[0][0] === runStops[0][runStops[0].length - 1]
    && out[out.length - 1].node === out[0].node;
  if (loopClosed || (out.length > 1 && sameStop(out[out.length - 1], out[0]))) out.pop();
  for (const r of out) {
    const stops = runStops[r.afterRun];
    r.afterFrom = stops?.[r.afterHop] ?? r.node;
    r.afterTo = stops?.[r.afterHop + 1] ?? -1;
  }
  return out;
}

/** T-5416: whether the line's stop at platform `(side, place)` of station `node` is Pinned (1) or Auto (0), from
 * `line_visits`; -1 when no run stops there. Side 2 (a one-way or one-track station's one platform) is either side,
 * and place 255 names no track, so it matches any. Pinned wins where the two runs differ. */
export function platPin(v: ArrayLike<number>, node: number, side: number, place: number): number {
  let pin = -1;
  for (let k = 0; k + 6 < v.length; k += 7) {
    if (v[k + 2] !== node || v[k + 3] !== 1 || (side !== 2 && v[k + 4] !== side)) continue;
    if (place !== 255 && v[k + 5] !== 255 && v[k + 5] !== place) continue;
    pin = Math.max(pin, v[k + 6]);
  }
  return pin;
}

/** T-5432: the line's plan closes on its first stop. `st` is what its trains run, so for a partly built line (T-3474)
 * the plan's own ends say it. */
export function planLoops(l: Pick<LineInput, "stops" | "planStops">, st: Pick<LineStats, "loop"> | undefined): boolean {
  const p = l.planStops;
  return p ? p.length >= 3 && p[0] === p[p.length - 1] : !!st?.loop;
}

/** Single stop-count rule shared by the line inspector panel and the Edit stops banner: the stops of its plan, which
 * the map draws and Edit stops edits (T-5432: a partly built line's too, not only the part its trains run). Only an
 * exact line lists its runs' visits; a simple line's visits (T-5416) are its Pinned/Auto platforms, not rows. */
export function displayedStopCount(l: Pick<LineInput, "stops" | "planStops">, st: LineStats | undefined): number {
  if (st?.exact && st.visits?.length) return exactRows(st.visits).length;
  const turned = st && !l.planStops ? turnedLine(l.stops, st) : null;
  return turned ? turned.rows.length : planStopsOf(l).length - (planLoops(l, st) ? 1 : 0);
}
