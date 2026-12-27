// The one reader of `TrackApi.line_marks`, for the stops diagram and the timetable chart.

import { nearestStation } from "../../game/places";
import { linesByNum, world } from "../../game/world";
import type { LineInput } from "../../game/types";
import { t as tr, tSeries } from "../../i18n";

/** A flat junction or flat crossing on the route (T-629), after the stop `gap`, `at` of the way to
 * the next; `others`: the other lines that use or cross it. */
export interface RouteMark { crossing: boolean; gap: number; at: number; near: string; others: string[] }
export function marksFrom(d: Float64Array): RouteMark[] {
  const lines = world.value ? linesByNum(world.value) : new Map<number, LineInput>();
  const out: RouteMark[] = [];
  for (let i = 0; i + 5 < d.length; ) {
    const n = d[i + 5];
    const others = Array.from(d.subarray(i + 6, i + 6 + n), (o) => lines.get(o)?.name ?? tr("lineInspector.lineNum", { num: o }));
    out.push({ crossing: d[i] === 5, gap: d[i + 1], at: d[i + 2], near: nearestStation(d[i + 3], d[i + 4])?.name ?? "", others });
    i += 6 + n;
  }
  return out;
}

export function markTip(m: RouteMark): string {
  return tr(m.crossing ? "lineInspector.flatCrossing" : "lineInspector.flatJunction", { hasNear: !!m.near, near: m.near, hasOthers: m.others.length > 0, list: tSeries(m.others) });
}
