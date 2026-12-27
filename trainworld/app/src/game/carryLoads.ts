// A line's riders per stretch carried onto a changed stop list (T-1419): while demand solves for an
// edited network, the map's hover and the panels keep showing the line's last figures where its stops still are (Traffic's
// widths: map/trafficHold.ts `widthsOn`).
// Pure, no signals (checks/t1419-carry.mjs runs it in node).

import { figuresFit } from "./lineRuns";
import type { DemandView } from "./demand";
import { splitFilter, type PurposeFilter, type PurposeKey } from "./purposes";

/** What makes two stop ids the same place: the station itself, or its complex (game/complexView.ts). */
export type StopKey = (id: string) => string;

/** At least this share of the new stops must have been on the line before; a line rebuilt beyond
 * that is shown blank. */
const KEEP_SHARE = 0.5;

/**
 * `loads[period]` as `LineDemand.loads` lays them out for the stops `was` (run 0's stretches, then
 * run 1's in its own travel order), made over for the stops `now`; null when too few of the new
 * stops were on the line. A new stretch between two stops that were on the line takes the busiest
 * old stretch it covers, so a stop added between two others leaves both halves as the old whole and
 * a stop removed leaves the busier side; a stretch next to a new end stop is 0.
 */
export function carryLoads(loads: readonly Float32Array[], was: readonly string[], now: readonly string[], key: StopKey = (s) => s): Float32Array[] | null {
  const m = was.length, n = now.length;
  if (n < 2 || !figuresFit(loads, m)) return null;
  const before = was.map(key);
  // each new stop's place on the old line, in order (a loop's first stop comes twice)
  const at = new Int32Array(n).fill(-1);
  let known = 0;
  for (let i = 0, from = 0; i < n; i++) {
    const k = key(now[i]);
    for (let j = from; j < m; j++) {
      if (before[j] !== k) continue;
      at[i] = j;
      from = j + 1;
      known++;
      break;
    }
  }
  if (known < 2 || known < KEEP_SHARE * n) return null;
  // for each new stretch the old ones it covers, [lo, hi), or none
  const lo = new Int32Array(n - 1).fill(-1), hi = new Int32Array(n - 1);
  for (let k = 0; k < n - 1; k++) {
    let a = k, b = k + 1;
    while (a >= 0 && at[a] < 0) a--;
    while (b < n && at[b] < 0) b++;
    if (a < 0 || b >= n) continue;
    lo[k] = at[a];
    hi[k] = at[b];
  }
  return loads.map((p) => {
    const out = new Float32Array(2 * (n - 1));
    for (let k = 0; k < n - 1; k++) {
      if (lo[k] < 0) continue;
      let fwd = 0, back = 0;
      for (let s = lo[k]; s < hi[k]; s++) {
        fwd = Math.max(fwd, p[s]);
        // run 1's stretch j covers run 0's stretch m - 2 - j
        back = Math.max(back, p[m - 1 + (m - 2 - s)]);
      }
      out[k] = fwd;
      out[n - 1 + (n - 2 - k)] = back;
    }
    return out;
  });
}

/** The purpose a line's figures under `filter` are of (`splitFilter`, T-7842). */
export function purposeOnLine<F extends PurposeFilter>(dv: DemandView | null, lineId: string, filter: F): F | "longer" {
  const riders = (key: PurposeKey) => dv?.purposes?.get(key)?.lines.get(lineId)?.ridersPerDay ?? 0;
  return splitFilter(filter, riders("holidays"), riders("longer"));
}

/** A line's riders per segment and period as the hover and the panels show them: one purpose's, or all. With
 * `now`, the line's stops as they are, and figures for other stops than those, the figures carried
 * onto `now` (T-1419, `carryLoads`) while demand solves for the edit; `key` makes a station and its
 * complex one place. */
export function lineLoadsFor(dv: DemandView | null, lineId: string, purpose: PurposeFilter = "all", now?: readonly string[], key?: StopKey, back?: number): Float32Array[] | undefined {
  if (!dv) return undefined;
  const d = dv.lines.get(lineId), shown = purposeOnLine(dv, lineId, purpose);
  // a purpose with no riders anywhere has no entry: zeros, not "unknown"
  const loads = shown === "all" ? d?.loads : dv.purposes?.get(shown)?.lines.get(lineId)?.loads ?? d?.loads.map((p) => new Float32Array(p.length));
  if (!now || figuresFit(loads, now.length, back, d)) return loads;
  if (!loads?.length) return undefined;
  if (!d?.stops || d.backCount !== undefined || back !== undefined) return undefined;
  const id = now.join(",");
  const had = carried.get(loads);
  if (had?.now === id) return had.out ?? undefined;
  const out = carryLoads(loads, d.stops, now, key);
  carried.set(loads, { now: id, out });
  return out ?? undefined;
}
const carried = new WeakMap<Float32Array[], { now: string; out: Float32Array[] | null }>();
