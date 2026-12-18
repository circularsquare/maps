// T-868: a selected train's next few stops with the riders getting off at each. The train's own
// loads on each stretch come from the boarding account (game/boarding.ts); the riders getting off
// at a stop are its load arriving times the line's alighting share there, as the account itself
// lets them off (`alight_shares` in sim/src/track/boarding.rs), so the figures agree with the
// train's loads: arriving less getting off plus boarding is the load leaving.

import { run0Stretch, runStops } from "../../game/lineRuns";
import type { BoardHour } from "../../game/boarding";
import { tripLoad } from "../../game/boarding";
import { clock } from "../../game/clock";
import { t as tr } from "../../i18n";
import { duration, exact as count, minutesText } from "../../game/format";
import { periodAt, PERIODS } from "../../game/periods";
import type { LineDemand } from "../../game/demand";
import type { LineInput, LineStats } from "../../game/types";
import { linesAtMap, stationNames, world } from "../../game/world";
import { sortLines } from "../../game/placeLineOrder";
import { profileS } from "../../map/networkEval";
import { complexes } from "../../game/complexView";
import { membersOf } from "../../game/complexes";
import { Chip } from "../widgets";
import { live } from "../../map/live";

/** Stops listed ahead of the train. */
const AHEAD = 4;

/** Whether run `r` receives riders staying aboard from another run (`fed`) and carries riders past
 * its last stop (`ridesOn`), matching `boarding.rs::line_carry`. */
export function runCarry(st: LineStats | undefined, n: number, r: number): { fed: boolean; ridesOn: boolean } {
  const ro = st?.runsOn;
  if (!ro) return { fed: false, ridesOn: false };
  const live = st.oneWay ? 1 : 2;
  const fits = (p: number) => p >= 0 && p < live && st.stopS[p].length === (p === 0 ? n : st.backRun?.length ?? n);
  const ok = (p: number) => fits(p) && fits(ro[p]);
  return { ridesOn: ok(r), fed: (ok(0) && ro[0] === r) || (ok(1) && ro[1] === r) };
}

/** The share of the riders arriving at each stop of run `r` who get off there, in period `p`
 * (travel order): demand's alightings over the riders it has arriving, the day's where none
 * arrive in the period. A port of `alight_shares` in boarding.rs. */
export function alightShares(dm: LineDemand, n: number, offset: number, fed: boolean, ridesOn: boolean): number[][] {
  const out: number[][] = [];
  const dayIn = new Array(n).fill(0), dayOff = new Array(n).fill(0);
  for (let p = 0; p < PERIODS.length; p++) {
    const b = dm.board?.[p], a = dm.alight?.[p];
    const row = new Array(n).fill(-1);
    out.push(row);
    if (!b || !a) continue;
    const at = (v: Float32Array, k: number) => Math.max(0, v[offset + k] ?? 0);
    let on = 0;
    if (fed) {
      let x = 0, low = 0;
      for (let k = 0; k < n; k++) { x -= at(a, k); low = Math.min(low, x); x += at(b, k); }
      on = -low;
    }
    for (let k = 0; k < n; k++) {
      const off = at(a, k);
      dayIn[k] += on;
      dayOff[k] += off;
      row[k] = on > 1e-6 ? Math.min(1, Math.max(0, off / on)) : -1;
      on = Math.max(0, on + at(b, k) - off);
    }
  }
  for (const row of out) {
    for (let k = 0; k < n; k++) if (row[k] < 0) row[k] = dayIn[k] > 1e-6 ? Math.min(1, Math.max(0, dayOff[k] / dayIn[k])) : 0;
    if (!ridesOn) row[n - 1] = 1;
  }
  return out;
}

/** Seconds into the trip at which it reaches offset `s` (m along its run). */
function reachAt(profile: number, s: number, from: number, to: number): number {
  const net = live.overlay?.renderer.net;
  if (!net) return NaN;
  let lo = from, hi = to;
  if (profileS(net, profile, hi) < s) return NaN;
  for (let k = 0; k < 40 && hi - lo > 0.5; k++) {
    const mid = (lo + hi) / 2;
    if (profileS(net, profile, mid) >= s) hi = mid;
    else lo = mid;
  }
  return hi;
}

export function TrainStops({ line, dm, board, trip, run, seg, stopS, profile, dep }: {
  line: LineInput; dm: LineDemand; board: BoardHour; trip: number; run: number; seg: number; stopS: number[]; profile: number; dep: number;
}) {
  const w = world.value;
  if (!w || !dm.board || !dm.alight) return null;
  const st = w.lineStats[line.id];
  const stops = runStops(line.stops, st?.backRun, run);
  const n = stops.length;
  if (n < 2) return null;
  // a circle's trip ends at its first stop again and carries on round as the next trip
  const last = st?.loop === "circle" ? n - 2 : n - 1;
  const names = stationNames(w);
  const { fed, ridesOn } = runCarry(st, line.stops.length, run);
  const shares = alightShares(dm, n, run * line.stops.length, fed, ridesOn);
  const load = (t: number) => tripLoad(board, trip, run0Stretch(line.stops, st?.backRun, run, t)) ?? 0;
  const net = live.overlay?.renderer.net;
  const tripS = net ? net.meta[profile * 4 + 2] : 0;
  const now = clock.now() - dep;
  const shift = w.lineStats[line.id]?.shift ?? 0;
  // T-886: the other lines calling at each stop or its complex, for changing trains
  const cx = complexes.value, linesAt = linesAtMap(w);
  const transfers = (s: string) => sortLines([...new Map(membersOf(cx, s).flatMap((m) => linesAt.get(m) ?? []).filter((l) => l.id !== line.id).map((l) => [l.id, l])).values()]);
  const rows: { name: string; inS: number; off: number; on: number; arriving: number; last: boolean; lines: LineInput[] }[] = [];
  for (let k = seg + 1; k <= last && rows.length < AHEAD; k++) {
    const arriving = load(k - 1);
    const at = reachAt(profile, (stopS[k] ?? 0) - 1, Math.max(0, now), tripS);
    const inS = Number.isFinite(at) ? Math.max(0, at - now) : NaN;
    const p = periodAt(clock.minute.value * 60 + shift + (Number.isFinite(inS) ? inS : 0));
    const end = k === n - 1 && !ridesOn;
    const off = end ? arriving : arriving * (shares[p]?.[k] ?? 0);
    const on = k === n - 1 ? 0 : Math.max(0, load(k) - (arriving - off));
    rows.push({ name: names.get(stops[k]) ?? tr("trainStops.aStation"), inS, off, on, arriving, last: end, lines: transfers(stops[k]) });
  }
  if (!rows.length) return null;
  return (
    <>
      <div class="h">{tr("trainStops.title")}<span class="right muted small">{tr("trainStops.gettingOff")}</span></div>
      <ul class="rows train-stops">
        {rows.map((r) => (
          <li data-tip={r.last
            ? tr("trainStops.lastTip", { name: r.name })
            : tr("trainStops.stopTip", { off: count(r.off), riders: count(r.arriving), name: r.name, on: count(r.on) })}>
            <span class="grow stop-name"><span class="name">{r.name}</span>{r.lines.length > 0 && <span class="bullets">{r.lines.map((l) => <Chip line={l} size="sm" />)}</span>}</span>
            {Number.isFinite(r.inS) && (
              <span class="muted small" data-tip={tr("trainStops.arrives", { time: duration(r.inS) })}>{r.inS < 60 ? tr("trainStops.underMin") : minutesText(r.inS / 60)}</span>
            )}
            <span class="val w-num" data-tip={tr("trainStops.offTip", { count: count(r.off), n: Math.round(r.off), name: r.name })}>{count(r.off)}</span>
          </li>
        ))}
      </ul>
    </>
  );
}
