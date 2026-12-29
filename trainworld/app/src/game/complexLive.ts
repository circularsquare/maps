// A station complex now (T-246): the riders waiting on each of its platforms, from the boarding
// account the map's platform fills are drawn from (game/boarding.ts, T-164, T-219). Read from the
// renderer's hour of the account, the same numbers the map draws, so the complex view and the map agree.

import { clock } from "./clock";
import { worldStep } from "./frame";
import { crowdAt, platformRoom, QUEUE_STRIDE } from "./boarding";
import { run0Stop, runStops } from "./lineRuns";
import type { LineId, LineInput, StationId, StationInput } from "./types";
import { linesAtMap, stationNames, stationsById, world } from "./world";
import { live } from "../map/live";

/** One line and direction's riders on one platform now. */
export interface QueueNow {
  station: StationId;
  line: LineId;
  run: number;
  /** +1: its trains run along the station's heading, -1 against it */
  dir: number;
  waiting: number;
  /** name of the station the run ends at, "" when unknown */
  to: string;
  /** the last train to leave left riders behind */
  leftBehind: boolean;
}

export interface ComplexPlatform {
  /** riders on its + side (trains along the heading) and - side */
  side: [number, number];
  /** room to stand on a side (both sides' room when trains use one side only, as the map draws it) */
  room: number;
  /** trains use one side only: the platform fills as one */
  oneSide: boolean;
  leftBehind: [boolean, boolean];
}

export interface ComplexNow {
  queues: QueueNow[];
  platforms: Map<StationId, ComplexPlatform>;
  /** changes whenever anything drawn from it does */
  key: string;
}

/** Which way a run (`stops` in travel order) passes station `s` (its stop `k`): +1 along the station's
 * heading, -1 against it, from where the previous stop (or the next, at the first) lies. */
function runDir(stops: readonly StationId[], run: number, k: number, s: StationInput, byId: Map<StationId, StationInput>): number {
  const n = stops.length;
  const ux = Math.cos(s.heading), uy = Math.sin(s.heading);
  const along = (j: number) => {
    const o = j >= 0 && j < n ? byId.get(stops[j]) : undefined;
    return o ? worldStep(o.x - s.x) * ux + (o.y - s.y) * uy : NaN;
  };
  const p = k >= 0 ? along(k - 1) : NaN;
  if (Number.isFinite(p) && Math.abs(p) > 1) return p < 0 ? 1 : -1;
  const q = k >= 0 ? along(k + 1) : NaN;
  if (Number.isFinite(q) && Math.abs(q) > 1) return q > 0 ? 1 : -1;
  return run === 0 ? 1 : -1;
}

/** T-3406: a station's queues as riders waiting toward each end station, the biggest first; the two sides
 * of a platform are told apart (a line running each way to the same name stays two rows only if the sides differ). */
export function waitToward(qs: QueueNow[]): { to: string; count: number }[] {
  const by = new Map<string, { to: string; count: number }>();
  for (const q of qs) {
    const k = (q.dir > 0 ? "+" : "-") + q.to, e = by.get(k) ?? { to: q.to, count: 0 };
    e.count += q.waiting;
    by.set(k, e);
  }
  return [...by.values()].sort((a, b) => b.count - a.count || a.to.localeCompare(b.to));
}

/** The complex `members` now, or null before the boarding account has an hour drawn. */
export function complexNow(members: StationId[]): ComplexNow | null {
  const w = world.value, r = live.overlay?.renderer, net = r?.net;
  if (!w || !r || !net) return null;
  const byId = stationsById(w);
  const names = stationNames(w);
  const byNum = new Map(members.map((m) => [byId.get(m)?.num, m]));
  const atMap = linesAtMap(w), lines = new Map<LineId, LineInput>();
  for (const m of members) for (const l of atMap.get(m) ?? []) if (!w.lineStats[l.id]?.bus) lines.set(l.id, l);
  const now = clock.now();
  const queues: QueueNow[] = [];
  const platforms = new Map<StationId, ComplexPlatform>();
  const b = r.board;
  if (b) {
    const t = now - r.tripsEpoch;
    for (let q = 0; q < b.queueCount; q++) {
      const base = q * QUEUE_STRIDE;
      const station = byNum.get(b.queues[base]);
      if (station === undefined) continue;
      const line = String(b.queues[base + 1]), run = b.queues[base + 2], l = lines.get(line), s = byId.get(station);
      if (!l || !s) continue;
      // a line stopping here twice (T-797): the visit at the queue's offset along run 0
      const st = w.lineStats[line], stops = runStops(l.stops, st?.backRun, run);
      const offs0 = st?.stopS[0] ?? [], qOff = b.queues[base + 3];
      const offAt = (j: number) => { const r0 = run === 0 ? j : run0Stop(l.stops, st?.backRun, j); return r0 >= 0 ? (offs0[r0] ?? Infinity) : Infinity; };
      let k = stops.indexOf(station);
      if (k >= 0 && qOff >= 0) {
        for (let j = k + 1; j < stops.length; j++)
          if (stops[j] === station && Math.abs(offAt(j) - qOff) < Math.abs(offAt(k) - qOff)) k = j;
      }
      const c = crowdAt(b, q, t);
      queues.push({ station, line, run, dir: runDir(stops, run, k, s, byId), waiting: c.waiting, to: names.get(stops[stops.length - 1]) ?? "", leftBehind: c.leftBehind });
    }
    for (const m of members) {
      const qs = queues.filter((x) => x.station === m);
      if (!qs.length) continue;
      const side: [number, number] = [0, 0], bad: [boolean, boolean] = [false, false];
      let sides = 0;
      for (const x of qs) {
        const i = x.dir > 0 ? 0 : 1;
        side[i] += x.waiting;
        bad[i] ||= x.leftBehind;
        sides |= 1 << i;
      }
      const room = platformRoom(byId.get(m)?.length ?? 0);
      const oneSide = sides !== 3;
      platforms.set(m, { side, room: oneSide ? 2 * room : room, oneSide, leftBehind: oneSide ? [bad[0] || bad[1], bad[0] || bad[1]] : bad });
    }
  }
  const key = queues.map((x) => Math.round(x.waiting) + (x.leftBehind ? "!" : "")).join(",");
  return { queues, platforms, key };
}
