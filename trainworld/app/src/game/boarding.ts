// The boarding account on the main thread (T-164, notes/T-164.md, sim/src/track/boarding.rs).
//
// The clock worker turns demand's riders per period into a load per train and a crowd per platform,
// a whole day at a time, and sends each game hour's slice with that hour's trips. This file packs
// demand's riders for the worker, reads an hour's slice, and evaluates a platform's crowd at a
// moment: the crowd left by the last train to leave it plus the riders who have arrived since.

import { signal } from "@preact/signals";
import { BOATS, boatOf, type Boat } from "./boats";
import { busSizeOf, type BusSize } from "./buses";
import type { DemandView } from "./demand";
import { figuresFit, ridesOn, run0Stretch, runStops } from "./lineRuns";
import { BUS_TYPES, TRAIN_TYPES } from "./trackSpecs";
import type { LineStats } from "./types";
import { nextTrip, profileLine, profileRun } from "../map/profiles";

/** Bumped each time an hour of the account arrives, so panels that ask the worker for a line's
 * day in the account ask again (T-230). */
export const accountVersion = signal(0);

/** Numbers per platform in an hour's slice (`QUEUE_STRIDE` in boarding.rs). */
export const QUEUE_STRIDE = 13;

/** Demand's riders as `TrackApi.set_riders` reads them: the busiest-hour factors, then per line
 * its id, run 0 and run 1 stop counts (`n0`, `n1`), per period the riders aboard as run 0's and run 1's
 * trains reach their first stop (0 where the loads don't fit the stops) and, per period, boardings then
 * alightings at each route node (`n0 + n1`). Null while a result has no per-node riders. */
export function packRiders(dv: DemandView): Float32Array | null {
  let size = 5;
  for (const [, l] of dv.lines) if (l.board && l.alight) size += 3 + 2 * (1 + (l.board[0]?.length ?? 0)) * l.board.length;
  if (size === 5) return null;
  const out = new Float32Array(size);
  for (let p = 0; p < 5; p++) out[p] = dv.peakHourFactor[p] ?? 1;
  let i = 5;
  for (const [id, l] of dv.lines) {
    if (!l.board || !l.alight) continue;
    const nodes = l.board[0]?.length ?? 0;
    const n1 = l.backCount ?? nodes / 2;
    const n0 = nodes - n1;
    out[i++] = Number(id);
    out[i++] = n0;
    out[i++] = n1;
    const known = figuresFit(l.loads, n0, l.backCount, l) && l.loads.length === l.board.length;
    for (let p = 0; p < l.board.length; p++) {
      for (const [stretch, stop] of [[0, 0], [n0 - 1, n0]]) {
        out[i++] = known ? Math.max(0, l.loads[p][stretch] - l.board[p][stop] + l.alight[p][stop]) : 0;
      }
    }
    for (let p = 0; p < l.board.length; p++) {
      out.set(l.board[p], i);
      i += nodes;
      out.set(l.alight[p], i);
      i += nodes;
    }
  }
  return out;
}

/** The riders coming to each platform (T-1255) as `TrackApi.set_arrivals` reads them: per line its
 * id, run 0 and run 1 stop counts (`n0`, `n1`) and, per period, the riders at each route node
 * (`n0 + n1`). Null while a result has none. */
export function packArrivals(dv: DemandView): Float32Array | null {
  let size = 0;
  for (const [, l] of dv.lines) if (l.board && l.alight && l.arrive) size += 3 + (l.arrive[0]?.length ?? 0) * l.arrive.length;
  if (size === 0) return null;
  const out = new Float32Array(size);
  let i = 0;
  for (const [id, l] of dv.lines) {
    if (!l.board || !l.alight || !l.arrive) continue;
    const nodes = l.arrive[0]?.length ?? 0;
    const n1 = l.backCount ?? nodes / 2;
    const n0 = nodes - n1;
    out[i++] = Number(id);
    out[i++] = n0;
    out[i++] = n1;
    for (const v of l.arrive) {
      out.set(v, i);
      i += nodes;
    }
  }
  return out;
}

/** One game hour of the account, as views into the worker's array. */
export interface BoardHour {
  epoch: number;
  trips: number;
  /** per trip: index of its first load or -1, seconds from departure to its last stop */
  offs: Float32Array;
  /** riders aboard per stop-to-stop stretch, numbered as on run 0 */
  loads: Float32Array;
  /** per platform QUEUE_STRIDE numbers: node, line, run, offset along run 0 (m), riders arriving
   * steadily a second at mid-hour, riders left behind this hour, longest wait this hour (s),
   * riders arriving this hour, first event, events, first pulse, pulses, riders waiting when the hour starts
   * (T-5903, `grownAt`) */
  queues: Float32Array;
  queueCount: number;
  /** per train leaving a platform: seconds from `epoch`, riders it left there */
  events: Float32Array;
  /** per platform in time order, riders changing onto it from another line's train (T-554):
   * seconds from `epoch` they reach it, riders */
  pulses: Float32Array;
  /** per event, when its train stopped there (T-1123): its crowd boards then */
  arrive: Float32Array;
  /** per pulse, the station node its riders walk from and the walk, s (T-1124) */
  pulseFrom: Float32Array;
  /** the crowded stretches (T-2236: the busiest hour's trains past the rated load, `CROWDED_FROM` in
   * boarding.rs): line id and run 0 stretch, pairs */
  crowdStretches: Float32Array;
  /** per crowded stretch, its busiest hour's load as a share of the rated load, the fuller way's */
  crowdLoads: Float32Array;
  /** per crowded stretch, that hour of the day in the line's local time */
  crowdHours: Float32Array;
}

/** A crowded stretch on the map (T-2236): its busiest hour's load as a share of the rated load, and
 * that hour of the day in the line's local time. */
export interface CrowdedStretch { load: number; hour: number }

export function readBoardHour(epoch: number, b: Float32Array): BoardHour {
  const [nt, nl, nq, ne, np] = [b[0], b[1], b[2], b[3], b[4]];
  let i = 5;
  const offs = b.subarray(i, (i += 2 * nt));
  const loads = b.subarray(i, (i += nl));
  const queues = b.subarray(i, (i += nq * QUEUE_STRIDE));
  const events = b.subarray(i, (i += ne * 2));
  const pulses = b.subarray(i, (i += np * 2));
  const arrive = b.subarray(i, (i += ne));
  const pulseFrom = b.subarray(i, (i += np * 2));
  const nf = b[i++] ?? 0;
  const crowdStretches = b.subarray(i, (i += nf * 2));
  const crowdLoads = b.subarray(i, (i += nf));
  const crowdHours = b.subarray(i, i + nf);
  return { epoch, trips: nt, offs, loads, queues, queueCount: nq, events, pulses, arrive, pulseFrom, crowdStretches, crowdLoads, crowdHours };
}

/** The most riders waiting on one platform side (T-1067, `WAITING_CAP` in boarding.rs): the account
 * holds its crowds to it as trains leave, and a crowd drawn between two trains stops there too. */
export const WAITING_CAP = 5000;

/** Riders who changed onto platform `q` from other lines' trains in (`t0`, `t`] (T-554). */
export function pulsesBetween(h: BoardHour, q: number, t0: number, t: number): number {
  const base = q * QUEUE_STRIDE, P = h.pulses;
  let lo = h.queues[base + 10], hi = lo + h.queues[base + 11];
  // the first pulse after t0
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (P[mid * 2] <= t0) lo = mid + 1;
    else hi = mid;
  }
  const end = h.queues[base + 10] + h.queues[base + 11];
  let sum = 0;
  for (let p = lo; p < end && P[p * 2] <= t; p++) sum += P[p * 2 + 1];
  return sum;
}

/** When event `e`'s train stopped (T-1123), or when it left without an arrival. */
export function stoppedAt(h: BoardHour, e: number): number {
  const a = h.arrive[e];
  return a === undefined ? h.events[e * 2] : a;
}

/** The last train at platform `q` to have stopped by `t` (its event index), or -1 without events. */
export function lastStopped(h: BoardHour, q: number, t: number): number {
  const base = q * QUEUE_STRIDE;
  const first = h.queues[base + 8], count = h.queues[base + 9];
  if (count <= 0) return -1;
  let lo = first, hi = first + count - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (stoppedAt(h, mid) <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/** Riders at platform `q` at `t` (>= its departure) after event `e`'s train left. The hour's steady rate grows the
 * crowd only inside the hour: after a train that left before it, the crowd starts from the account's own count when
 * the hour starts (T-5903), so a night without trains is not drawn at the rate of the hour that ends it. */
function grownAt(h: BoardHour, q: number, e: number, t: number): number {
  const b = q * QUEUE_STRIDE, t0 = h.events[e * 2], from = Math.max(0, t0);
  const base = t0 < 0 ? h.queues[b + 12] : h.events[e * 2 + 1];
  return Math.min(WAITING_CAP, base + Math.max(0, t - from) * h.queues[b + 4] + pulsesBetween(h, q, from, t));
}

/** Riders event `e`'s train took at platform `q`: the crowd grown since the train before it left, less those it left;
 * 0 for the platform's first event, whose train before it is not in the hour. */
export function boardedBy(h: BoardHour, q: number, e: number): number {
  if (e <= h.queues[q * QUEUE_STRIDE + 8]) return 0;
  return Math.max(0, grownAt(h, q, e - 1, h.events[e * 2]) - h.events[e * 2 + 1]);
}

/** Riders waiting at platform `q` at `t` seconds from the hour's epoch: those the last train to
 * stop there left, plus, once it has gone, who has arrived since (T-164). While a train stands
 * there its riders get on evenly over the stand (T-1785: the train's drawn load fills alike, in the
 * renderer's train shader), from the crowd it found to the crowd it leaves. 0 without events. */
export function waitingAt(h: BoardHour, q: number, t: number): number {
  const e = lastStopped(h, q, t);
  if (e < 0) return 0;
  const t0 = h.events[e * 2], left = h.events[e * 2 + 1];
  if (t >= t0) return grownAt(h, q, e, t);
  const first = h.queues[q * QUEUE_STRIDE + 8], stop = stoppedAt(h, e);
  if (e <= first || t < stop || t0 - stop < 1) return left;
  const found = grownAt(h, q, e - 1, stop);
  return found + (left - found) * ((t - stop) / (t0 - stop));
}

/** Riders waiting at platform `q` at `t` seconds from the hour's epoch, whether the last train
 * to stop there left anyone behind, and how many it left (T-284). */
export function crowdAt(h: BoardHour, q: number, t: number): { waiting: number; leftBehind: boolean; left: number } {
  const e = lastStopped(h, q, t);
  if (e < 0) return { waiting: 0, leftBehind: false, left: 0 };
  const left = h.events[e * 2 + 1];
  return { waiting: waitingAt(h, q, t), leftBehind: left >= 1, left };
}

/** Usable width one direction's riders wait on, m: half of a 6 m island platform less the edge
 * strip kept clear (T-219). */
export const PLATFORM_SIDE_WIDTH_M = 2.5;
/** Space a waiting rider takes on a full platform, m²: Fruin's queuing level of service E (0.2-0.3
 * m² a person, standing in contact with others, as the TCQSM uses for platforms), at its roomier
 * end, about the standing density of a train at crush (T-219). */
export const PLATFORM_M2_PER_RIDER = 0.3;
/** Riders who fit waiting on one side of a platform `lengthM` long (T-219): 1,250 for 150 m. */
export function platformRoom(lengthM: number): number {
  return (Math.max(20, lengthM) * PLATFORM_SIDE_WIDTH_M) / PLATFORM_M2_PER_RIDER;
}

/** Seats, riders at the rated load (100%) and at crush (150%, the most a car takes) per car:
 * `SEATS_PER_CAR`, `RATED_PER_CAR` and `CRUSH_PER_CAR` in sim/src/demand/api.rs (T-2186). */
export const SEATS_PER_CAR = 44;
export const RATED_PER_CAR = 160;
export const CRUSH_PER_CAR = 240;
/** A car's length, m. */
export const CAR_M = 20;

type VehicleSize = Pick<LineStats, "type"> & { bus?: { ferry?: { boat?: Boat }; size?: BusSize }; cars: number };

/** A vehicle in ordinary train cars, by the riders it holds. */
export function accountCars(line: VehicleSize): number {
  if (line.type) return line.cars * TRAIN_TYPES[line.type].ridersScale;
  return line.bus?.ferry ? BOATS[boatOf(line.bus)].ridersScale : BUS_TYPES[busSizeOf(line.bus)].ridersScale;
}

/** Seats, riders at the rated load and at crush of a train of `cars` cars, or of a bus (T-2919: its type's share of a
 * car, `BUS_TYPES`, so its crowding reads as a train's) or boat (game/boats.ts `BOATS`). */
export function capacity(cars: number): { seats: number; rated: number; crush: number } {
  return { seats: SEATS_PER_CAR * cars, rated: RATED_PER_CAR * cars, crush: CRUSH_PER_CAR * cars };
}

/** Everyone in a cabin sits, so its rated load equals its limit. */
export function vehicleRoom(st: VehicleSize) {
  const room = capacity(accountCars(st));
  return st.type === "cabin" ? { seats: room.crush, rated: room.crush, crush: room.crush } : room;
}

const fullAt = (crush: number) => crush - 0.5;
const cabin = vehicleRoom({ type: "cabin", cars: 1 });
export const CABIN_FULL_SHARE = fullAt(cabin.crush) / cabin.rated;

export function loadShare(riders: number, trips: number, { rated, crush }: ReturnType<typeof vehicleRoom>): number | null {
  return trips > 0 && rated > 0 ? Math.min(crush / rated, riders / (trips * rated)) : null;
}

/** Hour-relative float32 departures lose precision across slices. Round to whole seconds
 * before hashing in centiseconds so whole-second departures keep their variation. */
function tripVariation(way: number, departure: number): number {
  let x = Math.imul(way, 0x9e3779b1) ^ Math.round(departure) * 100;
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d);
  x = Math.imul(x ^ (x >>> 15), 0x846ca68b);
  return (x ^ (x >>> 16)) / 2 ** 31;
}

/** One variation per departure, bounded on each stretch so the displayed load stays in its crowding band. */
export function shownLoads(h: Pick<BoardHour, "epoch" | "offs" | "loads">, trips: Float32Array, lineOf: (line: number) => { stops: string[]; st: VehicleSize } | null): Float32Array {
  const loads = h.loads.slice();
  for (let i = 0; i < trips.length; i += 2) {
    const start = h.offs[i];
    if (start < 0) continue;
    const line = profileLine(trips[i]), l = lineOf(line);
    if (!l) continue;
    const { rated, crush } = vehicleRoom(l.st), full = fullAt(crush);
    const z = tripVariation(line * 2 + profileRun(trips[i]), h.epoch + trips[i + 1]);
    for (let j = start; j < start + l.stops.length - 1; j++) {
      const load = loads[j];
      if (load <= 0 || load >= full) continue;
      // The second fill starts at rated, the panel says crowded half a rider later.
      const crowded = rated + 0.5;
      const lo = load > crowded ? crowded : load > rated ? rated : 0;
      const hi = Math.min(full, load <= rated ? rated : load <= crowded ? crowded : full);
      const a = Math.min(1.5 * Math.sqrt(load), load - lo, hi - load);
      const shown = Math.fround(load + z * a);
      // Float32 rounding can land on the open edge of the band.
      if (shown > lo && shown <= hi && shown < full) loads[j] = shown;
    }
  }
  return loads;
}

/** A platform length stepped `dir` cars longer (negative: shorter), kept within the limits. */
export const stepPlatform = (track: { readonly platform: readonly [number, number] }, lengthM: number, dir: number): number =>
  Math.max(track.platform[0], Math.min(track.platform[1], lengthM + dir * CAR_M));

/** One platform of a station in the inspector: a line and direction. */
export interface PlatformNow {
  line: string;
  run: number;
  waiting: number;
  leftBehind: number;
  longestWait: number;
  arriving: number;
}

/** The platforms of station `node` now. */
export function platformsAt(h: BoardHour, node: number, t: number): PlatformNow[] {
  const out: PlatformNow[] = [];
  for (let q = 0; q < h.queueCount; q++) {
    const b = q * QUEUE_STRIDE;
    if (h.queues[b] !== node) continue;
    out.push({
      line: String(h.queues[b + 1]),
      run: h.queues[b + 2],
      waiting: crowdAt(h, q, t).waiting,
      leftBehind: h.queues[b + 5],
      longestWait: h.queues[b + 6],
      arriving: h.queues[b + 7],
    });
  }
  return out;
}

/** When the next train stops at any platform of station `node` after `t` (seconds from the hour's
 * epoch), or Infinity: the moment its crowd drops (T-238, T-1123). */
export function nextLeavingAt(h: BoardHour, node: number, t: number): number {
  let best = Infinity;
  const Q = h.queues;
  for (let q = 0; q < h.queueCount; q++) {
    const b = q * QUEUE_STRIDE;
    if (Q[b] !== node) continue;
    const first = Q[b + 8], end = first + Q[b + 9];
    for (let e = first; e < end; e++) {
      const s = stoppedAt(h, e);
      if (s > t) { best = Math.min(best, s); break; }
    }
  }
  return best;
}

/** Per trip of the hour, its train's stand at its last stop before its next departure (T-1785), four numbers
 * (`standLoad`): the stand's start and end (s from the epoch, the platform event's, so train and platform flow
 * together), the riders it comes in with who may stay on (0 unless its run carries on into the next, `ridesOn`), and
 * the riders it leaves with. A next trip in a later hour has no loads yet: a train that carries on holds its riders,
 * another takes the platform's. With no platform event the change waits for the departure. All 0 with no next trip.
 * `ends` and `nexts`: per trip, when its train's next trip leaves (s from the epoch) and that trip's
 * profile (NaN none), as `nextTrip` reads them. */
export function trainStands(h: BoardHour, trips: Float32Array, ends: Float32Array | null, nexts: Float32Array | null, lineOf: (line: number) => { stops: string[]; st: LineStats } | null): Float32Array {
  const n = trips.length / 2, out = new Float32Array(Math.max(1, n) * 4);
  if (!ends || !nexts) return out;
  const Q = h.queues;
  // each line and run's first and last stretch, and whether its riders stay on past its last stop
  const ways = new Map<number, { first: number; last: number; ridesOn: boolean } | null>();
  const wayOf = (profile: number) => {
    const line = profileLine(profile), run = profileRun(profile), key = line * 2 + run;
    let way = ways.get(key);
    if (way === undefined) {
      const l = lineOf(line), back = l?.st.backRun;
      way = l && {
        first: run0Stretch(l.stops, back, run, 0),
        last: run0Stretch(l.stops, back, run, runStops(l.stops, back, run).length - 2),
        ridesOn: ridesOn(l.st, run),
      };
      ways.set(key, way);
    }
    return way;
  };
  // each line and run's first stop: the lowest offset along run 0 for run 0, the highest for run 1
  const firstStop = new Map<number, number>();
  for (let q = 0; q < h.queueCount; q++) {
    const b = q * QUEUE_STRIDE, key = Q[b + 1] * 2 + Q[b + 2], was = firstStop.get(key);
    if (was === undefined || (Q[b + 2] === 0 ? Q[b + 3] < Q[was * QUEUE_STRIDE + 3] : Q[b + 3] > Q[was * QUEUE_STRIDE + 3])) firstStop.set(key, q);
  }
  for (let i = 0; i < n; i++) {
    const next = nexts[i], leaves = ends[i];
    if (Number.isNaN(next)) continue;
    const from = wayOf(trips[i * 2]), to = wayOf(next);
    if (!from || !to) continue;
    const q = firstStop.get(profileLine(next) * 2 + profileRun(next)) ?? -1, b = q * QUEUE_STRIDE;
    let e = q < 0 ? 0 : Q[b + 8];
    const end = q < 0 ? 0 : e + Q[b + 9];
    while (e < end && h.events[e * 2] < leaves - 0.5) e++;
    const event = e < end && h.events[e * 2] <= leaves + 0.5;
    const kept = from.ridesOn ? tripLoad(h, i, from.last) ?? 0 : 0;
    const j = nextTrip(trips, ends, nexts, i);
    out[i * 4] = event ? stoppedAt(h, e) : leaves;
    out[i * 4 + 1] = event ? h.events[e * 2] : leaves;
    out[i * 4 + 2] = kept;
    out[i * 4 + 3] = (j >= 0 ? tripLoad(h, j, to.first) : null) ?? (event && !from.ridesOn ? boardedBy(h, q, e) : kept);
  }
  return out;
}

/** Riders aboard trip `i`'s train at `t` (s from the epoch) once it is at its last stop, from `trainStands`: from those
 * it keeps to those it leaves with, evenly over the stand. The train shader (`TRAIN_VS`) works out the same. */
export function standLoad(stands: Float32Array | null, i: number, t: number): number {
  if (!stands) return 0;
  const [from, until, kept, leaves] = stands.subarray(i * 4, i * 4 + 4);
  return kept + (leaves - kept) * Math.min(1, Math.max(0, (t - from) / Math.max(until - from, 1)));
}

/** Riders aboard trip `i` of the hour on stretch `s` (run 0's numbering), or null if the trip has
 * no account. */
export function tripLoad(h: BoardHour, i: number, s: number): number | null {
  const o = h.offs[i * 2];
  if (!(o >= 0)) return null;
  return s < 0 ? 0 : h.loads[o + s] ?? null;
}
