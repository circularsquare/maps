// T-7791: where an Exact line's train can meet one coming the other way on single track, for the timetable chart
// (MareyChart.tsx, docs/ui-inspectors.md "The timetable chart"). A meeting is only the two trains' times: nothing about it is
// kept. The times on single track are the train guard's (`TrainGuard.singleUses`), so the chart and the map agree.

import { SINGLE_AFTER_S, type SingleUse } from "../../map/trainGuard";

/** The seconds an Exact departure is dragged by, and lands on, s of the line's local time. */
export const GRID_S = 15;
const DAY = 86400;
/** Game time `t` on the grid of the local time `shift` s ahead of it. */
export const onGrid = (t: number, shift: number) => Math.round((t + shift) / GRID_S) * GRID_S - shift;

/** A run's visit of a station, stopping or going through: where, its trip seconds from its arrival to its leaving (the same
 * for one going through), the station, its stop node there, and the ids of the tracks it comes in on and leaves on. */
export interface Visit { s: number; from: number; to: number; station: number; node: number; tracks: [number, number] }
/** What a profile does, in trip seconds and metres along its run. */
export interface Course {
  uses: SingleUse[];
  visits: Visit[];
  /** where it is at a time, m */
  posAt: (tau: number) => number;
}

/**
 * The visits of a run (`rows`, one run's of `TrackApi.run_visits`) as its profile makes them (`phases` from `first`, four numbers
 * each: t, s, v, a), one after another: each from when the train comes to rest there to when it moves again, however many holds
 * that is, or when it goes by (`timeAt`).
 */
export function visitsOf(phases: ArrayLike<number>, first: number, count: number, dur: number, rows: ArrayLike<number>, timeAt: (s: number) => number): Visit[] {
  const rests: { s: number; from: number; to: number }[] = [];
  for (let k = first; k < first + count; k++) {
    const t0 = phases[k * 4], v = phases[k * 4 + 2], a = phases[k * 4 + 3], to = k + 1 < first + count ? phases[(k + 1) * 4] : dur;
    let s = phases[k * 4 + 1], from = t0;
    if (v !== 0 || a !== 0) {
      // (the end of its braking, before it goes on or for the rest of the trip)
      if (!(a < 0) || t0 + v / -a > to + 0.1) continue;
      from = Math.min(to, t0 + v / -a);
      s += (v * v) / (2 * -a);
    }
    const last = rests[rests.length - 1];
    if (last && Math.abs(last.s - s) < 1 && from <= last.to + 0.1) last.to = to;
    else rests.push({ s, from, to });
  }
  const out: Visit[] = [];
  let next = 0;
  for (let i = 0; i + 4 < rows.length; i += 5) {
    const s = rows[i], station = rows[i + 1], node = rows[i + 2], tracks: [number, number] = [rows[i + 3], rows[i + 4]];
    let at = next;
    while (at < rests.length && Math.abs(rests[at].s - s) >= 1) at++;
    if (at < rests.length) next = at + 1;
    const { from, to } = rests[at] ?? { from: timeAt(s), to: timeAt(s) };
    out.push({ s, from, to, station, node, tracks });
  }
  return out;
}

export interface Train { key: string; dep: number; c: Course }
/** One train's time on a stretch of single track, game s. */
interface Hold { t: Train; u: SingleUse; from: number; to: number }
/** Every train's times on each stretch, by when they start, with the longest of them. */
export type Holds = Map<number, { list: Hold[]; longest: number }>;

export function holdsOf(trains: Iterable<Train>): Holds {
  const out: Holds = new Map();
  for (const t of trains) for (const u of t.c.uses) {
    let h = out.get(u.stretch);
    if (!h) out.set(u.stretch, (h = { list: [], longest: 0 }));
    h.list.push({ t, u, from: t.dep + u.from, to: t.dep + u.to });
    h.longest = Math.max(h.longest, u.to - u.from);
  }
  for (const h of out.values()) h.list.sort((a, b) => a.from - b.from);
  return out;
}

/** Trains to meet or keep clear of: by their course, with their times on single track and, once asked for, the places where
 * each pair of courses meets. Kept while the world and the window stay. */
export interface Board { holds: Holds; by: Map<Course, Train[]>; places: Map<Course, Map<Course, Place[]>> }
export function boardOf(trains: readonly Train[]): Board {
  const by = new Map<Course, Train[]>();
  for (const t of trains) {
    const ts = by.get(t.c);
    if (ts) ts.push(t);
    else by.set(t.c, [t]);
  }
  return { holds: holdsOf(trains), by, places: new Map() };
}
/** For each course that course `c` has places to meet with, those. */
function placesFor(c: Course, board: Board): Map<Course, Place[]> {
  let out = board.places.get(c);
  if (!out) {
    board.places.set(c, (out = new Map()));
    for (const o of board.by.keys()) {
      const ps = places(c, o);
      if (ps.length) out.set(o, ps);
    }
  }
  return out;
}

/** The window to ask trains for so that a train of a line whose longest run is `own` s, moved anywhere in [t0, t1), finds all it
 * can meet and whether each of those is on time. The answer has every train under way in it (`line_trips`), so a longer line's needs
 * no more; but one of those can be late by a train of any line (`runs`: their longest runs, s) that was done before. */
export const windowFor = (t0: number, t1: number, own: number, runs: readonly number[]): { t0: number; t1: number } => ({ t0: t0 - own - Math.max(own, ...runs), t1: t1 + own });

/** Five seconds exactly is room enough, whatever a sum of times rounds to. */
const ROUND_S = 1e-3;

/** The holds of `stretch` with less than `SINGLE_AFTER_S` between them and [from, to]. */
function* holdsIn(holds: Holds, stretch: number, from: number, to: number): Generator<Hold> {
  const h = holds.get(stretch);
  if (!h) return;
  let lo = 0, hi = h.list.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (h.list[mid].from < from - h.longest - SINGLE_AFTER_S) lo = mid + 1;
    else hi = mid;
  }
  for (; lo < h.list.length && h.list[lo].from < to + SINGLE_AFTER_S - ROUND_S; lo++) if (h.list[lo].to + SINGLE_AFTER_S - ROUND_S > from) yield h.list[lo];
}

/** Whether the guard keeps two uses of a stretch apart: opposite ways, or either turning back on it. */
const apart = (a: SingleUse, b: SingleUse) => a.way !== b.way || a.way < 0;
/** Whether they go opposite ways, neither turning back there. */
const opposite = (a: SingleUse, b: SingleUse) => a.way !== b.way && a.way >= 0 && b.way >= 0;

/** The trains `t` is on single track with going the other way: when they would be at one place, or come closest. */
export function clashes(t: Train, holds: Holds, skip: string): { with: Train; at: number; tau: number }[] {
  const out: { with: Train; at: number; tau: number }[] = [];
  for (const u of t.c.uses) for (const h of holdsIn(holds, u.stretch, t.dep + u.from, t.dep + u.to)) {
    if (h.t.key === skip || h.t.key === t.key || !opposite(u, h.u)) continue;
    // the room between them only shrinks
    let at = Math.max(t.dep + u.from, h.from), end = Math.max(at, Math.min(t.dep + u.to, h.to));
    while (end - at > 0.5) {
      const mid = (at + end) / 2;
      if (t.c.posAt(mid - t.dep) - u.a < h.u.b - h.t.c.posAt(mid - h.t.dep)) at = mid;
      else end = mid;
    }
    out.push({ with: h.t, at, tau: at - t.dep });
  }
  return out;
}

/** The departures in (from, to) that would put a train of course `c` on single track with another, merged and in order. */
function blocked(c: Course, holds: Holds, skip: string, from: number, to: number): [number, number][] {
  const all: [number, number][] = [];
  for (const u of c.uses) for (const h of holdsIn(holds, u.stretch, from + u.from, to + u.to)) {
    if (h.t.key !== skip && apart(u, h.u)) all.push([h.from - SINGLE_AFTER_S - u.to, h.to + SINGLE_AFTER_S - u.from]);
  }
  all.sort((a, b) => a[0] - b[0]);
  const out: [number, number][] = [];
  for (const x of all) {
    const last = out[out.length - 1];
    if (last && x[0] < last[1]) last[1] = Math.max(last[1], x[1]);
    else out.push(x);
  }
  return out;
}

/** A visit each of two courses makes of one station, on tracks of their own, between two stretches of single track they run
 * opposite ways. */
interface Place { a: Visit; b: Visit; before: SingleUse; after: SingleUse; bBefore: SingleUse; bAfter: SingleUse }

/** The places where course `b`'s trains can meet course `a`'s: at least one of them stops there. */
export function places(a: Course, b: Course): Place[] {
  const out: Place[] = [];
  const between = (c: Course, p: SingleUse, q: SingleUse) => c.visits.filter((x) => x.s >= p.b - 1 && x.s <= q.a + 1);
  for (let i = 0; i + 1 < a.uses.length; i++) for (let j = 0; j + 1 < b.uses.length; j++) {
    const before = a.uses[i], after = a.uses[i + 1], bBefore = b.uses[j], bAfter = b.uses[j + 1];
    if (bBefore.stretch !== after.stretch || bAfter.stretch !== before.stretch || !opposite(before, bAfter) || !opposite(after, bBefore)) continue;
    for (const x of between(a, before, after)) for (const y of between(b, bBefore, bAfter)) {
      if (x.station === y.station && (x.to > x.from || y.to > y.from) && !x.tracks.some((t) => y.tracks.includes(t))) out.push({ a: x, b: y, before, after, bBefore, bAfter });
    }
  }
  return out;
}

/** Departures, game s, at which a train meets another at a station (its stop node `node`); `at` when they do for a departure `dep`. */
export interface Meet { from: number; to: number; node: number; at: (dep: number) => number }

/**
 * The departures in [from, to) at which a train of course `c` meets one of `board`'s trains at a station and is on single track with
 * none of them anywhere, in order. `skip`: the train's own key. A train in another's way before it gets there may be late, so
 * no meeting is with one.
 */
export function meets(c: Course, board: Board, skip: string, from: number, to: number): Meet[] {
  const { holds } = board, found: Meet[] = [];
  const onTime = (t: Train, until: number) => t.c.uses.every((u) => {
    if (u.from >= until) return true;
    for (const h of holdsIn(holds, u.stretch, t.dep + u.from, t.dep + u.to)) if (h.t.key !== skip && h.t.key !== t.key && apart(u, h.u)) return false;
    return true;
  });
  for (const [o, ps] of placesFor(c, board)) for (const t of board.by.get(o)!) {
    if (t.key === skip) continue;
    for (const { a, b, before, after, bBefore, bAfter } of ps) {
      const lo = Math.max(from, t.dep + b.from - a.to, t.dep + bBefore.to + SINGLE_AFTER_S - after.from);
      const hi = Math.min(to - 1e-3, t.dep + b.to - a.from, t.dep + bAfter.from - SINGLE_AFTER_S - before.to);
      if (lo <= hi && onTime(t, b.to)) found.push({ from: lo, to: hi, node: a.node, at: (dep) => Math.max(dep + a.from, t.dep + b.from) });
    }
  }
  if (!found.length) return found;
  found.sort((p, q) => p.from - q.from);
  const shut = blocked(c, holds, skip, from, to), out: Meet[] = [];
  for (const m of found) {
    let lo = m.from;
    for (const [p, q] of shut) {
      if (q <= lo) continue;
      if (p >= m.to) break;
      if (p >= lo) out.push({ ...m, from: lo, to: p });
      lo = q;
    }
    if (lo <= m.to) out.push({ ...m, from: lo });
  }
  return out;
}

/** A departure on the grid that a train can be dragged to, and the meeting it makes. */
export interface Snap { dep: number; meet: Meet }
/** The departures on the grid in `ms` that are `free`. */
export function snapsOf(ms: readonly Meet[], shift: number, free: (t: number) => boolean): Snap[] {
  return ms.flatMap((meet) => {
    const out: Snap[] = [], hi = Math.floor((meet.to + shift) / GRID_S + 1e-6);
    for (let g = Math.ceil((meet.from + shift) / GRID_S - 1e-6); g <= hi; g++) {
      const dep = g * GRID_S - shift;
      if (free(dep)) out.push({ dep, meet });
    }
    return out;
  });
}
/** Whether a train leaving at `own` can be moved to a departure: one no other of its way has (`taken`, game s), on the same kind
 * of day, as each kind has its own departures. */
export function canTake(taken: ReadonlySet<number>, own: number, weekend: (t: number) => boolean): (t: number) => boolean {
  const day = weekend(own);
  return (t) => (Math.abs(t - own) < 1 || !taken.has(Math.round(t))) && weekend(t) === day;
}
/** The one of `snaps` nearest `dep`, at most `reach` s away; null for none. */
export const nearest = (snaps: readonly Snap[], dep: number, reach: number): Snap | null =>
  snaps.reduce<Snap | null>((best, x) => (Math.abs(x.dep - dep) <= (best ? Math.abs(best.dep - dep) - 1e-9 : reach) ? x : best), null);

/** The slot a departure at game time `t` runs in and when that one ends, from `TrackApi.exact_slots`' rows. */
export function slotAt(slots: ArrayLike<number>, t: number, shift: number): { slot: number; until: number } | null {
  const sec = (((t + shift) % DAY) + DAY) % DAY;
  let own = -1, last = -1, next = Infinity, first = Infinity;
  for (let i = 0; i < slots.length; i += 2) {
    const s = slots[i];
    if (s <= sec && (own < 0 || s > slots[own])) own = i;
    if (last < 0 || s > slots[last]) last = i;
    if (s > sec) next = Math.min(next, s);
    first = Math.min(first, s);
  }
  if (last < 0) return null;
  return { slot: slots[(own < 0 ? last : own) + 1], until: t + (next < Infinity ? next : first + DAY) - sec };
}
