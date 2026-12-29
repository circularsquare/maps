// T-7791: where an Exact line's train can meet one coming the other way on single track, for the timetable chart
// (MareyChart.tsx, docs/ui-inspectors.md "The timetable chart"). A meeting is only the two trains' times: nothing about it is
// kept. The times on single track are the train guard's (`TrainGuard.singleUses`), so the chart and the map agree.

import { SINGLE_AFTER_S, SINGLE_STOP_M, type SingleUse } from "../../map/trainGuard";

/** The seconds an Exact departure is dragged by, and lands on, s of the line's local time. */
export const GRID_S = 15;
const DAY = 86400;
/** Game time `t` on the grid of the local time `shift` s ahead of it. */
export const onGrid = (t: number, shift: number) => Math.round((t + shift) / GRID_S) * GRID_S - shift;

/** A place along a run: its trip seconds there, from its arrival to its leaving (the same for one passing by). */
export interface Stand { s: number; from: number; to: number; id: string }
/** What a profile does, in trip seconds and metres along its run. */
export interface Course {
  uses: SingleUse[];
  /** the stops it makes */
  stops: Stand[];
  /** its built tracks: from, to (m), id (`TrackApi.run_tracks`) */
  tracks: number[];
  /** when it is at a place it does not stop at, s, and where it is at a time, m */
  timeAt: (s: number) => number;
  posAt: (tau: number) => number;
}

/**
 * The stops of a run as its profile makes them (`phases` from `first`, four numbers each: t, s, v, a), one visit after another:
 * each from when the train comes to rest there to when it moves again, however many holds that is. `offs`: where each stop is
 * along the run, m. A stop the profile runs past has the time it goes by (`timeAt`).
 */
export function standsOf(phases: ArrayLike<number>, first: number, count: number, dur: number, ids: readonly string[], offs: ArrayLike<number>, timeAt: (s: number) => number): Stand[] {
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
  const out: Stand[] = [];
  let next = 0;
  for (let i = 0; i < ids.length; i++) {
    const s = offs[i];
    if (!Number.isFinite(s)) continue;
    let at = next;
    while (at < rests.length && Math.abs(rests[at].s - s) >= 1) at++;
    if (at < rests.length) { out.push({ id: ids[i], ...rests[at], s }); next = at + 1; }
    else if (i === 0) out.push({ id: ids[i], s, from: 0, to: timeAt(s) });
    else out.push({ id: ids[i], s, from: timeAt(s), to: timeAt(s) });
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

/** The ids of the tracks a course runs on between `a` and `b`. */
function tracksIn({ tracks }: Course, a: number, b: number): Set<number> {
  const out = new Set<number>();
  for (let i = 0; i < tracks.length; i += 3) if (tracks[i] < b - 0.5 && tracks[i + 1] > a + 0.5) out.add(tracks[i + 2]);
  return out;
}

/** A station both of two courses reach between two stretches of single track they run opposite ways, each on its own track. */
interface Place { id: string; a: Stand; b: Stand; before: SingleUse; after: SingleUse; bBefore: SingleUse; bAfter: SingleUse }

/** The places where course `b`'s trains can meet course `a`'s. */
export function places(a: Course, b: Course): Place[] {
  const out: Place[] = [];
  for (let i = 0; i + 1 < a.uses.length; i++) {
    const before = a.uses[i], after = a.uses[i + 1];
    // (tracks that only join at a junction leave nothing between them)
    if (after.a - before.b < 1) continue;
    for (let j = 0; j + 1 < b.uses.length; j++) {
      const bBefore = b.uses[j], bAfter = b.uses[j + 1];
      if (bBefore.stretch !== after.stretch || bAfter.stretch !== before.stretch || !opposite(before, bAfter) || !opposite(after, bBefore)) continue;
      const own = tracksIn(a, before.b, after.a);
      if ([...tracksIn(b, bBefore.b, bAfter.a)].some((id) => own.has(id))) continue;
      // each train's place beside the other's: the way across the gap is taken as the same share of either's
      const across = (s: number, [p, q]: readonly [number, number], [u, v]: readonly [number, number]) => v - ((s - p) / (q - p || 1)) * (v - u);
      const ga = [before.b, after.a] as const, gb = [bBefore.b, bAfter.a] as const;
      const beside = (c: Course, s: number, id: string): Stand => c.stops.find((x) => Math.abs(x.s - s) <= SINGLE_STOP_M) ?? { s, from: c.timeAt(s), to: c.timeAt(s), id };
      const within = (x: Stand, [p, q]: readonly [number, number]) => x.s >= p - 1 && x.s <= q + 1;
      const taken = new Set<Stand>();
      for (const x of a.stops) {
        if (!within(x, ga)) continue;
        const y = beside(b, across(x.s, ga, gb), x.id);
        if (!within(y, gb)) continue;
        taken.add(y);
        out.push({ id: x.id, a: x, b: y, before, after, bBefore, bAfter });
      }
      for (const y of b.stops) {
        if (!within(y, gb) || taken.has(y)) continue;
        const s = across(y.s, gb, ga);
        out.push({ id: y.id, a: { s, from: a.timeAt(s), to: a.timeAt(s), id: y.id }, b: y, before, after, bBefore, bAfter });
      }
    }
  }
  return out;
}

/** Departures, game s, at which a train meets another at station `id`; `at` when they do for a departure `dep`. */
export interface Meet { from: number; to: number; id: string; at: (dep: number) => number }

/**
 * The departures in [from, to) at which a train of course `c` meets one of `others` at a station and is on single track with
 * none of them anywhere, in order. `skip`: the train's own key.
 */
export function meets(c: Course, others: readonly Train[], holds: Holds, skip: string, from: number, to: number): Meet[] {
  const by = new Map<Course, Place[]>(), found: Meet[] = [];
  for (const t of others) {
    if (t.key === skip) continue;
    let ps = by.get(t.c);
    if (!ps) by.set(t.c, (ps = places(c, t.c)));
    for (const { id, a, b, before, after, bBefore, bAfter } of ps) {
      const lo = Math.max(from, t.dep + b.from - a.to, t.dep + bBefore.to + SINGLE_AFTER_S - after.from);
      const hi = Math.min(to - 1e-3, t.dep + b.to - a.from, t.dep + bAfter.from - SINGLE_AFTER_S - before.to);
      if (lo <= hi) found.push({ from: lo, to: hi, id, at: (dep) => Math.max(dep + a.from, t.dep + b.from) });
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

/** The departure on the grid nearest `dep` that is in one of `ms`, at most `reach` s away and `free`; null for none. */
export function snapTo(ms: readonly Meet[], dep: number, shift: number, reach: number, free: (t: number) => boolean): { dep: number; meet: Meet } | null {
  let best: { dep: number; meet: Meet } | null = null;
  for (const m of ms) {
    if (m.from > dep + reach || m.to < dep - reach) continue;
    const lo = Math.ceil((Math.max(m.from, dep - reach) + shift) / GRID_S - 1e-6), hi = Math.floor((Math.min(m.to, dep + reach) + shift) / GRID_S + 1e-6);
    for (let g = lo; g <= hi; g++) {
      const t = g * GRID_S - shift;
      if ((!best || Math.abs(t - dep) < Math.abs(best.dep - dep)) && free(t)) best = { dep: t, meet: m };
    }
  }
  return best;
}

/** The slot a departure at game time `t` runs in and when that one ends, from `TrackApi.exact_slots`. */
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
