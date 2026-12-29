// Train profile indices (T-3542, T-3346 stage 2). Each (line, run, slot) has its slot's profile and
// its train-by-train variants (a local's own waits at passing stations, an express timed behind its
// local): profile `((line * 2 + run) * SLOTS + slot) * PROFILE_VARS + var`. The index only names a
// profile; its row in `TrackApi.profile_meta` is where `metaAt` finds it. A slot is a demand period
// (game/periods.ts `PERIODS`, slot = period); periods every line runs alike share the first one's (the
// sim's `Network::period_slot`), and a trip names the slot and variant it runs. A slot no period uses,
// and a variant a run has not, has no phases.

/** The sim's `params::SLOTS` (the clock worker checks it against `TrackApi.profile_slots`). */
export const SLOTS = 5;
/** The sim's `timing::PROFILE_VARS` (checked against `TrackApi.profile_vars`). */
export const PROFILE_VARS = 256;
/** The sim's `service::LATE_MAX_S` (checked against `TrackApi.late_max_s`), how far back an hour's list of trips
 * reaches. No train is held further behind its timetable than this, s: past it the timetable is too far from what
 * can be drawn (a pattern the following loss does not foresee) and it is let through. */
export const LATE_MAX_S = 1200;
/** Profile indices a run takes: its slots' and their variants'. */
export const PROFILES_PER_RUN = SLOTS * PROFILE_VARS;
/** Profile indices a line takes: both runs'. */
export const PROFILES_PER_LINE = 2 * PROFILES_PER_RUN;
/** A trip time within this of a profile phase's start is in that phase, s: trainEval.ts `phaseAt` and `TRAIN_EVAL_GLSL`
 * (`trainDist`). The shader works trip time out in float32, off by up to about 2.5
 * float32 steps of its largest operand: 2^-9 s below 2^15 s (9 h), 2^-8 s up to 2^16 s (18 h), so under 0.01 s. A train
 * the guard holds at a jump (a turn's zero stand, whose far side starts the instant its braking ends) then lands on the
 * far side every frame instead of flipping between the two; a moving train changes phase this much early, which nobody
 * can see. Kept in a module importing nothing so `trainEval.ts`, `terminalBays.ts`, and `rendererShaders.ts` stay acyclic. */
export const PHASE_EPS_S = 1 / 32;
/** Allow for the same float32 rounding at both ends of a trip. */
export const TRAIN_TIME_EPS_S = 0.01;
/** How long a trip lasts on screen, s: its timetabled run and turnaround `seconds`, or up to when its train leaves on its next
 * trip (`end`, on the clock of its timetabled departure `dep`) where that is sooner: past it the train would be drawn twice.
 * A list with no ends has them far before any departure. A late trip (the guard's lag) lasts as long, later. As in trainDist. */
export const shownSeconds = (seconds: number, dep: number, end = -Infinity): number => (end > dep ? Math.min(seconds, end - dep) : seconds);
/** As in trainDist, a train may stand past its trip (`duration`: `shownSeconds`) until its next departure. */
export function tripDrawn(tau: number, duration = Infinity, time = Infinity, end = -Infinity) {
  return tau >= -TRAIN_TIME_EPS_S && (tau <= duration + TRAIN_TIME_EPS_S || time <= end + TRAIN_TIME_EPS_S);
}
/** Seconds into a profile's trip when its last phase stops (`t + v / -a` when braking, else `t`). */
export function phaseArriveS(phases: ArrayLike<number>, first: number, count: number): number {
  const k = (first + count - 1) * 4, t = phases[k], v = phases[k + 2], a = phases[k + 3];
  return a < 0 ? t + v / -a : t;
}
/** The slot each row (high, medium, low) is kept in on a line of three rows: the sim's `ROW_SLOT`. */
export const ROW_SLOT = [0, 3, 4] as const;

export const profileOf = (line: number, run: number, slot: number, v = 0): number => ((line * 2 + run) * SLOTS + slot) * PROFILE_VARS + v;
export const profileLine = (p: number): number => Math.floor(p / PROFILES_PER_LINE);

declare const PROFILE_META: unique symbol;
declare const META_ROW: unique symbol;
/** `TrackApi.profile_meta`, laid out as it says there. No index of its own: a profile's numbers are read at `metaAt`. */
export interface ProfileMeta extends ArrayBufferView { readonly [PROFILE_META]: true; slice(): ProfileMeta }
/** Where a profile's row lies in a `ProfileMeta` (`metaAt`) */
export type MetaRow = number & { readonly [META_ROW]: true };

const floats = (meta: ProfileMeta) => meta as unknown as Float32Array;
/** `TrackApi.profile_meta`'s answer as the table it is */
export const asProfileMeta = (raw: Float32Array): ProfileMeta => raw as unknown as ProfileMeta;
/** How many lines the table has. */
export const metaLines = (meta: ProfileMeta): number => floats(meta)[2];

/** The row of profile `p`; one the table has not (a line gone, a variant its line no longer runs) has the row of zeros
 * after the lines' own. The train shader's twin is in trainEval.ts `trainDist`. */
export function metaAt(meta: ProfileMeta, p: number): MetaRow {
  const m = floats(meta), lines = m[2], l = Math.min(profileLine(p), lines) * 4;
  const v = p % PROFILE_VARS, width = m[l + 1];
  return (v < width ? m[l] + (Math.floor(p / PROFILE_VARS) % (2 * SLOTS)) * width + v : lines) * 4 as MetaRow;
}
/** The row's first phase in the phase tables. */
export const phaseFirst = (meta: ProfileMeta, row: MetaRow): number => floats(meta)[row];
/** The row's phases, 0 for a profile there is not. */
export const phaseCount = (meta: ProfileMeta, row: MetaRow): number => floats(meta)[row + 1];
/** The row's trip, s: its run plus its turnaround. */
export const tripSeconds = (meta: ProfileMeta, row: MetaRow): number => floats(meta)[row + 2];
/** The length of the row's path, m. */
export const pathLength = (meta: ProfileMeta, row: MetaRow): number => floats(meta)[row + 3];

/** Line `l`'s rows as (first, past the last), 4 floats a row. */
function lineRows(meta: ProfileMeta, l: number): [number, number] {
  const m = floats(meta), first = m[l * 4] * 4;
  return [first, first + 2 * SLOTS * m[l * 4 + 1] * 4];
}

/** Line `l`'s phases, which lie together: the first, and how many. */
export function linePhases(meta: ProfileMeta, l: number): [first: number, count: number] {
  if (l >= metaLines(meta)) return [0, 0];
  const m = floats(meta), [from, to] = lineRows(meta, l);
  let count = 0;
  for (let o = from; o < to; o += 4) count += m[o + 1];
  return [phaseFirst(meta, metaAt(meta, profileOf(l, 0, 0))), count];
}

/** The table with each row's first phase, `first` of line `l`, moved to `to(l, first)`; 0 for a row of no phases. */
export function movePhases(meta: ProfileMeta, to: (l: number, first: number) => number): ProfileMeta {
  const out = meta.slice(), m = floats(out);
  for (let l = 0; l < metaLines(meta); l++) {
    const [from, end] = lineRows(meta, l);
    for (let o = from; o < end; o += 4) m[o] = m[o + 1] > 0 ? to(l, m[o]) : 0;
  }
  return out;
}

/** Whether every line's phases lie in its rows' order from its first row's on, as `linePhases` takes them. */
export function phasesInOrder(meta: ProfileMeta): boolean {
  const m = floats(meta);
  for (let l = 0; l < metaLines(meta); l++) {
    const [from, to] = lineRows(meta, l);
    for (let o = from, at = m[from]; o < to; at += m[o + 1], o += 4) if (m[o + 1] > 0 && m[o] !== at) return false;
  }
  return true;
}

/** A table made here and not by the sim (the front page's drawing, tests): `lines` lines, and per profile its index, first
 * phase, phase count, trip seconds and path length. */
export function packMeta(lines: number, rows: readonly (readonly [p: number, first: number, count: number, seconds: number, length: number])[]): ProfileMeta {
  const width = new Array<number>(lines).fill(0);
  for (const [p] of rows) width[profileLine(p)] = Math.max(width[profileLine(p)], profileVar(p) + 1);
  const heads: number[] = [];
  let at = lines + 1;
  for (const w of width) heads.push(at, w, lines, 0), (at += 2 * SLOTS * w);
  const m = new Float32Array(at * 4), meta = asProfileMeta(m);
  m.set(heads);
  for (const [p, ...row] of rows) m.set(row, metaAt(meta, p));
  return meta;
}

const byLine = new WeakMap<Float32Array, { offsets: Int32Array; indices: Int32Array }>();

/** Guard and culling count return rows differently, so only the trip buffer defines this index. */
export function tripsByLine(trips: Float32Array) {
  const cached = byLine.get(trips);
  if (cached) return cached;
  const count = trips.length / 2;
  let lines = 0;
  for (let i = 0; i < count; i++) lines = Math.max(lines, profileLine(trips[i * 2]) + 1);
  const offsets = new Int32Array(lines + 1), indices = new Int32Array(count);
  for (let i = 0; i < count; i++) offsets[profileLine(trips[i * 2]) + 1]++;
  for (let l = 1; l <= lines; l++) offsets[l] += offsets[l - 1];
  const cursor = offsets.slice(0, lines);
  for (let i = 0; i < count; i++) indices[cursor[profileLine(trips[i * 2])]++] = i;
  const index = { offsets, indices };
  byLine.set(trips, index);
  return index;
}

/** One number per profile and departure (s), which name a trip. */
export const tripKey = (profile: number, dep: number): number => profile * 2 ** 32 + Math.round(dep * 100);

const byTrip = new WeakMap<Float32Array, Map<number, number>>();

/** The row of the trip that trip `i`'s train runs next, or -1 when it leaves service or that trip is in a later hour.
 * The sim pairs them (`Service::hand_over`): `nexts` holds the next trip's profile, and it leaves at `ends`. */
export function nextTrip(trips: Float32Array, ends: Float32Array | null, nexts: Float32Array | null, i: number): number {
  if (!ends || !nexts || Number.isNaN(nexts[i])) return -1;
  let index = byTrip.get(trips);
  if (!index) {
    index = new Map();
    for (let k = 0; k < trips.length / 2; k++) index.set(tripKey(trips[k * 2], trips[k * 2 + 1]), k);
    byTrip.set(trips, index);
  }
  return index.get(tripKey(nexts[i], ends[i])) ?? -1;
}

export const profileRun = (p: number): number => Math.floor(p / PROFILES_PER_RUN) % 2;
export const profileSlot = (p: number): number => Math.floor(p / PROFILE_VARS) % SLOTS;
export const profileVar = (p: number): number => p % PROFILE_VARS;
/** The row (high, medium, low) whose trains a trip's slot runs, on a line of three rows. */
export const profileRow = (p: number): number => ROW_SLOT.filter((k) => k <= profileSlot(p)).length - 1;
/** For checks, which decode a trip's profile in the page (`window.tw.profiles`). */
export const PROFILES = { SLOTS, PROFILE_VARS, PROFILES_PER_RUN, PROFILES_PER_LINE, profileOf, profileLine, profileRun, profileSlot, profileVar, profileRow };
