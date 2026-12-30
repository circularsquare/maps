// T-7916: the time left of a whole solve run in step (a load's, a zone just reached): the one rule behind the loading card,
// the status tag and the zones' bars (docs/ui-panels.md "Every wait's time left is worked out fresh"). What is left is, for
// each pass still to run, the busiest worker's unfinished pieces and PASS_GAP_MS; before the first piece ends, what is left
// of opening the save too (`openingMs`). A piece is one city's commutes, one city's everyday trips or one connected group's
// trips between cities, in one of the periods. No imports, no text, no signals: a Node check loads it.

/** ms to calculate a city's trips over the periods, by its stations times twice the line stops in its reach, and by its
 * stations times the root of the millions of trips they can serve (fitted on logged loads, notes/T-7916.md) */
const CITY_NET_MS = 0.0028, CITY_TRIPS_MS = 5.5;
/** the same for the trips between a connected group of cities, by its stations times twice its line stops */
const GROUP_MS = 0.00268;
/** the everyday trips' part of a city's time, the rest its commutes' */
const EVERYDAY_SHARE = 0.31;
/** each pass's usual time over the first's: later ones skip the pieces whose crowding has settled. The last, which only the
 * status tag counts to, is the mean of two loads (0.59 and 0.33), not part of the fit */
const PASS_COST = [1, 0.77, 0.57, 0.46];
const PASS_GAP_MS = 500;
/** opening a save, from its stations being read to the first piece: ms in all, a city, a line stop */
const OPEN_MS = 2000, OPEN_CITY_MS = 320, OPEN_STOP_MS = 6;
/** how much of the first pass must have run for this load's own speed to count as much as the speed it began with */
const TRUST = 0.2;

export const cityMs = (stations: number, stopsNear: number, trips: number) => stations * (CITY_NET_MS * 2 * stopsNear + (trips > 0 ? CITY_TRIPS_MS * Math.sqrt(trips / 1e6) : 0));
export const groupMs = (stations: number, stops: number) => GROUP_MS * stations * 2 * stops;
export const openingMs = (s: Sizes) => OPEN_MS + OPEN_CITY_MS * s.zones + OPEN_STOP_MS * s.stops;

/** A network's guessed sizes at speed 1 (`loadSizes`): each city's ms over the periods, each connected group's with its
 * cities, each period's share of a piece's time, and how many zones and line stops it has */
export interface Sizes { cities: Map<string, number>; groups: { ms: number; cities: string[] }[]; share: readonly number[]; zones: number; stops: number }

/** city `id`'s commutes, or with `ev` its everyday trips; with no `id`, group `c`'s trips between cities; in period `q` */
export interface PieceId { c: number; id: string | null; ev: boolean; q: number }
interface Piece extends PieceId { key: string; /** its part of its city's time */ part: number }
/** what one worker will calculate (`keys`: the pieces' keys), and each of its groups' size, ms; `ahead`: the group
 * calculated through every pass before the others start */
export interface WorkerPlan { pieces: Piece[]; keys: ReadonlySet<string>; groups: Map<number, number>; ahead: number | null }

const keyOf = (p: PieceId) => `${p.c}:${p.id ?? ""}:${p.ev ? 1 : 0}:${p.q}`;
export function planOf(ids: readonly PieceId[], groups: Map<number, number>, ahead: number | null = null): WorkerPlan {
  const keys = new Set(ids.map(keyOf));
  return { pieces: ids.map((p) => ({ ...p, key: keyOf(p), part: p.id === null || !keys.has(keyOf({ ...p, ev: !p.ev })) ? 1 : p.ev ? EVERYDAY_SHARE : 1 - EVERYDAY_SHARE })), keys, groups, ahead };
}

/** What a solve's workers have said so far */
export interface Tally {
  /** each worker's plan, as it sent it */
  plans: (WorkerPlan | undefined)[];
  /** each piece's time when it last ran, ms, and in which pass */
  last: Map<string, { ms: number; pass: number }>;
  /** each first-pass piece's time, ms */
  first: Map<string, number>;
  /** when each worker's last piece ended, or its plan came */
  at: number[];
  /** the later pass in hand: the time its pieces took so far, and the same pieces a pass earlier */
  pass: number;
  is: number;
  was: number;
  /** the pass each resting piece rests from (it takes no time in it or the ones after) */
  rest: Map<string, number>;
  /** passes of a group's period whose rests are known, by `group:period` */
  told: Map<string, number>;
}
export const newTally = (): Tally => ({ plans: [], last: new Map(), first: new Map(), at: [], pass: 0, is: 0, was: 0, rest: new Map(), told: new Map() });

export function notePlan(t: Tally, w: number, plan: WorkerPlan, now: number) {
  t.plans[w] = plan;
  t.at[w] = now;
}
/** worker `w` has finished piece `p` in pass `pass` */
export function notePiece(t: Tally, w: number, p: PieceId, pass: number, ms: number, now: number) {
  const key = keyOf(p), plan = t.plans[w], o = t.last.get(key);
  if (plan && !plan.keys.has(key)) t.plans[w] = planOf([...plan.pieces, p], plan.groups, plan.ahead);
  if (pass === 0) t.first.set(key, ms);
  else {
    if (pass !== t.pass) { t.pass = pass; t.is = t.was = 0; }
    if (o && !rests(t, key, pass)) { t.was += o.ms; t.is += ms; }
  }
  t.last.set(key, { ms, pass });
  t.at[w] = now;
}
/** after pass `pass` of group `c`'s period `q` (-1: before the first), its pieces `resting` take no more time */
export function noteRests(t: Tally, c: number, q: number, pass: number, resting: readonly PieceId[]) {
  for (const p of resting) { const key = keyOf(p); if (!t.rest.has(key)) t.rest.set(key, pass + 1); }
  const k = `${c}:${q}`;
  t.told.set(k, Math.max(t.told.get(k) ?? 0, pass + 1));
}
const rests = (t: Tally, key: string, pass: number) => pass >= (t.rest.get(key) ?? Infinity);

/** when each pass's figures were in; `ahead`: the same for the group calculated ahead; `only`: that group is all that is
 * waited for */
export interface Passes { at?: readonly (number | undefined)[]; ahead?: readonly (number | undefined)[]; only?: boolean }

/** The ms left at `now` until pass `to` is in, the opening apart. `plans`: every worker's, its own or the page's guess
 * (`dealt`); `start`: the speed to begin at (`startSpeed`). */
export function loadLeft(sizes: Sizes, plans: readonly WorkerPlan[], t: Tally, start: number, to: number, now: number, passes: Passes = {}): number {
  return leftAt(partsOf(sizes, plans, t, start, to, passes), now);
}

export function partsOf(sizes: Sizes, plans: readonly WorkerPlan[], t: Tally, start: number, to: number, passes: Passes = {}) {
  const guess = (w: WorkerPlan, p: Piece) => (p.id === null ? w.groups.get(p.c) ?? 0 : sizes.cities.get(p.id) ?? 0) * sizes.share[p.q] * p.part;
  // [cities, between cities]: the first pass's time so far, its guess, and every first-pass piece's guess
  const ran = [0, 0], did = [0, 0], all = [0, 0];
  for (const w of plans) for (const p of w.pieces) {
    if (rests(t, p.key, 0)) continue;
    const k = p.id === null ? 1 : 0, g = guess(w, p), ms = t.first.get(p.key);
    all[k] += g;
    if (ms !== undefined) { ran[k] += ms; did[k] += g; }
  }
  const speed = [0, 1].map((k) => (ran[k] + TRUST * all[k] * start) / (did[k] + TRUST * all[k] || 1));
  const lean = TRUST * (ran[0] + ran[1]), again = (t.is + lean) / (t.was + lean || 1);
  const expected = (w: WorkerPlan, p: Piece, pass: number) => {
    const o = t.last.get(p.key), known = Math.min(2, Math.max(t.told.get(`${p.c}:${p.q}`) ?? 0, o?.pass ?? 0));
    const ms = o ? o.ms * (o.pass < t.pass ? again : 1) : guess(w, p) * speed[p.id === null ? 1 : 0];
    return ms * PASS_COST[pass] / PASS_COST[Math.min(pass, known)];
  };
  // the passes in the order they run: the group ahead through all of its own, then the others together
  const ahead = plans.some((w) => w.ahead !== null), order: { pass: number; ahead: boolean; from: number }[] = [];
  let from = -Infinity;
  for (const group of ahead ? [true, false] : [false]) {
    if (!group && ahead && passes.only) break;
    // (the others start once the group ahead has run its last pass, whichever pass is waited for)
    const at = group ? passes.ahead : passes.at, last = group && !passes.only ? PASS_COST.length - 1 : to;
    for (let pass = 0; pass <= last; pass++) {
      if (at?.[pass] === undefined) order.push({ pass, ahead: group, from });
      from = at?.[pass] ?? Infinity;
    }
  }
  const begun = plans.map(() => false);
  return order.map((o) =>
    plans.map((w, i) => {
      let ms = 0, q = -1, top = 0;
      for (const p of w.pieces) {
        if ((p.c === w.ahead) !== o.ahead || (t.last.get(p.key)?.pass ?? -1) >= o.pass || rests(t, p.key, o.pass)) continue;
        const x = expected(w, p, o.pass);
        ms += x;
        if (q < 0) q = p.q;
        if (p.q === q) top = Math.max(top, x);
      }
      // the piece in hand has run since the worker's last one ended
      const running = q >= 0 && !begun[i];
      if (running) begun[i] = true;
      return { ms, top, since: running ? Math.max(t.at[i] ?? Infinity, o.from) : Infinity };
    }));
}

export function leftAt(parts: ReturnType<typeof partsOf>, now: number): number {
  let left = 0;
  for (const pass of parts) {
    let busiest = 0;
    for (const { ms, top, since } of pass)
      busiest = Math.max(busiest, ms - Math.min(top, Math.max(0, now - since)));
    left += PASS_GAP_MS + busiest;
  }
  return left;
}

/** Until a worker says what it will calculate: every group's and city's pieces, dealt by `who` (the worker calculating a
 * city, or the trips between cities, in a period), for `n` workers. */
export function dealt(sizes: Sizes, n: number, who: (city: string | null, q: number) => number): WorkerPlan[] {
  const ids: PieceId[][] = Array.from({ length: n }, () => []);
  const groups = new Map(sizes.groups.map((g, c) => [c, g.ms]));
  sizes.share.forEach((_, q) => sizes.groups.forEach((g, c) => {
    for (const id of g.cities) for (const ev of [false, true]) ids[who(id, q)]?.push({ c, id, ev, q });
    ids[who(null, q)]?.push({ c, id: null, ev: false, q });
  }));
  return ids.map((x) => planOf(x, groups));
}

/** How this browser's last long load ran against the guesses at speed 1: the next one begins there */
const LOAD_SPEED = "anitabuilder-load-speed-v1";
export function startSpeed(): number {
  try {
    const v = Number(localStorage.getItem(LOAD_SPEED));
    return v > 0 ? v : 1;
  } catch { return 1; }
}
export function rememberSpeed(sizes: Sizes, t: Tally) {
  let ran = 0, guessed = 0;
  for (const w of t.plans) for (const p of w?.pieces ?? []) {
    const ms = t.first.get(p.key);
    if (ms === undefined) continue;
    ran += ms;
    guessed += (p.id === null ? w!.groups.get(p.c) ?? 0 : sizes.cities.get(p.id) ?? 0) * sizes.share[p.q] * p.part;
  }
  if (!ran || !guessed) return;
  try { localStorage.setItem(LOAD_SPEED, String(Math.min(5, Math.max(0.5, ran / guessed)))); } catch { /* storage unavailable */ }
}
