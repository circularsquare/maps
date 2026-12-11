// The loading bars' pure logic: no text, so a Node check can import it (the words are in loadBar.ts).
// T-6184, T-6191: every wait that shows a bar or a time left (the load card, the solve still running after it, a zone
// loading on the map, the status tag's) is one `Wait` with one stored figure, the time it is expected to end
// (`loadEnd`). The time left is that minus now and the bar's fraction the time gone over the whole, so the figure starts
// at the whole wait and only counts down. That figure is a guess: the bar shows it to half at most, and past half only a
// time left the work bounds (T-4264, `barPlace`). `tickWait` is the one place a time left or a share is worked out.

export type Stage = "game" | "data" | "demand";

/** T-6184: when a load's card is expected to go, from `prev` (null before one is set). It is set from `model` (a time) when
 * there is none, or at the network's arrival (`replace`: a remembered one for another size of network). Proven units
 * (`units`: ms left) only lower it. Spent with the load not done, it rises once to the units' time, else a fifth of the
 * time so far. */
export function loadEnd(prev: number | null, o: { now: number; since: number; model: number | null; units: number | null; replace?: boolean }): number | null {
  const end = o.replace && o.model !== null ? o.model : prev ?? o.model;
  if (end === null) return null;
  if (o.now >= end) return o.now + (o.units ?? 0.2 * (o.now - o.since));
  return o.units !== null ? Math.min(end, o.now + o.units) : end;
}
/** the part of the load's time gone */
export const loadShare = (since: number, end: number, now: number) => Math.min(0.99, Math.max(0, (now - since) / Math.max(1, end - since)));

/** T-6191: a wait that shows a bar or a time left (the load card, the running whole solve, a zone loading, the status
 * tag's): when it began, its one expected end (`loadEnd`; none before a figure) and its bar's place */
export interface Wait extends BarPlace { since: number; end?: number }
/** T-6191: the one rule every wait's bar and time left follow. `model`: the end the best figure at hand gives (read only
 * while none is set, or with `replace`: an event that adds work); `units`: ms left by work that bounds it (null when
 * nothing does), which only lowers the end and lets the bar pass half. */
export function tickWait(w: Wait, o: { now: number; model: number | null; units: number | null; replace?: boolean }): { shown: number; leftMs: number | null } {
  w.end = loadEnd(w.end ?? null, { now: o.now, since: w.since, model: o.model, units: o.units, replace: o.replace }) ?? undefined;
  const fraction = w.end !== undefined ? loadShare(w.since, w.end, o.now) : 0;
  return { shown: barPlace(w, fraction, o.units !== null ? fraction : null), leftMs: w.end !== undefined ? Math.max(0, w.end - o.now) : null };
}

/** T-884: how long a game's last load took in this browser, by slot (the last 12), with the network's stops */
const LAST_WAIT = "anitabuilder-load-wait-v2";
/** `workers`: the solving workers the load ended on (T-3932: Settings' Cores slider scales the wait by them) */
export interface WaitRecord { ms: number; stops: number; workers?: number }
export function lastWait(key: string): WaitRecord | null {
  try {
    const r = JSON.parse(localStorage.getItem(LAST_WAIT) || "null")?.[key];
    return r && r.ms > 0 ? r : null;
  } catch { return null; }
}
export function rememberWait(key: string, rec: WaitRecord) {
  try {
    const all: Record<string, WaitRecord> = JSON.parse(localStorage.getItem(LAST_WAIT) || "null") ?? {};
    delete all[key];
    const keep = Object.entries(all).slice(-11);
    localStorage.setItem(LAST_WAIT, JSON.stringify(Object.fromEntries([...keep, [key, rec]])));
  } catch { /* storage unavailable */ }
}
/** How this browser's last game load compared with the model, for a game it has not loaded before (T-1195; T-6184: "-v2":
 * `solve` before it was the solve stage's time over the model's, often 1 from a short load).
 * `solve`: the time from the network's arrival to the card going over the model's for it (`netEst`); 1.6 with none timed
 * (126 s against 78.5 s modelled on Anita's New York save): a faster browser's first load reads up to about twice long
 * and ends with a jump to done. T-1479: `later`, each crowding round's time over the first round's
 * (notes/T-1479.md: 0.26 on all-China, 0.6 on New York, 0.8 on Japan);
 * T-4211: `lateRate`, the ms a population of all a load's later units took over the first round's (New York on 1 worker 1.06-1.17;
 * the first later round's alone 1.9), 0 until a load has timed one */
const LOAD_PACE = "anitabuilder-load-pace-v2";
export interface Pace { solve: number; later: number; lateRate: number }
export const FIRST_PACE = 1.6;
export const LATER_GUESS = 0.5;
export function loadPace(): Pace {
  try {
    const p = JSON.parse(localStorage.getItem(LOAD_PACE) || "null");
    if (p && p.solve > 0) return { solve: p.solve, later: p.later > 0 ? p.later : LATER_GUESS, lateRate: p.lateRate > 0 ? p.lateRate : 0 };
  } catch { /* storage unavailable */ }
  return { solve: FIRST_PACE, later: LATER_GUESS, lateRate: 0 };
}
export function rememberPace(p: Pace) {
  const clamp = (x: number) => Math.min(10, Math.max(0.3, x));
  try { localStorage.setItem(LOAD_PACE, JSON.stringify({ solve: clamp(p.solve), later: Math.min(1.5, Math.max(0.1, p.later)), lateRate: p.lateRate > 0 ? Math.min(3, Math.max(0.5, p.lateRate)) : 0 })); } catch { /* storage unavailable */ }
}

/** T-1479: the time left as the card says it, rough on purpose (T-1654: always a figure, never a count
 * that gives up) */
export const FEW_MS = 5000;

/** a bar is full only once its work is done */
export const BAR_TOP = 0.99;
/** A bar's place: the best shown so far and that place's anchor, updated by `keepPlace` and `barPlace`. */
export interface BarPlace { best: number; anchor?: { shown: number; frac: number } }
/** The bar for a bounded `fraction`, never going back: when the fraction falls (an estimate grows) the bar keeps its
 * place and the rest of the work is spread over the rest of it. */
export function keepPlace(bar: BarPlace, fraction: number): number {
  const a = bar.anchor;
  let shown = a ? a.shown + (1 - a.shown) * Math.max(0, fraction - a.frac) / Math.max(1e-6, 1 - a.frac) : fraction;
  // (T-2552: a fall below the place's own fraction moves the place down to it, so the bar moves again with the
  // next work done rather than when the fraction is back where it was)
  if (shown < bar.best - 1e-6 || (a && fraction < a.frac)) { bar.anchor = { shown: bar.best, frac: fraction }; shown = bar.best; }
  bar.best = Math.max(bar.best, Math.min(BAR_TOP, shown));
  return bar.best;
}

/** T-2638: a load's model runs ahead of the clock early and crawls at the end (measured loads, notes/T-2638.md: at
 * 20% of the time the bar stood at 29-42%, at 50% at 66-68%). A guessed bar shows the model's fraction to this power. */
export const BAR_POWER = 1.7;
/** T-4264 (Anita, 11-25: "if we aren't able to bound the remaining time, i feel like the most we should show is like
 * 50%ish"): the most of the bar a guess fills. Where the model's fraction to BAR_POWER is 90% (her 11-22 call); it
 * stays there until the work is done or its time left is bounded. */
export const GUESS_TOP = 0.5;
export function guessShown(f: number): number {
  return f <= 0 ? 0 : Math.min(GUESS_TOP, Math.pow(Math.min(1, f), BAR_POWER) * GUESS_TOP / 0.9);
}
/** T-4264: every bar's place (the loading card, the status tag, the zones' bars): `guess`, the work's share by a
 * model, an expected time or a remembered wait, fills at most GUESS_TOP (`guessShown`); `bounded`, its share by
 * counted work or a time left from the work's own pace (null when nothing bounds it), runs from the bar's place to the
 * top in step with it. Never back, never full before the work is done. */
export function barPlace(bar: BarPlace, guess: number, bounded: number | null): number {
  if (bounded === null) {
    // (a bound that comes back later spreads what is left of it over the rest of the bar, from where the bar is)
    bar.anchor = undefined;
    bar.best = Math.max(bar.best, guessShown(guess));
    return bar.best;
  }
  return keepPlace(bar, bounded);
}

/** a remembered wait still describes the game: its network has not changed by over a fifth */
export const sameSize = (rec: WaitRecord, stops: number | null) => stops === null || Math.abs(stops - rec.stops) <= 0.2 * Math.max(stops, rec.stops) + 50;
