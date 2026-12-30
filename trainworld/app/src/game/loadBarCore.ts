// The loading bars' pure logic: no text, so a Node check can import it (the words are in loadBar.ts).
// T-6202: every wait that shows a bar or a time left (the load card, the solve still running after it, a zone loading on
// the map, the status tag's) keeps when it began and its bar's place (`Wait`). Each tick its owner works out the
// time left fresh from what is measured now, so it may go up; `tickWait` turns that into the bar, time gone over time gone
// plus left, holding its place unless new work joins the wait. Until the work itself measures the time left (a load's
// first pass, an edit's bounded units) it is a guess and the bar stops at half (T-4264, `barPlace`).

export type Stage = "game" | "convert" | "data" | "demand";

/** the time left of a stretch expected to take `whole` ms, `gone` ms into it: never under a fifth of the time gone, so a
 * stretch running over its figure still shows some time */
export const leftOf = (whole: number, gone: number) => Math.max(whole - gone, gone / 5);

/** New work may arrive before the next estimate. Keep the old place until both can change together. */
export interface Wait extends BarPlace { since: number; added?: boolean }
/** T-6202: the one rule every wait's bar follows, from its time left now (`left`, ms; null while there is no figure: the
 * bar keeps its place, no time) and whether the work measured it (`measured`; a guess stops at half). */
export function tickWait(w: Wait, o: { now: number; left: number | null; measured: boolean }): { shown: number; leftMs: number | null } {
  if (o.left === null) return { shown: w.best, leftMs: null };
  const gone = Math.max(0, o.now - w.since), left = Math.max(0, o.left);
  const fraction = gone / Math.max(1, gone + left);
  if (w.added) {
    w.best = 0;
    w.anchor = undefined;
    w.added = undefined;
  }
  return { shown: barPlace(w, fraction, o.measured), leftMs: left };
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

/** T-4264 (Anita, 11-25: "if we aren't able to bound the remaining time, i feel like the most we should show is like
 * 50%ish"): the most of the bar a guess fills; it stays there until the work is done or measures its time left. */
export const GUESS_TOP = 0.5;
/** T-4264: every bar's place (the loading card, the status tag, the zones' bars) for the work's share done `fraction`:
 * a guess (`measured` false) fills at most GUESS_TOP; a measured share runs from the bar's place to the top in step with
 * it. Never back, never full before the work is done. */
export function barPlace(bar: BarPlace, fraction: number, measured: boolean): number {
  if (!measured) {
    // (a measure that comes back later spreads what is left of it over the rest of the bar, from where the bar is)
    bar.anchor = undefined;
    bar.best = Math.max(bar.best, Math.min(GUESS_TOP, fraction));
    return bar.best;
  }
  return keepPlace(bar, fraction);
}

/** a remembered wait still describes the game: its network has not changed by over a fifth */
export const sameSize = (rec: WaitRecord, stops: number | null) => stops === null || Math.abs(stops - rec.stops) <= 0.2 * Math.max(stops, rec.stops) + 50;
