// T-7765: each time a saved game stops unexpectedly it opens one step lighter: 1, a lower quality map and half the cores;
// 2, no intercity trips either; 3, no trips. Kept with the save in this browser until the player changes it: a good session
// or a new version doesn't (Anita, 12-24: "if we automatically change something we shouldnt like sometimes automatically
// revert it"). What counts as a stop: loading.ts `gameStopped`.

interface Lighter {
  step: 0 | 1 | 2 | 3;
  /** the most solving workers, where step 1 took some */
  cores?: number;
}
const KEY = "anitabuilder-lighter";
function saves(): Record<string, Lighter> {
  try { return JSON.parse(localStorage.getItem(KEY) || "null") ?? {}; } catch { return {}; }
}
/** Whether it was kept. */
function keep(slot: string, to?: Lighter): boolean {
  try { localStorage.setItem(KEY, JSON.stringify({ ...saves(), [slot]: to })); return true; } catch { return false; }
}

let now: Lighter = { step: 0 };
/** What this page's game runs with, fixed before its map is made: none lowered with no slot. */
export function openAs(slot?: string) { now = (slot && saves()[slot]) || { step: 0 }; }
export const lighter = () => now;
/** A step as diagnostics and the crash count write it. */
export const stepWords = (step: number | "?" = now.step) => `step ${step}`;

/** `slot`'s game stopped on this page, having run `cores` solving workers: its next page takes the step after this page's, so
 * two failures on one page count once. Skips the step a game with no intercity trips wouldn't notice. False with no step
 * left, or when the browser keeps nothing. */
export function stopped(slot: string, ran: { cores: number; auto: number; intercity: boolean }): boolean {
  if (now.step === 0) return keep(slot, { step: 1, cores: ran.cores > 1 ? Math.min(ran.auto, Math.floor(ran.cores / 2)) : undefined });
  return now.step < 3 && keep(slot, { ...now, step: now.step === 1 && ran.intercity ? 2 : 3 });
}
/** The player's own settings again, for this save alone. */
export const mySettings = (slot: string) => keep(slot);
/** Calculate trips: from no trips to the step before it. */
export function stepBack(slot: string, intercity: boolean) {
  const was = saves()[slot];
  if (was?.step === 3) keep(slot, { ...was, step: intercity ? 2 : 1 });
}
