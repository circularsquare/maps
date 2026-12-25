// T-3933, T-4396, T-7121, T-7717: a game in a slot that ran out of memory, loading or in play, opens again with less, and
// the last thing to go is its trips. Two ways it ends so (notes/T-3933.md): the tab dies while loading or playing (iOS
// kills it; Chrome's renderer exits with its out of memory code), and the next page load in the same tab finds the
// died-load flag (game/loading.ts); or the last solving worker fails a WASM grow during a load, and the page saves and
// reloads itself into that same state. Either way the next page lowers the first of these that is left (`retryPlan`):
// half the solving workers (at least 1), as the tab's pool cap (`rememberPoolCap`, as a worker's own memory failure does);
// intercity trips, in this tab (`dropMarket`); detail (`coarseDemand`); the trips (`noTrips`). A retry that dies while
// loading goes straight to no trips, so nobody sits through more than two deaths in a row. Only a game that died without
// its trips, or one in no slot, gets the out of memory screen.
import type { GameChoice } from "../workers/clockClient";
import { forgetPoolCap, poolSize, rememberPoolCap } from "../workers/demandClient";
import { lodMode } from "../workers/demandLod";
import { lastSlot, pageWith, reloadIntoGame, reloadTarget } from "../workers/clockSaves";
import { lostCalculatingTwice, usualDrawing } from "../map/graphicsInfo";
import { diedLoad, handleLoadFail, keepLoadForRetry, loadFailed, loadInHand, loadRetried, reloadForRetry, startRetry } from "./loading";
import { coarseDemand, dropMarket, marketOff, restoreMarket, setDisplay, startMarket } from "./ui";

type Load = NonNullable<ReturnType<typeof loadInHand>>;
type RetryPlan =
  | { kind: "cores"; fewer: number }
  | { kind: "intercity" }
  | { kind: "detail" }
  | { kind: "trips" };
const no = (why: string) => { console.warn(`a load ran out of memory; not loading it again: ${why}`); return null; }; // i18n-ignore

/** What a retry of `d` will lower (setting the pool cap for `cores`), or null (and why, in the console) when none
 * applies. The most workers the load ran counts, not the count it died with: a fresh page with half holds less than a
 * pool that a worker's failure cut to that size. 0: it ran without trips. Unknown (it died before the demand pool
 * reported): this page's pool. All but `cores` are only applied in `retryDiedLoad` once the slot is known, never before a
 * reload. */
function retryPlan(d: Load): RetryPlan | null {
  const ran = d.workers ?? poolSize();
  if (ran === 0) return no("it ran without trips");
  if (d.retry) return { kind: "trips" };
  if (ran > 1) {
    const fewer = Math.max(1, Math.floor(ran / 2));
    rememberPoolCap(fewer); // a Try again from the out of memory screen also loads with fewer
    // `?demandWorkers` fixes the pool whatever the cap, so the retry would end the same way
    if (poolSize() >= ran) return no("the address sets the workers");
    return { kind: "cores", fewer };
  }
  if (!marketOff()) return { kind: "intercity" };
  if (!coarseDemand() && lodMode(true) === "coarse") return { kind: "detail" };
  return { kind: "trips" };
}

/** The game to open again after a died load, or null for the out of memory screen. Call once, at startup, after
 * `lastLoadDied()` said the last load died. */
export function retryDiedLoad(): GameChoice | null {
  const d = diedLoad();
  if (!d) return no("an older flag");
  // T-7121: a tab evicted while hidden in the background is not out of memory; reopen normally
  if (d.hidden) return d.slot ? { slot: d.slot } : null;
  // the tab's mark for this slot first: a game that already ran without intercity trips would else retry so again and again
  if (d.slot) startMarket(d.slot);
  const plan = retryPlan(d);
  if (!plan) return null;
  if (!d.slot) return no("its game was not in a slot yet");
  // no `startRetry`: the notice under the top bar says the trips are off (ui/TopBar.tsx)
  if (plan.kind === "trips") {
    console.warn("a load ran out of memory with only its trips left to lower, or as the retry; loading it again without trips"); // i18n-ignore
    return { slot: d.slot, noTrips: true };
  }
  if (plan.kind === "cores") {
    console.warn(`a load ran out of memory with up to ${d.workers ?? "?"} solving workers; loading it again with ${plan.fewer}`); // i18n-ignore
  } else if (plan.kind === "intercity") {
    dropMarket(true, d.slot);
    console.warn("a load ran out of memory on 1 solving worker; loading it again without intercity trips"); // i18n-ignore
  } else {
    setDisplay("coarseDemand", true);
    console.warn("a load ran out of memory on 1 solving worker; loading it again in less detail"); // i18n-ignore
  }
  startRetry(plan.kind);
  return { slot: d.slot };
}

/** T-7628: `choice` as the page opens it: without trips when its game lost the map's graphics twice running while
 * calculating them on one solving worker, since the next open would only do the same again. Only a game in a slot: a new
 * one, a file and a viewed network have no losses of their own. */
export function lightEnough(choice: GameChoice): GameChoice {
  if (choice.fresh || choice.newGame || choice.pending) return choice;
  return lostCalculatingTwice(choice.slot || lastSlot()) && poolSize() === 1 ? { ...choice, noTrips: true } : choice;
}

/** T-7759: "Reload with my settings": the page back in the same game, saved first, with nothing lowered any more, neither by
 * a retry nor by a lost map. */
export function useMySettings() {
  reloadIntoGame(() => {
    usualDrawing();
    forgetPoolCap();
    restoreMarket();
    // the one retry that lowers a setting itself, and only one that was off
    if (loadRetried.peek() === "detail") setDisplay("coarseDemand", false);
  });
}

/** T-2867: where "Play without intercity trips" goes, or null when it can't be offered: the game has none already, or the
 * reload would end on the start menu (a new game with nothing in it), where the mark could reach another game. */
export function withoutIntercityUrl(): string | null {
  if (marketOff()) return null;
  const to = reloadTarget();
  return to === pageWith({}) ? null : to;
}
/** The page back in the same game without intercity trips, saved first when one is running. */
export function playWithoutIntercity() {
  reloadIntoGame(() => {
    const to = withoutIntercityUrl();
    if (!to) return;
    dropMarket(true, new URL(to).searchParams.get("slot") ?? undefined);
    return to;
  });
}

/** The page's own sight of a load running out of memory (`loadFailed`): save the game, then reload into the retry
 * (the slot is known once the save lands), else the failure screen after all, also when the save fails.
 * `save`: main.ts's save before a reload, which rejects if the game could not be saved. A save with no answer in
 * SAVE_WAIT_MS counts as failed, so the page is never left waiting with no screen. `stay`: the page plays on after
 * all, so the slot that save let go is held again (a save that lands after the give-up let it go too). */
const SAVE_WAIT_MS = 30_000; // a big save written short of memory can take many seconds
export function retryLoadsInPage(save: () => Promise<void>, stay: () => void) {
  let reloading = false;
  handleLoadFail((why, memory, report) => {
    if (reloading) return true; // (another worker's failure on the way out)
    const d = memory ? loadInHand() : null;
    if (!d || !retryPlan(d)) return false;
    reloading = true;
    keepLoadForRetry(true);
    let ended = false;
    const giveUp = (because: string) => { if (ended) return; ended = true; no(because); reloading = false; keepLoadForRetry(false); stay(); loadFailed(why, true, false, report); };
    const timer = setTimeout(() => giveUp("its game was not saved in time"), SAVE_WAIT_MS);
    void save().then(() => {
      clearTimeout(timer);
      if (ended) return;
      if (loadInHand()?.slot) { ended = true; return reloadForRetry(); }
      giveUp("its game was not in a slot yet");
    }, () => { clearTimeout(timer); giveUp("its game could not be saved"); });
    return true;
  });
}
