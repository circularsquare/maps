// T-3933, T-7765: opening a save again after its game stopped, one step lighter (game/lighter.ts): a tab that vanished while
// loading or playing (iOS kills it; Chrome's renderer exits with its out of memory code), found by the next page in the
// same tab, or a load whose last solving worker ran out of memory in the page's sight.
import type { GameChoice } from "../workers/clockClient";
import { lastSlot, pageWith, reloadIntoGame, saveSlotsState } from "../workers/clockSaves";
import { rowForNextPage } from "./crashCount";
import { lighter, mySettings, openAs } from "./lighter";
import { diedLine, diedLoad, gameStopped, handleLoadFail, lighterReopening, loadFailed, slotStopped, stoppedWhen } from "./loading";
import { restoreMarket, startMarket } from "./ui";

const no = (why: string) => { console.warn(`a game stopped; not opening it again: ${why}`); return null; }; // i18n-ignore

/** The game to open again after a tab that vanished, or null for the out of memory screen. Call once, at startup, after
 * `lastLoadDied()` said so. */
export function retryDiedLoad(): GameChoice | null {
  const d = diedLoad();
  if (!d) return no("an older flag");
  if (!d.slot) return no("its game was not in a slot yet");
  if (d.hidden) return { slot: d.slot };
  // what the vanished page ran with
  openAs(d.slot);
  startMarket(d.slot);
  if (!slotStopped(d.slot, d.workers)) return no("it ran without trips");
  lighterReopening.value = diedLine("reopened lighter");
  return { slot: d.slot };
}

/** `choice` as the page opens it: a save on its step. A new game, a file and a viewed network have none. */
export function openLighter(choice: GameChoice): GameChoice {
  openAs(choice.fresh || choice.newGame || choice.pending ? undefined : choice.slot || lastSlot());
  return lighter().step === 3 ? { ...choice, noTrips: true } : choice;
}

/** The save in hand opens with the player's own settings next. */
export function ownSettings() {
  mySettings(saveSlotsState.peek().active);
  restoreMarket();
}
/** "Reload with my settings" */
export const useMySettings = () => reloadIntoGame(ownSettings);

/** The page's own sight of a load running out of memory (`loadFailed`): save the game, then open it again one step lighter
 * (the slot is known once the save lands), else the failure screen after all, also when the save fails.
 * `save`: main.ts's save before a reload, which rejects if the game could not be saved. A save with no answer in
 * SAVE_WAIT_MS counts as failed, so the page is never left waiting with no screen. `stay`: the page plays on after
 * all, so the slot that save let go is held again (a save that lands after the give-up let it go too). */
const SAVE_WAIT_MS = 30_000; // a big save written short of memory can take many seconds
export function retryLoadsInPage(save: () => Promise<void>, stay: () => void) {
  let reloading = false;
  handleLoadFail((why, memory, report) => {
    if (reloading) return true; // (another worker's failure on the way out)
    if (!memory) return false;
    reloading = true;
    let ended = false;
    const giveUp = (because: string) => { if (ended) return; ended = true; no(because); reloading = false; stay(); loadFailed(why, true, false, report); };
    const timer = setTimeout(() => giveUp("its game was not saved in time"), SAVE_WAIT_MS);
    void save().then(() => {
      clearTimeout(timer);
      if (ended) return;
      const slot = gameStopped(true);
      if (!slot) return giveUp("its game was not in a slot yet");
      ended = true;
      // not "out of memory": readers count those words as the screen and vanished tabs
      rowForNextPage(`load ran short of memory, reopened lighter ${stoppedWhen(lighter().step, false)}`); // i18n-ignore: the report
      reloadIntoGame({ save: false, before: () => pageWith({ slot }) });
    }, () => { clearTimeout(timer); giveUp("its game could not be saved"); });
    return true;
  });
}
