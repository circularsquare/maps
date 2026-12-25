// T-7121: docs/ui-panels.md "Loading" — tab-death record while hidden vs visible, and clearing retry once playing.
// Run with: npm run test:ts --prefix trainworld/app src/game/oomRetry.test.ts
export {};

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

// Minimal browser globals so loading.ts and oomRetry.ts run in Node.
function makeStorage(): Storage {
  const m = new Map<string, string>();
  return {
    get length() { return m.size; },
    clear() { m.clear(); },
    getItem(k: string) { return m.get(k) ?? null; },
    key(i: number) { return [...m.keys()][i] ?? null; },
    removeItem(k: string) { m.delete(k); },
    setItem(k: string, v: string) { m.set(k, String(v)); },
  };
}
const visListeners: (() => void)[] = [];
let visState: "visible" | "hidden" = "visible";
const session = makeStorage();
const local = makeStorage();
Object.assign(globalThis, {
  sessionStorage: session,
  localStorage: local,
  location: { search: "", href: "http://localhost/" },
  addEventListener: () => {},
  document: {
    get visibilityState() { return visState; },
    documentElement: { dataset: {} as Record<string, string>, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
    addEventListener(type: string, fn: () => void) { if (type === "visibilitychange") visListeners.push(fn); },
  },
});
Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 4, language: "en", languages: ["en"], userAgent: "" }, configurable: true });
function setVisibility(state: "visible" | "hidden") {
  visState = state;
  for (const fn of visListeners) fn();
}

// T-7628: an earlier page of this build lost the map's graphics while calculating slot-g's trips
const { BUILD } = await import("./buildInfo");
local.setItem("tw-graphics-refused", JSON.stringify({ build: BUILD, plain: true, slot: "slot-g", calc: 1 }));

const loading = await import("./loading");
const oomRetry = await import("./oomRetry");
const ui = await import("./ui");
const { coresPicked, forgetPoolCap, rememberPoolCap } = await import("../workers/demandClientCores");
const { calculateOnceMore } = await import("../map/graphicsInfo");

// 1. Visibility toggle updates the stored record, and dying while hidden reopens normally with nothing lowered.
loading.startGameWait("slot-a", { slot: "slot-a" });
loading.noteLoad("demand data", { workers: 2 });
loading.gameReady.value = true;
const playingRec = JSON.parse(session.getItem("tw-load-started")!);
assert(playingRec.playing === true && playingRec.slot === "slot-a" && !playingRec.hidden, `expected visible playing record, got ${JSON.stringify(playingRec)}`);

setVisibility("hidden");
const hiddenRec = JSON.parse(session.getItem("tw-load-started")!);
assert(hiddenRec.hidden === true, `expected hidden=true in record, got ${JSON.stringify(hiddenRec)}`);

// Simulate reload after background eviction while hidden.
const diedHidden = loading.lastLoadDied();
assert(diedHidden === true, "hidden tab with a slot should trigger reopen");
assert(loading.diedLoad()?.hidden === true && loading.diedLoad()?.slot === "slot-a", "diedLoad should carry hidden + slot");
assert(loading.diedSlot() === null, "background eviction must not mark tw-died-slot");
assert(loading.diedLoadReport === "", "background eviction must not set diedLoadReport");
const hiddenChoice = oomRetry.retryDiedLoad();
assert(hiddenChoice?.slot === "slot-a", "hidden eviction should reopen the same slot");
assert(loading.loadRetried.peek() === null, "hidden eviction must not set loadRetried");
assert(!ui.marketOff(), "hidden eviction must not turn intercity trips off");
assert(session.getItem("tw-pool-cap") === null, "hidden eviction must not lower pool cap");

// 2. Hidden tab with no slot returns false from lastLoadDied (no OOM screen).
session.setItem("tw-load-started", JSON.stringify({ kind: "new game", step: "picked", ms: 0, hidden: true }));
assert(loading.lastLoadDied() === false, "hidden tab with no slot should not count as died");

// 3. Returning to visible clears hidden; dying while visible retries with fewer cores and reports the load was over.
loading.startGameWait("slot-b", { slot: "slot-b" });
loading.noteLoad("demand data", { workers: 2 });
loading.gameReady.value = true;
setVisibility("visible");
const visibleRec = JSON.parse(session.getItem("tw-load-started")!);
assert(!visibleRec.hidden, `expected hidden cleared on return to visible, got ${JSON.stringify(visibleRec)}`);

const diedVisible = loading.lastLoadDied();
assert(diedVisible === true, "visible death should count as died");
assert(loading.diedLoadReport.includes("load over, died later"), `expected 'load over, died later' in report, got: ${loading.diedLoadReport}`);
assert(loading.diedSlot() === "slot-b", "visible death should record tw-died-slot");
const visibleChoice = oomRetry.retryDiedLoad();
assert(visibleChoice?.slot === "slot-b", "visible death should reopen slot-b");
assert(loading.loadRetried.peek() === "cores", `expected retry kind 'cores', got ${loading.loadRetried.peek()}`);

// 4. markPlaying clears retry once the retried load finishes playing, so a later visible death can still retry.
loading.startGameWait("slot-b", { slot: "slot-b" }); // consumes nextIsRetry = "cores" from step 3
const retryLoadingRec = JSON.parse(session.getItem("tw-load-started")!);
assert(retryLoadingRec.retry === "cores", `expected retry='cores' while loading, got ${JSON.stringify(retryLoadingRec)}`);
loading.gameReady.value = true; // transitions to playing via markPlaying()
const retryPlayingRec = JSON.parse(session.getItem("tw-load-started")!);
assert(retryPlayingRec.playing === true && retryPlayingRec.retry === undefined, `expected retry cleared once playing, got ${JSON.stringify(retryPlayingRec)}`);

// 5. T-7630: out of memory on 1 worker, a slot loads without intercity trips in this tab; the player's setting stays.
/** the page starts `slot` (main.ts `startLoad`) on 1 worker, or without trips, and plays if `play` */
function start(slot: string | undefined, play: boolean, noTrips = false) {
  ui.startMarket(slot);
  loading.startGameWait(slot ?? "pending", { slot });
  if (noTrips) loading.startWithoutTrips();
  else loading.noteLoad("demand data", { workers: 1 });
  loading.gameReady.value = play;
}
/** what the next page opens: the slot, "<slot> without trips", or the out of memory screen */
function dies(): string {
  if (!loading.lastLoadDied()) return "none";
  const c = oomRetry.retryDiedLoad();
  return c?.slot ? c.slot + (c.noTrips ? " without trips" : "") : "screen";
}
/** the tab's next page: nothing is fixed until its game starts */
const nextPage = () => { ui.marketRun.value = null; loading.loadRetried.value = null; loading.tripsOff.value = false; };
start("slot-c", false);
assert(!ui.marketOff(), "a game loads with intercity trips");
nextPage();
assert(dies() === "slot-c" && loading.loadRetried.peek() === "intercity", "a death on 1 worker retries without intercity trips");
start("slot-c", true);
assert(ui.marketOff() && ui.display.peek().intercityTrips, "the slot runs without them, the setting still on");

// 6. It dies in play: less detail next, never the same retry again; then (T-7717) without trips, whether the retry dies
// loading or in play.
nextPage();
assert(dies() === "slot-c" && loading.loadRetried.peek() === "detail", `expected the detail retry, got ${loading.loadRetried.peek()}`);
start("slot-c", false);
assert(ui.marketOff(), "still without intercity trips in less detail");
nextPage();
assert(dies() === "slot-c without trips" && loading.loadRetried.peek() === null, "a retry that dies opens without trips, with no note of its own");
start("slot-c", true);
nextPage();
assert(dies() === "slot-c without trips", "with nothing left to lower, a death in play opens without trips");

// 7. A game with no slot yet takes the mark, and names it once in a slot; another slot drops it; so does Save and reload.
ui.dropMarket(false);
start(undefined, true);
assert(ui.marketOff() && session.getItem("anitabuilder-no-intercity") === null, "a game with no slot uses the mark up");
ui.marketSlot("slot-d");
nextPage();
start("slot-d", true);
assert(ui.marketOff(), "the mark follows the game into its slot");
ui.restoreMarket();
ui.marketSlot("slot-d"); // a slot list that arrives while the page is leaving
nextPage();
start("slot-d", true);
assert(!ui.marketOff(), "Save and reload brings intercity trips back");
ui.dropMarket(true);
nextPage();
start("slot-d", true);
nextPage();
start("slot-e", true);
assert(!ui.marketOff(), "another slot keeps the player's setting");
nextPage();
start("slot-d", true);
assert(!ui.marketOff(), "and drops the mark");

// 8. "Play without intercity trips" is not offered where the reload ends on the start menu, so no mark waits for another game.
nextPage();
start(undefined, false); // a new game from the menu, nothing in it yet
assert(!ui.marketOff() && oomRetry.withoutIntercityUrl() === null, "an unsaved new game has nowhere to reload into");

// 9. A retry that dies while loading goes straight to no trips, whatever is left to lower (here intercity trips).
nextPage();
start("slot-f", false);
loading.noteLoad("demand data", { workers: 2 });
nextPage();
assert(dies() === "slot-f" && loading.loadRetried.peek() === "cores", "2 workers: fewer cores first");
start("slot-f", false);
nextPage();
assert(dies() === "slot-f without trips" && !ui.marketOff(), "the retry died");

// 10. T-7628: after graphics lost while calculating, a phone's picked core count is left out, a computer's is not.
assert(coresPicked(2, true) === null, "a phone goes back to Auto");
assert(coresPicked(2, false) === 2, "a computer keeps its pick");

// 11. T-7628: a slot whose trips were being calculated at two losses running opens without them; at most one loss a page.
const calc = () => JSON.parse(local.getItem("tw-graphics-refused")!).calc;
const canvas: Record<string, () => void> = {};
let afterWait: () => void = () => {};
Object.assign(globalThis, { window: { setTimeout: (f: () => void) => { afterWait = f; return 1; } } });
loading.watchGraphics({ addEventListener: (k: string, f: () => void) => { canvas[k] = f; } } as unknown as HTMLCanvasElement);
const lose = () => { canvas.webglcontextlost(); afterWait(); };
const light = (c: Parameters<typeof oomRetry.lightEnough>[0]) => !!oomRetry.lightEnough(c).noTrips;
forgetPoolCap();
start("slot-g", false);
assert(!light({ slot: "slot-g" }), "one loss: with its trips");
lose();
canvas.webglcontextrestored();
lose();
assert(calc() === 2, `a page counts one loss, got ${calc()}`);
local.setItem("anitabuilder-save-slot", "slot-g");
assert(light({ slot: "slot-g" }) && light({ url: "http://localhost/?continue=1" }), "two losses: without them, by its name or as the last game");
assert(!light({ fresh: true, newGame: true }) && !light({ newGame: true, newSlot: "New" }) && !light({ pending: "p" }), "never a game in no slot");
ui.setDisplay("cores", 2);
assert(!light({ slot: "slot-g" }), "with 2 workers fewer cores come first");
ui.setDisplay("cores", null);

// 12. Figures behind a lost map don't clear the losses, figures on a map that draws do; so does another slot.
loading.finalFiguresIn();
assert(calc() === 2, "the map is still lost");
canvas.webglcontextrestored();
assert(calc() === 0, "the map came back with the figures in");
local.setItem("tw-graphics-refused", JSON.stringify({ build: BUILD, slot: "slot-g", calc: 2 }));
calculateOnceMore("slot-g");
assert(calc() === 1 && !light({ slot: "slot-g" }), "Calculate trips gets its try");
assert(!light({ slot: "slot-h" }) && calc() === 0, "another slot forgets them");

// 13. T-7717: a phone's defaults (1 worker, intercity trips off, less detail on) have nothing left to lower but the trips.
ui.setDisplay("intercityTrips", false);
ui.setDisplay("coarseDemand", true);
nextPage();
start("slot-p", true);
nextPage();
assert(dies() === "slot-p without trips", "a phone's first death in play opens without trips");
start("slot-p", true, true);
nextPage();
assert(dies() === "screen", "a death in play without trips gets the screen");
start("slot-p", false, true);
nextPage();
assert(dies() === "screen", "so does one while loading");
start("slot-p", true); // Calculate trips
nextPage();
assert(dies() === "slot-p without trips", "and with trips again, it opens without them again");
start(undefined, false);
nextPage();
assert(dies() === "screen", "a game in no slot has nothing to open");

// 14. T-7759: "Reload with my settings" undoes what the retries and a lost map lowered, and only that.
ui.setDisplay("intercityTrips", true);
ui.setDisplay("coarseDemand", false);
rememberPoolCap(1);
ui.dropMarket(true, "slot-q");
nextPage();
start("slot-q", false);
nextPage();
assert(dies() === "slot-q" && loading.loadRetried.peek() === "detail" && ui.coarseDemand(), "a third retry turned less detail on");
start("slot-q", true);
let reloads = 0;
Object.assign(location, { reload: () => { reloads++; } });
local.setItem("tw-graphics-refused", JSON.stringify({ build: BUILD, plain: true, card: "a card", ratio: 1 }));
oomRetry.useMySettings();
await new Promise((r) => setTimeout(r, 0));
assert(reloads === 1, "the page reloads");
assert(local.getItem("tw-graphics-refused") === JSON.stringify({ build: BUILD, card: "a card", ratio: 1 }), "the map is drawn as usual again");
assert(session.getItem("anitabuilder-pool-cap") === null && session.getItem("anitabuilder-no-intercity") === null, "cores and intercity trips are back");
assert(!ui.coarseDemand() && ui.display.peek().intercityTrips, "and the detail the retry took");

console.log("oomRetry.test.ts ok (14 cases)");
