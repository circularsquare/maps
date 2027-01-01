// T-7121, T-7765: docs/ui-panels.md "Loading" — what counts as a stop, and the step a save opens on after each.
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
let leave = () => {};
let wentTo = "";
let held: { name: string }[] = [];
const session = makeStorage();
const local = makeStorage();
Object.assign(globalThis, {
  sessionStorage: session,
  localStorage: local,
  location: { search: "", href: "http://localhost/", pathname: "/", reload: () => {}, replace: (to: string) => { wentTo = String(to); } },
  addEventListener: (type: string, fn: () => void) => { if (type === "pagehide") leave = fn; },
  document: {
    get visibilityState() { return visState; },
    documentElement: { dataset: {} as Record<string, string>, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
    addEventListener(type: string, fn: () => void) { if (type === "visibilitychange") visListeners.push(fn); },
  },
});
Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 16, deviceMemory: 8, locks: { query: async () => ({ held }) }, language: "en", languages: ["en"], userAgent: "" }, configurable: true });
function setVisibility(state: "visible" | "hidden") {
  visState = state;
  for (const fn of visListeners) fn();
}

const loading = await import("./loading");
const oomRetry = await import("./oomRetry");
const ui = await import("./ui");
const { lighter, openAs, stepBack } = await import("./lighter");
const { poolSize } = await import("../workers/demandClientCores");
const { saveDb } = await import("./trackBuild");
const { saveSlotsState } = await import("../workers/clockSaves");
/** the step kept with a save, 0 for none */
const kept = (slot: string): number => JSON.parse(local.getItem("anitabuilder-lighter") || "{}")[slot]?.step ?? 0;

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
const diedHidden = await loading.lastLoadDied();
assert(diedHidden === true, "hidden tab with a slot should trigger reopen");
assert(loading.diedLoad()?.hidden === true && loading.diedLoad()?.slot === "slot-a", "diedLoad should carry hidden + slot");
assert(loading.diedSlot() === null, "background eviction must not mark tw-died-slot");
assert(loading.diedLoadReport === "", "background eviction must not set diedLoadReport");
const hiddenChoice = oomRetry.retryDiedLoad();
assert(hiddenChoice?.slot === "slot-a", "hidden eviction should reopen the same slot");
assert(kept("slot-a") === 0, "hidden eviction is no stop");
assert(!ui.marketOff(), "hidden eviction must not turn intercity trips off");
assert(poolSize() === 3, "hidden eviction must not lower the cores");

// 2. Hidden tab with no slot returns false from lastLoadDied (no OOM screen).
session.setItem("tw-load-started", JSON.stringify({ kind: "new game", step: "picked", ms: 0, hidden: true }));
assert(await loading.lastLoadDied() === false, "hidden tab with no slot should not count as died");

// 3. A tab that vanished in sight is a stop; its report says the load was over.
/** the page opens `slot` (main.ts `startLoad`), and plays if `play` */
function start(slot: string | undefined, play: boolean) {
  const choice = oomRetry.openLighter(slot ? { slot } : { newGame: true });
  ui.startMarket(slot);
  loading.startGameWait(slot ?? "pending", { slot });
  if (choice.noTrips) loading.startWithoutTrips();
  else loading.noteLoad("demand data", { workers: poolSize() });
  loading.gameReady.value = play;
}
/** what the save runs with, on the page in hand */
const runs = () => loading.tripsOff.peek() ? "no trips" : `${poolSize()} cores${ui.marketOff() ? ", no intercity" : ""}`;
/** the tab's next page: nothing is fixed until its game starts */
function nextPage() { ui.marketRun.value = null; loading.tripsOff.value = false; loading.gameReady.value = false; openAs(); }
/** the tab vanishes: the next page opens the same save, or the out of memory screen */
async function vanish(): Promise<string> {
  nextPage();
  if (!await loading.lastLoadDied()) return "menu";
  return oomRetry.retryDiedLoad()?.slot ?? "screen";
}
setVisibility("visible");
start("slot-b", true);
assert(runs() === "3 cores", runs());
assert(await vanish() === "slot-b", "it opens again");
assert(loading.diedLoadReport.includes("load over, died later"), `expected 'load over, died later' in report, got: ${loading.diedLoadReport}`);
assert(loading.diedSlot() === "slot-b", "visible death should record tw-died-slot");

// 4. A computer: half the cores, then no intercity trips, then no trips, then the screen; each stays with the save.
start("slot-b", false);
assert(kept("slot-b") === 1 && runs() === "1 cores", runs());
nextPage();
start("slot-b", true); // a good session changes nothing
leave();
nextPage();
local.setItem("tw-graphics-refused", JSON.stringify({ build: "an older version" }));
start("slot-b", true);
assert(kept("slot-b") === 1 && runs() === "1 cores", "nor does a new version");
assert(await vanish() === "slot-b", "the second stop");
start("slot-b", true);
assert(kept("slot-b") === 2 && runs() === "1 cores, no intercity" && ui.display.peek().intercityTrips, `${runs()}; the setting is still on`);
assert(await vanish() === "slot-b", "the third stop");
start("slot-b", true);
assert(kept("slot-b") === 3 && runs() === "no trips", runs());
assert(await vanish() === "screen" && kept("slot-b") === 3, "nothing left to lower");

// 5. A phone's defaults (1 core, no intercity trips): the map, then no trips. Calculate trips goes back over the step it skips.
ui.setDisplay("intercityTrips", false);
ui.setDisplay("cores", 1);
start("slot-p", true);
await vanish();
start("slot-p", true);
assert(kept("slot-p") === 1 && lighter().cores === undefined && runs() === "1 cores, no intercity", "the first step is the map alone");
await vanish();
start("slot-p", true);
assert(kept("slot-p") === 3 && runs() === "no trips", "the second is no trips");
stepBack("slot-p", ui.display.peek().intercityTrips);
assert(kept("slot-p") === 1, "a phone: back to the map alone");
ui.setDisplay("intercityTrips", true);
ui.setDisplay("cores", null);
stepBack("slot-b", ui.display.peek().intercityTrips);
assert(kept("slot-b") === 2 && kept("slot-p") === 1, "a computer: back to no intercity trips");
stepBack("slot-b", true);
assert(kept("slot-b") === 2, "a game with its trips has nothing to calculate");

// 6. A lost map, back in time, is no stop; not back, it is the same step, and one page takes one however many failures.
const canvas: Record<string, () => void> = {};
let afterWait: (() => void) | null = null;
Object.assign(globalThis, { window: { setTimeout: (f: () => void) => { afterWait = f; return 1; } }, clearTimeout: () => { afterWait = null; } });
loading.watchGraphics({ addEventListener: (k: string, f: () => void) => { canvas[k] = f; } } as unknown as HTMLCanvasElement);
nextPage();
start("slot-g", false);
canvas.webglcontextlost();
canvas.webglcontextrestored();
leave();
assert(kept("slot-g") === 0, "a map that comes back is no stop");
nextPage();
start("slot-g", false);
canvas.webglcontextlost();
afterWait!();
assert(kept("slot-g") === 1, "a lost map is a stop");
loading.loadFailed("out of memory");
leave();
assert(kept("slot-g") === 1, "two failures on one page are one step");
canvas.webglcontextrestored();
assert(await vanish() === "menu", "and the next page doesn't count it again");
start("slot-v", false);
canvas.webglcontextlost();
leave();
assert(kept("slot-v") === 1, "so is a page left while its map is lost");
canvas.webglcontextrestored();

// 7. The last worker out of memory: in play one step, while loading a save and the same save again by its address.
nextPage();
start("slot-m", true);
loading.loadFailed("out of memory in play");
assert(kept("slot-m") === 1 && loading.loadFailure.peek() === "out of memory in play", "in play: the step, and the notice");
nextPage();
start("slot-n", false);
loading.loadFailed("the network dropped");
assert(kept("slot-n") === 0, "another failure is no stop");
nextPage();
oomRetry.retryLoadsInPage(async () => {}, () => {});
start("slot-n", false);
loading.loadFailed("out of memory while loading");
await new Promise((r) => setTimeout(r, 0));
assert(kept("slot-n") === 1 && loading.loadFailure.peek() === "the network dropped" && wentTo.includes("slot=slot-n"), `while loading: opened again, got ${wentTo}`);

// T-8658: its row waits for the next page, and what still arrives on the way out is no second failure.
assert(session.getItem("tw-crash-row") === "load ran short of memory, reopened lighter (step 0, loading)", `the row left: ${session.getItem("tw-crash-row")}`);
loading.loadFailed("a worker's late error");
assert(loading.loadFailure.peek() === "the network dropped", "a leaving page shows nothing more");

// 8. No save, no step.
nextPage();
start(undefined, false);
assert(await vanish() === "screen", "a game in no slot has nothing to open");
local.setItem("anitabuilder-save-slot", "slot-g");
oomRetry.openLighter({ url: "http://localhost/?continue=1" });
assert(lighter().step === 1, "the last game is on its step by any address");
for (const c of [{ fresh: true, newGame: true }, { newGame: true, newSlot: "New" }, { pending: "p" }]) {
  oomRetry.openLighter(c);
  assert(lighter().step === 0, "never a game in no slot");
}

// 9. A save still open in another tab: this one is its duplicate, and nothing stopped.
start("slot-t", true);
held = [{ name: `${saveDb()}-save-slot-t` }];
assert(await vanish() === "slot-t" && kept("slot-t") === 0, "a duplicated tab is no stop");
held = [];

// 10. "Reload with my settings" is for that save alone.
nextPage();
start("slot-g", true);
saveSlotsState.value = { ...saveSlotsState.peek(), active: "slot-g" };
oomRetry.useMySettings();
assert(kept("slot-g") === 0 && kept("slot-m") === 1, "the other saves keep theirs");
nextPage();
start("slot-g", true);
assert(runs() === "3 cores", runs());

// 11. "Load without intercity trips", the player's own choice, is kept in the tab: a game with no slot yet takes the mark and
// names it once in a slot; another slot drops it; so does Save and reload.
nextPage();
ui.dropMarket();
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
ui.dropMarket();
nextPage();
start("slot-d", true);
nextPage();
start("slot-e", true);
assert(!ui.marketOff(), "another slot keeps the player's setting");
nextPage();
start("slot-d", true);
assert(!ui.marketOff(), "and drops the mark");

// 12. Graphics lost while the page starts: it reloads by itself, which is no stop, for a save picked while it waits either.
nextPage();
start("slot-s", false);
canvas.webglcontextlost();
loading.startGraphicsLost();
leave();
start("slot-s", false);
leave();
assert(kept("slot-s") === 0 && session.getItem("tw-load-started") === null, "a start that reloads by itself is no stop");

console.log("oomRetry.test.ts ok (12 cases)");
