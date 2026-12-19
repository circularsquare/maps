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

const loading = await import("./loading");
const oomRetry = await import("./oomRetry");
const ui = await import("./ui");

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

// 3. Returning to visible clears hidden; dying while visible retries with fewer cores and reports "while playing".
loading.startGameWait("slot-b", { slot: "slot-b" });
loading.noteLoad("demand data", { workers: 2 });
loading.gameReady.value = true;
setVisibility("visible");
const visibleRec = JSON.parse(session.getItem("tw-load-started")!);
assert(!visibleRec.hidden, `expected hidden cleared on return to visible, got ${JSON.stringify(visibleRec)}`);

const diedVisible = loading.lastLoadDied();
assert(diedVisible === true, "visible death should count as died");
assert(loading.diedLoadReport.includes("while playing"), `expected 'while playing' in report, got: ${loading.diedLoadReport}`);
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

console.log("oomRetry.test.ts ok (4 cases)");
