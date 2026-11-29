// T-2757: whether the player is away, for work that stalls the game while it runs and is better done unseen (a
// demand worker restarted for memory solves the whole network again, and every question waits for that).
/** the tab is hidden, or the player has not clicked, pressed a key or panned for this long, ms (`?awayMs=N` sets it,
 * for checks; 0 counts the player as always away) */
export const AWAY_MS = (() => {
  const q = typeof location === "undefined" ? null : new URLSearchParams(location.search).get("awayMs");
  return q === null || q === "" || !Number.isFinite(Number(q)) ? 180_000 : Number(q);
})();

/** a restart put off for the player may wait this long, ms, then goes anyway */
export const AWAY_MAX_WAIT_MS = 600_000;
/** it does not wait at all once the page holds more than this share of its budget */
export const AWAY_PAST_BUDGET = 1;
/** nor on a device with one solving worker and a budget under this, bytes */
export const AWAY_SMALL_BUDGET = 4 * 2 ** 30;

let lastInput = performance.now();
let watching = false;

export function watchPlayer() {
  if (watching) return;
  watching = true;
  const touch = () => { lastInput = performance.now(); };
  addEventListener("pointerdown", touch, { capture: true, passive: true });
  addEventListener("keydown", touch, { capture: true, passive: true });
  addEventListener("wheel", touch, { capture: true, passive: true });
  // (a drag or a touch pan; a mouse only moving over the map is not input)
  addEventListener("pointermove", (e) => { if (e.buttons) touch(); }, { capture: true, passive: true });
  // (coming back to the tab is the player returning)
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") touch(); });
}

/** ms until the player counts as away (0: now) */
export function awayIn(): number {
  if (document.visibilityState === "hidden") return 0;
  return Math.max(0, lastInput + AWAY_MS - performance.now());
}
