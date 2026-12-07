# T-5630 diagnosis: why two fix rounds failed Neon review (read-only, 12-07)

Tree: .tw-trees/finance-live (round 2 uncommitted, base 2b8a23729). Verdicts: artifacts/trainworld/gemini/t5630/verdict.md, verdict2.md.

## 1. verdict2 findings: new or already on master

- **Rebuild skips money (1a): already on master.** Master's `liveMoney` already returns while `saves.rebuilding`, and `reopened()` (clockPanic.ts:282) calls `restart(gameNow(), "autosave", "rebuilt")`, which sets `cs.settledT = t` and `partFare = partCost = hour fraction` without paying `[settledT, t]`. Round 2's `canSettle()` only closes the remaining callers (`handleMessage`, `today`, saves) during the rebuild, so the gap is the same size, give or take.
- **Side flip skips money (1a): new in round 2, small.** On master `handleMessage` settles to `gameNow()` right before `flipSide`'s `restart(gameNow())`, so the gap is about zero. In round 2 `settle()` stops at `cs.clk.t` (up to one 250 ms ask old, about 25 game minutes at 100x), then `restart(gameNow())` jumps past that and drops it.
- **`restart` extrapolates past the page's clock (1b): already on master.** Both rebuild and flip pass `gameNow()`, and the page then takes that clock (`clock.set(msg.clock)` on "loaded", clockClient.ts:1196). Round 2 left `restart` as the one path still on `gameNow()`, which is why it now shows up against the new rule.
- **clockAsk flooding (2): new in round 2.** The 250 ms timer posts `clockAsk` with no in-flight guard; a page stalled 30 s answers about 120 at once, each running `liveMoney`. Harmless to the money (each settle stops at the same time), but wasteful.
- **Caveats in 3 (slot card `day` from `gameNow()` in slots.ts:578, the 366-day settle cap, the partial-hour reset on load): all on master, cosmetic or by design.**

## 2. Trend and root cause

Round 1 fixed the wrong layer: it reordered messages (`clock` to preQueue, money timer one task later), and Neon found other paths that settle before the new clock is read (queued microtasks, the autosave tick, mid-load). Round 2 moved the rule to the right layer: `settle()` pays only up to the page's last reported time. Neon passed pause, speed change, saves, load and game switch. What is left is narrower each round: one pre-existing bypass and one small new cost.

The root cause of both failures is one missing invariant: **`cs.settledT` moves only through `settle()`**. `restart()` overwrites the money cursor directly, and with "rebuilt" (panic rebuild, side flip) it does so mid-game, from the extrapolated clock. Round 2 also widened the review scope (brief2 asked about rebuild by name), so a master-era gap counted against it.

## 3. Smallest design that keeps the invariant

Keep round 2, plus:
1. `restart(t, from, "rebuilt")` leaves the money cursor alone (`settledT`, `partHour`, `partFare`, `partCost`): it is the same game, nothing to reset. Callers pass `cs.clk.t`, not `gameNow()`, so the clock sent back in "loaded" is one the page has already shown. Only a real load or new game sets the cursor from the save or start clock. After a rebuild the next `settle()` pays the rebuild's stretch with the rebuilt model (paid once, never skipped). `partFare` stays monotonic, so clearing `hourShape` is safe.
2. One `clockAsk` in flight: a flag set when the ask is posted, cleared by the next `"clock"`.
3. Optional, cosmetic: the slot card's `day` from `cs.clk.t`.

Size: about 15-25 changed lines in clockMain.ts, clockPanic.ts and clock.worker.ts. About 20-30 minutes of one agent, the app-logic median (18 min). The typecheck and `t1826-saves` check stay as they are; one game run covers flip-side at 100x.

Recommendation: finish, don't drop. Master's freeze (a pause or slow-down read late while the worker is busy freezes every live money figure for minutes) is plausible in normal play: edits at speed make the worker busy. Round 2 is already the right design. The rebuild gap is pre-existing and rare (panics, side flips), so if a third Neon FAIL lands only on that, land round 2 with fix 2 and file the rebuild part as its own task.
