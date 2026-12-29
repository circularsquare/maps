VERDICT: simplest

1. One owner ([tripsWait.ts], fed by [demandProgress.ts]) replaces the split between `solveWait`/`solveLeft` ([demandProgress.ts:79-112]) and `StatusTag.tsx`'s `tagSolve`, `tickSolve`, `afterChangeLeft`, `recomputing`, `wholeSolveUnseen`, `editUnsettled`, and three effects ([StatusTag.tsx:34-130]), with no old system kept beside it.
   rule: While trips are calculating, the top status tag shows one bar for the whole wait—filling smoothly to finish, dropping once only when you add a new change—and says "Calculating trips…" until you make a change, then "Calculating trips after your change…" until all changes are in; exceptions:
   - while the loading card is up, the card owns the load's news (keep — avoids duplicating the card);
   - paused with "Recalculate trips while paused" off shows "Trips recalculate when you unpause" with no bar (keep — nothing is running);
   - failures and slow terrain (10 s past the 1.5 s threshold) take the tag over calculating trips (keep — failures and construction-blocking terrain need visibility);
   - while time left is a guess, the bar stops at half (keep — Anita's 11-25 rule, T-4264);
   - a waiting change expected to finish at the quick local result adds no extra solve time (keep — avoids false time doubling).

2. edit time ok
   `DemandProgress.progress()` is already throttled to 100 ms ([demandProgress.ts:25,68]), `tripsWait` signal writes are capped at 4 Hz (plan part 5.1), and `serviceSizes`/`loadSizes` is memoized per `Service` and zone set via `WeakMap` ([demandLoadModel.ts:71-80,115]).

3. derived state: none
   `tripsWait` is the single published view of `DemandProgress`'s wait (replacing `solveLeft` and deleting `StatusTag.tsx`'s separate `tagSolve` state and effects). Recording whether a player edit moved `editStamp` ([editCap.ts:22]) on each `uncovered` entry in `submitNetwork` ([demandClient.ts:655]) stores it once at source.

4. visible: three unanswered choices wait for Anita's yes (plan part 6: collapsing "Calculating trips here…" / "in N cities…" to "Calculating trips…", keeping the tag up after the viewed city finishes — open ask `a-2026-12-29-50` in [asks.json:3-8], and moving "Calculation 1 day behind" into the hover — open ask `a-2026-12-29-51` in [asks.json:11-16]); the fill/queueing fix and single-owner model can build as asked.

5. limits: ok
   No fixed speed or memory stop rules, and no track rules, test limits, or refusals are removed or loosened.

6. gaps:
   - **Orphaned signals & untouched callers/tests:** Deleting `tickSolve` in [StatusTag.tsx:123] leaves `demandWork` ([demand.ts:405], written in [demandClientSolve.ts:301,616] and [demandClientPublish.ts:431,630]) with zero readers; delete it or state why it stays. Replacing `editHeld` in `StatusTag.tsx:126` leaves only [demandTrace.ts:119] and [demandKept.test.ts:591,684] (which asserts `!editHeld.peek()` during a load) reading it; state whether `editHeld` stays for diagnostics or is removed/updated. Clarify whether `statusTag.recomputingHere` ([en.json:2656], [context.json:2638]) is rewritten in place or replaced. (`solveLeft`, `solveRestarted`, and the six deleted i18n keys have no other code readers.)
   - **Ticking during pure edit solves:** [demandProgress.ts:162,169] only reschedules `progressSoon()` when `zoneWaits.size > 0 || !!this.solveWait` (and `progressTick` only runs while `this.job` is active, [demandProgress.ts:239]). Plan part 5.1 must include an active edit wait in `moving` so `tripsWait` ticks while only an edit runs.
   - **Preconditions & test/done details:** `T-8323` is still `(taking)` in [TASKS.md:286], and part 6.1 is not yet filed in [asks.json]. Name the docs heading `tripsWait.test.ts`'s comment will cite ([ui-panels.md:188,1277], `"Status and busy tags"` / `"Time left and bars"`), name `player-big.save` ([player-saves.json:9]) for the one game look (fits `App logic` budget, [CLAUDE.md:119]), and list the done commands (all worker-allowlisted in [worker_allowlist.py:15,70]): `npm run typecheck --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/game/tripsWait.test.ts`, `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, and `node --experimental-strip-types trainworld/checks/load-bar-model.mjs`.

## Goals

No goal tag on `T-8327` in [TASKS.md:289].
goals: none further away

CHECK: PASS WITH FIXES
