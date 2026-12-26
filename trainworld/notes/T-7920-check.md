VERDICT: simplest

1. Replacing [gameDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/gameDemand.ts), `figuresKept`, `viewFiguresIn`, and the days half of `stale` in [demandFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demandFeed.ts#L51-L59) with a private `rawDays` signal gated by `daysGame === numberedAt` in [demand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demand.ts#L305) deletes the parallel model in one landing and fixes every raw reader at the source. Both marks (`daysGame` and `client.game`) are necessary (without `client.game`, Save B opened over A and then B opened again before B has figures would promote A's figures). Also confirmed against [T-7919.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7919.md#L48): if T-7920 lands first, T-7919 step 2 no longer needs the `roughSoon` second-game guard ([demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L216-L224)).
rule: A newly opened save never shows numbers from an earlier game, keeping its map and panels empty until its own figures are confirmed or arrive; exceptions: none.

2. edit time ok
Adds only integer stamp comparisons (`daysGame === numberedAt`, `s.version <= versionBeforeGame`, `msg.game !== game`) and clearing `modesOf` on game change in [attractionMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/attractionMarks.ts#L153-L182); no loops, scans, or edit-path work.

3. derived state: none
`demandByDay` becomes a `computed` over `rawDays`, `daysGame`, and `numberedAt`; `daysGame` and `client.game` are source stamps rather than caches, and manual sync state (`gameDemand.ts`, `figuresKept`, `figSeq`/`figDays`) is removed.

4. visible: as asked
Matches T-7920's goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L113-L115) and Anita's 12-26 rule ("a save that is still loading is a game in use"): second saves show lines and gray bubbles early without the prior game's numbers, with no new UI controls or text.

5. limits: ok
The drop rule in [T-7920.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7920.md#L62) compares against master ("more than 1 s later than master"), not a fixed number; no penalties, rules, or track tests are touched.

6. gaps: 6 fixes needed before launching:
- **Missed writer of `demandByDay`**: [t2793-figure-dips.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2793-figure-dips.mjs#L152) assigns `dm.demandByDay.value = ...`, which will throw once `demandByDay` is a `computed`; update it to use the setter.
- **Safety net false-fires on an idle second game**: [T-7920.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7920.md#L53) logs a smoke-failing error when a network is accepted, nothing is waiting or solving, and raw figures exist but are hidden. Opening a new/empty game over dead space after a save hits `settleIdle()` ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L360-L370)) with the prior game's `rawDays` still hidden and nothing waiting/solving; clear `rawDays` on `settleIdle()` or check only when `rawDays` belongs to `this.latest()`.
- **Setter refusal vs `CACHE_VERSION = 0` and non-solve writes**: [T-7920.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7920.md#L21) refuses `version <= versionBeforeGame`, but `applyCache` ([demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L246)) writes `CACHE_VERSION = 0` ([demandCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L40)) and `dropEarly` ([demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L463)) / `addBareViews` ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L783)) have no live solve; state that the version check applies only when a live `Solve` is passed.
- **Late-ending `keepLast(s)`**: [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L333-L353) also writes `finalWorld`, `demandUpdating = false`, and `finalFiguresIn()` and needs the same `s.version <= versionBeforeGame` guard (keeping `solver.flush()`).
- **Broken existing tests and stale doc**: [demandKept.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandKept.test.ts#L475-L494) imports `viewFiguresIn` and asserts `mapBlank` stays true for a second game until `viewFiguresIn()`; [cityBubbles.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/cityBubbles.test.ts#L126) has 3 `demandByDay.value =` sites (L126, L407, L458), not 4, plus L402 `figuresKept.value++` which is deleted; [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L328) still cites `figuresKept` and `map/gameDemand.ts` (update it, and cite `docs/demand-runtime.md` "The first drawing" in the new `demandKept.test.ts` table test comment).
- **Minor master-claim & launch details**: the effect to remove in [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L331-L339) is L331-339 (not L328-338); in [demandFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demandFeed.ts#L59), `!tripsOff.value && !loadFailure.value` was only part of the days check and drops out with it; and the plan should name the exact worker done commands (`npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/workers/demandKept.test.ts`, `npm run test:ts --prefix trainworld/app src/game/cityBubbles.test.ts` — all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L208-L211)) and which two saves to use for the 1 App-logic game run ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)).

## Goals

No `{goal:...}` tag on T-7920 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L113).
goals: none further away

CHECK: PASS WITH FIXES
