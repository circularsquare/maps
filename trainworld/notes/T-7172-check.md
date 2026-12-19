VERDICT: simplest
Building the English report line at the failure site and handing it to [crashCount.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts) is the simplest overall model (no server change, no reverse-translating UI strings). Two local simplifications inside that model are listed under items 3 and 5 (`figuresStopped` as a `computed`, and passing `report?: string` as a parameter instead of a module variable).

2. edit time ok
No edit path is touched. `quietWhat()` and `unansweredWhat()` run only on the 2 s `watchFigures` tick ([figuresStopped.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/figuresStopped.ts#L30-L40)) when a side is already past its 3-minute threshold, scanning only `this.workers` and `this.packs.downloads` ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L391-L398)).

3. derived state: `figuresWhy` paired with `figuresStopped` ([figuresStopped.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/figuresStopped.ts#L20-L39)) and module var `reportWhy` + `loadFailureReport` paired with `loadFailure` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L102), [loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L489-L492), [loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L576-L581))
- Fix 1: Make `figuresWhy = signal("")` the sole signal and `export const figuresStopped = computed(() => !!figuresWhy.value)` (nothing outside [figuresStopped.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/figuresStopped.ts#L39) writes `figuresStopped`). This prevents an ordering hazard where [crashCount.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crashCount.ts#L50) fires on `figuresStopped` before `figuresWhy` is set.
- Fix 2: Drop the module-level `reportWhy` side-channel and pass `report?: string` as an optional parameter through `stopDemand` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L560-L561)), `DemandClient.fail` ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L544-L566), [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L767)), and `loadFailed` ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L489)). This avoids stale/lost `reportWhy` across `oomRetry` ([oomRetry.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.ts#L72-L79)) and lets `fail()` callers supply English directly.

4. visible: as asked
`loadFailure` continues to hold the shown text for UI screens; only the `/trainworld/crash` payload changes.

4b. limits: ok
No fixed speed/memory stop rule, no penalty/rule/test limit removed, and 0 track rule rows added or rewritten.

5. gaps: missed translated caller `refusedWhy(refused.text)`, one missed reader, and two minor plan/test details
- **Missed translated `loadFailure` path**: [demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L252-L253) calls `this.h.fail(refusedWhy(refused.text))`, where `refused.text` is translated via `t("memoryCheck.zones", ...)` ([memoryCheck.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/memoryCheck.ts#L84)). The plan's grep (`loadFailKey|outOfMemoryText|loadFailText`) misses `refusedWhy`/`memoryRefusal`, and a `loadCannotFinish`-only `reportWhy` would not cover `this.h.fail(...)`. Passing `report?: string` to `fail()` (Fix 2 above) fixes it (e.g. `"memory refused: too many zones"`).
- **Missed reader**: [demand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demand.ts#L365) also reads `figuresStopped.value` (still works unchanged with `computed`).
- **Debug exposure for the done check**: The plan's `?figuresMs=3000` `play.mjs` run reads `figuresWhy`, so [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1155) (`window.tw.figures`) should also expose `why: figuresWhy`.
- **Minor**: `stuckSince()` ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L423-L425)) is only non-null when `this.waiting` is truthy, so `quietWhat()`'s `", network waiting"` suffix will always be appended (17 redundant chars toward the 120-char server cap, especially when clock + demand are joined with `" + "`). Done commands (`npm run check`, `gates.mjs --change fix`, unit test, `?figuresMs=3000` run) are otherwise complete; no new setting starts off; no edit pricing step is added.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1234-L1236) carries no goal tag on `T-7172`. Purely internal crash-count reporting; no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true and no refusal or rollback is added.

CHECK: PASS WITH FIXES
