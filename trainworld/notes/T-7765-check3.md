VERDICT: simplest
Replaces four overlapping recovery mechanisms (`retryPlan`/`loadRetried`, tab `POOL_CAP_KEY`, `NoMarket.ranOut`, and `GraphicsRecord`'s `slot`/`calc`/`plain`) with one per-save store (`game/lighter.ts`, ~35 lines) and one notice (`SaveNotice` under the top bar), ~100 net fewer lines and no old model kept beside it.
rule: Each time a saved game stops unexpectedly, it opens one step lighter (lower quality map and half cores, then no intercity trips, then no trips) and says so under the top bar until you change it; exceptions:
- A step that would change nothing on this device/settings is skipped (keep: otherwise a failure would reopen identically and fail again).
- Non-stops don't step: tab closed/hidden, map back within 6 s, mid-game worker halving, track model OOM, duplicated tab (keep: prevents normal tab use or unhelpable faults from downgrading a save).
- Games without a save slot don't step: start menu, refused before open, viewed network, unsaved file (keep: no per-save key to store against without affecting other saves).

2. edit time ok — touches only load/startup, failure handling, and UI notices; no edit loop or sim work.

3. derived state: none — `{[slot]: {step, cores?}}` in localStorage is stored once and read at load (`openAs(slot)`).

4. visible: as asked — matches Anita's 12-24 words ("if we automatically change something we shouldnt like sometimes automatically revert it. please have it beinterpretable") with one persistent notice under the top bar and "Reload with my settings".

5. limits: ok — no fixed speed/memory stop rule, no track rules or edit refusals touched.

6. gaps: three small fixes in the plan before launch:
   - **`stepBack()` ("Calculate trips") on a phone / intercity-off save:** [T-7765-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7765-plan.md#L9-L11) skips steps that change nothing going forward (phone: `1 -> 3`) and says `"Calculate trips", which goes back one step`, with only desktop `3 -> 2` tested ([T-7765-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7765-plan.md#L52)). If `stepBack()` does a naive `step - 1`, a phone with `intercityTrips` off lands on step 2 and shows `"so it now loads without intercity trips and with a lower quality map."` when intercity trips were already off. Have `stepBack()` skip steps that change nothing (`3 -> 1` when intercity is off) and add a `stepBack()` case for both desktop and phone to `oomRetry.test.ts`.
   - **`oomRetry.test.ts` case 1:** [T-7765-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7765-plan.md#L51) says cases 1 and 2 stay, but case 1 asserts `loading.loadRetried.peek() === null` and `session.getItem("tw-pool-cap") === null` ([oomRetry.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oomRetry.test.ts#L71-L73)), and `loadRetried` is deleted; update case 1 to check the `lighter` step stays 0.
   - **Minor string count typo:** [T-7765-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7765-plan.md#L41) says `Strings: 5 out, 3 in`, while the table at lines 35-37 has **4** new strings (step 1 multi-core, step 1 1-core, step 2, step 3).
   - **Short check verified:**
     - *Auto-revert / auto-skip:* none revert on their own (no build check, `clearCalcLosses` deleted, `webglcontextrestored` leaves steps alone); only no-op steps are skipped per the rule.
     - *Stuck lighter on any device:* no — `.save-notice` ([TopBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TopBar.tsx#L316-L339), [style-main.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-main.css#L126-L129)) is shown on all screen sizes at every opening with "Reload with my settings", and closing on step 1/2 is for that opening only.
     - *Deleted readers:* all accounted for — `rememberPoolCap`/`forgetPoolCap` callers ([demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L89), [demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L224), [demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L372), [SettingsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L494-L510)); `NoMarket.ranOut` kept without `ranOut` for `saveRun.tsx:65`; `retryNoteShown` ([BasemapNote.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/BasemapNote.tsx#L16), [InstallBanner.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/InstallBanner.tsx#L72)) still works for the remaining `"memory"` and `"off"` notes; `playWithoutIntercity` ([DemandStopped.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/DemandStopped.tsx#L19), [LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L62-L63)) cleanly removed; `StartMenu.tsx:93` drops `graphicsRefusedBefore`; `navigator.locks.query()` matches `leaseSlot`'s `${saveDb()}-save-${key}` lock ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1849-L1861), held by [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L338-L343)).
     - *Commands & fixture:* all `Done` commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L14-L16) and fit the `App logic` budget; `artifacts/trainworld/scratch/t7628/game.mjs` exists.

## Goals
- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L132-L135).
- goals: none further away

CHECK: PASS WITH FIXES
