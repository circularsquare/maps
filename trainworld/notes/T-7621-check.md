1.
VERDICT: simplest
Both facts are already stored (`fine` and `levelPosted` in [demandLodState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandLodState.ts#L46-L51)); computing `leaving()` on demand, deferring those drops in `lodApply` until `refreshNow` (or over `lodBudgetGB`), making `refresh` non-`localable` in [demandWorkerPlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerPlan.ts#L348), and restarting `localAt` in `solveDone` whenever a refresh is owed deletes the standalone left-alone recalculation with no second model or extra set. Sending the 10-minute solve quietly would still move riders; dropping time-based coarsening reverses [DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md) (T-1222).
rule: Leaving the game untouched or only looking around never starts "Calculating trips" or moves riders; cities left alone for 10 minutes go to low detail quietly in the 2-minute recalculation after an edit; exceptions: memory-budget drops still coarsen at once with the notice (keep — prevents out-of-memory crashes on large saves); looking at a low-detail city, opening a new place, or changing the detail setting still calculates with the notice (keep — the player asked for that detail or data); a loaded game whose tab already holds a city open at full detail beyond the save's list gets one quiet recalculation 2 minutes in (keep — brings open detail in line with the loaded save without a notice).

2. edit time ok
Both first-check failures are now settled:
- **Slower loads — settled:** [demandLod.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandLod.ts#L95-L117) (`planFine`), `this.fine`, and `reportDemandFine` ([demandLodState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandLodState.ts#L207)) are unchanged, so the save's `demandFine` list and `firstFine` on reload are identical to master. If a player closes after 10+ idle minutes without editing, `tryCache` ([demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L182-L190)) still shows the kept figures immediately as a stand-in while the normal background load solve runs (`applyCache`, [demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L210-L255)).
- **More cities staying at full detail — settled:** Continuous editing already resets `touched` for every fine city while `editsSettling` is true ([demandLodState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandLodState.ts#L188-L190)), and Change 3 makes `solveDone` / `refreshSoon` ([demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L479-L518)) owe a quiet refresh whenever `leaving()` is non-empty, covering fare and intercity edits (`localEdits === 0`). `lodApply` still drops waiting cities immediately if open fine cities exceed `lodBudgetGB()`.
- **Remaining cost:** Only fare/intercity edits after ≥10 idle minutes redo waiting cities at full detail until the first 2-minute pause (city edits freeze untouched cities). In the logs that is 1 city in 10/15 drops and 6–11 of 200–260 open cities in 5/15—same cost as an edit made just before minute 10 on master.

3. derived state: none
`leaving()` is computed from `fine` and `levelPosted`. `refreshFor` stores `s.version` (number) compared against `this.h.cur.version`, which every `dispatch` increments ([demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L241-L272)), so it needs no sync or cleanup.

4. visible: as asked
No new UI controls or in-game strings; `StatusTag.tsx`'s "1 cities" is left out.

5. limits: ok
No fixed speed or memory stop numbers, no penalties or limits removed, and 0 track rule rows added or changed.

6. gaps: none
- Readers verified on master; minor non-blocking notes: `levelFor` is also called at [demandAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L869) (unchanged, asks what a focus solve opens at), and `page()`'s `lax` `levels` stub in [demandKept.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandKept.test.ts#L85) will need `leaving: () => []` (already in the plan's file list).
- The second fault (`solveDone` only updating `localAt` when `s.local?.length`, [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L484)) and `reopen` removing from `opened` ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L207-L216)) are confirmed on master.
- All 4 check commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L211) (lines 211, 296, 306, 496, 686–700) and the App logic budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L186)). Real save `artifacts/trainworld/perfbench/saves/player-typical.save` exists, changelog area `demand` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)), and no existing standing game check is run.

## Goals

- T-7621 carries no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L119-L122).
- goals: none further away — the one cost left (fare/intercity edits after ≥10 idle minutes redoing waiting cities at full detail until the first 2-minute pause) does **not** make goal P2 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L41)) less true: per [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L111-L113), only a step-sized (~2x) slowdown hit by ≥10% of players counts, whereas this affects a small fraction of open cities (1–11 of ~200–260) in a narrow window bounded by the first 2-minute pause.

CHECK: PASS
