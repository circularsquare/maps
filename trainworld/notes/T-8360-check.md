VERDICT: simplest

1. Simplest model:
   - Replaces the 7 local flags in [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L831-L859) and `rowsFirst` in [clockWordLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWordLines.ts#L14-L17) with one pure `answerAt` in the existing leaf module [clockFollowUpOrder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts) and unit tests in [t5495-clock-msg-table.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5495-clock-msg-table.mjs). Drops Finding 4 (`saveFile.ts` split) cleanly.
   - rule: Every edit is answered at the same point as today (pure internal refactor, no player-visible rule changes); exceptions: none.

2. edit time ok
   - Pure refactor calling the same `answer`, `rowsSoon`, `sendRows`, and `later` in the same order with no new scans or work per edit ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L831-L880)).

3. derived state: none
   - `answerAt` is computed on demand from the edit's flags and `TRAITS[op]` ([editTraits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/editTraits.ts#L63-L199)); nothing is cached or synced.

4. visible: as asked
   - No UI, string, or behaviour change.

5. limits: ok
   - No fixed speed/memory stop rule, no penalty/rule/refusal loosened, no track rules touched.

6. gaps: (a) [T-8360-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8360-plan.md#L3) says "nothing was run" yet [L50](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8360-plan.md#L50) schedules `one t4170 run` ([t4170-one-path.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs)) without recording master's result for it. (b) Minor: name the docs heading [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L116) (`Order of answers`) for the new `t5495` test comment, and note dropping the then-unused `TRAITS` import in [clockWordLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWordLines.ts#L9).
   - **Equivalence verified**: Every branch outside `const early..let answered` (settings at [clock.worker.ts:682](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L682), run-end/clip/ground refusals at [L684-L708](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L684-L708), refused-edit undo at [L722-L726](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L722-L726), `FOLD_SPLIT` at [L731-L734](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L731-L734), no-op at [L741-L748](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L741-L748), clean refusal at [L778-L781](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L778-L781), save/leave/stopped questions above `handleEdit`) is untouched. Within [L831-L880](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L831-L880), `answerAt` + Step 2 match master across all combinations under `skipPatch` (including `lineStops` taking `"stateRows"` before `rowsFirst`, `!rowsCanGo()` returning `"state"` without falling through to `"patch"`, `setPeriods` sending rows before its state, `sendRows()` returning `rowsCanGo()` at [clockMain.ts:915-922](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L915-L922), and dirty refusals with `charge = 0`).
   - **T-4248 landing 5 (`origin/claude/t-4248-m5`) merge verified**: `origin/claude/t-4248-m5` only adds `cutMoved = followSeam()` (`clock.worker.ts:785`) and `cutMoved ||` in `skipPatch` (`clock.worker.ts:800`), 31 lines above `const early`; lines 831–876 are identical to master, so either order merges cleanly and `cutMoved` feeds `patched = undefined` into `answerAt` identically.
   - **Readers, claims, allowlist, budget verified**: `rowsFirst` has only one caller ([clock.worker.ts:35,846](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L846)); `t5495-clock-msg-table.mjs` is in [smoke.mjs:16](file:///C:/Users/anita/projects/maps/trainworld/checks/smoke.mjs#L16); all referenced `t4170` cases exist ([t4170-one-path.mjs:151-281](file:///C:/Users/anita/projects/maps/trainworld/checks/t4170-one-path.mjs#L151-L281)); `npm run check --prefix trainworld/app`, `node trainworld/checks/t5495-clock-msg-table.mjs`, and `node trainworld/checks/t4170-one-path.mjs` are all allowed for Astra/Gemini/Claude ([worker_allowlist.py:495,501-506](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L495-L506)) and fit the App logic budget ([CLAUDE.md:119](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119)).

## Goals

- No goal tag on `T-8360` ([TASKS.md:487](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L487)).
- goals: none further away

Fixes before launch:
- Record master's result for `node trainworld/checks/t4170-one-path.mjs` in [T-8360-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8360-plan.md#L50).
- Note citing `docs/architecture.md` `Order of answers` in the new `t5495` test comment and removing the unused `TRAITS` import in [clockWordLines.ts:9](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWordLines.ts#L9).

CHECK: PASS WITH FIXES
