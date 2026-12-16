VERDICT: simplest
Splitting `buildState` after `stateRows` commits (`clockMain.ts:618-767`, `stateRows.ts:984-986`) mirrors `networkSteps` (`clockMain.ts:942-950`) without holding taken change lists across edits, and gating `scheduleSnapshot` on `clockPanic.ts` `quiet(SNAPSHOT_DEBOUNCE_MS)` reuses the single owner of worker quietness (`clockPanic.ts:129-131`) and `cs.editsQueued` (`clock.worker.ts:206,209`).

2. edit time ok
No scan added, no cache skipped, and no whole-save work added per edit or preview; the rows do the same work in 4 pieces (`clockMain.ts:618-767`), a dropped state restarts on the next follow-up as already happens between network pieces (`clockFollowUp.ts:68,209`), and `demand's snapshot` runs once after a burst instead of mid-run and again after (`clockDemand.ts:972-977`).

3. derived state: none
`work.takeMs` / `cs.timing.sTake` is diagnostics only, overwritten on each `begin` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L153), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L655-L657)).

4. visible: as asked
Later clicks on big saves wait behind at most one rows piece instead of all of `rows` or `demand's snapshot`, and trips for a quick run start 0.5 s after the last click; up to three ~4 ms task hops on a state build, no new UI or player text.

4b. limits: ok
The stop rule ([T-4442-plan-next3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4442-plan-next3.md#L124-L130)) compares tree against master back to back in one session with no fixed speed or memory number; no penalty, rule, or test limit is removed.

5. gaps: two small fixes needed in `clockMain.ts` and `clockDemand.ts` (readers table verified against master; no check or tool hardcodes `"rows"` or `"demand's snapshot"` in `behind`; no new off-by-default setting; no edit-pricing change):
- **Fix 1 — yield gaps in `buildState` / `stateSteps` timings:** [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L685) (`sSamples = tq3d - tq3c`), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L711) (`sRest = tq4 - tq3`, `sMarks = tq4 - tq3d`), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L721) (`sPhases = performance.now() - tq5`), and [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L891-L894) / [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L957-L958) (`state = t1 - t0`, `s.ms[0]`, `freezeCheckpoint("build-state-end")`) take start timestamps before the proposed yields. Without taking fresh timestamps after each `yield` and subtracting accumulated `rowsBetween` from `t1 - t0` and `sRest` (as `between` does for `networkSteps` at [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L941-L959)), inter-task waits and previews will inflate the state-timings line used to choose landing 2.
- **Fix 2 — guard `!cs.api || cs.midLoad` before re-arming `snapTimer`:** [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L976) currently exits without re-arming when `!cs.api || cs.midLoad`. Because `quiet()` ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L130)) returns `false` when `!cs.api` (after `stopModel`) and does not check `cs.midLoad`, re-arming on `!quiet(SNAPSHOT_DEBOUNCE_MS)` without first checking `if (!cs.api || cs.midLoad) return;` would spin a 500 ms timer indefinitely when the model is down.

6. goal P1 still untrue: edits on large saves still wait behind save-sized work (whichever rows piece remains largest, `settle: timing`, broken-line retries, built-track splits, blueprint undo/redo, and whole-save Construct/line ops); held by T-4442, T-6558, T-6560, T-6564, T-6565, T-6566, T-6567, T-6657, T-6702, T-6703, T-6710 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L106-L219)).
goals: none further away

CHECK: PASS WITH FIXES
