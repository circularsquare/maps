VERDICT: simplest

1. Simplest model: reusing the train half (`phases`, `meta`, `samples`, `sampleSide`, `lineTable`, `sampleBend`, `bends`) of `posted.net` while `a.owes_trains()` is simpler than the first version (no Rust/WASM changes, no `backDrawn`/`dropped`/`droppedBack` fallback, no expected test changes), and fixes all three issues from the previous check under one rule.
   rule: After a stop edit, a line's trains keep running on their previous path and timetable until the new timetable is ready, then switch together; exceptions: if the set of running lines changed or a new ok line's id is past the last network's table, the new path waits for the settled state (keep: prevents out-of-bounds indexing into `posted.net`'s tables or drawing trains for a line that no longer runs).

2. edit time ok
   - During the path-first `state(false)` ([clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L126-L130)), skipping `profile_meta()`, `tablesForRuns`, and `stateRows.phases` does *less* work than master; in `netForPost` ([clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L232-L237)) all seven kept fields hit `same` and skip projection/transfer; in `buildSpeeds` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1135)) unchanged lines still hit `sp.phases === r.phases` in O(1), and on the settled state `sp.table === tableOf(l.id)` still holds for unchanged lines.

3. derived state: none
   - No new cache is added; `trainsKept` is a transient flag on the in-flight `ClockState` stripped in `postState`, and `posted.net` already holds the last-posted world train arrays (sliced before transfer in [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L240-L243), never mutated in place).

4. visible: as asked
   - Trains stay drawn on their previous path and timetable during the ~2 s stop-edit settle instead of vanishing, and the false `?patch=check` error disappears.

5. limits: ok
   - No fixed speed/memory stop rule, no loosened refusal or penalty, no track rule rows changed, and no expected test result changes (`kept_tests.rs` lines [215-229](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept_tests.rs#L215-L229) stay as on master).

6. gaps:
   - **Edge cases verified sound against the code:**
     - *Two quick clicks:* if click 2 arrives after `settle: services` and its `forget()` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L166-L181)) drops or splices `L`, Step 2 preserves `pathsMoved`, `dropped`, `droppedBack`, and `stateRows.phasesMoved` across click 2's `trainsKept` state, and `keepRun0`/`keepBack` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L189-L196)) never overwrite `dropped`/`droppedBack` once `lineMerc`/`backDrawn` was deleted; `StatePhases.pending` ([stateRowsPhases.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsPhases.ts#L64-L65)) is also kept until the settled state reads `stateRows.phases()`. Nothing can leave the page with an old path for good.
     - *Undo in between:* `undo` is an `edit` ([clockFollowUpOrder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts#L61)) that can `standAside` a waiting follow-up; if it still owes trains it takes `trainsKept`, and if not, `followSteps` skips `state(false)` and posts a normal settled state.
     - *Line made, copied, deleted, or broken while owed:* Step 3's `running !== runningLines || s.lines.some((l) => l.ok && l.id >= metaLines(posted.net.meta))` catches any running line added/copied/deleted/broken and any new ok blueprint line past `metaLines`, falling back to `postRows`; an ok blueprint line with an existing id `< metaLines` has `count === 0` in `posted.net.lineTable` and builds cleanly in `makeSamples`.
     - *Save or load in between:* `saveSlot`, `import`, `export`, `newGame`, `wholeState`, `anchor`, and `flipSide` are all `"flush"` ([clockFollowUpOrder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts#L73-L91)) and `saveBytes`/`saveParts` call `settleOwedNow()` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L53-L80)); `restart()` calls `forget(true)` -> `postWhole()`.
   - **Three small implementation fixes to include when building:**
     1. *Guard `posted.net` in Step 1:* check `!rowsOnly && posted.net && a.owes_trains()` in `buildStateSteps` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L745)) so a path with `posted.net === null` can never dereference it.
     2. *Do not delete `s.trainsKept` before `listsPosted` reads it (Step 2):* `postState` deletes `s.rowsRead` at [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L471-L472) *before* calling `listsPosted(s)` (line 481) and `touchedOf(s, ...)` -> `listsPosted(s)` (line 500 -> 453). Save `const kept = s.trainsKept; delete s.trainsKept;` and pass `kept` into `touchedOf`/`listsPosted` (otherwise `listsPosted` will see `undefined` and silently clear `pathsMoved`/`dropped`/`droppedBack`/`phasesMoved`).
     3. *Place Step 3 before `rowsBuilt` and clear `platforms`:* put Step 3's `postRows({ ...s, platforms: undefined }, t0); return;` before `if (pieces) rowsBuilt?.(...)` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L1030-L1034)) so `postRows` is not sent twice and stale `guard_platforms` aren't sent on the rows-only fallback.
   - **Claims, commands & budget:** `architecture.md` heading ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L415)) and `player-big.save` exist; all commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L309) and line [850](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L850). Step 0 + after-run is two `player-big.save` runs vs. 1 game run in the Edit speed row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120)), justified here because Step 0 gates whether to code the full fix or only `checkSamples`.

## Goals
- No goal id in T-8348's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L478)).
- goals: none further away

CHECK: PASS WITH FIXES
