1.
VERDICT: simplest
rule: Switching a line to Exact starts with the same number of trains each way, and each direction has its own daily count box (+, -, or typed number) that changes only that direction's departures (or one box on a one-way line); exceptions: none.
Replaces the single both-ways box with per-way boxes and deletes `schedulePanel.dailyEachWay`, `schedulePanel.dailyTrainsTip`, the empty-box fallback, and `oneCount` in [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8454/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L331-L368). Old unequal saves already fit the two-box model with no fallback path.

2. edit time ok
`from_lattice` ([daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L271-L309)) runs only on explicit switch to Exact (never on load or track edits), adding 1–3 `run_day` iterations on one line. `step_line_daily_count` / `set_line_daily_count` touch one way instead of two, and `lineDrawnReversed` ([northUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/northUp.ts#L45-L49)) is O(1).

3. derived state: none
No new caches or derived tables; `Mark::even` stays one bool per kind of day (no `LEX1` change in [mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L894-L923)), and `Mark::steps` splits into one undo stack per way. Direction labels and order call existing `depDirection` ([StationTimetable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationTimetable.tsx#L163-L170)) and `lineDrawnReversed` ([northUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/northUp.ts#L45-L49)), matching [TrainTable.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8454/trainworld/app/src/ui/inspector/TrainTable.tsx#L496).

4. visible: as asked
Matches Anita's words (two boxes, one each way, and equal counts on switch), keeping one box on one-way lines and dropping the now-redundant/inaccurate hover `schedulePanel.dailyTrainsTip` and tooltip `schedulePanel.dailyEachWay`.

5. limits: ok
No fixed speed/memory thresholds, no loosened/removed refusals or track rules. Adds only the `run > 1 || (run == 1 && one_way)` bounds check matching `add_daily_train` ([schedule.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8454/trainworld/sim/src/track/wasm/schedule.rs#L626-L628)).

6. gaps: four small fixes needed before launch:
   - **`spaces()` and `Mark::even` / `Mark::steps` ([daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L32-L37), [L112-L174](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L112-L174)):**
     (a) Do not let an emptied single way set `marks[row].even = true` while the other way still has non-even departures, or the next `+`/`-` on the other way will wipe its placed trains. Only flip `marks[row].even = true` when all live ways are empty (as today).
     (b) Dropping the stored `even: bool` from `Mark::steps` breaks `t7587_plus_keeps_placed_trains_and_minus_takes_it_back`'s `"empty"` case ([daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L744-L766)), where `before.marks[0].even` is `false`, `+` sets `even = true`, and `-` pops `steps` leaving `even == true != false` on `DailySchedule`'s `PartialEq`. Keep `(bool, Vec<u32>)` in `steps` (or reset `even` when popping back to all-empty).
   - **`from_lattice` 2-vs-1 fallback ([daily.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L289-L296), [L400-L405](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/daily.rs#L400-L405)):** When the longer way has 2 departures and the shorter has 1, there is no interior departure ("never the first or last"); specify `drop_one`'s fallback (drop the last, preferring an unmoved departure) so the loop cannot spin.
   - **Missed callers to update:** [trainPicks.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trainPicks.test.ts#L42) asserts `schedulePanel.dailyTrainsTip` and must drop that line; [balloon_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/balloon_tests.rs#L996-L997) and [edit_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edit_table_tests.rs#L1357) call `set_line_daily_count` and need the new `run` argument.
   - **Doc heading for new tests:** New Rust tests in `daily.rs` should cite [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2542) "Exact daily trains".
   - All other claims verified: `ExactControls` is identical in [t8454](file:///C:/Users/anita/projects/maps/.tw-trees/t8454/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L331-L368) and [t8458](file:///C:/Users/anita/projects/maps/.tw-trees/t8458/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L332-L369); `schedule.tsx:334`, `TrainTable.tsx:496`, `style.css:335,378`, `clockEdits.ts:550-553`, `protocolEdits.ts:302-304`, and worker commands match.

## Goals
No goal ids in T-8461's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L402)).
goals: none further away

CHECK: PASS WITH FIXES
