VERDICT: simplest
[history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L583-L600) has a single restore path (`restore` -> `commit_recorded` -> `commit_with`), and `commit_with` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1155-L1194)) has only that one caller (`commit_recorded`). Skipping the two whole-network price tallies and pre/post cost reads when `back.is_some()` (or via a `Pricing` enum replacing `bill`) touches one production file and avoids storing any running cost total.

2. edit time ok
Removes two whole-network `total_and_built_cost` scans plus `held_spreads`, `move_plan_before`, `flat_crossings_of`, `held_refund`, and `move_plan_adjust` from every undo, redo, `trial_with_bill` rollback, and `commit_edit` refusal ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L154), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L202), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L216), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L385), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1158-L1190)). Adds no scans or per-edit work.

3. derived state: none
No cached totals or new state are added; `restore` returns zero price fields just like `commit_local` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L642)).

4. visible: as asked
Only edit speed changes (undo/redo/rollback skip unread pricing); no prices, refusals, routes, or undo outcomes change.

4b. limits: ok
The stop rule compares undo built against master in the same hold and against live's figure from step 1's run (within 20%, matching goal P2) rather than a fixed ms number. No penalty, rule, or test limit is removed.

5. gaps: none
- Readers: `git grep` across `trainworld/sim/` for `restore(`, `.cost_before`, `.cost_after`, `.built_before`, `.built_after`, `.rise`, and `.charge` matches the plan's readers table. `TrackApi::step` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1205-L1206)) goes through `step_paid` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L176)), which already sets `r.charge = 0.0` before `settle` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L378)) or `last_charge` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L17)) reads it; no test reads price fields from `undo()`/`redo()`.
- Done command, fixture, and split: `edit_bench --only undo --steps --runs 3` is supported ([edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L711-L743)), `work` (`msg.ms`) is populated in `--dist` production builds ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L746)), `Scan::TotalCost` is already noted in `Network::tally` ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L358)), and [world_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world_tests.rs#L501-L556) has an existing undo test fixture. No new off-by-default mode or post-edit pricing step.

6.
goal P2 still untrue: Fix A removes ~14 ms native (~20-35 ms WASM) of a ~90-100 ms undo gap on NYC (step 1 splits the remaining leg), and other NYC edits remain >20% slower than 0.4.7.4; held by T-6804 (remaining leg if left open), T-6805, T-6806, T-6807 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L198-L213)).
goals: none further away
No refusal, rollback, or "edit is undone" is added; removing unread whole-network scans in `restore` also moves slightly toward P1 and P2 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L33-L34)).

CHECK: PASS
