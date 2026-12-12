VERDICT: simplest
- Replaces three mechanisms in [passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L447-L476) (`batch` closure + suspect list, second batch, and `lay_one_passing` loop) plus `rail_lines_at` tracking in [passing_batch](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L490-L512) with one recursive halving function `lay_passing_set`.
- Dropping stations on broken lines would lose passing tracks that succeed one-at-a-time (violating T-6243's goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L684-L687)); fixing why large batches break lines is unproven before step 1's probe and touches routing for all edits.

2. edit time ok
- `lay_old_passing` runs only during `reload_with` when `load == true` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L88-L93)) and only when stations still have `upgrades::PASSING` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L421-L424)); interactive edits, trials, and previews never call it.
- Each recursive call does the same `passing_batch` + `apply_rerouted` + `ran` check as master's batch closure, with no new whole-world scan inside a loop over stops, pairs, or lines.

3. derived state: none
- Nothing new is stored; `upgrades::PASSING` is cleared up front as today ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L426-L442)) and real passing tracks are laid directly via `apply_rerouted`.

4. visible: as asked
- Faster load of big v0.4 saves with passing tracks while keeping at least master's 565 stations' passing tracks; no new UI or player-facing text (`twLoadStep` strings in [progress.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/progress.rs#L1-L4) are diagnostics/watchdog only, and the changelog item is tagged `--note "fixes unreleased T-6179"` to fold away).

4b. limits: ok
- No stop rule uses a fixed speed or memory number (`T6179_SECS` in [load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L41-L48) is a hang timeout only), and no penalty, rule, or test limit is removed.
- Note: native Korea timing compares against the planner's recorded master run (1038 s / 1263.9 s) rather than re-running a 21-minute master baseline unless within a third of it ([T-6243-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6243-plan.md#L61-L62), [L86-L88](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6243-plan.md#L86-L88)); step 1's two-batch probe on master gives a same-run speed sanity check against the planner's 182 s, and `perf_bench compare` runs tree vs v0.4.7.2 in the same run.

5. gaps: none
- Readers verified by `git grep` match the plan's table: `lay_old_passing` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L92), [overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L512)), `lay_one_passing` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L475)), `passing_batch` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L448), [overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L48-L49)), `rail_lines_at` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L342), [L494](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L494)), `"passing tracks one at a time"` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L474); no readers in `app/` or `checks/`), and `t6179_day324_loads_in_time` ([load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L45)).
- Progress logging: `passing_batch` posts `"passing tracks"` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L493)) before each `"passing tracks: one edit for {n} stations"`, resetting `last.name` in [progress.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/progress.rs#L58-L62) so consecutive same-size halves still log.
- Done commands, tests/callers (`overtake/tests.rs#passing_on`), real-save fixture, and pricing (load-only, `free = true`, no edit charging) all match. Disjoint from [T-6017-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6017-plan.md) (only shared file is `overtake/tests.rs` at line 48 vs 450). Minor non-blocking typo: [T-6243-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6243-plan.md#L62) says "step 3's figure" for step 4's timed run.

CHECK: PASS
