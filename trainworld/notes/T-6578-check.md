VERDICT: simplest
1. `spread_delta` rewrites `LaneShifts::shift` once inside `spread_groups` ([spread.rs:1013](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1013)) before `spread_group` walks, using existing `Station::spread` with no new stored record or save level; the same step with old = new pins `refresh_stored_spread_s` ([spread.rs:600](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L600)), deleting `old_partners` ([ops.rs:333](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L333)) and unifying held solves behind `planned_spread`.

2. edit time ok
- Adds one local `lane_shifts` query per platform group on own station edits and `held_price` ([spread.rs:1690](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1690)), with no extra `way_out` walk or `spread_clear`.
- No whole-world scan added; `find_planned_neighbors` ([ops.rs:1188](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1188)) is unchanged in scope and only swaps its solve call to `planned_spread`.

3. derived state: none
- `SpreadPlan::was` is transient pre-edit capture for one `apply_spread_updates` call; no new field on `Network`, `Station`, `TrackRec`, or saves.

4. visible: as asked
- Gaps stay on lengthen/add/remove/convert platform (her 12-14 "gap stays for good"), lost 0.5.0.2 curves return on next platform edit (approved give-up row in [rework-plan.md:67](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md#L67)), side-by-side delete moves no rail ([rework-plan.md:65](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md#L65)), held quotes match Construct charge, and no in-game text is added or changed.

4b. limits: ok
- Stop rule ([T-6578-plan.md:126-127](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6578-plan.md#L126-L127)) compares edit-table failures against master in the same run with no fixed speed or memory number; no penalty, rule, or test limit is removed (`t6554_platform_edit_after_add_or_middle_delete` at [spread_tests.rs:6194](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L6194) is strengthened).

5. gaps: three small fixes before/during build
- **Missed planned reader:** `Network::station_track_shift` ([spread.rs:875-911](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L875-L911), called by `seam_choice` at [parting.rs:100](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/parting.rs#L100)) falls back to raw `lane_shifts` when `planned && self.station_planned(m)`, which will disagree with `planned_spread(m)` after a middle track delete on a held station; apply `spread_delta` there too (or read `planned_spread`).
- **Multi-node holder delete:** handing the deleted holder's live pushes to the next cluster member in `apply_spread_updates` should skip if a surviving node of the same station is already in batch 1 (`surviving_nodes`, [ops.rs:1116-1122](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1116-L1122)) / `done`, so partial node deletes don't overwrite batch 1.
- **Done command vs rework plan:** [rework-plan.md:81-82](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/simplify-track/rework-plan.md#L81-L82) includes one game run on her Berlin save after `agent_cargo.py wasm`, omitted from [T-6578-plan.md:129-136](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6578-plan.md#L129-L136) (all other readers, pricing paths in [store.rs:763-776](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L763-L776) and [history.rs:923-1061](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L923-L1061), and test fixtures match master).

6. goal T1 still untrue: a linked single still follows live, adding back/widening and passing tracks near joints still remain; held by T-6580, T-6610, T-6611, T-6579 (note: [TASKS.md:755](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L755) omits `{goal:T1}` and `{after:T-6634}` on T-6578's head line; T-6578 makes T1 true for platform edits and side-by-side deletes).
goals: none further away

CHECK: PASS WITH FIXES
