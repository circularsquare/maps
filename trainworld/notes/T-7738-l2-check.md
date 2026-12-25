VERDICT: simplest
1. Reuses existing `same_build` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L752-L769)) and `RunSnap::line_moved` ([world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L244-L255), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L64-L100)), both guarded by exhaustive struct destructuring, in one place (`services_begin`) with no old fallback kept beside it; closes T-7792 without special-casing cosmetic line fields or `back_watch`.
   rule: An edit only re-times a rail line when its route, stops, settings or the track it runs on changed; exceptions: none (buses and ferries have no timing group; held platform sides on a constructed station with lines still re-time today and are noted under "Left for later").

2. edit time ok
   Checks run cheapest-first per listed line (`der.lines`), with `builds_same` last and skipped whenever a run touches `der.edges`/`der.rails`/`der.moved`/`cap_nodes` or `line_moved` is true; no whole-world scan is added. Build cost for unchanged lines is bounded in the plan (0.7–1.7 M of 3,000–4,000 M on big), with a step-1 typical count before tests and relative stop rules on both saves.

3. derived state: none
   Reads only existing `svc.lines` and `RunSnap` (already captured on every edit); adds no cache, table, or copy.

4. visible: as asked
   No new UI, strings, prices, charges, or refusals; only faster edits and 0 unrelated lines retimed on a far edit instead of 3 (which [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L2) already treats as right).

5. limits: ok
   Every stop rule compares against master in the same run (no fixed ms/MB thresholds). No penalty, rule, test limit, or refusal is removed or loosened; 0 track-rule rows are added or rewritten (only one sentence in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1545)).

6. gaps: `Begun::idle` in `services_after` breaks `Op::AutoSpace`
   - **Must fix:** [wasm/schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L157-L161) runs `Op::AutoSpace` through `services_after`. [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L867-L872) calls `n.set_autospace` ([net/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L759-L764)), which touches nothing in `n.touch`, and [nudge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/nudge.rs#L194-L201) (`nudge::lines_of`) only lists `Op::Nudge` and `Op::MoveTrain`, not `Op::AutoSpace`. With `Begun::idle` used in `services_after`, `b.settles`, `b.has_settle`, `b.restored`, `t.weekend`, `end_k_owed`, and `edit.nudged` are all empty/false, so `services_after` will skip `services_end` -> `retime_with` -> `gap_pass` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L534)), leaving `set_line_autospace` (and its undo) unable to space trains. Existing tests (`gap_pass_tests.rs:268` calls `w.retime()` explicitly; `move_tests.rs:136` only checks the flag) would miss this. Fix: add `Op::AutoSpace { id, .. } => out.push(*id)` to `nudge::lines_of` (and add `trainworld/sim/src/track/nudge.rs` to "Production files, landing 2"), or keep `AutoSpace` out of `Begun::idle`.
   - **Note for implementation:** `cap_nodes` in [world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1675-L1676) appends `t.stations` to `der.nodes` without sorting, so don't `binary_search` `cap_nodes` unless it is sorted first (or search `der.nodes` and `t.stations` separately).
   - **Verified ok:** all readers (`Dirty.lines`, `service.rebuilt`, `note_lines` at [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1867-L1873), `note_dirty_with` at [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L325-L332), `dirty_demand_lines` at [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L143-L152)); all step names in [edit-steps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/edit-steps.mjs#L312-L428); all worker commands against [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L65-L92); testing/measuring budget matches the "Edit speed" row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119); test extends [scope_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scope_tests.rs#L300) using `loop_past` from [oneway_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway_tests.rs#L138) (0 new track tests).

## Goals
No goal id in T-7738's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L158)).
goals: none further away

CHECK: PASS WITH FIXES
