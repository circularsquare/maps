VERDICT: simplest
- Clearing `d.path` and `d.back = None` in `gone_ops` (folding in `via_ops`) and on decode in [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L108-L122) removes `dead_edge` and avoids any trimming/repair helper; [reroute.rs:432](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L432), [gap.rs:492](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L492), and [cycle.rs:104](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L104) already handle empty paths, and [impact.rs:239](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L239) keeps empty-path broken lines mendable.

2. edit time ok
- `gone_ops` walks only lines already in `aff_ids`/`pool`, linear in their entries, and rides the existing `apply_rerouted_inner` batch ([reroute.rs:258-264](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L258-L264)). No extra derive or whole-save scan.

3. derived state: none
- Stale track ids are removed from the stored `path`/`back`; no new derived state is added.

4. visible: as asked
- Play is unchanged aside from the latent mend fix at [impact.rs:239](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L239) (broken empty-path lines now mend on station removal) and the dev-only `line.path-edge-missing` log disappearing. No new player text or changelog item.

4b. limits: ok
- No fixed speed or memory numbers; no penalty, rule, or test limit removed; 0 track rule rows added or rewritten.

5. gaps: four small fixes needed before launch:
- **`dead_track_entry_gets_no_turn_row` is not "rename only"**: [T-7190-plan.md:105,125](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7190-plan.md#L105) says rename only and unchanged expected result, but [gap_tests.rs:232](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap_tests.rs#L232) asserts `assert_eq!(a.w.net.dead_step(...), None)` on a live-piece stale track key (`entry_track == None`). Widening `dead_step` to `gone_entry` makes it return `Some((0, 0))`, so line 232 must assert `Some((0, 0))` (or `is_some()`).
- **`save/decode.rs` should clear both `path` and `back` when either has a dead entry**: [T-7190-plan.md:59-60](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7190-plan.md#L59-L60) clears only `path` or only `back`. Clearing only `back` on a broken one-way line leaves non-empty `path` with `back = None` (triggering a false reason-3 `line_gap` in [gap.rs:492-505](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L492-L505)), and clearing only `path` leaves `d.back = Some(...)` with empty `d.path`. Clear both to match `gone_ops`.
- **Check `line_back[l]` directly for `gone_entry`**: [perdir.rs:668-673](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L668-L673) `back_run` (used by `back_path`) returns `None` when `line_runs_once(l)` is true, hiding any kept `line_back` on a one-way loop (and allocating a `Vec`). Both `line_breaks` ([invariants.rs:195](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L195)) and `gone_ops` should read `line_back[l]` directly.
- **Non-existent test in Done command**: [T-7190-plan.md:130](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7190-plan.md#L130) names `t5531_real_saves_hold_invariants`, which no longer exists (`git grep t5531 trainworld/sim/` returns nothing; it would run 0 tests). Replace with an existing real-save `load_breaks` test (e.g. `load_timing_tests.rs`'s `t6179_day324_loads_in_time`, [load_timing_tests.rs:35](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L35)) or drop it and rely on `held-saves.mjs`.
- Verified by `git grep`: all readers of `dead_step`, `via_ops`, `dead_edge`, and `edge_ok(path_edge` match the plan's table; `lines_over` already covers `back_over` ([paths.rs:332-338](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L332-L338)); fixture (`scenes::straight`), no off-by-default setting, and no edit-pricing step (`Op::Line` has no cost) are all ok.

6. Goals: no goal tag on T-7190 ([TASKS.md:979](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L979)).
- goals: none further away — no new refusals (T4/T9), waypoints/stops/runs kept (T6), and no other goal affected.

CHECK: PASS WITH FIXES
