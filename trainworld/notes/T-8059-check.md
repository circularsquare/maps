VERDICT: simplest

1. Simplest model: one reader (`LineSchedule::phases_of`) replaces the four direct comparisons in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L74-L77), both `line_rates_of` copies ([world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L241-L242), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1243)), and the four `Network` getters ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L681-L683), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L769-L779)), while `put_phases` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1280-L1290)) preserves the existing `place_weekend` / `LWP1` invariant (empty when `!rest_solved`, full length with weekday fallback when `rest_solved`) instead of leaving `put_at` holes. No old path or second model stays.
   rule: A line without its own weekend departures uses its weekday departures everywhere — in the timetable, on undo, and when tracking moved trains; exceptions: none.

2. edit time ok
   - `phases_of`, `line_moved`, and `line_rates_of` remain O(1) per line.
   - Growing weekend lists in `put_phases` and noting own-weekend lines in `services_begin` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1761-L1770)) are single O(n_lines) passes that run only on an undo/reslot/put_back_run that toggles `rest_solved` or grows the table, never on normal edits, trials, or previews.

3. derived state: none
   - No new cache, table, or copy is added; `line_phase_rest` and `line_split_rest` already hold weekday copies while `rest_solved` is on ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L894-L895), [mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L101-L102)), and `put_phases` is fixed to stop breaking that invariant.

4. visible: as asked
   - No new UI, text, or controls; fixing the undo fault only restores what undo already promises, and fixing `line_moved` prevents weekend trains under way from jumping once.

5. limits: ok
   - No fixed speed or memory stop rules; 0 track rule rows added or rewritten; no refusals removed or loosened.
   - Item 6 loosens exact `assert_eq!` on `line_summary` (`Vec<f64>`) in `t6565_drawn_crossover_on_running_line_owes_nothing` ([answer_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L1215), [answer_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/answer_tests.rs#L1225)) to `1e-12` relative for Linux, naming the failing pair (`:1215`, approved) and the matching post-Construct check (`:1225`). Note: use a zero-safe comparison (`x == y || (x - y).abs() <= 1e-12 * x.abs().max(y.abs())`) for any `0.0` entries.

6. gaps: none
   - **Readers & callers verified by `git grep`:** every production reader of `line_phase_rest` and `line_split_rest` matches the plan's table; all three `put_phases` callers ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L329), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L982), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L765)) are ordered after `rest_solved` is set; the other two `LineSchedule` literals ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L658), [stubturn_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stubturn_tests.rs#L245)) use `..schedule()` struct update syntax and keep compiling.
   - **Done command without `data/packs`:** `cargo test` in `trainworld/sim` uses default features `["track-api", "diagram"]` ([Cargo.toml](file:///C:/Users/anita/projects/maps/trainworld/sim/Cargo.toml#L10)), leaving `demand` off, and all four track tests referencing `data/packs` ([realwater_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/realwater_tests.rs#L7), [real_start_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/real_start_tests.rs#L8), [regional_water_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/regional_water_tests.rs#L103), [water_gap_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/water_gap_tests.rs#L218)) are `#[ignore]`.
   - **Tests & docs:** no new test functions; extends `t7314b_weekend_elsewhere_stays` ([scope_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scope_tests.rs#L572-L597)) on its existing `merge_and_apart` fixture, keeps `undo_express_stop_drop_restores_every_lines_departures` ([stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L102-L124)) unchanged, and updates [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2344-L2353) ("On weekends").
   - **Implementation note for step 5 (`services_begin`):** collect "before" `runs_own_weekend` lines before `put_rates(&set)` mutates `line_tph`/`line_tph_rest`, collect "after" lines after `self.net.rest_solved = solved`, and call `self.svc.note_changed` directly (weekend-only undos have `has_settle == false` and take the `else if !t.weekend.is_empty()` branch at [settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L320), bypassing `settle.rs:302`).

## Goals
- No goal id in T-8059's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L183-L185)).
- goals: none further away

CHECK: PASS
