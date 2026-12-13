VERDICT: simplest
Nothing new is stored: `entry_built` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L289)) and the saved runs are already stored, and rejecting planned-track candidates in `keeps_mend` / `mend_one` / `undo_worse` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L158-L239)) lets `try_turns` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L475-L494)) fall through to the existing D6 legacy-turn trial at B without threading a new search flag through `CycleInput`/`LineData` or breaking planned lines (R56).

edit time ok
None of `keeps_mend`, `mend_one`, `retry_legacy`, or `undo_worse` run during player edits, trials, or previews; they run only on load ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L213-L236)) and post-load `retry_legacy` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L268-L287)), and `runs_built` is a single linear pass over one line's path and optional return.

derived state: none
Built flags and saved paths/returns are already stored; `was_built` is a local boolean per call.

visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L710-L712): 0.4 lines on built A–B with planned B–C stay on built track and turn back at B (via a built crossover if one fits, else v0.4 turning under the existing D6 alert), with no new UI or text; the busway bridge report is kept separate.

limits: ok
No stop rule uses a fixed speed or memory number (the Korea check compares against master's figures in `t6299_old_save_end_without_room_runs`, [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L9-L68)), and no penalty, rule, or test limit is removed.

gaps: two small fixes needed; readers table and pricing ok
- **Empty `path` in `runs_built`:** `[].iter().all(...)` is vacuously `true`. In `undo_worse` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L221-L239)) or `mend_one`, an unrouted line with an empty `path` would read as `was_built == true` and reject being routed onto planned track. Fix: require `!path.is_empty()` in `runs_built`.
- **`retry_legacy(0)` in the new test will be a no-op as written:** `saves.rs` populates `self.mend.retries` from `line_legacy_ends` at [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L171-L173) *before* `mend_old_cycles` runs at [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L213). After loading a 0.4 fixture at `OLD_CYCLES`, `self.mend.retries` is empty, so `retry_legacy(0)` exits immediately at [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L269) without calling `try_turns`. Fix: save the mended network and reload it with `set_load_older_update(true)` (as `older_placer_save()` does at [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L166-L173)), assert `load_retries() == [0]`, then call `retry_legacy(0)`.
- **Minor (`one_way_old_rings`):** [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L108-L128) also re-routes old rings at load via `close_way` -> `CycleInput::route` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L27-L44)); adding the same `!was_built || runs_built(...)` guard at line 119 keeps the invariant airtight.
- **Readers, done command, pricing:** `git grep` confirms all callers of `keeps_mend`, `mend_one`, `retry_legacy`, `undo_worse`, `LineWas`, and `try_turns` match the plan's table (`entry_built` is read-only and also used in [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L456)); `agent_cargo.py` accepts `--ignored --nocapture` directly ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L13-L14)); no edit-pricing path is affected (mend and `retry_legacy` are free and off-history).

**Overlap with `t6336b` (`notes/T-6336-plan2.md`):**
- None of T-6285's four `wasm/mend.rs` functions (`keeps_mend`, `mend_one`, `retry_legacy`, `undo_worse`) are changed by `t6336b`. [T-6336-plan2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6336-plan2.md#L66-L80) and [L128](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6336-plan2.md#L128) change only `mend_old_cycles` and `mend_cycles` in `wasm/mend.rs` (and `.tw-trees/t6336b/trainworld/sim/src/track/wasm/mend.rs` currently matches master). Both trees do touch `wasm/mend.rs`, `wasm/mend_tests.rs`, and the D6 row of `docs/track-rules.md`.

CHECK: PASS WITH FIXES
