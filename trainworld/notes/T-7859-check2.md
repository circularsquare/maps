1. Simplest model:
VERDICT: simplest
- Drops the multi-entry walk and `Rates::line_edit` from [T-7859-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7859-check.md#L1-L8); inspects only `self.undo.last()` via read-only `click_undone` and commits its inverse with a new `HistoryMode::PutBack` ([T-7859-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7859-plan.md#L51-L67)). No old model kept beside a new one.
- `rule: Clicking a stop off and right back on (or on and right back off), or removing a waypoint just added, restores the line's route, platforms, crossovers, and every line's train rates from before the first click, as a new undo step; exceptions: another edit, load, or construction in between, or a later click of a multi-click owed run, settles normally (keep — avoids undoing later edits or restoring unknown rates); buses, ferries, and exact lines are excluded (keep — they do not auto-route stops this way).`

2. edit time ok
- `click_undone` is O(1) read-only on `self.undo.last()` and runs before `pay_owed`; on a miss, `row_back` returns `false` without paying owed work so normal stop clicks rejoin the owed run as today ([T-7859-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7859-plan.md#L51-L59), [edits.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/wasm/edits.rs#L172-L177)).

3. derived state: none
- `Rates::line_edit` and its `owed_worked` sync point are gone ([T-7859-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7859-plan.md#L67)).

4. visible: as asked.

5. limits: ok
- No fixed speed/memory threshold (`edit-work` compares against master); no penalty, rule, or test limit removed; no new or rewritten track-rules row (one sentence in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1611-L1622)).

6. gaps: two small guards to tighten in `click_undone`:
- **Direction on `take_stop`:** [take_stop](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/wasm/lines.rs#L409-L416) does not guard that `station` is currently a stop. A directionless "same stops but for `station`" check would match a prior `take_stop(id, station)` and re-add `station` if `take_stop` is called twice directly. Require `station` to be in current stops and absent in the inverse for `take_stop` (and vice versa for `add_stop_in`; symmetric flip for `toggle_stops`; exact `vias` minus `k` for `drop_line_via`).
- **Owed-run target check:** for the `later == 0` owed case ([T-7859-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7859-plan.md#L53)), check `matches!(o.from, OwedFrom::Click { first } | OwedFrom::Redo { first, .. } if o.later == 0 && first + 1 == self.undo.len())` so an `OwedFrom::Undo` (whose rates target `self.redo`, [history.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/world/history.rs#L1103-L1106)) cannot match.
- All other items from [T-7859-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7859-check.md#L1-L39) are taken in: [t6972_accepted_click_after_hover_replays_its_op](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L610-L665) setup update (no expected result changes), extending [t7517_a_line_rerouted_onto_full_track_takes_nothing](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/wasm/t1071_tests.rs#L689-L703), hover/click check parity and `dry.tried` reset, `unrefused` money handling, deduplicated `flips` in [toggle_stops](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/wasm/lines.rs#L351-L361), `pairs2.mjs` prototype call removal, and T-7764's [add_stop_in](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/wasm/lines.rs#L1067-L1095) / [one_way_stop_in](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/wasm/lines.rs#L1182-L1188) layout.

## Brief questions
- **First check's findings all taken in?** Yes, every finding in [T-7859-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7859-check.md#L1-L39) is addressed.
- **New form simplest?** Yes (`VERDICT: simplest`).
- **Does splitting `checked` in `commit_recorded` change plain undo or redo?** No. [restore](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/world/history.rs#L667-L670) (the only path used by `step` for undo/redo and rollback) continues to pass `checked = false` -> `commit_with(op, false, ...)` ([history.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/world/history.rs#L682), [L1463-L1465](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/world/history.rs#L1463-L1465)), leaving plain undo/redo (`step` and `step_local`) unchanged. Only `HistoryMode::PutBack` passes `checked = true` with `back = Some(&rates)`, which also runs [apply_rerouted_inner](file:///C:/Users/anita/projects/maps/.tw-trees/t7764/trainworld/sim/src/track/world/reroute.rs#L159) with `rerouted = true` (explicitly flagged in [T-7859-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7859-plan.md#L49) for the builder's first replay to verify).
- **Can the match take back anything but the player's own last stop click?** Only the `take_stop`-on-non-stop direction edge case above. Otherwise `again.is_none()` blocks `join_edit` and off-history actions, no `Op::Station` blocks station placement/deletion, no non-crossover `Op::Edge` without a crossover blocks drawn/deleted track, other lines keeping their stops blocks multi-line stop edits, and inspecting only `self.undo.last()` ensures intermediate platform picks, waypoints, or other edits cannot be reverted.

## Goals
- Task head tag (`T-7859 [P1] {L:solve-speed}`, [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L264)) names no goal id.
- goals: none further away (Track 6 holds with the walk dropped; no new refusal).

CHECK: PASS WITH FIXES
