# T-8438 plan: Planned crossovers disappear as soon as no line uses them

**Fault and cause:** Cleanup of unused auto-planned crossovers is duplicated across partial, `turnbacks_enabled()`-gated callers—missing `waits_for`/`alone_crossovers` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L320), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L477), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L596), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1063), [upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L99), [links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1024)) and skipped entirely by `commit_unrouted` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1167)), direct `Op::Line` edits ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L797)), and `undo`/`redo` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1470)). `finalize_line_crossovers` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1116-L1132)) sweeps leftovers later with `EditHistory::Off { with_edit: true }`, which [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L296) drops on undo (`op_lines` is `None`), bringing them back.

**Rule:** Every edit that can free a planned auto-crossover (`is_blueprint_turnback`, never player-drawn) removes any `unneeded_turnbacks` in that same edit, and `undo`/`redo` leaves none behind.

**Steps:**
1. Add `blueprint_turnbacks()` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1736), filtering `placed_turnbacks` by `is_blueprint_turnback`) and switch T-8414's `unused_crossovers` (`links.rs:408`) from O(E) `blueprint_edges()` to it. Add `with_unused_cleanup(&mut self, op: Op) -> Op` in `turns.rs`: O(1) skip when `op` cannot free a crossover (service/look/bus/ferry/pure-build) or `blueprint_turnbacks()` is empty; for pure rail `Op::Line` edits, scope candidates to those whose `lines_near(&[xo])` hits an edited line; sketch `op`, drop `unneeded_turnbacks(&cands)` via `drop_turnback_ops`, unsketch, and fold into one `Op::Batch`. Pre-existing `placed_turnbacks` excludes newly laid edges, avoiding `t6827` piece-id churn.
2. Call `with_unused_cleanup` at the two edit choke points: `commit` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L114), when history is not `Off`/`Built`) and `run_answered` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L185)), before `dry_commit` so previews and cached clicks match. Because removal sits in the edit's own batch, normal undo/redo restores and re-removes the crossover with the edit.
3. After `step(redo)` succeeds ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1470)), if `blueprint_turnbacks()` has any `unneeded_turnbacks` (e.g. old saves), drop them via `EditHistory::Off { with_edit: true }` so redo still pops and replays cleanly.
4. Remove the redundant per-edit cleanups: `run_and_clean`, `with_cleanup`, `run_remove_line_turnbacks` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L454-L485); [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L882) calls `run_answered`), `old_xos` cleanup in `run_line_turnbacks_core`/`accept_crossover_offer`/`plan_terminal_turns_ops(false)` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L320-L343), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L619), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1063-L1072); [upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L99) only for `on`), and `waited` cleanup in `apply_removal` ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1024-L1042)). Keep `finalize_line_crossovers` step 1 as a no-op backstop for raw `w.apply` tests.

**Proof:** One Rust unit test in `wasm/crossover_tests.rs` covering line delete, stop move/unrouted, platform change, Terminal off (with `auto_crossovers` on and off), undo/redo, and a hand-drawn crossover staying put.

**Strings / changelog:** No UI strings. Changelog (`changelog/next.json`): "planned crossovers the game added now disappear right away when no line uses them any more, including after undo".

**Unsure:** Whether `blueprint_turnbacks()` should also skip `edge_off` crossovers to match `blueprint_edges()` in T-8414, and whether `step_is_service` / `take_back_owed` needs a guard if post-`step` cleanup fires on an old save.

Budget: logic

## Production files
- `trainworld/sim/src/track/wasm/edits.rs`
- `trainworld/sim/src/track/wasm/turns.rs`
- `trainworld/sim/src/track/wasm/crossovers.rs`
- `trainworld/sim/src/track/wasm/links.rs`
- `trainworld/sim/src/track/wasm/lines.rs`
- `trainworld/sim/src/track/wasm/upgrades.rs`
- `trainworld/changelog/next.json`
