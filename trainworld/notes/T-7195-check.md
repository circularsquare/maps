VERDICT: simplest
Checking `!net.line_broken` in [`capacity::line_active_rail`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L973-L979) and mirroring the broken bit in [`LineMoney.flags`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L281-L294) matches T-7210's reader rule ([`TrackApi::svc_any`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L962-L964)) without mutating owed `LineSvc` state that [`owed_from`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L198-L206) and [`put_back_run`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L797) depend on.

2. edit time ok
One O(1) slice read in [`capacity::line_active_rail`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L973-L979) inside existing line passes, and one bit in [`line_money`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L285) inside the existing [`lines_moved`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L999-L1014) pass.

3. derived state: `Kept`'s cached `LineK.used`, `LineK.moves`, `plat_spans`, `pairs`, and `in_use` ([wasm/kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L334-L364)) now also depend on `net.line_broken`, kept in sync via `LineMoney.flags` in `lines_moved`/`money_moved` ([wasm/kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L982-L1006)) and `units_key`'s `active` bit ([wasm/kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L438-L439)), verified by [`kept_check`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L230-L293).

4. visible: as asked
Junction/crossing marks clear and train guard stops waiting for a newly broken line at the click instead of after owed services settle; no new player text.

4b. limits: ok
No fixed speed/memory stop rule, no removed penalty/limit, and 0 track rule rows added or rewritten.

5. gaps: fixture for the delete case in `t7195_broken_line_counts_at_no_junction_while_owed` and bit offset in `LineMoney.flags`.
- **Fixture:** in [`scenes::y_junction`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L232-L247), `Main` at `(4400, 0)` and `Branch` at `(4150, 1650)` are anchor stations that do not split `main_piece` (`2500..5000`) or `branch_piece`. Calling `delete_parts` on `piece_near(4800, 0)` deletes `main_piece` itself at the junction, dropping `port_count(junction)` below 3 and making `d_live` false, which already clears the crosses bit on master ([wasm/kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L838), [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L1093)). Fix: extend one leg with a second built segment and station beyond `(5000, 0)` (added to line M) and delete that outer piece so all three junction pieces stay live while M breaks.
- **Bit layout:** in [`line_money`](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L285), `(s.live_runs() as u64) << 4` can be `2` (`0b10`), occupying bits 4 and 5; place the broken bit at `<< 6` or higher (or in `LineMoney.net.0`) so it cannot collide with `live_runs()`.
- All readers of `line_active_rail`, `track_in_use`, `move_conflicts`, `edges_in_use`, `conflict_nodes`, `LineMoney.flags`, and `svc_any` match the plan's Readers table; done commands and budget are complete.

6. No goal tag in the task's head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L964)).
goals: none further away
No refusal, rollback, undo, or extra track rule is added.

CHECK: PASS WITH FIXES
