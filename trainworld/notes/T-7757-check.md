VERDICT: simplest

1. Deleting the eight rate/fleet copies relies on `write_line_with_service` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L529-L590)) keeping rates whenever `LineData::same_service` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L690-L704)) holds, with only `one_way_old_loops` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L118-L163)) preserving rates because it flips `one_way`. (Note: `write_line_with_service` only writes `line_tph[i]` and never touches `line_tph_rest[i]`, so `one_way_old_loops` only strictly needs to save/restore `line_tph[l]`.)
rule: opening an old save keeps every line's trains per hour as saved; exceptions: a loop saved with no route and no loop kind gets its rates from its rows when the load routes it (keep: it ran nothing in the save, and other load steps already do this on master).

2. edit time ok
All modified code (`wasm/mend.rs`, `world/load.rs`, `loops.rs`, `passing.rs`, `runs.rs`) runs only on save load, never on player edit, trial or preview paths; save load does less work by dropping up to eight copies of every line's rates/fleet.

3. derived state: none
No cache, table or derived copy is added; `has_exact_blank` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L29-L31)) and the rate/fleet copies are deleted.

4. visible: as asked
Nothing visible to the player changes; old saves open with the same lines, trains and rates.

5. limits: ok
No fixed speed or memory stop rules (the stop rule compares against master in the same run). No penalty, rule, refusal or test limit is removed or loosened; 0 track-rule rows are added or rewritten.

6. gaps: two small fixes needed in the plan before launch:
   - **`world/load.rs#settle_lines` fall-through ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L485-L573)):** On master, block 1 (lines 485–509) runs *before* `if !self.net.invariant_line(l)` (line 531). When an unrouted exact line syncs stops and routes cleanly, `invariant_line(l)` ([invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L160-L166)) becomes `true` and master falls through to lines 549–573 (`settle_auto`, `share_ends`, `stops_off_path`). Putting the merged block inside `if !self.net.invariant_line(l) { ... continue; }` ([T-7757-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7757-plan.md#L35-L38)) would skip lines 549–573 for that newly-routed line. Fix: re-check `if !self.net.invariant_line(l) { continue; }` *after* the merged exact-line block so newly-routed lines still fall through.
   - **Master result for existing checks:** The plan was written by reading only ([T-7757-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7757-plan.md#L8)) and does not state master's result for `node trainworld/checks/held-saves.mjs` and `node trainworld/checks/gates.mjs`.
   - Verified ok: all readers of `SavedFleet`, `has_exact_blank`, `settle_lines`, `settle_net_of` and the three `rates` copies match section 3; all 41 held saves exist in `artifacts/trainworld/held-saves/saves/`; all four commands plus the scratch `.mjs` script are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L274-L339) and fit the sim + save-check budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120-L123)); Step 1 extends `t7553_a_04_loop_on_one_way_track_loads_one_way` ([loop_way_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_way_tests.rs#L60)) named by E26 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L162)), copies `t4690_a_path_edit_keeps_rates_by_slot` ([slot_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/slot_tests.rs#L147)), and includes the 2-run stop rule; all cited docs and existing tests exist.

## Goals

No goal tag on `T-7757` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L560)).
goals: none further away

CHECK: PASS WITH FIXES
