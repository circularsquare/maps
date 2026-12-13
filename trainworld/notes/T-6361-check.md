VERDICT: simplest
The fix is a 3–4 line branch inside [world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L61-L68) (`TrackWorld::reload_with`): when `!d.exact`, `d.runs[0]` is non-empty, `forward` is true, and `d.runs[1]` is empty, keep `d.runs[0]` and take only `filled[1]` from `autofill_in`. No new state, helper, or repair pass; edit-time callers of `autofill_in` and `seed_empty_lap1` ([world/impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L291), [world/impact.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L337)) stay untouched.

2. edit time ok
`reload_with` runs only on loads ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L18), [wasm/saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L181)) and bulk rebuilds ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L24)), never on edits, trials, or previews. It performs the same single `autofill_in` call per qualifying line as today.

3. derived state: none
Stored `d.runs[0]` is preserved as-is; `d.runs[1]` is filled once on load as before.

4. visible: as asked
Korea day-1737 line 23 (and any other old-save line with a passing outward run and empty return) keeps its saved outward run and runs after load; fresh games, new saves, and player text are unchanged.

4b. limits: ok
No fixed speed or memory threshold in any stop rule, and no penalty, rule, or test limit is removed. The `load_stopped()` comparison explicitly compares against master in the same run if `t6323` lands first.

5. gaps: two test-fixture mismatches in `wasm/mend_tests.rs` (readers table, done command, and callers are otherwise accurate)
- **`t6332_korea_old_lines` decoded run 0:** Korea day-1737 is level 41 (pre-level-72, no `LRS1` chunk; [notes/T-6337.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6337.md#L22)). `save::decode_at` ([wasm/mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L18)) leaves `saved.line_runs[23]` empty until `migrate_runs()` runs ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L45), [save/migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L188-L213)). Comparing `a.w.net.line_runs(23)[0]` directly to `saved.line_runs[23][0]` from `decode_at` will compare against an empty slice; the test needs to run `migrate_runs()` on the decoded network (after `derive`) to obtain the pre-fill run 0, and compare `serves`/`node` rather than raw `RunStop` equality since `settle_auto` ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L312)) and `mend_one` settle Auto `side`/`place`.
- **`t6361_old_line_keeps_passing_run0` fixture shape:** `old_save()` ([wasm/mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L69-L88)) only has 2 stations on line 0 (`double_at`), so there is no middle stop without adding a 3rd station. Moreover, `autofill_in` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L438-L463), `keep_role`/`try_pick`) preserves a middle stop's platform pick and `Pin` when it is in `old0`; to reproduce Korea 23's rewrite on master, omit a middle stop from `d.runs[0]` while leaving it in `d.stops` (with `d.runs[1]` empty so `had_r1 == false`, [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L430), [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L589-L646)).
- Readers verified by `git grep`: `reload_with` (`world/load.rs:18,:24`, `wasm/saves.rs:181`), `seed_empty_lap1` (`world/load.rs:67`, `world/impact.rs:291,:337`), `autofill_in` (`world/load.rs:65`; all other callers untouched). No edit pricing/charging paths are touched.

CHECK: PASS WITH FIXES
