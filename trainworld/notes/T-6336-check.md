VERDICT: simplest
Replaces `ran` in [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L68-L72) and T-6353's `NoWayBack | NoLapBack` filter in [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L202-L208) with one predicate, folds `link_broken` into `partway` for `mend_cycles` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L127-L139)), and fixes the same assumption in `runs_join` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L522-L529)) instead of adding stored partway-turn state or a second retry gate.

2. edit time ok
`mend_old_cycles` and `saves.rs::load` run only on repairing loads. `runs_join` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L522-L529)) is called during edits only via `write_cycle_runs(l, false, ..)` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L2029), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L510)), where a linear path-step walk over one line's entries sits beside a full cycle search and does no whole-world scan.

3. derived state: none
`partway` is a local `Vec<u32>` inside `mend_old_cycles` for one load; no fields are added to `Network`, `TrackWorld`, `TrackApi`, or `MendOut`.

4. visible: as asked, except dropping the `NoWayBack | NoLapBack` filter on T-6353's retry means a line a player broke in 0.5 play by deleting track (`LinePath`) could also be auto-mended with free crossovers on its first open in a newer update if an alternate route exists.
Unmended `LinePath` lines stay silent as today because `load_stopped` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L279-L280)) filters `mend.stopped` to `NoWayBack | NoLapBack`.

4b. limits: ok
Both stop rules are structural or compare before/after in the same session; Korea's 5-minute load goal is explicitly "not a stop" and compared against master in the same run. No penalty or test limit is removed (`ran` is replaced with the justification that 0.4 saves do not record which lines ran).

5. gaps: two small code fixes; readers, done command, fixture, callers, and edit pricing are otherwise verified clean.
- **`runs_join` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L522-L529)):** reuse `net.path_runs(path)` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L346-L349)) instead of duplicating the `steps_on_at` loop, and check `back` too (`back.is_empty() || net.path_runs(&back)`). Checking only run 0 (`path`) would still let a line with a bad step in `line_back` pass `runs_join`, causing `write_cycle_runs(l, false, ..)` to skip it and `try_turns` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L492)) to accept it.
- **`partway` selection ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L64-L77)):** `check_route_with` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L415-L417)) maps any `check_run` error on a closed line's return lap (`back`) to `Issue::NoLapBack`, not `Issue::LinePath`. Select `partway` by `link_broken` or `!net.path_runs(net.line_path(l))` or `back.is_some_and(|b| !net.path_runs(&b.path))` (or `LinePath` plus that) so a closed line reversing partway on lap 1 also gets `MidRun::UntilClosed`.
- Readers (`mend_old_cycles`, `mend_cycles`, `runs_join`, `write_cycle_runs`, `load_stopped`, `cycle_lenient`) match `git grep` across `trainworld/sim/` and `trainworld/app/`; `old_save()` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L78-L89)) matches the planned test fixture; `t6179_day324_loads_in_time` ([load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L64)) exists; no edit pricing path is affected (load mend is free and off undo history).

CHECK: PASS WITH FIXES
