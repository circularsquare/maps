VERDICT: simplest
Splitting `resettle` into `settle_net` and `rebuild_service` in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L140-L194), deferring the single `rebuild_service` in [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L184-L266) until after the joins block, and having `running_before_repairs` call `build_line(net, l).running` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L97-L104), [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L454-L472)) eliminates the duplicate service/timetable passes with no new flags, caches, or repair layers.

2. edit time ok
Only `TrackApi::load` changes; `TrackWorld::reload` and `TrackWorld::loaded` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L13-L25)) still run both halves, so no edit, trial, or preview path gains whole-save work. Inside `load`, `running_before_repairs` runs `build_line` once per line only on old/unconverted saves (`level < LOOPS_LEVEL || conns_old`), replacing at least one full `svc.update_all` + settle + pacing + `retime` pass.

3. derived state: none
No new field or flag is added. `self.w.svc` stays empty between `TrackWorld::opened` and the single `rebuild_service`; every `.svc` read before that point either moves to `build_line` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L99)), uses `.get` safely ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L579), [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L823)), or is `#[cfg(test)]` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L183-L189)), while `allocate_unallocated`, kept bus stops, `decode_eras`, and `record_stopped` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L285-L304)) all run after `rebuild_service`.

4. visible: as asked
Repaired old saves open faster with unchanged lines, stops, routes, and crossovers; train counts/departures on repaired saves are computed once on the repaired track (unrepaired saves are unchanged). No new player text.

4b. limits: ok
The stop rule compares World Sandbox, Korea, and day-324 against master in the same run (plus checking `"service"` appears once in the progress log); no fixed time/memory threshold and no penalty, rule, or test limit is removed.

5. gaps: minor omissions in the readers table only (nothing breaks)
- `running_before_repairs` also has a test caller at [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L111) (still passes).
- `TrackWorld::loaded` is also called by `TrackWorld::new` at [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L8) (unchanged).
- `mend_old_cycles` has two direct test callers ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L119), [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L572)); line 119 calls `record_stopped` right after `mend_old_cycles` without `rebuild_service`, which still passes because `load_fill` populated `svc` and line 0 stays broken, and line 572 does not read `svc`.
- `rates_from_save` is also read at [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L613), [legacy_merge_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/legacy_merge_tests.rs#L271), and [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L811) (all unaffected).
- Done commands (`agent_cargo.py test ... --ignored --nocapture --secs 600 --save ...`, `--full`, `wasm`, `held-saves.mjs --new`, `npm run check`, `gates.mjs`) and flags match [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L14) and [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L2). No new off-by-default setting and no edit pricing path touched.

6. goal P2 still untrue: T-6603 only recovers T-6551's old-save load regression (World Sandbox day-73 112 s -> ~65 s) and does not bring NYC/Tokyo loading and editing within 20% of 0.4.7; held by T-6260, T-6269, T-6595, T-6596, T-6275, T-6311 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L125-L176)).
goals: none further away

CHECK: PASS
