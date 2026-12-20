1.
VERDICT: simplest
The broken flag is already stored on `Network::line_broken` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L347-L349)). Clearing `svc.lines[l]` at commit time would corrupt the pre-edit service that `settle_owed_step` diffs against for undo rates and fleet accounting ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L836-L865)). Routing `svc_line`, `svc_geom`, `svc_live`, `lines_info`, `line_trains_now`, and `line_tph_now` through one `TrackApi::svc_any(l)` owner ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L960-L988), [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L294-L317), [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L516-L547)) fixes every broken-while-owed reader without duplicating state or patching checks.

2. edit time ok
Adds one boolean lookup (`line_broken`) per service read in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L964-L988) and [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L294-L538); no whole-world scan, no skipped cache, no whole-save work.

3. derived state: none
Reads the existing `Network::line_broken` maintained by `derive_with`; adds no new cached field or flag to keep in sync.

4. visible: as asked
A line broken by a stop click (or removal/delete) shows as not running and its trains leave the map at the click rather than after `settle_owed`, and the two dev/8800 errors (`line.empty-run` at [invariants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/invariants.ts#L102) and `T-4214 check` at [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L872)) stop firing. No new player text or UI.

4b. limits: ok
No fixed speed or memory stop rule, no penalty/rule/test limit removed, and 0 track rule rows added or rewritten.

5. gaps: none
- Independent greps of `svc_line(`, `svc_geom(`, `svc_live(`, `lines_info`, and `svc.lines` across `sim/src/track/wasm/` match the plan's Readers list. The remaining raw `w.svc.lines` readers not changed (`running_shifts` at [world_data.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/world_data.rs#L89), `line_car_value` at [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L1315), `money.rs`, `schedule.rs`, settled-only `demand.rs`/`crowding.rs`/`line_span`, bus `line_stops` at [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L338), and `kept.rs`/junctions owned by T-7195) are either pre-settle accounting, post-settle readers, or out-of-scope bus/junction paths.
- `stateRows.ts` detects `ok`/`running` flips from `lines_info` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L413-L433)) and rebuilds `readHeavy` including `line_run_rows` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L671)), which now agrees with `applyLinePatch` and `checkPatched` ([clockPatchLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L99), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L844-L869)).
- Fixture, existing tests (`t7162_*` at [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L998), `t6412_*` at [t1071_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/t1071_tests.rs#L560), `t5916_*` at [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L487), [clockPatchLines.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.test.ts)), and done command (Rust tests, app typecheck, WASM build, 1 game run on her Warsaw save, `gates.mjs --change fix`) are complete. No off-by-default setting and no new edit-pricing step.

6. goals: none further away
T-7210 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1015-L1017). The plan adds no refusal or rollback (T4/T9 unaffected), adds no track rules (T8 unaffected), adds only an O(1) bool check (P1-P3 unaffected), and keeps trains from being drawn on a broken line while owed (L4).

CHECK: PASS
