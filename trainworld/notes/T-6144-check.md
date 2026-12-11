VERDICT: simplest
The route is already stored once; reading unstopped passes off `d.path` / `net.back_path(id)` via `pass_slots` and `stand_at` ([runs.rs:49-68](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L49-L68)) adds no stored state or repair step, and extracting `move_target` from [platforms.rs:834-890](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L834-L890) lets `platform_reach` ([platforms.rs:163-183](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L163-L183)) drive the hover directly and delete the `movesPick` guess in [stopMarkers.ts:1096](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1096). `sn.arr[k - 1]` is always in bounds in `pass_slots` because `pos > 0` requires at least one matched stop index `< k`, so `k >= 1` ([stops.rs:85-98](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stops.rs#L85-L98), [lines.rs:1595-1607](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1595-L1607)).

2. edit time ok
`passes_unstopped` runs only after a Move branch matches a stop, doing at most one `stop_nodes_for` + `match_run` per run plus one `match_run` per unstopped pass of that station—the same work step 4 already does in `shortlist_run` ([platforms.rs:979-981](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L979-L981)). In `platform_reach` ([platforms.rs:176-181](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L176-L181)), each unlit row already runs a full dry `can_platform_stop`. No world/line/stop scan or skipped cache.

3. derived state: none
`passes_unstopped` and `move_target` read stored `runs`, `path`, and `back_path`. `platReach` in [stopMarkers.ts:237](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L237) is already invalidated per edit/line by `syncPlatReach` ([stopMarkers.ts:479-489](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L479-L489)).

4. visible: as asked
Clicking an unstopped passed platform adds a stop at that pass and shows the existing "Add a stop at this platform" hover; the only other visible change is that hovering the opposite side of a shared terminus now says "Move the stop to this platform", matching what step 2(b) ([platforms.rs:867-890](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L867-L890)) already does on click.

4b. limits: ok
No fixed speed or memory thresholds, and no penalty, rule, or test limit removed; existing Move tests (`t4773_*`, `t5199_*`, `t6019_*`, `t6013_*`) stay unchanged as stop rules.

5. gaps: one minor reader fix to specify
- All readers of `passed_slots`, `platform_reach`, and `movesPick` in the repo match the plan's table (`clockQueries.ts:25`, `stopMarkers.ts:519-520,1096,1104`, `her_cases_tests.rs:32`, `runs_tests.rs:178-179,514`, `exact_tests.rs:1981-1982,1995-1997,2179-2180,2609`, `plats_tests.rs:377`).
- `platform_stop` passes `allow_dup = false` ([platforms.rs:260](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L260)), which is safe because `new_dup_refused` ([runs.rs:238-245](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L238-L245)) allows same-station different-platform stops. `mend_tests::load_real` is `pub(crate)` ([mend_tests.rs:369](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L369)), R65 is the next free row in [track-rules.md:149](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L149), and the day-107 save exists at `artifacts/trainworld/scratch/t6145/fetched/trainsworld-helsinki-day-107.save`.
- **Fix:** in [runs_tests.rs:179](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L179), `reach.chunks_exact(3).any(|c| c[0] == 1.0)` has both the wrong stride and the wrong column (`c[0]` is `side`, not `why` at `c[2]`). Update it to `chunks_exact(REACH_STRIDE).any(|c| c[2] == 1.0)`, not just the stride.

CHECK: PASS WITH FIXES
