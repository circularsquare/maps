VERDICT: simplest
Pinning kept lanes in T-6578's `spread_delta` and deriving only the added lane's shift from its nearest kept lane is one rule in one place, reusing the existing `lane_shifts` solve with no new stored state or save level ([T-6610-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6610-plan.md#L21-L38)).

2. edit time ok
`SpreadPlan::added` rides on the existing `walk` pass in [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L950-L984); each followed station runs the same `lane_shifts` per group as today's whole solve with no extra walk, no whole-world scan in a loop, and no whole-save work.

3. derived state: none
`SpreadPlan::added` is edit-local and discarded after `apply_spread_updates`; no field is added to `Network`, `Tracks`, `Station`, `LineSvc`, or `Cycle`.

4. visible: as asked
Adding a track back or doubling a single-track station keeps the existing track in place and bends only the new track out for the platform; no new controls or player text.

4b. limits: ok
The stop rule compares edit table failures against master in the same run ([T-6610-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6610-plan.md#L107-L108)). No penalty, rule, or test limit is loosened; the `moves_placed_rails("T-6610", ..)` exemption in [wasm/spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L2412) is removed and its planned `p2.len()` expectation change is explicitly named.

5. gaps: `plan_spread_edits` misses Construct after `add_track` on a built single-track station
- **Built piece `add_track` -> `construct_all` gap:** On a built 1-track island station (`k0` built with +6 m push), `add_track` adds `k_new` with `planned: true` and `pushes_for_tracks` copies +6 m onto `k_new` ([world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L475), [net/beside.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/beside.rs#L10-L37)). During `add_track`, `anchor_followed` sees `usable_n == 1` ([net/stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L502-L512)), so `doubled` is false and `followed_stations` is empty. When `construct_all` runs ([wasm/links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L341-L348)), `d.tracks = d.tracks.all_built()` flips `k_new.planned` `true -> false` without adding a new key, and `anchor_follow_ops` now fires (`doubled == true`). Because Change 1 only records *new* keys in `Op::Edge` ([T-6610-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6610-plan.md#L41-L42)), `SpreadPlan::added` is empty at Construct, so `spread_delta` pins both `k0` and `k_new` at +6 m, hits the `deficit > 0` fallback (4 m < 10 m), and runs a whole solve that moves the built rail `k0` by 3 m.
- **Fix:** In `plan_spread_edits`, also record `(piece, key)` in `SpreadPlan::added` when a key on a live piece flips `planned: true -> false` in `Op::Edge`, and add a test for built 1-track island -> `add_track` -> `construct_all` asserting `k0` stays to 1 mm and Construct quote equals charge (`construct_quote` in [wasm/money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L553-L558) runs `trial_with`, so it will match; `blueprint_cost` via `spread_split` at [net/spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1735) still prices `pushes_for_tracks`'s copied push pre-Construct, same as master).
- **Readers, done command, fixture, docs:** All production readers in the plan's table match master (`followed_stations`, `only_lost_gone_tracks`, `anchor_follow_ops`, `anchor_followed`, `SpreadPlan`, `plan_spread_edits`, `apply_spread_updates`, `pushes_for_tracks`); done commands match the "Trip figures, sim" budget row; `t4941` fixture ([wasm/spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L2348-L2430)) and doc targets ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L78), [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1215-L1216)) exist as cited.

6. goal T1 still untrue: linked singles still follow live, widening a single to double still rewrites its kept ramp, and old-save crossing repair still moves piece 531; held by T-6580, T-6611, T-6628 (and T-6578 ahead of this task for platform-edit gaps)
goals: none further away
Task head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L892) is `{goal:T1}`; checked against all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L33).

CHECK: PASS WITH FIXES
