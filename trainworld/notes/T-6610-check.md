VERDICT: simplest
Pinning kept lanes in `spread_delta` and deriving only the added lane's shift from its nearest kept lane is one rule in one place, reusing `lane_shifts` with no new stored state or save level ([T-6610-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6610-plan.md#L21-L38), [lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L80-L101)).

2. edit time ok
`SpreadPlan::added` rides the existing `walk` pass in [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L928-L952); each followed station runs one `spread_before` and the same `lane_shifts` per group as today's whole solve, with no whole-world scan in a loop, no cache skipped, and no whole-save work.

3. derived state: none
`SpreadPlan::added` is edit-local and discarded after `apply_spread_updates`; no field is added to `Network`, `Tracks`, `Station`, `LineSvc`, or `Cycle`.

4. visible: as asked
Adding a track back or doubling a single-track station (including at Construct) keeps the existing track in place and bends only the new track out for the platform; no new controls or player text.

4b. limits: ok
No stop rule uses a fixed speed or memory number; no penalty, rule, or test limit is loosened. The `moves_placed_rails("T-6610", ..)` exemption in [wasm/spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L2487) is removed and its planned `p2.len()` expectation change is explicitly named ([T-6610-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6610-plan.md#L105-L108)).

5. gaps: deleting the `moves_placed_rails` call in `t4941` leaves `TrackApi::moves_placed_rails` dead
- [wasm/spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L2487) is the only remaining caller of `moves_placed_rails` ([invariants_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants_tests.rs#L61-L71)); deleting the call without removing `moves_placed_rails` will emit a `dead_code` warning under `cargo test`. **Fix:** delete `moves_placed_rails` in `invariants_tests.rs:61-71` (and list `invariants_tests.rs` in the plan's Deletes/Production files).
- All readers in the plan's table match master (`followed_stations`, `only_lost_gone_tracks`, `SpreadPlan`, `plan_spread_edits`, `apply_spread_updates`, `SpreadAsk`, `spread_delta`, `spread_before`, `pushes_for_tracks`, `lay_old_loops`). The Construct gap is folded in cleanly (`planned -> built` keys in `plan_spread_edits` + `t6610_construct_keeps_the_built_single`). No new post-edit step for pricing (`apply_spread_updates` already runs in both real edits and `construct_quote`'s `trial_with` at [wasm/money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L553-L558)); no new off-by-default mode/setting; done commands match the "Trip figures, sim" budget row plus `held-saves.mjs` and `gates.mjs --change fix`.

6. goal T1 still untrue: old saves' station-end ramps and Helsinki crossing repair still move rails on load, and edit-table coverage for passing tracks and four new layouts is still open; held by T-6625, T-6628, T-6606
goals: none further away
Task head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L858) is `{goal:T1}`; checked against all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L43) (rule count stays 85, so T8 is unchanged).

CHECK: PASS WITH FIXES
