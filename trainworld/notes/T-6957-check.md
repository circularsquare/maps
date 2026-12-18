VERDICT: simplest
`LineRiders` storing `n: [usize; 2]` on the shared `span_slot` layout and mapping run 1 onto run 0's numbering through `LineSvc::stop_index` + `stretch_index` fixes the root limitation in [boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L179-L187) and deletes T-6879's `accountStops`/`packRow` adapters in [boarding.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6879/trainworld/app/src/game/boarding.ts#L20-L28) with no repair passes.

2. edit time ok
`stop_index` on an asymmetric line scans `self.stops` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L329-L337)), and the plan builds the per-line map once per line per call (not inside per-trip or per-hour loops like `fill_trip_loads` in [hour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/hour.rs#L287-L297)). All existing caches (`account_key`, `periods_memo`, `share_key`, `day_key`) remain intact.

3. derived state: none
`n: [usize; 2]` arrives in the packed riders/arrivals wire header and is validated against `[ls.run_stop_count(0), ls.run_stop_count(1)]` in `ensure_where` ([boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L831)).

4. visible: as asked
Only exact-stops lines whose return run has a different stop count change (panel riders, return train loads, return platform crowds, crowding panel/station counts on shared stops); symmetric lines stay bit-for-bit identical, with no new controls or player strings. Map return-train drawing numbering is already tracked separately in T-6960 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L397-L400)).

4b. limits: ok
Stop rules compare against master in the same run (NYC figure diff) and require all existing tests to pass unchanged apart from their `[id, n]` -> `[id, n, n]` packer header. No fixed speed/memory numbers and no penalties or test limits removed.

5. gaps: one missed test packer (`set_arrivals_day`) and one formula wording slip
- **Missed reader/packer:** `riders_come_and_wait_only_for_a_train_with_room_soon` in [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/tests.rs#L668-L683) builds `let mut come = vec![l as f32, 3.0];` and calls `b.set_arrivals_day(&come, 0)`. It is missing from the plan's Readers list ([T-6957-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6957-plan.md#L59)) and Production files ([T-6957-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6957-plan.md#L102)) and needs the `[id, n0, n1]` header too.
- **Minor wording fix:** [T-6957-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6957-plan.md#L47-L48) writes `n1 = backCount ?? n0 (n0 = row length minus n1)`, which is circular; in [boarding.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6879/trainworld/app/src/game/boarding.ts#L21-L24) it should be `n1 = l.backCount ?? nodes / 2; n0 = nodes - n1;`.
- All other `LineRiders`, `set_riders`/`set_arrivals`, `packRiders`/`packArrivals`, `span_slot`, `stop_index`, `trip_loads`, `line_crowding_detail`, and `QUEUE_STRIDE` readers match the plan. Done command, fixture ([exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L112), [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L428)), and edit-pricing impact have no gaps; no off-by-default mode is added.

6. goals: none further away
T-6957 carries no `{goal:...}` tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L391)). No Track, Lines and trains on the map, Performance, or Demand and world data goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true, and no new refusal or rollback is introduced.

CHECK: PASS WITH FIXES
