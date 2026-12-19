VERDICT: simplest
Replaces `target: Option<Hop>` with `cap: Option<usize>` in [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L130-L193) and moves `hop`'s miss loop ([order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L116-L124)) into `search` so one uncapped search per heading answers all future hops at that radius. No new struct fields, no frontier state, and the probe gates any production edit.

2. edit time ok
Removes repeated forward Dijkstra searches from the same heading in `HopTable::hop` ([order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L110-L128)). Trade-off: a heading queried for only one reachable far hop now settles out to `limit` instead of stopping early at `target`; the plan explicitly gates this with the Asia sweep stop rule against master in the same run.

3. derived state: none
Reuses existing `HopTable.times` and `HopTable.misses` on `TrackWorld::order_table` ([world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L402)), already cleared by `note_model_change` on track edits ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L489-L491)), `reload_with` on load ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L41)), and `(line, tram, turns)` mismatch ([order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L70-L76)). Per-`Hop` misses stay valid when a new station is added later because only `stops` present during the search are marked.

4. visible: as asked
Matches `T-7101` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L308-L310) (faster first stop click on long lines; no new player text; Seoul/Asia answer parity checked by stop rule).

4b. limits: ok
All performance stop rules compare against master in the same run (plus a 50% share gate on master's own `quickest_runs` split). No penalty, rule, or test limit removed (`check_cold_rows` at [order_table_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table_tests.rs#L126-L132) has zero callers). Adds/rewrites 0 track rule rows.

5. gaps: minor
- Readers table matches `git grep` except two trivial sites: `order_table` init at [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L24) and `self.times.contains_key(&pair)` at [order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L158) (which is being deleted).
- In `HopTable::search` ([order_table.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L132-L133)), keep the zero-other-stops early return (`stops.len() - usize::from(stops.contains(&start.0)) == 0`) even when `cap` is `None`, and clamp `cap` to that count while skipping miss-marking whenever the loop breaks on `cap`.
- Done command order: after running the temporary `t7101_seoul_order_check` probe and removing the probe + `scans` hooks, re-run `agent_cargo.py test` before `gates.mjs --change fix`. If tree `t6972` has already been removed by launch time, build the probe from master's `load_real` / `disable_reuse_check_for_timing` ([load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L62)).

6. goal P1 still untrue: Seoul stop clicks without a hover first still run capped searches in `price_slots`, and other edit/frame paths remain; held by T-6972 (and its end-moving-slot follow-up) and other `{goal:P1}` tasks.
goals: none further away

CHECK: PASS
