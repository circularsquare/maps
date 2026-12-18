VERDICT: simplest
Memoizing `platform_aim` inside `Pass` ([cycle.rs:600-601](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L600-L601)) avoids a synced reverse index in `Network`, and carrying the winning `route_on_track` answer and cost in `TrackWorld::stop_pick` ([world.rs:397](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L397)) reuses an existing cache with one invalidation owner instead of adding a new route cache. Dead `plat_users` ([platgoal.rs:105](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L105)) and duplicate route searches are deleted.

2. edit time ok
Replaces per-state, per-track full-line scans in `aimed_platform` ([platgoal.rs:128,144,156](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L128-L156)) with one pass per `(station, side)` met in a search, and removes duplicate `route_on_track` / `choose_runs_in` calls in `commit_order` ([platforms.rs:1060](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1060)) and `quickest_runs` ([order_table.rs:458](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L458)).

3. derived state: none
The aim memo lives only for one search on `Pass` ([cycle.rs:600-601](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L600-L601)), and the carried route/cost share `stop_pick`'s existing single owner (`note_model_change` at [kept.rs:498](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L498) and `reload_with` at [load.rs:24,42](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L24-L42)) and are dropped if `quickest_runs` tries another order ([platforms.rs:995-1007](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L995-L1007)).

4. visible: as asked
Faster hovers and stop clicks on big saves with identical results (checked by the test-build assert and timing comparison); no new UI or player text; one performance changelog item. The hover "calculating" idea is only a question for Anita, not built.

4b. limits: ok
All stop rules compare against master's breakdown and timings in the same session ([T-6934-plan.md:126-131](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6934-plan.md#L126-L131)); no fixed speed/memory threshold, and no penalty, rule, or test limit (`CYCLE_SETTLE_MAX`) is removed.

5. gaps: `quickest_runs` widening guard (`order_table.rs:504`) breaks if `best` is pre-filled; one missed doc comment (`net.rs:1220`)
- **`order_table.rs:504` (fix required):** `quickest_runs` sets `limit` from the old line's stored path ([order_table.rs:463-465](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L463-L465)) and only widens `solve.limit` to `current_best` for an extension when `!own.is_finite() && best.is_none()` ([order_table.rs:504-512](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/order_table.rs#L504-L512)). Initializing `best` from the carried cost makes `best.is_none()` false while `solve.limit` is still the shorter old-line cost, skipping the widening and changing results on line extensions. Track whether `solve.limit` already came from `best` (e.g., a `used_best` bool or comparing `solve.limit`) instead of `best.is_none()`.
- **Missed reader (minor):** [net.rs:1220](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1220) names `aimed_platform` in `line_plats`'s doc comment (not listed alongside [track-and-service.md:1764](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1764)). All code readers in the plan's table match `git grep`.
- **Fixture & done command:** `artifacts/trainworld/perfbench/saves/asianita-day633.save` exists; no new off-by-default mode; no post-edit pricing step added.

6. goal P1 still untrue: refused/unclosing stop-click searches still settle to the 200,000-state cap (and other P1 tasks remain open); held by nobody (follow-up to be filed from this run's breakdown)
goals: none further away
Adds no refusal, rollback, or undone edit, and only removes work on stop clicks.

CHECK: PASS WITH FIXES
