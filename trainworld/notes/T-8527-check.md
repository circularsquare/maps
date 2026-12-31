VERDICT: simplest

1. **Simplest model:** Part A unifies `start_stand`, `Run::stop_platform`, `station_rows`, and `demand_islands` onto one owner (`Network::start_point` via `LineSvc::stop_platform`), deleting the two ad-hoc first-stop lookups with no fallback path kept. Part B reuses `passing.rs` `rail_lines_by_station` + `Network::back_over` across 2 files (`passing.rs`, `platgoal.rs`); on the edge, adding `line_back` to `edge_lines` ([derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L692-L716)) would remove `back_over` from `plat_uses`, but touches ~25 `lines_on_edge` readers including upkeep shares ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L224)), so it is not simpler for T-8278 (and is the right fallback if B trips its 1% stop rule).
   - rule A: the station panel, transfer walking times, and Edit stops name the platform a line's trains actually stand at; exceptions: none (normal lines with `end_back` stand at both arrival and departure platforms, so the panel lists both and `demand_islands` keeps the departure stand for its single island per stop).
   - rule B: an unpicked stop leans off platforms other lines use, whichever way they run; exceptions: a line that ends there doesn't count as running through (keep, T-8406); picked stops don't lean (keep, R48/Track 6).

2. **edit time ok**
   - Part A adds no loops or scans (O(1) lookup on the incoming hop, else `first_stop_point_as`).
   - Part B calls `Network::back_over` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L557-L574)) once per `HopBounds::plats_of` group of stations with a platform choice ([aims.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L173-L183), [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L232-L240)). The plan bounds the cost from master's `edit-work` cache (`big.json`: 1.1M instructions for `back_over`, <=0.6% on counted steps, ~8% on an uncounted 85M hover), makes B alone step 1 with `node trainworld/checks/edit-work.mjs <tree> --saves big`, and drops B if any step exceeds master by >1%.

3. **derived state: none**
   - Nothing new is stored or cached across edits. `station_rows` ([platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L488)) and `demand_islands` ([demand.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/demand.rs#L201)) stop re-deriving the first stop and call `LineSvc::stop_platform` -> `Network::start_point`.

4. **visible: as asked**; **controls: none new**
   - Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L89-L91) (T-8527) and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L578-L581) (T-8278). No new controls or in-game strings.

5. **limits: ok**
   - Stop rule for B compares against master in the same `edit-work.mjs` run (>1% drops B); no fixed speed or memory number.
   - No refusal removed or loosened (`run_passes_as` at [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L828) and `platform_misses` at [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L395) intentionally stay on `first_stop_point_as`).
   - No track-rules row is added or reworded (only R40's Code column in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L190) updates).

6. **gaps: two small fixes**
   - **`start_stand` fallback when `start_point` is `None`:** On master, `start_stand` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L640-L650)) returns `Some((leave_side, None))` when `arrive_stand` and `first_stop_point` are both `None` (e.g. a non-`by_track` station with no platform on that track), which `settle_auto` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1099)) and `migrate_runs` ([migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L299-L314)) read. When rewriting `start_stand` on top of `start_point`, keep the `Some((self.leave_side(p0)?, None))` fallback when `start_point` returns `None`.
   - **WASM build before `edit-work.mjs`:** [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L335-L343) requires `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` in the tree before running `node trainworld/checks/edit-work.mjs <tree> --saves big`. Both commands (plus `agent_cargo.py test`, `test --full`, and `figures`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L273-L296).
   - **Other checks clean:** All readers of `start_stand`, `first_stop_point`, `stop_platform`, `platform_span`, `platform_spans`, `rail_lines_at`, `rail_lines_by_station`, and `plat_uses` match the plan (minor omission: `arrive_stand` is also asserted in [platform_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/platform_tests.rs#L81), untouched). Both tests extend existing named rule tests (`t5467_run_on_end_stands_where_it_arrives` in R40, [runs_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs_tests.rs#L767); `t7193_passing_stations_on_separate_one_way_legs` in R117, [oneleg_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneleg_tests.rs#L211)), adding 0 new test functions. Changelog entries should pass `--area track --fix`.

## Goals

- Neither T-8527 nor T-8278 carries a goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md).
- **goals: none further away** (checked all rows of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): no new refusals, no rule-count increase, no save-conversion regression, picked stops stay as picked).

CHECK: PASS WITH FIXES
