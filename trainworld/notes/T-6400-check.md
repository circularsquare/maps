VERDICT: simplest
Reuses `try_turns`/`lay_line`/`keeps_mend`/`SavedFleet`/`reload_as_saved` in [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L24-L217) and [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L475-L519) with a single `load_routed: Vec<u32>` handoff from [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L92-L105) to [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L215-L238). Folding into `mend_cycles` would still run before later lines' mend crossovers and before `reroute_against_ways`/`stop_every_pass`, and would mix into `mend.mended`.

2. edit time ok
Only `TrackWorld::reload_with(..., load = true)` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L27-L105)) and `TrackApi::load` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L133-L238)) change; no edit, trial, or preview path is touched. Current saves keep stored returns (`kept == true`) so `load_routed` and `changed` stay empty. Inside `relay_load_lines`, `ok` is computed once and each relayed line runs one bounded `lay_line`.

3. derived state: `TrackWorld::load_routed` in [world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L342-L419)
A take-once handoff written only when `load == true` in [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L92-L105) and consumed via `std::mem::take` in [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L237), matching `net.auto_turnbacks`; nothing to keep in sync after edits.

4. visible: as asked
Older saves' load-routed lines get the edit's crossover choice free on the loaded network; current saves are untouched and no new UI or player text is added.

4b. limits: ok
Stop rules compare against master in the same session (no broken/stopped lines master runs; no relayed line dearer than master). `T6179_SECS=1800` is only the test harness timeout in [load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L65); no penalty, rule, or test limit is removed.

5. gaps:
- **No existing-track fallback on `keeps_mend` rejection in `relay_load_lines`:** unlike `mend_one` ([mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L198-L214)), if `lay_line` lays a crossover that breaks a neighbour or is refused by `opened_spreads`, `try_turns` unlays everything and leaves the line on its stale early-load route instead of falling back to `try_turns(l, &[stored], None, ...)` on existing track (e.g. Korea line 105's 21,708 s route via crossover 9783).
- **Fixture inaccuracies for `t6400_load_routed_line_gets_the_edit_crossovers`:**
  - `draw_xo` is in [util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L80), not in `t6313_a_line_turns_back_past_a_junction` ([turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L159-L195)).
  - `double_at` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L82-L88)) has no crossover at W, so `CycleInput::on_track` needs a crossover at both ends (and enough distance past the end station for a closer crossover to save > 20 s).
  - Calling `relay_load_lines(&[0, 1])` directly passes line 1 into the relay rather than exercising the `reload_with` -> `load_routed` -> `saves.rs::load` path (saving line 0 without `back` and line 1 with `back`, then `load`ing at `OLD_CYCLES` proves `load` relays 0 and skips 1).
- **Minor callers/tests notes:** `MendOut::mended` (unchanged) is also read via `load_mended()` in [demand_mem.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/demand_mem.rs#L371), [loop_way_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_way_tests.rs#L52-L57), and additional lines in `mend_tests.rs`; `TrackWorld` has only one struct literal ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L17)); `undo_worse` has only one caller ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L234)); `t6299_old_save_end_without_room_runs` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L22-L37), `#[ignore]`) asserts exact `tph` for Korea line 24, which could shift if a relayed line shares track with it. No edit pricing/charging paths are touched.

CHECK: PASS WITH FIXES
