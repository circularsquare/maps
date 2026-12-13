VERDICT: simplest
Moving the 5-bit reversal state machine (`FRESH`..`SEG`) into `TurnState` + `Turn` in [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L606-L678) so `Pass::search`/`Pass::next` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L772-L979)), `cycle_cost`/`lap_price` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1261-L1339)), `into_cands` ([propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L200-L216)), and `build_run` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L187-L192)) all step one owner is the smallest model both incremental A* and finished-path walkers can call.

2. edit time ok
`TurnState` keeps the same 1-byte `Copy + Hash` representation in `State.lend` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L442-L447)), `run_turns` stays one pass over `path`, and the parity assertion in `build_run` is `#[cfg(test)]`-only.

3. derived state: none
No new stored fields; `TurnState` is transient search/walk state.

4. visible: as asked
No new controls, text, or changelog item; the two rare 1-turnaround shifts align the sim and router to the single R28 turnaround rule.

4b. limits: ok
No fixed speed or memory stop rule; step 9's conditional removal of `slot_bound`'s turnaround allowance, `route_with`'s retry, and `t6342_near_miss_retries_unbounded` names what they held up (the router-vs-`cycle_cost` gap closed by L1/L2) and forbids widening tolerances.

5. gaps: two small logic bugs in the plan's wiring; readers table, done command, and fixtures all verified against master.
- **`build_run` passing `stops_at` instead of `run.stop_idx`** (plan step 7): in [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L135-L152), `stops_at` filters out `run.away` stops, so `stops_at.len() < stops.len()` whenever a run passes an away stop; passing `stops_at` as stop indices to `end_turns_on`/`run_turns` shifts stretch boundaries (e.g. `stops_at[1]` becomes stop 2's index) and disagrees with L1's stop walk. Pass `run.stop_idx` (length `stops.len()`) for stretch order instead.
- **`Pass::next` far-flavour candidate at a run end** (plan step 5): in [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L772-L777) and [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L890), when `at_stop && end` is true, `st.lend` is the pre-stop arrival state (so `FRESH` is clear) while `stand` already paid `terminus_s` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L862)). Calling `TurnState::reverse` on `st.lend` there would return `Turn::Bare` and double-charge the turnaround; map `free` to `Turn::RunEnd` and `!free` to `Turn::Bare` via `TurnCosts::of`.
- Readers check: `FRESH`..`SEG`, `end_turns_on`/`end_turns`/`open_end_turns`, `is_mid_stop`, `change_ends`, `end_bounds`, `Pass::lends`, and `lap_kind` (on routed laps) all match `git grep` on master; all named test fixtures (`t5426_*`, `t5695_run_end_turnaround_counted_once`, `t5686_shift_click_fresh_matches_add_then_one_way`) and the done command (`agent_cargo.py test --full` + `gates.mjs --change refactor`) are accurate.

CHECK: PASS WITH FIXES
