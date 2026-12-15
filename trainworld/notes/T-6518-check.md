VERDICT: simplest
Replaces the last load-time station re-solve (`SpreadPlan::opened` -> `apply_spread_updates` in [world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L269-L289)) with the existing `carried_pushes` path shared with `apply_rerouted_inner` ([world/reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L126-L147)), deleting `SpreadPlan::opened`, `within_full_spread`, and dead `Issue::StationThroatRoom` (~110 lines + 32 i18n lines). Keeping ramps untouched isn't safe while master still writes `EndFrame::Laid`; T-6576 will delete this carry and `WithPushes` once the drawn frame is the only frame.

2. edit time ok
No edit path changes (`apply_rerouted_inner` runs the same code through `carry_spread_ops`). Load becomes cheaper: `carried_pushes(&carried, &[])` per carry-on instead of `compute_station_spread` per owner in `apply_spread_updates`.

3. derived state: none
Carried pushes are stored once in `Station::spread` (`LSS1`) via `Op::Spread`, and ramps in `TrackEase`, identical to edits today.

4. visible: as asked
Saves below level 87 no longer re-solve station curves on load; station tracks stay where saved, carry-ons still meet them, and the unreachable `StationThroatRoom` string is removed.

4b. limits: ok
No fixed speed or memory stop rules (the new ignored test compares decoded-and-derived against loaded in the same tree before and after). Removing `Issue::StationThroatRoom` drops a refusal unreachable since T-6501 (only mapped when `validate == true` at [world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L319), while load passes `validate = false`).
Both intentional edits to `t6070_old_station_ends_lose_the_push_on_load` ([wasm/spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L4015-L4094)) are justified by the invariant and do not hide a regression:
- **Case 6** (carry-on + turnout, `:4015-4066`): master only kept eases because `load.rs:270` treated `!one_to_one` as refused to avoid re-solving the station into a doubled push. `carried_pushes` carries both 1-to-1 and branch pushes without touching saved pushes; `refused` is empty, so carrying both and stripping both ramps matches today's edit state.
- **Case 7** (25 m carry-on into a junction, `:4068-4094`): specifically tested a failed `compute_station_spread` (`NoRoomToSpread`). Load no longer calls `compute_station_spread`; with `runs = &[]`, `walk_legs` ([net/spread/way.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/way.rs#L113-L116)) returns `Stop::Hard(25.0)` at the far junction (`clamp_end = true`, `avail_len = 25.0`), so `carried_pushes` ([way.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/way.rs#L416-L421), [parting.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/parting.rs#L150-L152)) closes the push to 0 at `j2` while keeping saved pushes byte for byte. Real refused joints stay tested in Case 4 (`:3947-3975`).

5. gaps: none
Every reader of `opened_spreads`, `SpreadPlan::opened`, `apply_spread_updates`, `StationThroatRoom`/`stationThroatRoom`, `within_full_spread`, `carried_pushes`, `CarriedSpread.one_to_one`, and `EndsState::WithPushes` was verified by `git grep` and matches the plan's Readers table. Done command covers `--full`, `edit_table_tests`, the new ignored test, `npm run check`, `i18n.mjs --no-scan`, `agent_cargo.py wasm`, `held-saves.mjs`, and `gates.mjs --change fix` (which runs `track-rules.mjs`). No edit pricing path is touched.
Minor implementation notes (not blockers): [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L1-L3) does not mention re-spreading (only `:391-392` needs updating); in [world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L291-L295)'s `retain`, replace `o.is_empty() && b.iter().all(|x| x.one_to_one) && r.is_empty()` with `b.is_empty() && r.is_empty()` as the plan's prose specifies so a 1-to-1 ramp isn't stripped if `carried_pushes` added nothing.

6. goal T1 still untrue: station edits still re-fit nearby stations and single-on-double ends follow live; held by T-6576, T-6577, T-6580
goal T4 still untrue: E29 `StationCurve`, ramp-on-spread, and passing-track refusals remain; held by T-6576, T-6534, T-6579
goals: none further away

CHECK: PASS
