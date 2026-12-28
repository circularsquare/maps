# T-8081: landing C of notes/T-7592-plan.md

The whole plan is there: section 3 "C", the tables under it, "Deletes", and "Settled after the check", which wins. Its check: notes/T-7592-check.md (PASS WITH FIXES, taken in).

## Production files
- `trainworld/sim/src/demand/api/tests.rs#transfers_real_network#complexes_real_network#left_behind_real_network#nyc_day`
- `trainworld/sim/src/demand/everyday/tests.rs#everyday_real_network#ferry_fans_real_cost`
- `trainworld/sim/src/demand/intercity/tests.rs#intercity_real_network_outputs`
- `trainworld/sim/src/demand/trip/tests.rs#trip_real_network`
- `trainworld/sim/src/demand/kernel/assign.rs#*`
- `trainworld/sim/src/demand/kernel/tests.rs#*`
- `trainworld/sim/src/demand/everyday.rs#*`
- `trainworld/sim/src/demand/intercity/pass.rs#*`
- `trainworld/sim/src/track/wasm/places_tests.rs#places_nyc_px_steps_and_single_owner#places_nyc_woodside_is_one_bundle_until_it_opens#places_real_save_settled_lines_dont_overlap#places_real_save_zoomed_out_lines_keep_their_slots#places_real_save_traffic_covers_less_in_its_own_slots#places_nyc_table_closes_every_joint`
- `trainworld/docs/demand-views.md`

VERDICT: simplest
