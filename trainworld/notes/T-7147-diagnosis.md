# T-7147 diagnosis (d7147, 12-19)

Premise of the Neon worker's three runs: each failure was the new shared-middle code being wrong. It was not: every
failure was a test expectation or test setup, and the tree as left now passes.

Failures, from agy.log (all in `track::wasm::polylines::polylines_tests::`):
- Run 1, `t7087_crossover_row_sends_host_middle`: "crossover interior at s=35.0 shared_mid -0.8717017208406638 !=
  -0.8730000000000002". Expected was the old `-rail.off_at(s)` (offset from the centre line). Got = 0.873 x cos(3.1 deg)
  = 0.8717: the new `double_mid_from` projects onto the crossover rail's own (tilted) normal. Same middle, measured along
  the rail's normal, 1.3 mm apart. Expected value tied to the old measure, so it correctly moves; orchestrator approved
  (expected now `rail.double_mid_from(...)` on the host rails' mean). Passed in runs 2 and 3.
- Run 2, both new tests, in the `line()` helper (`set_line_with_trains` returned 1): `LinePath { line: 0 }`
  (`t7147_station_single_pulls_to_the_double_it_meets`) and `OneWayReach { line: 0 }`
  (`t7147_off_centre_double_draws_on_its_middle`). Setup: after `delete_tracks` the tracks left had the same one-way
  direction (and slots were picked wrong). Line never routed, so the code under test never ran. Fixed in setup.
- Run 3, `t7147_station_single_pulls_to_the_double_it_meets`: `NoWayBack { line: 0 }`. East double's -6 m track (slot 1),
  the only one the west single links to at the joint, was set eastbound-only (way 1), so westbound trains had no way back.
  Setup again. The worker then set all three tracks two-way (`[3, 3, 3]`) and was stopped before running it.

Observation (my one run, current tree, no edits):
`agent_cargo.py test track::wasm::polylines::polylines_tests::t7147_station_single_pulls_to_the_double_it_meets`
-> "test result: ok. 1 passed; 0 failed". Run 3 already had the other 12 polylines tests passing, so the module is green.
That test asserts the invariant directly: single at -6 m meets a double at -6/-2 m and sends +2 m (to their mean -4 m),
not +6 m (to the centre line), and 0 past the fade.

Next run should:
- Run the whole suite (`agent_cargo.py test`) and the two ignored real-save checks from the plan, then the rest of L1's
  done list. No code fix needed.
- Not ask for any further expected-value change: none is pending.
- Optional cleanups: the comment at polylines_tests.rs t7087 "still send -off_at" now describes the old value. And t7087's
  new expected uses the same `double_mid_from` as the code, so it checks the host rails and chainage, not the measure;
  `t7147_station_single...` is the independent check of the invariant (hard-coded +2 m).
- The plan named a station-spread single (Mestre shape) for the new test; the worker used a deleted-tracks single. Same
  invariant, different fixture; fine unless the orchestrator wants the station spread covered too.
