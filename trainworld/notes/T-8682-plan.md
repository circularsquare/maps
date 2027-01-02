# T-8682: a Rust test for cables run through lone stations

T-8669 landed in the app only. Left: the same rule seen from the simulation's side.

In `t8668_a_run_goes_on_past_a_stations_far_end` (no new test function), three cases laid the way the game lays them:
1. A cable run that goes through a lone cable station's own node, drawn from left to right: it comes out as one run with the station on it.
2. The same, drawn from right to left.
3. A cable run that starts from a station 17 m along a 30 m cable: it joins there and leaves no loose end.

Each case is seen to fail once with the joining it checks switched off by hand, which is then put back. If one fails on master as it is, stop and report: that is a fault in the game, not in the test. No game code changes.

## Production files
- trainworld/sim/src/track/wasm/edit_table_tests.rs#t8668_a_run_goes_on_past_a_stations_far_end

## Done when
The test passes with the three cases, `agent_cargo.py check` and the gates pass.
