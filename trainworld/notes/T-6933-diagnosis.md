# T-6933 diagnosis (d6933, 12-17)

**Premise of the failed runs:** the test fails because the West-Mid and Mid-East gaps were still roomy enough for a
crossover, so each rerun tightened `half_gap` until `add_stop(l, mid)` would be refused.

**Observation:** the third run (gap now 24.6 m: `tight` 19.6 + `PLAT_TURNOUT_CLEAR`) never reaches `add_stop`. It fails in
the fixture's own setup, at `platform_stop(l, east, side_e, express_key)` (moving the express onto the unserved track):
`NoRoomForCrossovers { line: 0, from: 3, to: 3 }`. One print run, prints since removed:

    T6933DBG west=2 mid=4 east=3 e=0 express_key=0 served=[1, 2] plat=120 280 120
    T6933DBG fwd=[(0, 1, (2, 4)), (0, 1, (4, 3))]        (edge, key, nodes): the line is created on key 1 both ways
    T6933DBG lay c=Candidate { piece: 0, part: 2, a_key: 1, b_key: 0, s0_dm: 6296, s1_dm: 6492, far: None } i=1 run0=2 n=4 station=3 plat=120
             all=[(0,1,1,0,(2,4)), (0,2,1,0,(4,3)), (0,2,0,1,(3,4)), (0,1,0,1,(4,2))]
    T6933DBG refused Candidate { .. same .. } -> (3, 3)

- `set_line_with_trains` puts the express on key 1, which has a platform at Mid. Pinning East to key 0 makes the cycle
  reverse at East from key 1 to key 0 (i = 1 = run 0's last entry). That is a run-end turnback at a station with a
  platform. Its crossover has to go in part 2, the 24.6 m Mid-East gap the test squeezed on purpose, so it is refused.
- (East, East) is **correct** by the plan's invariant: one station twice only for a turnback at a run end.
  `no_room_stops` took its turnback branch as designed. **lay_candidate's change is not at fault.**
- The test's expectation (two different stations either side of the crossover for a through stop) is also right per the
  plan. **The fixture is at fault:** the squeeze that makes `add_stop` refuse also blocks the fixture's own lane change
  onto the express track. Runs 1-2 got past setup only because their gaps were loose. Then `add_stop` passed too.

**Next run, concretely** (`t6933_through_crossover_refusal_names_both_stations` in wasm/tests/reach_tests.rs only; no change
to turns.rs or net.rs): put the express line on key 0 *before* the gaps are squeezed. Keep `half_gap` as it is.
1. Build the scene, add Mid at 120 m (`add_station_as`, as now), read `served` and `express_key`, then `construct_all`.
2. Create the line and do both `platform_stop` moves (East, then West) to `express_key` while Mid is still 120 m. The gaps
   are then 104.6 m, roomy enough for a lane change.
3. Only then `set_station_props(mid, 280, ..)`. Mid is not on the line yet, so this should not touch the express. If it is
   refused because a lane-change crossover from step 2 is left in a gap, assert first that `line_crossovers(l)` is empty
   after step 2 and report that, rather than retuning the gap.
4. `finalize_line_crossovers`, `add_stop(l, mid)`, and the existing asserts unchanged.

Risk the builder should know about: `lay_input` reports the stops of the *last* refused candidate (`refused = Some(stops)`,
turns.rs). If the proposer tries a run-end turnback at West or East after the through crossover, the issue could still
read `w:w` or `e:e`, and that would be correct for that candidate. In that case, report the candidate list. Don't change
the expectation.
