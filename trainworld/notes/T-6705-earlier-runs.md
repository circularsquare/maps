# T-6705 implementation

## Before rerun 4

The second diagnosis supersedes the earlier grouping. I removed the temporary traces.
Both the cycle search and stored runs now track the last reversal on approach to an open
end until its departure settles whether it reversed at the platform. Readers include
check_route_with, open_end_turns, price_visits, lap pricing and service/build.rs.
shunt_track and shunt_back feed shunts_from, shunt_walk, far_turn_run, stubturn and
shunt_span. The walk already checks whether the shunt fits.

| Cause | Count | What to do |
|---|---:|---|
| Planned and track-end shunts suppressed | 11 | Allow the existing walk to check length on both. |
| Turn on arrival beyond 450 m | 3 | Bound the final stretch unless the platform turns the train. |
| Scene 8 and T-3952 | 4 | Restore M-B, full tail, First at 500 including T-5788 and a drawn T-4811 crossover. |
| Old end geometry or removal | 9 | Draw T-5417 crossovers, slow the T-5415 tail, extend T-3662 through the split, verify T-3711 removal. |

## Before rerun 3

Full run after the amendment, 2133 passed, 52 ignored and 27 failures. First reading of the log follows.
I moved Tail onto scene 8's shorter track, shortened the second T-5788 fixture too, and added
temporary search and stored-turn traces to separate geometry from search decisions.

| Cause | Count | What to do |
|---|---:|---|
| T-5415 currently prices a shunt or longer turn where the test needs the bare end (one tail computes to 580 m) | 2 | Put the bare end within reach without changing the price assertions. |
| Scene 8 copy, Tail position and first stop direction flag | 3 | Check the two geometry fixes and trace T-4811. |
| M-B and split-leg edits succeed, one leaves an invalid line | 5 | Inspect the closing move and which end owns the turn. |
| Auto or drawn crossovers on doubles fail, including the four shared T-5348 setups and the six T-5417 impact cases | 17 | Compare the proposed switches, shunt and stored reversal, keeping the blueprint expectations. |

## Design round 2

This supersedes the first build's test decisions below. The 450 m limit applies to an end turn
on planned or built track. T-3595 reverses partway between M and Br, so its original test and
documentation stand. The orchestrator supplied a one-sentence R27 for the 30-word gate.

The cut fix belongs in `anchor_of`. Its readers include `recut`, route construction, station
placement, geometry edits and save handling. `FAR0` lives only in the cycle search until
`close` knows the arrival. Stored runs already know their incoming path. The order table's
`prepare_with` and `hop` use `search`, where only a forward search knows the departure
station for an included turn. The reverse-search comparison and miss-cache test use paid hops.

## Before rerun 2

The first suite stalled before printing assertions. The diagnosis traced the hang to a 0.362 mm
negative part and grouped the outcomes as follows.

| Cause | Count | What to do |
|---|---:|---|
| Reach skipped all blueprint track | 18 | Walk planned pieces too. Keep the existing assertions. |
| Anchor beyond piece length, unknown first arrival, hop price mismatch, T-3595 misclassification | 4 | Bound the cut on read, defer the first decision, price only reachable end turns, restore the partway test. |
| Old run-past expectation or setup | 24 | Apply the approved fixture and refusal changes below. |

Scene 8 now turns 390 m past First, covering the ten teardrop cases. T-5674 continues across
the split. T-6400 starts with switches 440 m out, T-5415 ends its tail 440 m out, and T-5009
uses bare ends 400 m out. T-6390 expects a planned crossover near B. T-5348 layout 5, Tallinn's
dead-end trunk and the M–B case of T-3952 lose their distant turn. T-3565 and T-3651 start
from turnable stops and retry refused leg clicks. Finishing on a leg is refused, including
T-4748. T-3711 clicks Q before either leg.

R27 bounds a reversal while a run still owes its first stop a turn. The limit starts at the
platform end and reaches the near switch, track end or platform along built track. A train can
still carry on around an oval without reversing. D6 keeps its existing load repair order.

## Readers

The reader table in T-6705-plan.md applies. The search also found the direct constructor and
state literals in `net/cycle_tests.rs`. The service flag that used the swap is now `carries_on`.
The route check and service both use `runs::came_in`, the run's own visits and its waypoints.
The load repair still reads `turn_point`. The 450 m limit comes from `throat::THROAT_MAX_M`.

## Test decisions

- The unmodified straight double had no cycle with Auto off in any of the three cases. The
  orchestrator approved drawing single-track tails at both ends to give the baseline bare ends
  where the two directions meet.
- T-3595, `built_past_a_headshunt_to_a_station_leaves_the_line_running`, now requires a turn
  in reach or a broken line after construction. The blueprint guard keeps its original expectation.
  The extension ends at x = -4,000 m. T is at 0 and is not in the stop list. M and Br are the two
  stops, joined through J at x = 3,000 m.
- Tallinn's first two stops, two-way trunk and line edit, Heathrow T4 with and without a Hatton
  Cross station, and the return route matched without Hatton Cross lose their borrowed turns.
  The Hatton Cross stop case stays. T-5695 loses the Tallinn turnaround accounting because that
  cycle should be unavailable. Its tail-turn and partway assertions stay.
- The layout 5 guard in `her_cases_tests.rs` loses only the assertion on the deleted classifier.

## Before rerun 1

The first line edit with no crossover succeeded unexpectedly. The test-only automatic turnback
setting can remain enabled when Auto crossovers is off. Used the shared `auto_off` helper and
added route diagnostics without changing expectations. Removed the old borrowed-turn count
subtraction from the service flag since covered turns now contain only the run's own turn.
The original router with drawn tails ran to x = 5,340 from E at 2,940 (603 s cycle), or via
both the 440 m and the 600 m crossover (531.21 s and 538.41 s respectively).

## Full suite, 2026-12-16

The filtered T-6705 test passed. The full suite reached 1,948 of 2,212 with 45 failures and
stayed at that count through 541 s. All seven T-6705 tests passed. The harness has printed
the names and outcomes in `sim/target/agent-test.log`. It has not printed the panic messages,
the failed assertions, the before and after seconds for guards or the actual routes. Distances
below come from fixture geometry, measured from the platform end unless labeled otherwise.
For the shared teardrop, First is at 700 with a 120 m platform and the tail ends at 0.
For the C–D corridor, the old comment describes a turn via E but the newer T-5208 assertion
requires a new crossover beyond D. The log does not distinguish those paths.

“Run-past” means an old route outside the new bound, including setup routes. “Blueprint”
means the walk excludes unbuilt pieces even where a turn is nearby. “Regression” flags a
case for investigation beyond those two. All diagnoses are provisional. A question mark
marks particular uncertainty about which case or stage failed.

| Test | Expected | Observed | Distance in m | Read |
|---|---|---|---|---|
| `her_r3_reverse_right_past_a_switch` | Spur to East reverses in a shunt at the branch | Failed, detail unavailable | Switch ≥850 m from Spur center, branch blueprint | Regression? A partway switch move may be treated as the first end turn before the search knows the closing move. |
| `her_t5348_turn_past_crossover` | Use both drawn crossovers in all five layouts | Failed, detail unavailable | 1–4 near 100 m. Layout 5 ≥500 m to siding exit + 160 m to switch − 60 m ≥600 m | Run-past? Layout 5 is outside reach despite the plan calling it near. |
| `i1_quiet_on_crossover_turnbacks` | I1 clean, S2 turns beyond its platform | Failed, detail unavailable | 20 m to switch, 140 m to end | Blueprint |
| `t5415_costs_in_effective_seconds` | Charge only running time plus two turnarounds | Failed, detail unavailable | 390 m to switch, 940 m to track end | Blueprint? Near crossover on an unbuilt tail. Check whether the reversal is a shunt. |
| `t5415_tie_break_15s_25s` | Keep a tail costing 15 s extra, replace at 25 s | Failed, detail unavailable | 200, 400 and 1,000 m from E center, then computed lengths | Blueprint? Even the short calibration tails are unbuilt. |
| `t5666_teardrop_balloon_turns_on_its_tail` | One balloon lap uses the tail once | Failed, detail unavailable | 640 m | Run-past |
| `t5666_teardrop_lap_one_goes_the_other_way_around` | Second lap uses same tail and opposite loop direction | Failed, detail unavailable | 640 m | Run-past |
| `t6021_a_rerouted_balloon_reverses_at_mid_when_quicker` | Reroute the stored long lap through a quicker Mid reversal | Failed, detail unavailable | 640 m at First | Run-past in initial balloon |
| `t5467_run_on_end_stands_where_it_arrives` | Return run stands on C’s arrival platform, removal closes | Failed, detail unavailable | 20 m to switch, 140 m to end | Blueprint |
| `t5674_resplit_invariant_across_leg_flips` | Resplit stays stable across flips and unlink | Failed, detail unavailable | N/S about 1,000 m from junction, 3,000 m from bare end by x | Run-past? Includes lines ending on the split. Also blueprint. |
| `t5729_balloon_flag_stored_saved_and_migrated` | Keep and migrate balloon flag | Failed, detail unavailable | 640 m | Run-past in fixture |
| `t5426_tallinn_dead_end_trunk` | One candidate on the dead-end trunk | Failed, detail unavailable | Pu to J ≥670 m plus 1,000 m to end, less 100 m half platform | Run-past. Even J is outside reach. |
| `t5683_end_walk_after_tail_turn_walks_past_first_stop` | End walk starts behind First, excludes forward branch | Failed, detail unavailable | 640 m | Run-past in fixture |
| `t5695_run_end_turnaround_counted_once` | Count one tail turn in price, capacity and dwell | Failed, detail unavailable | 640 m | Run-past in remaining teardrop cases. Tallinn assertion location unknown. |
| `t5788_balloon_first_stop_stands_at_arrival` | First stands on the arrival platform | Failed, detail unavailable | 640 m in first case | Run-past in fixture |
| `t6027_a_change_of_ends_costs_what_the_train_stands` | 120 s more turnaround adds 240 s with Mid reversal | Failed, detail unavailable | 640 m at First | Run-past in fixture |
| `t6537_only_the_tail_uses_a_turnaround` | Only the tail stands a turnaround, other end dwells | Failed, detail unavailable | 640 m | Run-past |
| `t6544_end_loop_one_way_track` | One-way balloon runs, no second lap | Failed, detail unavailable | 640 m | Run-past in fixture |
| `t5415_existing_far_beats_new` | Keep existing crossover instead of laying a new one | Failed, detail unavailable | 30 m to switch, 240 m to end | Blueprint |
| `t6390_planned_double_turns_at_the_distant_bare_end` | Lay at distant bare end and leave B’s side empty | Failed, detail unavailable | 2,940 m to end, required crossover in last 450 m | Run-past. Explicitly requires the removed behavior on blueprint. |
| `t6400_load_routed_line_gets_the_edit_crossovers` | Load a previously routed line, preserve pins and compare edit crossovers | Failed, detail unavailable | 1,940 m to either switch | Run-past. Fixture asks router to price the old far route before loading. |
| `t6283_table_hops_match_the_router` | Hop table agrees with router to 0.001 s | Failed, detail unavailable | Unknown pair | Regression? Hop table may still price an unavailable turn. |
| `run_on_end_stand_faces_the_way_the_run_leaves` | Return stand faces the departure direction | Failed, detail unavailable | 20 m to switch, 140 m to end | Blueprint |
| `t6004_out_and_back_over_a_double_is_one_stroke` | Return on the double draws one stroke | Failed, detail unavailable | 20 m to switch, 140 m to end | Blueprint |
| `t5415_stub_turn_far_side_tail` | Use existing far-side stub and wrong-way tail | Failed, detail unavailable | 490 m to switch, 940 m to end | Run-past. Also unbuilt. |
| `t4863_far_side_fallback_routes_both_ends_continuously` | Continuous far-side fallback at both ends | Failed, detail unavailable | 290 and 330 m tails per fixture | Blueprint |
| `t4863_drawn_far_side_crossover_on_double_tail_honored_even_with_arrival_room` | Honor drawn crossover without laying another | Failed, detail unavailable | 340 m tail | Blueprint |
| `t4863_single_track_tail_stub_turns_without_arrival_crossover` | Use single tails without arrival crossovers | Failed, detail unavailable | 400 m from station node | Blueprint |
| `t5169_turnback_walks_past_branch_on_other_tracks` | Walk past the branch on unaffected slots and find both crossovers | Failed, detail unavailable | 310 m west tail, 440 m east tail | Blueprint? Verify which side failed. |
| `t5208_mid_corridor_terminus_distant_turnback_and_aggressive_short_turn` | C lays beyond D in one case and in tight gap in another | Failed, detail unavailable | D 130 m beyond C center, 10 or 30 m gaps, actual switch unknown | Blueprint? The first case expects a nearby switch beyond D. |
| `t6467_orphan_turnback_cleanup_rejoins_and_restores` | Orphan cleanup rejoins the host and undo restores it | Failed, detail unavailable | Stations 140 m apart, 540 and 1,600 m to ends, switch unknown | Blueprint? Check setup before attributing this to cleanup. |
| `t6348_unpinned_one_way_waits_for_the_return_side` | Wait for second passage at D on return | Failed, detail unavailable | D 130 m past C center, E 1,370 m past C center | Blueprint? Same C–D corridor as T-5208. Actual switch unknown. |
| `t6348_router_price_is_the_stored_price` | Candidate price equals stored route price | Failed, detail unavailable | D +130 m, E +1,370 m from C center | Blueprint? Same corridor. |
| `the_stretch_ends_in_a_plain_join_and_a_plain_one_way_piece_goes_double` | Rebuilt end retains station, relaid line runs and plain one-way track doubles | Failed, detail unavailable | 1,000 m from S0 center to west end, 120 m to new join | Regression? Rebuild changes track count at a station. Failed step unknown. |
| `t5348_passed_through_return_platform_and_reach_parity` | Return platform at D is reachable and click agrees | Failed, detail unavailable | D +130 m, E +1,370 m from C center | Blueprint? Same corridor. |
| `t5348_return_platform_gets_its_dwell` | D’s return platform gets dwell or end turnaround | Failed, detail unavailable | D +130 m, E +1,370 m from C center | Blueprint? Same corridor. |
| `t3952_turns_read_the_table` | Removing a turn in the table invalidates the route | Failed, detail unavailable | M to bare W 2,500 m from center | Run-past? Second case expressly needs W, which is off the stop list. |
| `t3565_click_order_never_matters` | Click order independent even when ending on a leg | Failed, detail unavailable | Leg center to bare end ≥3,000 m by x | Run-past? Intermediate line ends on a leg. |
| `t3565_drop_and_end_beside_a_leg` | Removing stops and ending beside a leg preserves service | Failed, detail unavailable | Leg center to bare end ≥3,000 m by x | Run-past? |
| `t3565_three_and_one_three_and_none` | Same line for three and one or three and zero leg stops | Failed, detail unavailable | Leg stops ≥2,500 m from bare ends by x | Run-past? Click order can create temporary leg ends. |
| `t3651_passing_tracks_click_order_never_matters` | Passing tracks keep order independent and each leg served once | Failed, detail unavailable | Leg stops ≥2,500 m from bare ends by x | Run-past? Check temporary leg ends. |
| `t3711_one_way_stop_at_a_two_way_platform` | One-way platform selection avoids zigzag and survives save | Failed, detail unavailable | Side platforms at x=3,000, ends at 0 and 6,000 | Regression? Through service should not need a distant end turn. Check intermediate clicks. |
| `t4748_leg_end_served_once_by_the_arriving_run` | Leg end served once on arrival, opposite leg served on return | Failed, detail unavailable | Leg center ≥3,000 m to bare end by x | Run-past. Fixture requires carrying on beyond the leg. |
| `t5009_wider_track_to_double_and_single` | Narrow to double or single, preserving stations and line through undo | Failed, detail unavailable | 1,400 m to each bare end in first case | Run-past. Auto off and blueprint single tails. |
| `built_past_a_headshunt_to_a_station_leaves_the_line_running` | After construction turn within reach or show broken | Failed, detail unavailable | 4,000 m past T, 10,000 m from M center | Regression. Both M and Br are track ends. The stored run has already reversed when it leaves them. |
| `t5970_add_exact_stop_after_beats_cheaper_slot` | Branch inserts after B despite a cheaper slot after First | Hung, no assertion printed | First tail 640 m, branch switch 340 m from First platform | Regression, likely a search that does not terminate. |

### Conflicts to resolve

T-3595 and `blueprint_past_a_headshunt_leaves_the_line_running` start with the same
`reversal_fixture_with(false)` and build from X at −3,000 to −4,000. Both serve M and Br.
T at 0 is not a stop. The blueprint guard passed, including the check that the line keeps
running and moves its turn off X. The revised station test failed. My read is that both
retain the distant reversal. M and Br themselves force a reversal, so the search leaves
without FRESH. The off-stop turn is then Bare. The 450 m check only applies while FRESH
is set. Extending it to all Bare reversals would change the protected case too. The
failure stage and actual turn coordinates remain unconfirmed.

For the hang I would inspect the new heap loop in `Network::end_reach` first. The test
sketch adds a branch and crossovers on an anchored stem. The step uses `hi - lo` from
the cuts and current piece length. If a trial split leaves a cut beyond the current
length even temporarily, that last part would have negative length in both directions.
Each traversal would improve the other node indefinitely. This is a hypothesis, with
no stack trace or evidence of such a cut yet. If all lengths are nonnegative, check
candidate retries in `Pass::propose_on` for repeated clashes. The ordinary search has
a settle cap and `lay_input` has a round limit.

The orchestrator requested no further edits to expectations or reruns before review,
and will stop the stuck process. No held-save comparison or WASM build was attempted.

## Before rerun 5

The last complete run predates the arrival and shunt fixes above. The filtered
planned-double test checks whether the far-side crossover now has a shunt.

| cause | count | what to do |
|---|---:|---|
| Shunt unavailable on planned or terminal track | 11 | Use the shunt walk on both. |
| One-way arrival turns beyond reach | 3 | Check the last approach in search and stored paths. |
| Scene geometry or partway reversal | 4 | Restore the tail and T-3952, move First, add the T-4811 crossover. |
| Old distant turns | 9 | Exercise drawn crossovers, slower calibration, through lines and leg removal. |

## Before rerun 6

The first arrival implementation counted a departure turn against both ends. General
shunt permission also changed single tails. The orchestrator confirmed the following
changes and the existing distinction between adding a stop and removing one.

| cause | count | what to do |
|---|---:|---|
| End reach charged twice or unrestricted shunts in ordinary route and pricing cases | 38 | Only bind bare arrivals, clear on passing own stop, restrict new legs to crossovers, price actual shunt in far_turn_run. |
| T-5415 effective seconds counted the whole tail | 1 | Use path_time for the shunt and retain 360 s. |
| Split order, leg ends, T-3711 | 7 | Retry after the shared fix, check fixed order NoWayBack, keep automatic leg checks. |
| T-5417 bridging impact | 3 | Recheck after restoring single-tail movement and correcting end ownership. |

## Before rerun 7

T-4748 still accepts a click. The search may have placed the new leg inside
the line. I added node pairs to the assertion message to check the actual route
alongside the other failures after the shunt and arrival changes.
