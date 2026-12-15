# Test survey, 2026-12-15: which tests cost reruns without catching bugs

Her question (12-15): "do we have too many tests?" Read-only survey by testsurvey; no code changed.

## Summary

1. sim/ has 2,497 Rust tests (2,153 under sim/src/track), about 82,000 lines inside test functions (helpers not counted).
2. Notes T-6004 to T-6634 hold 588 "Before rerun" sections in 142 task notes. 149 of them (25%) stopped on an existing test (one another task wrote); the other 439 stopped on the task's own new tests, its own code, compile errors or a diagnostic step.
3. Those 149 reruns carried about 560 existing-test failures: 368 churn (66%), 166 real bugs (30%), 26 timing, stale pack data or unclear (5%).
4. Counted by rerun: 88 were churn only (59%), 49 caught at least one real bug (33%), 12 other. Five design-sized events (T-6082, T-6342, T-6348, T-6559, T-6576) hold 108 of the 166 real-bug failures.
5. Churn is not spread over many tests. Only 140 existing tests are named in any rerun section, and none failed in more than 4 tasks. The cost sits in how test scenes are built and what they assert, not in the number of tests.
6. Churn by cause: scenes built by writing network records by hand, about 180 failures (T-6551 76, T-6583 41, T-6111/T-6146/T-6150 48); reading services before they settle, 50 (T-6460, T-6559); an expected number tied to a default, about 46 (fleet cap 18, the 90 s reversal cost 14, `merge_waits_are_at_the_join` 10); a rule changed on purpose, about 70; internal details such as byte arrays, row strides or a function's return value, about 20.
7. Proposed: delete 2 tests (`t4914_rebuild_keeps_converted_pairs`, `a_balloon_still_turns_at_its_end`, 60 lines), delete 1 more once a held save below level 73 is checked on load (`t6070_old_station_ends_keep_their_ramps_on_load`, 329 lines), rewrite about 20 tests or shared scene helpers, keep the rest.
8. What that would have saved: the 3 deletions about 3 of the 88 churn-only reruns. Laying scenes through the game's own edit calls and one settling reader target about 230 of the 368 churn failures; expected numbers worked out from their constant, about 46 more; no raw bytes or strides, about 20. Together roughly half of the 88 churn-only reruns. Rules changed on purpose will keep costing a rerun each; that rerun is where the change gets its ack.
9. No call removes the only check of a track-rules row. R85 is checked only by the t6414/t6433 spread tests, R2 only by `t4024_side_and_refusals`, R14 only by `trackplat_tests.rs`: all are "keep, rewrite the scene".
10. A side effect worth knowing: hand-written scenes invite fixing a failure by editing the scene, which hides a real change. T-6551 rerun 20 is that: the orchestrator restored 12 scene edits that had suppressed a fan, replaced approach tracks or forced a platform setting. A scene laid the game's way leaves nothing to tweak.

Not read: T-6544's own rerun notes live in its agent tree (.tw-trees), so its 25 failures and 3 real bugs from the brief are not in these counts.

## Top offenders and calls

"Reruns" counts Before-rerun sections where the test or group failed; "bugs" counts tasks where its failure was a real bug. Rows R.. are docs/track-rules.md. "Other cover" was found by reading the rule row's Check cell or the test code, not by name alone.

| # | test or group | file (sim/src/track/) | reruns, tasks | bugs | what it guards | other cover | call |
|---|---|---|---|---|---|---|---|
| 1 | Hand-written scene helpers: `four_tracks`, `triple`, `east_pair`, `quad_stations`, `quad`, `edge_with`, `random_op`, `wide_keys`, conns_tests `lay`, the 16-track scene in `t4024` | trackdraw, trackplat, plats, bundle_ways, tests.rs, capacity/tests, conns, addtrack | about 15 reruns; T-6150, T-6551, T-6583 (130+ failures) | 0 | app track rows (t4034, t4814), waypoint track (on_a_pair), R14 stations on tracks, flat crossing per track, R2 | none needed: the tests stay | Rewrite each helper to lay track with `add_route` plus `set_tracks_way` / `set_parts_tracks` / `add_track`, the calls the toolbar uses. `lay_piece` still takes hand-built records (it only checks kept keys); 31 raw writes remain marked `// T-6583:` in 19 files, plus 41 `Op::Edge` and 25 `Tracks::from_recs` in test files. `from_old_save` only for a real old shape |
| 2 | Single-track termini given a raw `st.one` | trackplat_tests, vias_tests (`stop_twice_*`, `two_way_single_track_*`), nudge/tests `a_master_save_with_held_rows_opens_here` | 4 reruns, T-6551 (17 failures) | 0 | stops at a one-platform terminus | the tests themselves | Rewrite: place the station with `add_station_as` on laid track instead of setting `one` |
| 3 | `bench::synth` (random network, 11 tests: capacity `incremental_equals_global` and others, invariants_tests, slot_tests, tests.rs) | bench.rs | 2 reruns, T-6551 (22 failures) | 1 (T-6576, I3 in `incremental_equals_global`) | capacity incremental = global, invariants on a big random world | none | Keep. Already fixed: synth now stores joins with `store_joins_ops`. It is the one generator that has to follow every change to how joins are stored |
| 4 | Services read straight after a stop or route edit (44 tests in 15 files) | many | 1 rerun, T-6460 (44), plus T-6559 (5) | 0 | service rows, tph, saves | n/a | Done (165 `settle_owed()` calls now). Rewrite into one test reader that settles first, so the next change to when services update touches one helper, not 15 files |
| 5 | Scenes that relied on hidden junction switches: vias `single_bypass_line`, trackflip `scene` / `scene_with_crossovers`, `diamond`, `teardrop`, `compact`, route_tests scene | vias, trackflip, diamond, turn, route_tests | 13 reruns; T-6111, T-6146, T-6150 | 0 from the scenes | R13 (no hidden cross-rank switches) | R13 lists 20 tests | Rewritten already. Further: lay them with auto crossovers on, as the game does, instead of hand-picked crossover coordinates (T-6111 spent 4 reruns placing one crossover for t5121) |
| 6 | Loop scenes sized by hand: `barbell`, `teardrop_west`, `balloon_fixture`, `barbell_stem` | stop_pass, turn, tests.rs, derived_route_tests | 4 reruns; T-6021, T-6027 (18 failures) | 0 | balloons and loops turning where expected | E9 rows name whole files | Rewrite: size each loop from the reversal cost constant (going round must beat reversing by a stated margin), not a fixed km |
| 7 | `edit_scans_real_nyc` | wasm/scan_tests.rs | 6 reruns, 4 tasks (T-6088, T-6123, T-6251, T-6283) | 0 | no whole-world scan runs in a loop per edit, on the real NYC save | none (edit_bench is a bench, not a test) | Keep. Its wall-clock limit (2 of the 6 reruns) is already gone; the count budgets failing on purpose is its job, reset by the rule at its top |
| 8 | `merge_waits_are_at_the_join` | tests.rs | 10 reruns, T-6118 | 0 | the merge resource sits at the join, is marked from 75%, flyover keeps it | none (only test of wire kind 12) | Rewrite: keep the place, owners and marking checks; work out rho and the Kingman mix from the lines' actual tph instead of asserting exactly 3600/320 |
| 9 | `t5009_wider_track_to_double_and_single` | wasm/rebuild_tests.rs | 7 reruns; T-6017, T-6551, T-6583 | 2 (T-6017, T-6551 twice) | 3+ tracks cut to double or single keeps stations and lines | `t5220_track_count_edits_beyond_two` | Keep; rewrite its scene (raw write at line 890) |
| 10 | `t5121_s4_non_adjacent_crossover_conflicts_only_crossed_slot` | wasm/diamond_tests.rs | 6 reruns; T-6111, T-6604 | 1 (T-6604) | a crossover conflicts only with the slot it crosses | none found | Keep; rewrite the scene (row 5) |
| 11 | `t6013_circle_on_turned_exact_line_picks_its_leg` | wasm/exact_tests.rs | 6 reruns; T-6111, T-6348 | 2 | platform circles on a turned exact line | R71 `t6013_circle_on_ring` (other half) | Keep |
| 12 | `t4914_rebuild_keeps_converted_pairs` | wasm/conns_tests.rs | 3 reruns; T-6146, T-6150, T-6551 | 0 alone (T-6146's bug also failed the two double_tests) | a rebuilt branch keeps only its own pairs | double_tests `a_one_way_join_keeps_the_main_double_a_two_way_one_does_not`, `built_double_track_rebuilds_as_single_for_free` (both rebuild through rebuild.rs), I6 | **Delete.** Each failure was an edit to its expected `mates` list, an internal detail. Fault to plant: remove `net.keep_on_track(p, &ends, &mut new_conns);` at wasm/rebuild.rs:758; both double_tests should fail on I6, as they did in T-6146 rerun 4 |
| 13 | `a_balloon_still_turns_at_its_end` | wasm/loop_way_tests.rs | 1 rerun, T-6021 | 0 | a balloon runs one way and its only terminus is the stem end | tests.rs `a_balloon_turns_back_at_its_first_stop`: same fixture, same stops, asserts `one_way`, the Terminus at A and none at K | **Delete** (duplicate). Fault to plant: in net/cycle.rs:46 change `(d.one_way \|\| d.balloon())` to `d.one_way`; `a_balloon_turns_back_at_its_first_stop` should fail on `ls.one_way` |
| 14 | `t6070_old_station_ends_keep_their_ramps_on_load` | wasm/spread_tests.rs | 6 reruns; T-6170, T-6501, T-6518, T-6576 | 1 (T-6170 rerun 2) | an old save's station ends keep their ramps on load | R8 also names `t6578_a_lengthen_keeps_the_gap`, `t6578_side_by_side_delete_takes_off_only_its_push`, `t6115_*`, `t6554_*`; held saves | **Delete once** held-saves.mjs (or a Rust check) loads a save below `ENDS_LEVEL` 73 and checks its rails: the test builds "old saves" by rewinding a world laid today, which her 12-14 rule rules out. Fault to plant: in world/load.rs:211 loop over `LaidEnds::of(&all)` only (drop the unpushed-first pass); the held-save check must fail. If nothing fails, keep it and move its cases onto a held level-41 save (game day 212 or 324) |
| 15 | `stop_twice_stop_insert_keeps_waypoint_on_second_occurrence` | wasm/vias_tests.rs | 4 reruns; T-6017, T-6040, T-6551 | 3 | a waypoint stays on the second A to B hop through stop edits | `stop_twice_line_binds_waypoint_to_exact_hop_occurrence` (other half) | Keep; scene fix in row 2 |
| 16 | `t6022_one_way_by_track_loop_with_forward_via_stays_running`, `t6022_runs_once_moves_or_refuses_return_via` | wasm/vias_tests.rs | 6 reruns, T-6146 | 0 | R25 waypoints in order on their own track | R25 also names `t6022_unreachable_waypoint_breaks_line`, `t6040_route_cycle_blocks_wrong_way_via_loop` | Keep (half of R25); rewrite the scene through the game's calls (rerun 5 and 6 fought `NodeHeading` with hand coordinates) |
| 17 | `t6030_open_loop_keeps_return_pins` | wasm/turn_tests.rs | 3 reruns, T-6111 | 0 | R48 opening a turned exact loop keeps return pins | R48 names `t6017_exact_station_click_pins_and_breaks`, `t6017_exact_loop_turn_keeps_return_pins` | Rewrite the `teardrop` scene (row 5); keep |
| 18 | `stop_tiers_follow_the_line_tool` | wasm/tests/route_tests.rs | 4 reruns, T-6111 | 0 | E25 stop marker tiers come from the line tool | E25 names `t6283_hover_leaves_out_the_reorder` | Rewrite the scene with auto crossovers on; keep |
| 19 | `t4796_four_track_aabb_anchor_becomes_six_tracks` | overtake/tests.rs | 3 reruns; T-6017, T-6150 | 2 | a 4-track A A B B station takes passing tracks, local moves out | `passing_tracks_price`, `joint_station_with_uneven_layouts_refused_passing_tracks` (other cases) | Keep |
| 20 | `t5220_track_count_edits_beyond_two` | wasm/rebuild_tests.rs | 4 reruns; T-6551, T-6554 | 1 (master's fake fan hid a `fewer_gone` bug) | 2-4-6-4-1 track-count edits keep lines | `t5009` | Keep |
| 21 | `t3711_one_way_stop_at_a_two_way_platform` | wasm/oneleg_tests.rs | 2 reruns; T-6023, T-6029 | 1 | one-way stop at a two-way platform | E23, R50 rows | Keep |
| 22 | `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks` | wasm/plats_tests.rs | 4 reruns; T-6019, T-6150 x2, T-6551 | 0 | a clicked platform is never silently swapped | R67 `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`; `t5545` hands its reachable case to t5199 | Rewrite: its `quad_stations` scene writes records by hand; its own comment says it should move to `scenes::straight(4, ..)` with `set_tracks_way` (T-5806) |
| 23 | `t4772_lines_keep_their_platforms_at_an_aa_station`, `t4772_a_loop_from_an_aa_anchor_closes_on_its_own_platform` | trackflip, plats | 4 reruns; T-6111, T-6150, T-6551 | 0 | lines keep their platform at an A A station | none found | Rewrite the scenes (rows 1, 5) |
| 24 | `a_flat_crossing_is_held_per_track_on_a_wide_piece` | capacity/tests.rs | 4 reruns; T-6150, T-6551 | 0 | a flat crossing holds one resource per track | R10 tests cover crossing shape, not capacity | Rewrite: `wide_keys` rewrites records by hand |
| 25 | `convert()` return and unconverted-end asserts: `t4826_*` (3), vias x4, `t4775_*`, `t4932_*`, `t4067_*` | conns, vias, bundle_ways, passloop, connect | 5 reruns; T-6111, T-6551 | T-6551 found 2 real bugs in `t4932` (dead pairs) | old joints convert without changing moves | held saves for old joints | Rewrite: assert the moves and pairs, never `convert()`'s return value; keep old-joint shapes behind `from_old_save` |
| 26 | Fixed byte arrays and row strides: `t4910_legacy_lpf1_*`, `t5170_stored_spreads_lss1_*`, t1071 `a_count_change_*`, `weekend_counts_*`, `t5600_*`, `t6080_reversed_double_keeps_its_way` | save/tests, t1071_tests, exact_tests | 6 reruns; T-6013, T-6082, T-6299 x2, T-6340, T-6551 | 0 | old formats decode; saves keep eras | the tests themselves | Rewrite: compare decoded values and `encode(decode(x)) == x`, not byte counts; one shared reader for `line_platforms` rows (test files hold 108 `chunks(7)` / `chunks(6)` calls, many of them parsing these rows by position; T-6013 and T-6082 each lost a rerun to a moved column) |
| 27 | Raw run-record equality: `t5244_stage2_*`, `t5545_*`, `t5668_*`, `t6551_old_save_0502_*` | exact, stop_edit, impact, conns | 4 reruns; T-6030, T-6122, T-6551 | 0 | shared ends, loaded rings | R22, E26 rows | Rewrite: compare station, platform and pin through a reader, not `RunStop` or `PathEntry` structs |
| 28 | Spread push checks: `t6414_*` x3, `t6433_*`, `t6183_*`, `t6197_*`, `t5880_*`, `t5230_*`, `t5399_*`, `t5127_*`, `t6395_*`, `t6121_*` | wasm/spread_tests.rs, offset_tests | about 8 reruns; T-6121, T-6478, T-6501, T-6576, T-6583 (about 25 failures) | 0 | R85, R59, R66, R87, R6, R8 | R85 is checked only by these | Keep (only check of R85). T-6501 moved most to `assert_rails_kept`; finish it: no assert on raw `Push` fields or `assert_refresh_matches` |
| 29 | Fleet cap expectations (about 17 unnamed tests, T-6412 cause tables) | many | 3 reruns, T-6412 (+1 in T-6336) | 1 (quote priced before the edit) | train counts | `assert_mended_trains` | Rewrite: expect counts through the cap helper, not literal train numbers |
| 30 | Expected numbers tied to one constant: `without_room_for_a_ramp`, `close_crossings_islands_and_banks_build` (ramp floor), `t5596_*` (sample step vs ramp slope), `t5208_*` (reuse cap), `an_auto_stop_stands_at_the_complex_station_serving_its_way` (0.01 s tie-break) | ramp, water_gap, offset, crossover, runs_tests | 5 reruns; T-6017, T-6124, T-6484, T-6571 | 0 | ramps, turnbacks, stand-in stops | the tests themselves | Rewrite: place the scene relative to the constant (`ramp floor + shore - 10 m`), never a hand-picked metre |
| 31 | Stop-order fixtures: `t3565_*`, `t3651_*`, `t3672_*`, `t6043_*`, `t5685_click_path_is_the_commit`, `passed_stations_and_stop_passed_allow_stopping_twice` | oneleg, stop_edit, stop_order | about 6 reruns; T-6073, T-6283, T-6348, T-6400 | T-6348 (price walk disagreement), T-6122 (`t5685`) | stop order, click equals hover | R22, D4, R36, R77 rows | Keep; T-6283 already builds their scenes with ordering off |
| 32 | Timing and noise: `a_long_route_bridges_each_river_on_its_own`, `trips_per_destination_hold_at_any_sample_count` | bridge_tests, demand/everyday/tests | 2 reruns | 0 | bridges over every river; trip shares hold at any sample count | n/a | Keep. The bridge one is "unclear" in T-6501 (2.3 s under load, it has no time check of its own); the trips one was fixed with 4000 draws |
| 33 | Real-save checks: `t6111_her_day105_crossover_nodes`, `t5531_real_saves_hold_invariants`, `t5414_option_a_real_saves` | wasm/mend_tests.rs | 5 reruns | 3 | her saves load clean | held-saves.mjs | Keep: these caught bugs no unit scene did |

## Every existing test named in a rerun section

B real bug caught, C churn (setup, default, old rule changed on purpose, internal detail), U unclear in the section's own words, T timing, noise or data. Sections that name tests only by task id (`t5199`, "T-4940") or by count are not in this list; they are in the counts above. The task's own new tests are left out.

| test | file (under sim/src/track) | task and verdict |
|---|---|---|
| `edit_scans_real_nyc` | wasm/scan_tests.rs | T-6088 T, T-6123 C, T-6251 T, T-6283 C |
| `t4914_rebuild_keeps_converted_pairs` | wasm/conns_tests.rs | T-6146 B, T-6150 C, T-6551 C |
| `t5009_wider_track_to_double_and_single` | wasm/rebuild_tests.rs | T-6017 B, T-6551 B, T-6583 C |
| `a_loop_that_only_goes_out_and_back_ends_where_it_turns` | wasm/stop_edit_tests.rs | T-6021 C, T-6027 C |
| `a_loop_whose_way_back_runs_past_its_stops_stops_there_too` | wasm/stop_pass_tests.rs | T-6027 C, T-6122 B |
| `stop_twice_stop_insert_keeps_waypoint_on_second_occurrence` | wasm/vias_tests.rs | T-6017 B, T-6040 B |
| `t3711_one_way_stop_at_a_two_way_platform` | wasm/oneleg_tests.rs | T-6023 B, T-6029 C |
| `t4024_side_and_refusals` | wasm/addtrack_tests.rs | T-6551 C, T-6583 C |
| `t4796_four_track_aabb_anchor_becomes_six_tracks` | overtake/tests.rs | T-6017 B, T-6150 B |
| `t5121_s4_non_adjacent_crossover_conflicts_only_crossed_slot` | wasm/diamond_tests.rs | T-6111 C, T-6604 B |
| `t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks` | wasm/plats_tests.rs | T-6019 C, T-6150 C |
| `t5220_track_count_edits_beyond_two` | wasm/rebuild_tests.rs | T-6551 B, T-6554 C |
| `t5230_spread_quad_extend_and_outer_delete_preserve_positions` | wasm/offset_tests.rs | T-6501 C, T-6583 C |
| `t5685_click_path_is_the_commit` | wasm/stop_edit_tests.rs | T-6073 C, T-6122 B |
| `t6013_circle_on_turned_exact_line_picks_its_leg` | wasm/exact_tests.rs | T-6111 B, T-6348 B |
| `a_balloon_still_turns_at_its_end` | wasm/loop_way_tests.rs | T-6021 C |
| `a_balloon_turns_back_at_its_first_stop` | tests.rs | T-6021 C |
| `a_count_change_with_a_lead_takes_effect_then_and_saves_with_its_eras` | wasm/t1071_tests.rs | T-6340 C |
| `a_joint_that_cannot_be_merged_says_so` | wasm/tests/platform_tests.rs | T-6067 B |
| `a_long_route_bridges_each_river_on_its_own` | wasm/bridge_tests.rs | T-6501 T |
| `a_loop_past_the_end_stop_turns_at_the_end_stop` | wasm/turn_tests.rs | T-6027 C |
| `a_neighbour_given_a_second_track_moves_the_station_price_in_the_kept_totals` | wasm/passloop_tests.rs | T-6111 B |
| `a_one_way_circle_goes_round_once_with_every_train` | tests.rs | T-6205 B |
| `a_one_way_join_keeps_the_main_double_a_two_way_one_does_not` | wasm/double_tests.rs | T-6146 B |
| `a_one_way_loops_return_run_reads_nothing` | wasm/t4116_tests.rs | T-6122 C |
| `a_slower_end_loop_is_not_offered` | wasm/turn_tests.rs | T-6120 B |
| `a_station_removed_beside_another_moves_its_kept_price` | wasm/passloop_tests.rs | T-6111 B |
| `a_stop_with_no_way_back_says_so` | wasm/oneway_tests.rs | T-6024 B |
| `a_terminus_past_a_one_way_loop_goes_as_its_stop_would` | wasm/oneway_tests.rs | T-6348 B |
| `an_auto_stop_stands_at_the_complex_station_serving_its_way` | runs_tests.rs | T-6017 C |
| `both_ends_turn` | wasm/turn_tests.rs | T-6021 C |
| `built_double_track_rebuilds_as_single_for_free` | wasm/double_tests.rs | T-6146 B |
| `close_crossings_islands_and_banks_build` | wasm/water_gap_tests.rs | T-6484 C |
| `incremental_equals_global` | capacity/tests.rs | T-6576 B |
| `joint_station_with_uneven_layouts_refused_passing_tracks` | overtake/tests.rs | T-6082 C |
| `merge_waits_are_at_the_join` | tests.rs | T-6118 C |
| `one_way_passaround_via_keeps_straight_return_on_linear_and_loop_lines` | wasm/vias_tests.rs | T-6027 C |
| `one_way_single_track_has_double_tracks_capacity_per_direction` | wasm/oneway_tests.rs | T-6118 C |
| `passed_stations_and_stop_passed_allow_stopping_twice` | wasm/stop_order_tests.rs | T-6283 C |
| `passing_tracks_price` | overtake/tests.rs | T-6554 B |
| `quad_drawn_through_points_carries_both_pairs_on` | wasm/tests/quad_tests.rs | T-6111 B |
| `stop_tiers_follow_the_line_tool` | wasm/tests/route_tests.rs | T-6111 C |
| `t3164_one_way_pieces_no_train_can_use` | wasm/lanes_tests.rs | T-6146 C |
| `t3344_which_track_a_single_joins_at_a_double` | wasm/lanes_tests.rs | T-6080 C |
| `t3565_click_order_never_matters` | wasm/oneleg_tests.rs | T-6348 B |
| `t3565_three_and_one_three_and_none` | wasm/oneleg_tests.rs | T-6348 B |
| `t3651_passing_tracks_click_order_never_matters` | wasm/oneleg_tests.rs | T-6348 B |
| `t3651_side_platforms_beside_passing_tracks` | wasm/oneleg_tests.rs | T-6400 C |
| `t3955_single_from_a_loose_end` | wasm/snapshot.rs | T-6098 C |
| `t4033_relaid_tracks_keep_their_lines` | wasm/trackpaths_tests.rs | T-6583 C |
| `t4036_loop_tools_and_related_at_anchor_as_split` | derived_route_tests.rs | T-6021 C |
| `t4037_turn_at_middle_anchor_as_split` | derived_route_tests.rs | T-6283 C |
| `t4038_one_track_reversed_its_lines_moved_and_undone` | wasm/trackflip_tests.rs | T-6146 C |
| `t4038_own_ways_survive_a_save_and_load` | wasm/trackflip_tests.rs | T-6146 C |
| `t4715_staggered_tram_stops_y_branch_and_straight` | wasm/perdir_tests.rs | T-6021 C |
| `t4772_lines_keep_their_platforms_at_an_aa_station` | wasm/trackflip_tests.rs | T-6111 C |
| `t4797_one_track_of_four_removed_a_station_keeps_the_rest` | wasm/trackflip_tests.rs | T-6583 C |
| `t4826_converting_a_node_keeps_its_moves` | wasm/conns_tests.rs | T-6551 C |
| `t4826_pairs_survive_a_frame_conversion` | wasm/conns_tests.rs | T-6551 C |
| `t4826_unjoin_reads_each_joint_by_its_own_ends` | wasm/conns_tests.rs | T-6111 C |
| `t4870_removal_spans_are_what_goes` | wasm/anchor_tests.rs | T-6583 C |
| `t4897_asymmetric_exact_runs_save_copy_and_switch` | wasm/exact_tests.rs | T-6111 C |
| `t4913_drawing_at_an_old_junction_keeps_its_moves` | wasm/conns_tests.rs | T-6146 C |
| `t4914_oneway_moves_single_pair_at_converted_junction` | wasm/conns_tests.rs | T-6146 C |
| `t4941_add_and_remove_track_preserve_island_faces_and_spread` | wasm/spread_tests.rs | T-6554 C |
| `t5041_removing_track_at_double_track_anchor_keeps_passing_place` | wasm/trackflip_tests.rs | T-6583 C |
| `t5041_removing_track_from_three_platform_station_keeps_other_two` | wasm/trackflip_tests.rs | T-6583 C |
| `t5066_delete_blueprint_track_keeps_built_face0_platform_across_reload` | wasm/station_join_tests.rs | T-6583 C |
| `t5113_ts_wasm_stride_and_price_parity` | wasm/snapshot.rs | T-6264 C |
| `t5127_extending_past_dead_end_island_station_keeps_station_s` | wasm/spread_tests.rs | T-6501 C |
| `t5169_turnback_walks_past_branch_on_other_tracks` | wasm/crossover_tests.rs | T-6604 B |
| `t5170_edits_never_respread_a_neighbour` | wasm/spread_tests.rs | T-6414 U |
| `t5170_passing_tracks_spread_room_computes_new_spread_and_skips_tight_station` | wasm/spread_tests.rs | T-6554 C |
| `t5208_aggressive_turnback_fits_tight_and_near_crossing` | wasm/crossover_tests.rs | T-6124 C |
| `t5244_interior_return_side_ones_never_forces_outbound_run` | wasm/plats_tests.rs | T-6583 C |
| `t5244_stage2_lxs2_roundtrip_legacy_derivation_and_malformed` | wasm/exact_tests.rs | T-6030 C |
| `t5249_remove_platform_with_stopping_lines` | wasm/exact_tests.rs | T-6029 B |
| `t5280_long_line_stop_tiers_and_platform_reach_match` | wasm/plats_tests.rs | T-6583 C |
| `t5343_taper_placed_track_spacing_to_existing_rails` | wasm/offset_tests.rs | T-6583 C |
| `t5350_terminal_upgrade_two_way_scissors_and_both_platforms_invariant` | wasm/crossover_tests.rs | T-6200 B |
| `t5356_relaxing_bundle_track_to_twoway_does_not_warn` | wasm/oneway_tests.rs | T-6551 U |
| `t5399_spread_double_to_spread_double_invariant` | wasm/offset_tests.rs | T-6501 C |
| `t5400_clicked_track_anchor_invariant` | wasm/offset_tests.rs | T-6114 B |
| `t5401_immutable_existing_rails_invariant` | wasm/offset_tests.rs | T-6478 C |
| `t5414_option_a_real_saves` | wasm/mend_tests.rs | T-6122 U |
| `t5416_exact_clicks_from_zero_stops_as_the_app_reads_them` | runs_tests.rs | T-6030 B |
| `t5418_station_loop_meets_double` | wasm/lanes_tests.rs | T-6067 C |
| `t5424_two_way_piece_free` | wasm/wrongway_tests.rs | T-6124 C |
| `t5427_overfull_joint_is_not_joinable` | wasm/offset_tests.rs | T-6583 C |
| `t5431_move_home_end_platform_to_another_track` | wasm/platpic_tests.rs | T-6583 C |
| `t5447_tracks_off_any_run_of_any_kind_start_on_their_rails` | wasm/offset_tests.rs | T-6114 B |
| `t5462_terminal_overlapping_x_scissors` | wasm/crossover_tests.rs | T-6200 B |
| `t5474_set_records_are_stored_as_given` | wasm/offset_tests.rs | T-6583 C |
| `t5481_home_station_carried_by_split_join_and_relay` | save/tests.rs | T-6583 C |
| `t5531_real_saves_hold_invariants` | wasm/mend_tests.rs | T-6114 B |
| `t5545_open_line_end_is_one_stop_on_removal_and_click` | wasm/stop_edit_tests.rs | T-6030 C |
| `t5583_exact_line_off_path_stays` | world/impact_tests.rs | T-6017 C |
| `t5596_lengthened_loop_meets_at_its_new_ends_and_runs_on_unbroken` | wasm/offset_tests.rs | T-6571 C |
| `t5600_cutting_pieces_at_a_node_station_never_turns_it` | save/tests.rs | T-6013 C |
| `t5665_asymmetric_reads_stored_runs_without_line_back` | wasm/exact_tests.rs | T-6111 C |
| `t5666_teardrop_lap_one_goes_the_other_way_around` | net/cycle_tests.rs | T-6122 B |
| `t5666_teardrop_laps_share_their_turnback` | net/cycle_tests.rs | T-6122 B |
| `t5668_ring_without_partner_return_loaded_with_none_and_stale_lap1_loads_broken` | world/impact_tests.rs | T-6122 C |
| `t5672_stand_at_unifies_router_settle_and_cost` | net/cycle_tests.rs | T-6348 B |
| `t5682_loop_marker_parity_on_teardrop_tail` | wasm/turn_tests.rs | T-6027 B |
| `t5695_run_end_turnaround_counted_once` | wasm/balloon_tests.rs | T-6537 C |
| `t5749_nudged_auto_corner_keeps_speed_at_lower_design_speed` | wasm/t1898_tests.rs | T-6111 C |
| `t5770_platform_way_2_to_3_track_single_platform_follows_far_offset` | wasm/polylines_tests.rs | T-6583 C |
| `t5789_platform_continues_matches_r41_and_r42` | wasm/tests/platform_tests.rs | T-6583 C |
| `t5861_a_station_given_its_track_back_keeps_its_stops` | wasm/platpic_tests.rs | T-6081 B |
| `t5866_tap_on_free_sister_node_swaps_stop` | wasm/stand_in_tests.rs | T-6023 B |
| `t5880_station_past_extension_keeps_rails_joined` | wasm/spread_tests.rs | T-6501 C |
| `t5971_platform_click_past_end_keeps_old_end_both_ways` | wasm/exact_tests.rs | T-6019 C |
| `t6022_one_way_by_track_loop_with_forward_via_stays_running` | wasm/vias_tests.rs | T-6146 C |
| `t6022_runs_once_moves_or_refuses_return_via` | wasm/vias_tests.rs | T-6146 C |
| `t6030_open_loop_keeps_return_pins` | wasm/turn_tests.rs | T-6111 C |
| `t6069_two_way_track_takes_its_neighbours_way` | wasm/oneway_tests.rs | T-6135 C |
| `t6080_a_level12_save_runs_as_it_did` | wasm/bundle_ways_tests.rs | T-6082 C |
| `t6080_carried_ways_continuations_splits_branches_and_single` | wasm/bundle_ways_tests.rs | T-6189 C |
| `t6080_reversed_double_keeps_its_way` | wasm/exact_tests.rs | T-6082 C |
| `t6081_a_quad_into_a_junction_pairs_one_to_one` | wasm/lane_preview_tests.rs | T-6080 C |
| `t6081_opposite_ways_join_shows_unusable_badge` | wasm/lane_preview_tests.rs | T-6080 C |
| `t6081_quad_rejoins_loose_ends_one_to_one` | wasm/lane_preview_tests.rs | T-6080 C |
| `t6111_her_day105_crossover_nodes` | wasm/mend_tests.rs | T-6070 B |
| `t6121_a_branch_starts_where_clicked_on_a_station_curve` | wasm/spread_tests.rs | T-6478 C |
| `t6150_a_double_off_a_grouped_quad_meets_one_track_each` | wasm/conns_tests.rs | T-6189 C |
| `t6183_fewer_tracks_carry_on_off_a_quad_end_past_a_station` | wasm/spread_tests.rs | T-6501 C |
| `t6197_fewer_tracks_carry_on_off_a_station_end_either_way` | wasm/spread_tests.rs | T-6501 C |
| `t6299_old_save_end_without_room_runs` | wasm/mend_tests.rs | T-6400 C |
| `t6395_carrying_on_into_a_platform_just_past_a_station_says_why` | wasm/spread_tests.rs | T-6501 C |
| `t6414_a_station_holds_to_the_parting_without_slowing` | wasm/spread_tests.rs | T-6501 C |
| `t6414_an_outer_track_ending_leaves_the_inner_held` | wasm/spread_tests.rs | T-6501 C |
| `t6414_tracks_parting_right_past_platforms_stay_apart` | wasm/spread_tests.rs | T-6501 C |
| `t6433_a_later_station_keeps_the_hold_through_it` | wasm/spread_tests.rs | T-6501 C |
| `t6443_tracks_between_two_stations_curve_in_all_or_none` | wasm/spread_tests.rs | T-6583 C |
| `t6554_wide_spaced_track_keeps_pitch_and_clears_platform` | wasm/spread_tests.rs | T-6583 C |
| `trips_per_destination_hold_at_any_sample_count` | sim/src/demand/everyday/tests.rs | T-6031 T |
| `weekend_counts_equal_to_the_weekdays_settle_nothing_more` | wasm/t1071_tests.rs | T-6340 C |
| `whole_line_counts_survive_route_changes_save_and_undo` | tests.rs | T-6348 C |
| `without_room_for_a_ramp` | wasm/ramp_tests.rs | T-6484 C |

## Method

- Sections: every `## Before rerun` heading in trainworld/notes/T-6NNN.md (142 files, 588 sections; notes/archive has no T-6 notes). The brief's 596 in 150 notes likely counted a wider set; the shares here would not move much.
- Tests: every `#[test]` function under sim/src (2,497), with its file and length.
- An "existing test" is a test function named in a section that is not the task's own: a `t<task>_` prefix equal to the note's task is left out, and so are six tests `git log -S` shows were added by the task that failed them (T-6441, T-6460, T-6480, T-6515, T-6525, T-6569). Mentions that were not failures (a test that passed, one used as a pattern, a cleanup) are left out by hand.
- Sections that name no test function were read when they gave a count or a cause table, or mentioned another task's tests (37 such sections); their failures are in the counts but not in the per-test list.
- Verdicts use the section's own words. Real bug: the section names a production fault that the failure exposed and that was fixed in code or made the change be reverted (including the task's own fresh mistake, since the old test is what caught it). Churn: the fix was to a test's setup, to an expected value after an approved rule change, or to an assert on an internal detail. Unclear where the section did not settle it. Counts from cause tables are taken as written; where one failure appears across several reruns it is counted once per rerun in the rerun counts and once in the failure counts.
- Rule rows: each docs/track-rules.md row's Check cell parsed for test names, `tNNNN` prefixes and whole test files.
- Limits: counts are hand-classified and good to about 10%. T-6544's rerun notes are in its agent tree and were not opened.
- Scratch scripts and extracts (outside the repo, may be cleared): C:\Users\anita\AppData\Local\Temp\claude\s\469365892980\scratchpad\testsurvey\ (extract.py, flagged.txt, sec_flags.txt).
