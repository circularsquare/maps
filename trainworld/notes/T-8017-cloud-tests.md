# T-8017: the full Rust tests, run in the cloud (2026-12-28)

Commit tested: 218361619f419dac0af64823e4927fd7b5ef884f (`tw/t8017`), in a clone of its own, nothing changed in it.
rustc 1.99.0, Linux, 4 threads. The commands are the ones `agent_cargo.py test --full` gives cargo
(`cargo test --profile agent --lib`, then with `--features demand`); the script itself was not used.

| Run | Passed | Failed | Ignored |
| --- | --- | --- | --- |
| Plain | 1433 | 1 | 42 |
| With demand | 1767 | 1 | 59 |

## The one failure, the same in both runs, and not T-8017's

`track::wasm::tests::answer_tests::t6565_drawn_crossover_on_running_line_owes_nothing`, answer_tests.rs:1215,
`assert_eq!(a.line_summary(l_a), twin.line_summary(l_t))`: a drawn crossover's line against its split twin.
Got (left) 1194.2407028389177, expected (right) 1194.2407028389175, three times each; every other number is equal.
Run alone on master 8861523a it fails at the same line with the same two numbers. The gap is the last digit of the sum,
so the test wants a tolerance or the lengths summed in one order; whether it passes on Windows I can't tell from here.

## Not run: the cloud lacks their data or saves

Passed without testing anything, since data/packs is not here (11, demand run only):
`far_explorer_and_bubble_trips_are_the_corridors`, `a_streamed_pass_is_the_pass_to_the_bit`,
`a_window_keeps_its_pairs_trips`, `eachway_with_its_curves_is_eachway`, `far_chunk_pairs_keep_each_place_pairs_trips`,
`fare_factors_weigh_trips_by_their_origin`, `sampled_pairs_keep_each_zones_trips_with_each_place`,
`sampled_selection_rail_stays_within_trips`, `t1760_window_express_estimate`,
`the_explorer_counts_commutes_as_the_selection`, `the_window_keeps_every_trip`.

Likewise `t7617_her_helsinki_strokes` (both runs): the Helsinki day 308 save is not here.

Marked ignored, both runs (42): `write_track_specs`, `t309_real_save_runs_as_before`, `limits_on_the_real_save`,
`update_on_the_real_save`, `real_save_figures`, `her_s1_stop_clicks_respected`, `real_save_shared_stretches`,
`t6179_day324_loads_in_time`, `t6098_bastioni_last_stop_round_trips`, `t6118_her_single_used_one_way`,
`t6141_her_tallinn_badges`, `t6299_old_save_end_without_room_runs`, `t6416_her_niigata_parallel_tracks_cross_nothing`,
`t6431_boblovespi_joins_meet`, `t6518_held_saves_keep_station_pushes`, `t6551_her_berlin_save_node1`,
`t6592_real_saves_two_track_strokes`, `t6825_her_berlin_end_at_turn`, `t6973_her_leeds_regent_st_on_both_tracks`,
`t7155_her_tashkent_line2_loads_joined`, `t7181_weik_one_way_marks_survive_play`, `t7261_her_sao_paulo_hairpin`,
`t7350b_singapore_split_lines_run`, `places_nyc_px_steps_and_single_owner`, `places_nyc_table_closes_every_joint`,
`places_nyc_woodside_is_one_bundle_until_it_opens`, `places_real_save_route_joints_against_the_angle_rule`,
`places_real_save_settled_lines_dont_overlap`, `places_real_save_traffic_covers_less_in_its_own_slots`,
`places_real_save_zoomed_out_lines_keep_their_slots`, `places_warsaw_line_between_another_ones_tracks_is_beside_it`,
`places_warsaw_lone_line_stays_out_of_bundles`, `t6335_build_level`, `t6335_real_starts_run`,
`t7350_her_single_to_double_stations`, `t6144_her_quad_loop_adds_a_stop_per_passed_platform`,
`t6205_her_reopened_one_way_loop_lists_way_back_stops`, `t6205_real_saves_invariant_every_lit_platform_has_visit`,
`t6207_her_ring_start_circle_has_its_number`, `t7152_tashkent_load_fills_blank_exact_stop`,
`t3553_real_save_water_cost`, `copied_nyc_loads_at_x1_x2_x4`.

Marked ignored, demand run only (17): `t2214_no_network`, `t2214_sado_ferry`, `complexes_real_network`,
`left_behind_real_network`, `nyc_day`, `t2365_commute_lengths_of_real_packs`, `transfers_real_network`,
`every_pack_everyday`, `everyday_real_network`, `ferry_fans_real_cost`,
`university_real_pack_preserves_existing_generation`, `intercity_real_network_outputs`,
`real_far_lines_share_rail_with_air`, `write_purpose_table`, `trip_real_network`, `northeast_pack_water_crossings`,
`nyc_water_sweep`.
