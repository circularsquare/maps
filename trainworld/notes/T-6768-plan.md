# T-6768 plan: track tests keyed to rules, the gate and the clearest cuts (L1)

**Call made mid-build, 12-17 04:53 (orchestrator, to t6795):** Heads-up: T-6791 and T-6794 (the two cuts before yours) add test names to many Check cells in docs/track-rules.md. Before you report, rebase your tree on master (agent-tree.mjs rebase t6795) and, on a conflict there, keep both sides' names in each cell, then agent-tree.mjs continue t6795.

Written 12-16 from notes/test-review-2026-12-16.md (its L0 and L1) and her 12-16 yes; revised against master e58cf8b3c after T-6762 landed (Neon's check, notes/T-6768-check.md item 5: R89 trimmed, `t5230_spread_quad_extend_and_outer_delete_preserve_positions` kept, counts 130). Paths are under `trainworld/sim/src/track/` unless they start with `checks/` or `docs/`. Counts are from a scan of every `#[test]` under track/ (2,242) against every Check cell. Nothing was run.

## Simplest model and invariant
- **One store:** a rule row's Check cell is the only list of which tests prove that rule. No allowlist file, no second copy.
- **Invariant (checked at every landing that touches track, app or the rules page):** no row names more than 5 tests, and every `#[test]` a landing adds under `sim/src/track/` is named by some row, outside the service, capacity, boarding and bus modules (`UNKEYED`, her 12-16 "leave services, capacity, boarding and buses for now").
- **Why nothing simpler:** without the "new test" half the suite regrows (it grew 45% in the 13 days after the 12-03 trim). A cap alone lets unnamed tests pile up beside the rows.
- **Cuts in L1 follow one rule:** in `wasm/spread_tests.rs` and `wasm/offset_tests.rs`, every test that no row names today goes (138), minus 8 kept below: 6 rescued into rows, 2 held for proposed rows. These two files are the review's main internal-detail case (816 reads of network internals in 138 tests; golden vectors; 4 copies of one `t5578` helper call; old-save `t5024`/`t5226`/`t5170_r2` cases; the Paulstrasse pin).
- **Rows:** adds 0, removes 0. 20 rows change their Check cell only (below); no rule text changes.

## The gate
- **checks/track-rules.mjs**
  - `checkNames(cell)` (new, exported): the (file, name) pairs of a Check cell, from the existing `tokens()`: each backticked non-file token after a file token. One parser for the cap, the new-test check and `brokenLinks`.
  - `rowIssues`: a row whose Check names more than 5 fails: "R13: Check names 18 tests (max 5); keep the five that best prove the rule and leave the rest unnamed".
  - `UNKEYED` (new const, one regex): `service`, `timing`, `capacity`, `boarding`, `bus`, `ferry`, `streets`, `overtake`, `nudge`, `move_train`, `gap_pass`, `span` as a folder or `.rs`; `daily`, `spacing`, `profile`, `hours_tests`, `slot_tests`, `moves_tests`, `transition_tests`, `world_tests`; `wasm/` `bus_tests`, `keeps_tests`, `scope_tests`, `streets_rework_tests`, `t1071_tests`, `move_tests`, `ferry_tests`, `crowding`, `service`, `demand`; `wasm/tests/fleet_tests`. 372 tests today. It shrinks when one of those areas gets rows.
  - `unnamedNewTests(pairs, rows)` (new, exported): test fn names (`#[test]`, then any attributes, then `fn name`, comments and strings blanked as `RUST_QUOTED` does) in all `after` texts minus those in all `before` texts, so a test moved between files is not new; minus every name `checkNames` finds in any row; minus pairs whose path `UNKEYED` matches. Returns [{file, name}].
  - Header comment (line 1) says it also caps rows and refuses unnamed new track tests.
- **checks/gates.mjs `trackRulesGate`** takes `into`; after `checkDoc` it calls `unnamedNewTests(sourcePairs(dir, files, into, keep), parseDoc(text))` with keep = `.rs` under `trainworld/sim/src/track/`. On any hit it throws: "New track tests no rule row names: <file> <name>, .... Name each in the Check cell of the docs/track-rules.md row it proves (at most 5 per row), or fold its claim into a test that row already names. Service, capacity, boarding and bus tests are exempt for now." `sourceGates` passes `into`.
- **docs/track-rules.md Part C "Enforcement"** gains the two checks in one sentence.

## Check cells that change (20 rows, Check column only)
A file token left with no names after a drop is removed too, unless it was a whole-file cite before.
- **Rescues** (unnamed today, now named, so L1 keeps them): R3 `wasm/offset_tests.rs` `r3_track_count_edits_keep_placed_rails` (replaces the helper token `assert_rails_kept`); R91 `t6578_a_lost_curve_comes_back`; R16's whole-file `wasm/spread_tests.rs` becomes `t3976_island_on_a_double_spreads_both_tracks_3_m`, `t3976_side_on_a_quads_middle_two_pushes_the_outer_two_6_m`, `t6661_island_keeps_room_along_the_whole_taper`; R90 swaps `t6554_panel_short_piece_keeps_ten_m_spacing` (asserts a stored field is 1200) for its twin `t6554_short_piece_keeps_ten_m_spacing` (measures the drawn 10 m gap).
- **Trims to 5** (dropped names stay in their files, unnamed, for their area's landing):
  - R3: drop `t6519_a_curve_change_outside_a_station_edit_is_noted`, `t6519_the_probe_samples_every_piece_a_station_edit_names` (tests of the I3 probe; `invariants_tests.rs` covers it).
  - R89 (7 since T-6762): drop `t5230_spread_quad_extend_and_outer_delete_preserve_positions` (positions kept is R3's claim) and `t6571_passing_tracks_with_branch_keep_spacing_along_platform` (`t6571_passing_loop_keeps_spacing_along_platform` proves the same clause); both stay in their files. Keeps `t6762_a_track_beside_the_connector_is_not_refused`.
  - R90: keep `t6554_wide_spaced_track_keeps_pitch_and_clears_platform`, `t6554_short_piece_keeps_ten_m_spacing`, the three `t6491_*`; drop the rest.
  - R59: drop `t6115_tracks_carry_on_one_to_one_from_a_station_curve` (R8 and R66 still name it).
  - R55: drop `t6108_a_level13_save_runs_as_it_did`. D5: drop `t6119_one_stop_line_keeps_its_opening`.
  - R58: drop `t6081_a_loose_node_of_several_pieces_shows_no_marker`, `t6141_one_way_crossover_used_by_shunt_shows_no_badge`.
  - R13: keep `after`, `t6150_a_wider_end_meets_a_narrower_one_in_a_fan`, `t6551_delete_tracks_keeps_straight_joins`, `t6612_add_track_beside_a_single_keeps_its_joins`, `t6551_her_berlin_save_node1`; drop the other 13.
  - R42: drop `t5418_unjoinable_inline_node`, `a_platform_lengthens_past_a_clicked_node`. R22: drop `t5685_click_path_is_the_commit` (R36 keeps it).
  - D4: drop `t3672_lines_saved_before_the_rule_load`, `t5970_branch_stop_on_turned_exact_line_lands_on_way_out`. E20: drop `t5066_blueprint_platform_does_not_ground_existing_line_on_one_way_station`.
  - R97: drop `t6579_passing_tracks_part_past_plain_joints`, `t6752_passing_tracks_cross_a_count_change_on_their_far_side`, `t6752_passing_tracks_continue_past_an_earlier_single_port`. R80: drop `t6323_a_line_turns_back_past_short_passing_tracks`.
  - E32: keep `t6315_automatic_crossovers_off_keeps_the_planned_junction`, `t6437_terminal_scissors_move`, `t6315_relay_cost_matches_the_charge_and_leaves_no_unused_blueprints`, `t6340_built_automatic_crossover_moves_charged_as_new`, `t6340_short_room_squishes_then_names_the_station`; drop 5.
  - R36: keep `t5416_can_equals_click_and_dry_is_clean`, `t5475_previews_leave_the_game_as_it_was`, `t5496_removal_report_parity`, `t5685_click_path_is_the_commit`, `t5858_previews_draw_the_trial_rails`; drop 5.
  - E19: drop `t6004_out_and_back_over_a_double_is_one_stroke`, `t6364_loop_pair_closes_onto_single`.
- **R18:** its three `file#name` tokens become `file` `name`, the form every other row uses (today `tokens()` reads them as no file, so neither the link check nor the gate sees them).

## What L1 deletes: 130 tests
- `wasm/spread_tests.rs`: 89 of 138 (49 left). `wasm/offset_tests.rs`: 41 of 60 (19 left; `t5230_...` was named by R89 when L1's cut was fixed, so it stays though R89 now drops it). Track tests 2,242 to 2,112; the keyed part 1,870 to 1,740.
- Kept though unnamed, for rows proposed below: `t5170_undo_and_redo_restore_stored_spreads_without_recalculating`, `t4940_short_of_room_the_s_is_shorter_and_slower`.
- Helpers only the cut tests call go too (the compiler's dead-code warnings list them). `assert_rails_kept`, `snapshot_rails`, `stored_ends` stay in offset_tests.rs: 9 other files call them (Readers).
- `her_cases_tests.rs` comments name 3 cut tests (`t5126_unjoined_pick_preserves_existing_spread`, `t5127_dead_end_double_track_island_station_spreads_tracks`, `t5401_immutable_existing_rails_invariant`): reword them so the Deletes check passes.
- Held-saves conversion stays checked: `checks/held-saves.mjs` and every `wasm/mend_tests.rs` real-save test are untouched, and the load path is not edited.

## Deletes
symbols: t6661_count_joint_matches_track_beside, t6661_lengthening_an_island_across_a_joint_counts_the_old_push_once, t6634_join_carries_both_stations_without_owning_their_rails, t6634_a_key_kept_only_beyond_the_split_does_not_own_rails, t6634_held_sides_do_not_own_laid_rails, t6314_station_spreads_over_tracks_drawn_beside, t3976_island_on_a_pair_of_an_old_quad_moves_the_pair_beside, t4940_an_s_runs_on_past_a_plain_joint, t4940_a_line_on_the_pair_beside_is_timed_again, t3976_spreads_are_charged_as_quoted, t6317_construct_charges_the_quote_when_the_new_track_is_not_moved, t6557_open_ground_click_names_the_same_nodes, t6557_faced_prices_follow_their_reach, t3976_a_spread_across_pieces_straddling_due_north_reads_each_pieces_faces, t3977_edges_are_read_on_each_platforms_own_piece, t3976_a_station_in_anothers_s_zone_is_refused, t3977_a_second_edge_on_a_track_is_the_spanish_solution_and_spreads_like_any_face, t3977_a_use_goes_to_the_edge_drawn_where_it_is_set, t3977_an_edge_added_at_a_built_station_pays_the_spread_at_construct, t4991_the_pick_of_an_island_on_a_double_shows_its_spread, t5090_merge_pick_ends_follow_current_drawn_positions, t5126_unjoined_pick_preserves_existing_spread, t6363_new_stations_never_legacy, t6363_bulk_redraw_counts_only_legacy_neighbours, t5024_older_built_side_station_drags_to_island_and_adds_removes_edge, t5024_older_built_old_quad_keeps_zero_spread_until_construct, t5024_older_blueprint_drags_at_once_and_passing_loop_stays_refused, t5024_older_use_only_beside_other_track_is_free_and_unspread, t5088_shortened_outer_s_pulls_inner_s_in_so_tracks_never_cross, t5089_spread_near_loose_end_stays_open_and_keeps_clearance, t5089_spread_near_adjacent_stations_preserves_clearance, t5127_dead_end_double_track_island_station_spreads_tracks, t5127_extending_past_dead_end_island_station_keeps_station_s, t5880_station_past_extension_keeps_rails_joined, t6121_branch_five_metres_past_curve_keeps_full_length, t6121_a_station_curve_runs_on_through_a_branch, t6121_branch_at_a_kink_follows_the_joined_piece, t5880_crossover_in_station_s_allowed_and_meets_after_delete, t5880_mend_keeps_crossover_inside_station_s, t5880_uneven_curve_facing_islands_seam, t4941_add_and_remove_track_preserve_island_faces_and_spread, t6610_construct_lays_an_explicit_platform_edit_despite_the_relay, t4941_side_by_side_stations_on_parallel_pieces_share_one_strip, t4998_edge_add_price_and_station_faces_uses, t5169_spread_continues_per_track_past_branch_and_narrowing, t5062_all_two_of_five_windows_with_spread, t5170_edits_never_respread_a_neighbour, t5170_split_and_unjoin_carry_stored_spread_continuously, t5170_passing_tracks_spread_room_computes_new_spread_and_skips_tight_station, t5170_spread_pricing_uses_stored_owner_and_excludes_off_partners, t5170_multiple_joins_in_one_batch_compose_carried_spreads, t5170_r2_legacy_save_keeps_spreads_across_branch_and_crossover_in_s, t5170_r2_station_placement_and_edit_check_neighbors_held_spreads, t5170_r2_mixed_cluster_pricing_derives_from_stored_spread_without_drift, t5170_r3_laid_edit_of_station_with_held_sides_checks_held_plan, t5226_beside_snap_auto_spreads_legacy_station, t5226_free_legacy_station_upgrade_single_and_all, t5295_free_stations_faced_platform_removal_and_crossover_edits, t5461_held_platform_in_a_neighbours_s_is_refused_at_placement, t5461_station_beside_a_built_station_on_merging_double_constructs, t6577_a_station_two_along_keeps_its_curves, t6577_a_rename_or_track_delete_moves_no_neighbour, t6577_the_game_and_the_check_name_the_same_neighbours, t6433_drawing_onto_the_station_keeps_the_free_click, t6433_a_covered_ramp_keeps_the_hold_to_its_loose_end, t6433_a_parallel_pair_carrying_on_at_full_width_ends_on_the_click, t6472_ghost_matches_built_beside_joint_crossing_station, t6472_held_edge_add_hover_quote_charge_agree, t6478_branch_off_held_single_loose_and_onto_track, t6501_extending_from_station_keeps_placed_track, t6501_extending_in_short_pieces_matches_one_stroke, t6501_a_single_between_two_stations_is_pushed_once, t6501_extending_into_platform_just_past_loose_end_is_laid, t6501_full_width_even_bundle_closes_and_ends_on_click, t6501_even_pair_to_uneven_pair_keeps_track_spacing, t6501_island_on_held_double_before_parting_is_laid_and_joined, t6501_seamed_facing_station_refreshes_when_partner_changes, t6501_push_ahead_without_full_curve_room_never_refuses_or_slows, t6501_even_stop_caps_hold_at_four_full_curves_on_one_long_piece, t6578_a_lengthen_and_back_keeps_the_store, t6578_outer_platform_changes_keep_the_gap, t6578_partial_station_delete_keeps_the_other_node, t6578_held_quote_after_a_delete, t6554_passing_tracks_side_platform_close_neighbor_accepted, t6554_e29_added_track_beside_merged_pushed_tracks_accepted, t6570_ground_island_keeps_a_through_tram_on_flat_and_ramped_approaches, t6570_passing_tracks_continue_to_dead_end_beyond_plain_joint, t6570_passing_cut_search_precedes_plain_joint_fallback, t6534_ramp_starts_while_station_tracks_are_spread, t4727_a_single_off_one_track_of_a_double_runs_straight_on_its_line, t6396_a_branch_with_ends_on_different_lines_leaves_its_track, t6397_a_squeezed_lead_in_keeps_its_track, t4727_the_circle_is_tangent_to_the_track, t4727_no_join_point_and_a_bare_node, t4865_track_spacing, t5091_extend_adjacent_tracks_from_wider_bundle, t5117_add_track_preserves_shifted_bundle_offset, t5128_quad_side_and_shifted_double_preview, t5006_deleting_one_track_of_a_double_keeps_the_other_in_place, t5147_t5171_unified_preview_matches_built_track, t5171_draw_params_and_golden_vectors, t5172_set_route_pick_identity_and_standard_double_link, t5207_shifted_single_connecting_curve_has_no_kink, t5261_single_track_tail_merge_without_teleporting_blueprint, t5343_taper_placed_track_spacing_to_existing_rails, t5401_immutable_existing_rails_invariant, t5400_clicked_track_anchor_invariant, t5403_track_ease_save_reload_invariant, t5418_split_join_never_moves_rails, t5427_eased_split_then_join_is_the_piece, t5427_overfull_joint_is_not_joinable, t5474_set_records_are_stored_as_given, t5578_cut_and_laid_parts_meet_at_every_end, t5596_lengthened_loop_meets_at_its_new_ends_and_runs_on_unbroken, t5724_laid_ends_meet_after_passing_tracks_and_a_lengthened_loop, t5578_station_loop_on_a_curve_off_a_double_meets_at_every_end, t5578_station_loop_on_a_straight_single_off_a_double_meets_at_every_end, t5578_loop_lengthened_on_a_straight_single_off_a_double_meets_at_every_end, t5578_loop_lengthened_on_a_curve_off_a_double_meets_at_every_end, t5474_double_from_a_one_way_single_keeps_the_single, t5418_branch_split_invariant, t5418_keep_one_keeps_the_kept_rail, t5418_stub_extend_shifts_and_extends_eases, t5447_tracks_off_any_run_of_any_kind_start_on_their_rails, t6579_paulstrasse_rebuilt, t6579_platform_on_short_piece, t6579_the_line_keeps_its_speed, t6579_short_ring_cut_once, t6579_ring_gap_too_short_to_split, t6571_no_platform_keeps_exact_stored_eases

## Readers, from a search
- `rowIssues`, `checkDoc` (owner track-rules.mjs): track-rules.mjs:172, :187; gates.mjs:15, :163; track-rules.test.mjs:8, :14, :20, :42-54.
- `trackRulesGate` (owner gates.mjs): gates.mjs:180. `sourceGates`: agent-tree.mjs:695, gates.mjs:221, gates.test.mjs:62.
- `sourcePairs` (owner line-limit.mjs, reused unchanged): line-limit.mjs:46, deletes.mjs:14, gates.mjs (every gate).
- offset_tests helpers that stay (owner wasm/offset_tests.rs): addtrack_tests.rs:14, :190; branch_tests.rs:3; clicked_tests.rs:5; connect_tests.rs:560, :811, :921, :1014, :1061; conns_tests.rs:554; crossover_tests.rs:274, :1134; edit_table_tests.rs:1; mend_tests.rs:932. Nothing outside spread_tests.rs calls into it.

## What the player will see
Nothing. Tests, a landing check and the rules page's Check column change; no game code, no player text, no changelog item.

## Not asked for
- Should rows stop citing whole Rust test files (20 rows do, R16 being fixed here) once each has 1-3 names? That is the last landing below; it makes every rule's proof a short list.
- Should the gate also print, per landing, which rows' named tests ran? Cheap to add later; not in this build.

## Edit time and derived state
- Edit time: untouched (tests and landing checks only). The gate reads only the landing's changed `.rs` files.
- Derived state: none. The Check cell is the one list; the gate derives nothing it stores.

## Production files
- trainworld/checks/track-rules.mjs#checkNames#rowIssues#UNKEYED#unnamedNewTests
- trainworld/checks/gates.mjs#trackRulesGate#sourceGates
- trainworld/checks/track-rules.test.mjs, trainworld/checks/gates.test.mjs (new cases below)
- trainworld/docs/track-rules.md (20 Check cells, Part C one sentence)
- trainworld/sim/src/track/wasm/spread_tests.rs#* and trainworld/sim/src/track/wasm/offset_tests.rs#* (most of each file goes)
- trainworld/sim/src/track/her_cases_tests.rs (three comments)

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`: passes, and its test count is master's minus 130 in the same run.
- `node --test trainworld/checks/track-rules.test.mjs trainworld/checks/gates.test.mjs`, then `node trainworld/checks/track-rules.mjs` prints `track-rules: ok`.
- `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-6768-plan.md`
- New gate tests must show: a row naming 6 tests fails and 5 passes (track-rules.test.mjs); `unnamedNewTests` lists a new unnamed test, not a named one, not one moved between files, not one under `service/` or `capacity/`; in gates.test.mjs's temp tree (copy its `put`/`git` setup), a new `#[test]` in `sim/src/track/x_tests.rs` throws with the message, and naming it in the fixture row passes. The existing "real doc has 0 problems" test proves the 20 changed cells.
- Budget: "Trip figures, sim" with `--full`; no figure diff (no game code).

## Later landings to about 500 (each its own task and landing; cuts are "test total minus what rows name", about)
| Landing | Files | Tests now | Cut |
|---|---|---|---|
| L2a joins and crossovers | conns, lanes, crossover, trackflip, double, branch, clicked, diamond | 211 | ~170 |
| L2b ways and turnbacks | bundle_ways, stubturn, turns, turn, lane_preview, oneway, wrongway, bundle, trackpaths, flip, joins | 135 | ~95 |
| L3a exact lines and stop clicks | exact, plats, platpic, oneleg, stop_edit, stop_pass, perdir, stand_in, onetrack, tracksel, cycle_price, order_table, stop_order | 190 | ~145 |
| L3b reach and answers | reach, answer, route, world/impact, gap, detour, t4116, pick_removal, her_cases, runrows | 155 | ~115 |
| L3c routing and loops | vias, runs_tests, balloon, net/cycle, loop, loop_way, tram | 140 | ~100 |
| L4 saves (Opus: decoders block by block) | save/tests, mend, legacy_merge, merc, frame, derived, derived_route, built_day | 160 | ~125 |
| L5a track laying | tests.rs, passloop, polylines, addtrack, template, flyover, ramp, connect, anchor, beside | 244 | ~185 |
| L5b stations and edits | stroke, platform, station_join, wedge, move_plan, quad_edit, quad, blueprint, line, drag, remap, scenes, changed, about 30 small files | 265 | ~190 |
| L6 areas with no rows | bridge, cost, related, rebuild, buildings, ground, params, ramp_speed, names, limits, water, geom, cross, lv, roads | 151 | ~100, with rows for prices and bridges drafted then |
| L7 last | spread/offset leftovers, whole-file cites become names, gate refuses whole-file Rust cites | ~80 | ~40 |
Total cut about 1,395 with L1's 130: the keyed suite ends near 475-525, plus the 372 service, capacity, boarding and bus tests left as they are. Each landing: Astra unless marked, about 60-90 min (L1's figure, corrected after it lands).

## Rule rows proposed (for the orchestrator; none changes what a player sees)
- **Undo:** "Undo puts the track, stations, lines and money back exactly as before the edit, and redo makes the same edit again." Names `t5170_undo_and_redo_restore_stored_spreads_without_recalculating` now, more in L5.
- **Saves:** "A game saved and loaded again has the same track, stations, lines, trains and money." Needed before L4, since save/ tests sit under track/ and new ones would otherwise be refused.
- **Spread curve speed:** "A station's spread curve is the gentlest its room allows, and trains slow on it only where that room is short." Names `t4940_short_of_room_the_s_is_shorter_and_slower`.

## Overlap and estimate
- T-6762 has landed (counts above include it). t6705b (track-rules.md, her_cases_tests.rs) and t6705c (track-rules.md) are open: launch after they land. A name they add to a row is kept, and a row they push over 5 gets the same trim.
- Similar: T-6487 (delete, 41 min) and T-6625 (delete, 45 min); this is more lines but mechanical. Gate and tests about 20 min, 20 cells 10, cuts and helpers 25, the full suite and gates 15: **about 70 min, Astra.**

VERDICT: simplest
