# Track rules

This page is the model of track, stations and lines. Rows marked `(target: T-…)` become true when that stage lands;
every other row names code that exists today. `docs/track-and-service.md` section 6.1 is the detail behind these rows.

**Core principle (Anita, 2026-12-05).** Follow standard rail sims (NIMBY Rails, Transport Fever 2) and physical
reality closely. Every place we differ is a planned divergence with its own row; there are no unplanned ones.

**Rule precedence.** When two rules disagree, the higher one wins:

1. An explicit player act: a clicked end or track, a picked platform, a bought Terminal, a removal.
2. Existing things staying put: placed rails, crossovers, other lines' routes.
3. The quickest automatic choice: the quickest full round trip, with new crossovers priced in.
4. Looks: uniform width, tight packing.

**What the player set stays; the rest is quickest (Anita, 2026-12-09).** Each stop is either set by the player (its
station, platform, direction of arrival, and its place in the order when the act named one) or left to the game. On an
exact line every stop is set, where clicked or where the line first ran (`R48`). On a normal line, what the player sets
by hand counts as set too: a clicked platform or a shift-clicked one-way stop, and a waypoint, which
stays on the route or the line shows broken (target: T-6022). A set stop is kept at any cost. A click that can't be
honoured is refused with its reason; an edit elsewhere that makes a set stop impossible is applied and the line shows
as broken. Nothing the game does moves, drops or adds a set stop. Everything not set goes by the round trip's
seconds plus these prices, each written only here:

- A new crossover must save more than 20 s (`D1`).
- Running against a track's way costs only the time it really takes (`R73`).
- Changing ends costs one price, partway or at an end.
- An Auto stop leans 1.5 s toward the platform fewest other lines use, so lines spread over platforms about equally
  quick; the 1.5 s is Anita's for now (2026-12-09).
- A tie keeps what the line had: an Auto stop leans 0.05 s to where it was.

On a normal line a partway reversal is priced like any other turn and taken when it is quickest.
On a normal line the game picks the stop order (`R77`).

## Part A: The model

**Quickest slot (`D4`, Anita 2026-12-09).** In NIMBY Rails and Transport Fever 2 a clicked stop goes where the player
puts it in the list. Here it goes in the quickest slot, and on a normal line every stop edit then puts all its
stops in the quickest order found (`R77`, Anita 2026-12-12). End the line here keeps the end the player picked.

**Words the rows use.**

- **Piece**: a bundle of side-by-side tracks (single, double, quad), saved and drawn together.
- **Exact line**: a line whose every stop is set.
- **Auto stop / set stop**: a stop the game places by cost / a stop the player set.
- **Run 0, run 1**: the way out and the way back.
- **Complex**: stations close enough that one can stand in for another; the **stand-in** is the one a stop uses.
- **Lap**: one trip around a ring, run 0 or run 1. **Balloon**: a loop at a line's end that trains run around to turn.
- **Hop**: the stretch of a line between two neighbouring stops or waypoints.
- **Throat**: the track at a station's end where trains turn back and change tracks.
- **Spread**: how far a station's own tracks are moved apart to fit its platforms.
- **Branch**: a point where one track becomes two, so a train coming along it can take either one; a crossover is two
  branches facing each other that join two parallel tracks, so a train can move from one to the other.
- **Carry on**: a track continues past a point with nothing between; a quad becoming two doubles or four singles is
  all four tracks carrying on, with no branches. **End**: a track stops.
- One word for one thing (her 12-13): branch, never turnout or switch. Split and narrowing are never used for track
  counts (her 12-11); split means only cutting one track in two at a point.

## Part B: The rules table

Each row is one plain sentence of at most 30 words with at most one condition. `exception to Rn` names its parent rule.
Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `checks/`.

### Track placement, offsets and spread

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R1 | Every track is its own unit; a piece only groups side-by-side tracks for saving and drawing. | rule | `compile.rs` `compile_piece` | `wasm/quad_piece_tests.rs` |
| R2 | A piece holds any number of tracks from one up to the track limit. | rule | `tracks.rs` `MAX_TRACKS` | `wasm/addtrack_tests.rs` `t4024_side_and_refusals` |
| R3 | Nothing moves a placed rail except the move tool, deleting it, or its own station spreading its tracks for platforms. | rule | `drawn.rs` `Rail`, `track_pos_at`; `net/spread.rs` `station_spread`; `wasm/move_plan.rs`; `wasm/oneway.rs` `delete_track` | I3; `wasm/offset_tests.rs` `assert_rails_kept`; `wasm/spread_tests.rs`; `wasm/move_plan_tests.rs`; `wasm/trackedit_tests.rs` |
| R4 | A rail's drawn path depends only on the offset profile stored on its own track record. | rule | `drawn.rs` `Rail`, `ends.rs` `end_eases` | I3, I5 |
| R5 | A new track and its ghost, a refused one too, start exactly at the clicked end and finish exactly on the drawn rail they join, whatever ways they run. | rule | `ends.rs` `end_eases`, `wasm/route.rs` | `wasm/connect_tests.rs`, `wasm/anchor_tests.rs`, `wasm/offset_tests.rs` `t6114_a_refused_turnout_ghost_starts_on_a_drawn_rail` |
| R6 | A new track tapers between its two ends, else shifts sideways, else is refused, with a single blending two off-centre ends over the whole piece. | rule | `ends.rs` `end_eases`, `lateral.rs` `taper_lens`, `fits`, `world/reroute.rs` `end_ops` | `wasm/offset_tests.rs` `t6233_single_between_tracks_runs_straight` |
| R7 | Splits store fitted radii at each arc's midpoint scale on the 1 mm grid and cut offset profiles, while joins put profiles end to end. | rule | `geom.rs` `Piece::scale_mid`, `net/paths.rs` `split_plan`, `lateral.rs` `slice_lateral` | I3, `tests.rs` `t6111_a_split_beside_a_narrowed_corner_keeps_the_centre_line`, `t6145_a_crossover_split_on_a_curve_keeps_every_corner`, `merc_tests.rs` `t6145_a_clamped_corner_stored_back_keeps_its_arc`, `wasm/t4112_tests.rs` `t6145_a_point_on_a_ramped_curve_moves_no_rail` |
| R8 | A station's spread is worked out again only when its platforms or track count change, a track carries on one to one from a push, or an older save loads. | rule | `net/stations.rs` `set_station_spread`, `ends.rs` `opened_spreads`, `world/ops.rs` `apply_spread_updates`, `world/load.rs` `ends_push_free` | `wasm/spread_tests.rs` `t6115_tracks_carry_on_one_to_one_from_a_station_curve`, `t6070_old_station_ends_lose_the_push_on_load` |
| R66 | Fewer tracks drawn off a station's end (a double off a quad) are tracks carrying on one to one, the rest ending: never a split, never refused. | rule | `ends.rs` `opened_spreads`, `wasm/route.rs` `single_track_pick`, `wasm/draw.rs` `branch_end` (`joins_only_loose_tracks` once at the leaving node) | `wasm/spread_tests.rs` `t6115_tracks_carry_on_one_to_one_from_a_station_curve`, `t6183_fewer_tracks_carry_on_off_a_quad_end_past_a_station`, `t6197_fewer_tracks_carry_on_off_a_station_end_either_way` |
| R59 | A branch inside a station's spread is refused, except a crossover, a limit to lift after 0.5 (target: T-6121). | rule | `net/stations.rs` `set_station_spread`, `ends.rs` `opened_spreads`, `world/ops.rs` `apply_spread_updates` | `wasm/spread_tests.rs` `t5880_branch_on_station_s_moves_past_it`, `t6115_tracks_carry_on_one_to_one_from_a_station_curve`, `t6395_a_branch_past_a_station_curve_leaves_its_spread_as_laid`, `t6395_carrying_on_into_a_junction_just_past_a_station_says_why` |
| R72 | A track crossing a station's moved tracks on one level never stops the spread; they cross it flat, and only a crossing at the platforms is refused. | rule | `net/spread.rs` `spread_clear`; `net/stations.rs` `check_anchor` | `wasm/spread_tests.rs` `t6206_a_crossing_track_never_stops_a_spread` |
| E16 | A single track joined onto one track of a wider piece is drawn on that track at the joint. | exception to R4 | `drawn.rs` `Rail`, `linked_end_offs` | `wasm/polylines_tests.rs` |
| R70 | A single drawn with no corners between the two ends of a piece it runs along joins that piece as one more track, on the side its ends lie. | rule | `wasm/crossings.rs` `drawn_added_track` | `wasm/connect_tests.rs` `t6186_two_singles_double_to_quad_make_one_double`, `t6186_two_singles_double_to_double_make_one_double`, `t6186_ramped_singles_and_third_track_never_pinch` |

### Branches, crossings and levels

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R9 | Tracks meet end to end at nodes, and a train may take only the moves stored at a node, such as either track at a branch. | rule | `compile.rs` `moves_from`, `move_ok`, `end_moves`; `ends.rs` `leads_at` | I1, `wasm/mend_tests.rs` `t6098_bastioni_last_stop_round_trips` |
| R10 | Two tracks crossing on one level with no branch between them make a flat crossing, which trains run straight over. | rule | `wasm/stroke.rs` `trial_crossings` | `wasm/diamond_tests.rs` |
| R11 | Tracks on different levels never meet unless a ramp joins them. | rule | `lv.rs` `levels`, `wasm/flyover.rs` `plan_flyover` | `wasm/flyover_tests.rs`, `wasm/ramp_tests.rs` |
| R12 | Setting a track's direction never re-lays any track. | rule | `wasm/oneway.rs` `set_tracks_way` | `wasm/oneway_tests.rs` |
| R69 | A branch off a wider piece joins the adjacent tracks the pointer picks, any adjacent pair, as at an end (her 12-11). | rule | `wasm/route.rs` `pair_route_ends`, `end_target_offs`; `wasm/draw.rs` `pick_window`, `branch_end`; `app/src/map/trackSnap.ts` `snap` | `wasm/conns_tests.rs` `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways` |
| R68 | A track drawn from existing track takes the direction of the track it joins, at an end or a branch (her 12-11). | rule | `net/conns.rs` `carried_partner`, `carried_ways` | `wasm/conns_tests.rs` `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways`, `wasm/bundle_ways_tests.rs` `t6080_carried_ways_continuations_splits_branches_and_single` |
| R55 | Track direction is player-set or automatic: singles follow their ends, 2+ tracks keep their laid direction, and an exact stop opens an automatic 2+ track while used (D5). | rule | `tracks.rs` `TrackRec::set`, `TrackRec::opened`; `net/conns.rs` `carried_ways`; `world/reroute.rs` `end_ops`, `close_ops` | `wasm/exact_tests.rs` `t6080_reversed_double_keeps_its_way`, `t6119_exact_stop_opens_without_setting`, `t6119_corrected_stop_closes_it`; `wasm/bundle_ways_tests.rs` `t6080_t6108_wider_off_reversed_and_same_way_double`, `t6108_a_level13_save_runs_as_it_did`, `t6108_wide_track_keeps_its_way_after_edits` |
| D5 | Clicking an exact stop against an automatic track's direction opens that direction until no line uses it; only a track direction action sets a direction (Anita 12-10, 12-13). | divergence | `tracks.rs` `TrackRec::opened`, `Tracks::run_ways`; `net/corridor.rs` `corridor_trace`, `used_openings`; `wasm/platforms.rs` `place_flexible`, `flex_way_ops_for`; `world/reroute.rs` `close_ops` | `wasm/exact_tests.rs` `t6119_exact_stop_opens_without_setting`, `t6119_corrected_stop_closes_it`, `t6119_one_stop_line_keeps_its_opening`, `t6119_rider_keeps_it_open`, `t6119_cut_corridor_closes_the_unused_side`, `t6119_opened_track_saves_and_loads` |
| R65 | Turning a two-way track one way takes the direction its one-way end neighbours agree on, or else one direction along the whole stretch: its automatic one-way direction or a-to-b. | rule | `ways.rs` `agreed_way`; `net/conns.rs` `joined_ends`; `wasm/oneway.rs` `agreed_ways` | `wasm/oneway_tests.rs` `t6069_two_way_track_takes_its_neighbours_way`, `t6135_fallback_is_one_way_along_the_run` |
| R57 | A route of 2+ tracks drawn onto several pieces across meets them one to one in compiled lateral order, around any track end the pointer names. | rule | `net/conns.rs` `bundle_pick`, `nearest_pairs`; `app/src/map/trackSnap.ts` `pointerJoin` | `wasm/lane_preview_tests.rs` `t6081_quad_rejoins_loose_ends_one_to_one`, `t6081_a_quad_into_a_junction_pairs_one_to_one`; `wasm/conns_tests.rs` `t5186_bare_quad_defaults_wwee_and_double_merges_preserve_directions` |
| R58 | A paired track end or one-way single that no train move uses, either way, at a two-sided non-station node shows the converging or diverging badge. | rule | `compile.rs` `node_unusable`, `end_moves` (node move, stub turn or shunt leg), `one_sided` | `wasm/lane_preview_tests.rs` `t6081_opposite_ways_join_shows_unusable_badge`; `wasm/lanes_tests.rs` `t3164_one_way_pieces_no_train_can_use`, `t6081_a_loose_node_of_several_pieces_shows_no_marker`; `wasm/stubturn_tests.rs` `t6141_crossovers_show_no_unusable_badge`, `t6141_one_way_crossover_used_by_stub_turn_shows_no_badge`, `t6141_one_way_crossover_used_by_shunt_shows_no_badge`; `wasm/mend_tests.rs` `t6141_her_tallinn_badges` |
| R61 | A single track is shared by both directions only where trains run on it both ways; track every train uses one way is held per direction, whatever its way. | rule | `throat.rs` `section_directed`, `capacity.rs` `build_sections` | `wasm/oneway_tests.rs` `one_way_single_track_has_double_tracks_capacity_per_direction`, `wasm/mend_tests.rs` `t6118_her_single_used_one_way` |
| R13 | Every crossover mark is a deletable crossover piece: opposite pieces meet one to one in order where the wider carries on, and in a non-crossing fan where it ends. | rule | `wasm/crossovers.rs` `plan_manual_crossover`; `net/conns.rs` `auto_rank`, `pair_window`, `beside_through`, `off_track`, `off_track_in`, `off_track_pairs`, `keep_on_track` | I6, `wasm/crossover_tests.rs`, `wasm/trackflip_tests.rs` `t6111_a_track_reversed_past_a_junction_pairs_rank_to_rank`, `t6146_a_track_reversed_past_a_branch_keeps_the_single_on_its_track`, `wasm/conns_tests.rs` `t6146_a_double_drawn_past_a_branch_pairs_the_single_once`, `t6146_doubling_past_a_passing_loop_end_drops_far_pair`, `t6150_a_wider_end_meets_a_narrower_one_in_a_fan`, `t6150_a_double_off_a_grouped_quad_meets_one_track_each`, `wasm/mend_tests.rs` `t6111_her_day105_crossover_nodes`, `t6146_her_day107_branch_singles`, `t6150_her_day107_tapers` |

### Stations and platforms

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R14 | A station sits on one or more adjacent single tracks, such as the middle two of a quad. | rule | `wasm/stations.rs` `anchor_plan`; `world/remap.rs` `TrackRemap::Home` | `wasm/trackplat_tests.rs` |
| R15 | A platform serves the tracks it touches. | rule | `net/stations.rs` `platform_tracks_of`, `net/stations.rs` `home_track` | `wasm/platpic_tests.rs` |
| R16 | Choosing island, side or one-side platforms shifts the station's own tracks to make room. | rule | `net/spread.rs` `station_spread` | `wasm/spread_tests.rs` |
| R17 | A platform serves one direction only when every track it touches runs one way. | rule | `net/stations.rs` `platform_one_way` | `wasm/onetrack_tests.rs` |
| R41 | A platform may run across a joint where all its tracks carry straight on into one piece of the same kind, built or planned alike. | rule | `Network::platform_walk`, `net/stations.rs` `anchor_continues_across` | `wasm/lanes_tests.rs` `t5603_a_joint_made_joinable_under_a_platform_stays_in_the_edit`, `t5602_drawn_loop_at_an_offset_joint_is_laid_on_load`, `t5418_unjoinable_inline_node` |
| R42 | A station whose platform would reach a joint it can't run across is refused, naming what changes at the joint. | rule | `Network::platform_clear`, `net/stations.rs` `check_anchor`, `room_issue`, `anchor_continues_across`; `world/join.rs` `unjoin_near` (bare-end and node stations until T-5861) | `wasm/lanes_tests.rs` `t5418_unjoinable_inline_node`; `wasm/tests/platform_tests.rs` `a_joint_that_cannot_be_merged_says_so`, `a_platform_with_no_spot_that_fits_says_how_long_one_fits`; `her_cases_tests.rs` `her_p1_station_stays_where_clicked_near_a_joint`; `wasm/tests/reach_tests.rs` `platform_room_refusals_name_what_is_reached`, `a_platform_lengthens_past_a_clicked_node` |
| R78 | When you construct track that a platform sits on, the game also constructs the rest of the track under that platform, up to the next joint. | rule | `net/stations.rs` `platform_closure`, `wasm/links.rs` `construct_ops_with_plan` | `wasm/tests/blueprint_tests.rs` `t6349_construct_line_builds_the_track_under_its_end_platform` |
| R79 | Disable and Enable act on a station and its platform track together, with new stations taking the track's setting and added platforms taking their station's setting. | rule | `wasm/links.rs` `set_blueprint_off`, `net/stations.rs` `platform_group`, `wasm/stations.rs` `station_ops_with` | `wasm/tests/blueprint_tests.rs` `t6349_construct_line_builds_the_track_under_its_end_platform`, `wasm/across_tests.rs` `t6349_new_station_inherits_disable_from_either_pair` |
| R81 | Construct all skips and disables the whole platform if any part is disabled, while Construct builds the selected line, station or piece whether or not it is disabled. | rule | `wasm/links.rs` `construct_all_ops`, `held_off_ops`, `construct_ops_with_plan`, `net/stations.rs` `held_off`, `wasm/money.rs` `blueprint_cost_items` | `wasm/tests/blueprint_tests.rs` `t6349_construct_line_builds_the_track_under_its_end_platform` |
| R43 | A station click places the station at the clicked point of a track under the pointer, or is refused with its reason. | rule | `app/src/map/stationTool.ts` click (`firstAccepted` over `tk.alts`), `wasm/stations.rs` `anchor_plan` | `her_cases_tests.rs` `her_p1_station_stays_where_clicked_near_a_joint`, `wasm/station_sweep_tests.rs` `t5787_station_stays_where_clicked_near_a_joint`; `checks/t671-station-snap-check.mjs` |
| E14 | A click whose platform would reach a loose track end, or up to 30 m past it, places an end station against that end. | exception to R43 | `net/stations.rs` `loose_end_reached`, `wasm/stations.rs` `bare_end_at`, `anchor_clear_of`, `planned_mid`, `app/src/map/stationSnap.ts` `layoutIssues`, `app/src/map/trackSnap.ts` `danglingEndSnap` | `wasm/tests/reach_tests.rs` `t6315_click_short_of_a_loose_end_places_an_end_station`, `t6315_end_station_spans_a_short_piece_with_a_speed_limit`, `t6315_bay_ghost_and_placement_choose_the_end_before_a_station_beside_it`, `checks/t671-station-snap-check.mjs` |
| E15 | A click over another station's platform adds platforms to that station at its middle. | exception to R43 | `wasm/stations.rs` `anchor_joined`, `beside_level` | `wasm/station_join_tests.rs` `t5067_merge_only_within_twelve_percent_and_snap_pick_to_station` |
| R54 | A station on a joint keeps its platforms on its home piece, whatever track counts the pieces there have. | rule | `net/stations.rs` `home_of`, `home_track`; `net/validate.rs` `check_node_with`; `world/remap.rs` `TrackRemap::home` | `wasm/trackflip_tests.rs` `t5861_a_station_where_the_count_changes_stays_on_the_joint` |
| R60 | Reshaping track never moves a platform to the other side of its track; only joining pieces that run opposite ways swaps sides. | rule | `net.rs` `FACE_LEFT`, `PlatformAt`; `world/remap.rs` `TrackRemap::platform` | `wasm/onetrack_tests.rs` `a_flip_keeps_the_platform_on_its_track` |

### Line routing, cycles and stops

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R18 | A line's stops are in two runs, out (run 0) and back (run 1), and each stop names a station, a single track and a side. | rule | `runs.rs` `Runs`, `RunStop`, `share_ends`, `serve_unserved`, `net/cycle.rs` `CycleRuns`, `net/validate.rs` `check_route_with`, `save/migrate_runs.rs` `derive_legacy_runs`, `world/load.rs` `reload_with` | I1, I2, `runs_tests.rs#t6392_a_stop_in_neither_run_fails_the_line_check`, `runs_tests.rs#t6392_migration_keeps_partner_when_neither_run_serves_a_stop`, `save/tests.rs#t6392_a_saved_stop_in_neither_run_loads_in_run_1` |
| R19 | Out-and-back is an editor shortcut that writes run 1 as run 0 reversed. | rule | `wasm/turns.rs` `CycleInput::of` | `net/cycle_tests.rs` |
| R21 | One router finds each line's quickest full round trip in seconds (running, dwells, turnarounds and the listed prices), and the line stores it once. | rule | `net/cycle.rs` `route_cycle`, `cycle_cost`, `apply_runs`, `invariants.rs` `line_gap`, `net/validate.rs` `check_route_with` | I1; `net/cycle_tests.rs`, `wasm/mend_tests.rs` `t6270_a_balloon_that_cannot_turn_at_its_first_stop_is_broken` |
| R22 | Each end of an open line is one stop shared by both runs: the arriving run holds the player's pick and the leaving run copies it. | rule | `runs.rs` `is_pinned`, `share_ends`, `end_pin`, `settle_auto`; `world/remap.rs` `TrackRemap::Hand`, `TrackRemap::Home` | I2; `runs_tests.rs` `t6030_share_ends_one_stop_collapses_same_plat`; `wasm/exact_tests.rs` `t6017_exact_station_click_pins_and_breaks`, `t6019_exact_end_click_keeps_far_end`, `t6019_exact_platform_click_allows_partway_reversal`, `t6030_shared_end_pin_stored_once`; `wasm/stop_edit_tests.rs` `t5685_click_path_is_the_commit` |
| R48 | Once an exact line has run, all its stops are set, and opening or turning its loop keeps the return run's set stops. | rule | `runs.rs` `settle_auto`, `autofill_in`, `opened`; `wasm/lines.rs` `open_loop` | `wasm/exact_tests.rs` `t6017_exact_station_click_pins_and_breaks`; `wasm/turn_tests.rs` `t6017_exact_loop_turn_keeps_return_pins`, `t6030_open_loop_keeps_return_pins` |
| R49 | A stop the player sets to one way stays in its run until the player sets it both ways or it becomes an end. | rule | `runs.rs` `RunStop`, `autofill_in`; `wasm/lines.rs` `one_way_stop`; `save/migrate_runs.rs` `derive_legacy_runs` | `runs_tests.rs` `t6029_one_way_keeps_picked_platform`, `t6128_old_one_way_mark_on_an_end_keeps_it_in_both_runs` |
| R50 | A station only one run can stop at goes in the run that passes it on the line's current round trip when given, else its quickest through the other stops. | rule | `runs.rs` `autofill_in`; `net/cycle.rs` `plain_cycle` | `wasm/oneleg_tests.rs` `t3672_lines_saved_before_the_rule_load` |
| R77 | After a stop edit on a normal open line, its stops take the quickest order found for its stations, keeping their previous order on a tie. | rule | `wasm/order_table.rs` `HopTable`, `solve_near`, `solve_wide`, `quickest_runs`; `wasm/platforms.rs` `commit_line_in` | `wasm/tests/route_tests.rs` `t6283_click_order_does_not_change_the_round_trip` |
| E33 | A stop hover previews where a click puts the station, without R77's re-order of the other stops (her 12-12). | exception to R36 | `wasm/order_table.rs` `quickest_runs`; `wasm/lines.rs` `click_path` | `wasm/tests/route_tests.rs` `t6283_hover_leaves_out_the_reorder` |
| E23 | A one-way station the line passes on neither run goes in the run with the quicker round trip; fewer reversals only break a tie. | exception to R50 | `runs.rs` `autofill_in`; `net/cycle.rs` `quicker` | `wasm/oneleg_tests.rs` `t3651_passing_tracks_click_order_never_matters`; `net/cycle_tests.rs` `t6120_quicker_prefers_seconds_then_reversals` |
| R44 | An Auto stop whose station can't serve its run's direction uses another station of its complex, the one it used before if possible, else the nearest, or skips that run. | rule | `runs.rs` `autofill`, `resplit_routed`; `perdir.rs` `serving_station`; `world/load.rs` `settle_lines` | `runs_tests.rs`, `wasm/stand_in_tests.rs` |
| R45 | A tap on another node of a stop's station puts that node in the stop's place. | rule | `perdir.rs` `stand_in`, `wasm/standin.rs` `stand_in_tap` | `wasm/stand_in_tests.rs` |
| D4 | A clicked stop goes on the quickest slot and platform, every one priced; ties go after the last stop, then to closest stops, then run 0. | divergence | `wasm/platforms.rs` `choose_runs`, `choose_runs_cost`; `wasm/lines.rs` `best_runs`, `one_way_stop`; `wasm/route_search.rs` `slot_orders` | `wasm/stop_edit_tests.rs` `t5685_click_path_is_the_commit`, `t5970_branch_stop_on_turned_exact_line_lands_on_way_out`; `wasm/stop_pass_tests.rs` `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`; `wasm/perdir_tests.rs` `t5686_shift_click_fresh_matches_add_then_one_way` |
| E34 | A slot ruled out on existing track skips new crossovers, except for end moves with automatic crossovers on. | exception to D4 | `wasm/platforms.rs` `choose_runs_in`, `price_slots`; `net/cycle.rs` `route_cycle_bounded` | `wasm/stop_edit_tests.rs` `t6342_bounded_pick_matches` |
| E17 | A tap on a node a run of the line already stands at takes the stop out. | exception to R45 | `perdir.rs` `stand_in`, `wasm/standin.rs` `stand_in_tap` | `wasm/stand_in_tests.rs` |
| E18 | At a through stop, a tap on a node serving only the return run's way makes it that run's stand-in. | exception to R45 | `perdir.rs` `stand_in`, `wasm/standin.rs` `stand_in_tap` | `wasm/stand_in_tests.rs` |
| R24 | A train stops only at a platform serving the track and direction it arrives on. | rule | `runs.rs` `stand_at` | I2, `wasm/exact_tests.rs` `t6013_circle_on_ring` |
| R25 | A train passes each waypoint in order, on the waypoint's own track. | rule | `vias.rs` `vias_now`, `set_via_runs`; `net/cycle.rs` `route_cycle_in`, `search` | `wasm/vias_tests.rs` `t6022_unreachable_waypoint_breaks_line`, `t6022_runs_once_moves_or_refuses_return_via`, `t6022_one_way_by_track_loop_with_forward_via_stays_running`, `t6040_route_cycle_blocks_wrong_way_via_loop` |
| R52 | When a reorder reverses the stops around a one-way waypoint, the waypoint moves to the run that passes it the right way, else the reorder is refused. | rule | `vias.rs` `set_via_runs`, `hop_vias`; `wasm/platforms.rs` `settle_edit` | `wasm/vias_tests.rs` `t6040_one_way_waypoint_moves_on_reverse_or_refuses` |
| R53 | A waypoint goes in the hop where the round trip is quickest; on double track, ties go to run 0. | rule | `wasm/vias.rs` `via_slot` | `wasm/vias_tests.rs` |
| R26 | A tram line runs only on tram track and a train line never does; an edit that would break this is refused. | rule | `world/reroute.rs` `check` | `wasm/tram_tests.rs` |
| E5 | Deleting a waypoint's track takes the waypoint out. | exception to R25 | `vias.rs` `vias_now` | `wasm/vias_tests.rs` `a_waypoint_moves_the_route_and_the_save_keeps_it` |
| D3 | A ring set both ways runs two independent laps in one line, one each way around. | divergence | `net/cycle.rs` `route_cycle_in` | `net/cycle_tests.rs` |
| E10 | A rerouted exact loop never gets more partway reversals than the lap the player gave it, where a lap of that kind exists. | exception to R21 | `net/cycle.rs` `CycleInput::route` | `net/cycle_tests.rs` `t6021_exact_loops_keep_no_partway` |
| E9 | A loop runs one lap, in run 0 only, when set one way or a balloon (until T-5723). | exception to D3 | `net/paths.rs` `runs_once`; `net/cycle.rs` `CycleInput::of`, `apply_runs`; `net/edit.rs` `set_line` | `wasm/loop_way_tests.rs`, `wasm/loop_tests.rs`, `wasm/balloon_tests.rs` |
| R62 | Closing a loop on existing track that takes trains around only one way sets it One way (even if a new crossover could make lap 1). | rule | `wasm/lines.rs` `set_stops_data`, `set_line_with_trains`, `close_way` | `wasm/loop_way_tests.rs` `t6122_loop_closed_on_one_way_track_is_set_one_way` |
| R76 | A ring set both ways that can't run the other way is set One way when an older save loads, as R62 does (her 12-12). | rule | `wasm/mend.rs` `one_way_old_rings`, `wasm/lines.rs` `close_way` | `wasm/loop_way_tests.rs` `t6332_old_ring_on_one_way_track_loads_one_way` |
| E20 | Stops move between a line's runs only where the round trip then takes no longer. | exception to R19 | `runs.rs` `resplit_routed` | `wasm/tracksel_tests.rs` `t3662_one_kerbside_piece_switched` |
| R56 | A rail line runs only when all its track, stations and platforms are built; until then it is planned. | rule | `service/build.rs` `build_line` | `tests.rs` `a_partly_built_line_waits_for_construct_and_runs_once_whole`, `an_unbuilt_station_keeps_a_line_planned`, `a_wholly_planned_line_previews_its_plan_without_running` |
| R67 | Clicking another platform at a stopped station moves that stop there, unless the line already passes that platform that way without stopping, which adds a stop there. | rule | `wasm/platforms.rs` `move_target`, `passes_unstopped`; `runs.rs` `stand_at` | `wasm/plats_tests.rs` `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`, `t6144_her_quad_loop_adds_a_stop_per_passed_platform` |
| R71 | On an exact line, every stop in `made` (including both laps of a two-way ring) is one numbered row, and every lit platform circle shows its stops' numbers. | rule | `net/cycle.rs` `made`, `line_runs_once`; `wasm/lines.rs` `line_visits`, `tiers_in`; `wasm/platforms.rs` `line_platforms`, `platform_reach`, `plat_pin`, `line_platform_visits`; `app/src/game/exactRows.ts` `exactRows`, `platNumbers` | `wasm/plats_tests.rs` `t6205_reopened_one_way_loop_pairs_second_stop_both_ways`, `t6205_her_reopened_one_way_loop_lists_way_back_stops`, `t6205_real_saves_invariant_every_lit_platform_has_visit`, `t6207_her_ring_start_circle_has_its_number`; `wasm/exact_tests.rs` `t6013_circle_on_ring`; `app/src/game/exactRows.test.ts` |

### Turnbacks and auto-laid crossovers

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R74 | Where a station's own tracks meet a different count, two or more carrying on, they run far enough past its platform to lay a turnback. | rule | `throat.rs` `turn_run_out`, `loops.rs` `run_out`, `passing.rs` `passing_windows`, `wasm/rebuild.rs` `windows` | `wasm/turns_tests.rs` `t6276_a_line_turns_back_at_a_passing_station` |
| R80 | When no turnback crossover fits right past the platform, the game looks up to 450 m along the line's own tracks, past branches other than a single track branching off. | rule | `wasm/turns.rs` `lay_turn`, `wasm/crossovers.rs` `spot_on_side_ex`, `pair_walk.rs` `turn_step_clear`, `pair_past_merge`, `pair_past_junction`, `net/conns.rs` `tracks_into`, `stubturn.rs` `stub_walk`, `stub_at`, `throat.rs` `throat` | `wasm/turns_tests.rs` `t6323_a_line_turns_back_past_short_passing_tracks`, `t6313_a_line_turns_back_past_a_junction` |
| R27 | A train turns back only at a stop, a track end, a turn point an end stop lends, or a train length plus 40 m past a branch. | rule | `platgoal.rs` `reachable_places`; `shunt.rs` `shunt_back`, `shunt_m`, `shunt_walk`, `shunt_span`, `steps_on_at`; `compile.rs` `shunts_from`, `shunt_ok`; `stubturn.rs` `stub_at`, `stub_shunt_in`, `stub_shunt_out`, `wrong_cost`; `net/cycle.rs` `next`, `search`; `net/validate.rs` `end_turns_on` | `her_cases_tests.rs`, `wasm/stubturn_tests.rs`, `wasm/turns_tests.rs`, `wasm/balloon_tests.rs` |
| R28 | Each turn back costs the line's turnaround time, and a late train still stands at least 60 s. | rule | `params.rs` `TURN_MIN_S` | `timing/tests.rs` |
| R29 | A train never turns back at a waypoint. | rule | `net/cycle.rs` `search` | `wasm/vias_tests.rs` |
| R31 | No track's direction changes to let a train turn. | rule | `wasm/turns.rs` `lay_turn` | `wasm/wrongway_tests.rs` |
| D1 | The game lays new crossovers only where the line has no round trip on existing track, or where one saves more than 20 s. | divergence | `net/propose.rs` `propose_cycle`, `cands`; `wasm/turns.rs` `lay_input`, `lay_turn`; `wasm/platforms.rs` `choose_runs`, `choose_runs_in` | `net/cycle_tests.rs`; `wasm/turns_tests.rs`; `wasm/tests/route_tests.rs` `t6073_ring_clicked_in_order_keeps_its_order`; walk.mjs |
| R73 | A train running against its track's way goes at most 40 km/h once it is more than 450 m from where it turns back. | rule | `stubturn.rs` `stub_at`, `wrong_cost`; `service/build.rs` `build_run`; `params.rs` `WRONG_WAY_V` | `wasm/wrongway_tests.rs` |
| D6 | Loaded lines without crossover space on built track turn at the last stop without added delay under an alert, and each new update retries stopped lines and legacy turns once. | divergence | `wasm/saves.rs` `load`, `wasm/mend.rs` `mend_one`, `retry_legacy`, `wasm/turns.rs` `try_turns`, `net/cycle.rs` `search`, `invariants.rs` `legacy_turn` (alert and scheduling in T-6300) | `wasm/mend_tests.rs` `t6353_stopped_line_retried_once_per_update`, `t6299_old_save_end_without_room_runs`, `t6299_mend_rollback_keeps_the_turnback` |
| D2 | A Terminal station always gets arrival-side scissors on the arrival track and its partner, whatever the cycle needs. | divergence | `wasm/turns.rs` `ensure_terminal_scissors`; `wasm/crossovers.rs` `other_platform_slot` | `wasm/crossover_tests.rs`, `wasm/turns_tests.rs` `t6215_a_terminal_x_takes_the_partner_track` |
| R63 | A crossover the player removes from a line's proposals is never laid again for that line through the same spot. | rule | `wasm/turns.rs` `drop_auto_crossover`, `lay_input`, `on_dropped` | `wasm/turns_tests.rs` `t5834_a_dropped_crossover_is_not_laid_again`, `t6127_a_drop_names_its_crossover_by_spot` |
| R64 | Removing a proposed crossover is refused when the line ran before and would no longer run after. | rule | `wasm/turns.rs` `drop_auto_crossover` | `wasm/turns_tests.rs` `t6127_dropping_the_last_way_to_turn_back_is_refused` |
| E28 | A Terminal scissors leg the player removed is not laid again (and its spot vetoes both X diagonals if re-laid). | exception to D2 | `wasm/turns.rs` `ensure_terminal_scissors` | `wasm/turns_tests.rs` `t5834_a_terminal_scissors_leg_stays_dropped` |
| E29 | A branch drawn from track inside a station's curve is laid just past the curve. | exception to R59 | `net/spread.rs` `Push::throat`, `wasm/draw.rs` `branch_end` | `wasm/spread_tests.rs` `t5880_branch_on_station_s_moves_past_it`, `t6395_a_branch_past_a_station_curve_leaves_its_spread_as_laid` |
| E30 | A train turning back at a stop whose platform the player set turns on that platform alone, Terminal or not; the Terminal still lays its scissors. | exception to R28 | `capacity.rs` `turn_places`, `turn_spreads`; `runs.rs` `platform_set`, `end_platform_set`; `wasm/crossovers.rs` `terminal_alt_ends`; `wasm/runrows.rs` `line_run_rows`; `app/map/terminalBays.ts` `terminalEnds` | `wasm/crossover_tests.rs` `t6200_a_set_end_keeps_its_platform_at_a_terminal` |
| E31 | Lengthening or shortening a platform that ends at a loose track end keeps that end in place and moves the rest along the track. | exception to R42 | `wasm/stations.rs` `lengthen_op`, `end_kept_op`, `wasm/edits.rs` `anchor_moved_op` | `wasm/tests/reach_tests.rs` `t6315_end_station_keeps_its_end_when_lengthened_or_shortened` |
| E32 | With automatic crossovers on, lengthening a platform moves automatic crossovers in its way beyond it, built ones charged as new and shortened to fit (target: T-6340), except Terminal scissors. | exception to R42 | `wasm/stations.rs` `reached_turnbacks`, `lengthen_op`, `wasm/turns.rs` `drop_turnback_ops`, `lay_line`, `sketch_cleanup_turnbacks` | `wasm/tests/reach_tests.rs` `t6315_automatic_crossovers_off_keeps_the_planned_junction`, `t6315_terminal_scissors_stay_put`, `t6315_drawn_crossover_stays_put`, `t6315_relay_cost_matches_the_charge_and_leaves_no_unused_blueprints` |
| E7 | A turn back holds the station's turning places at least 4 minutes in all: every platform track at a Terminal, half of them elsewhere. | exception to R28 | `capacity.rs`, `throat.rs` | `capacity/tests.rs`, `wasm/stubturn_tests.rs` |
| E27 | A train turning on another line's platform track takes 25 s longer. | exception to R28 | `capacity.rs`, `throat.rs` | `capacity/tests.rs`, `wasm/stubturn_tests.rs` |

### Track edits under lines

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R32 | An edit applies first, and lines it did not touch keep their stored cycle unchanged. | rule | `world/reroute.rs` `apply_rerouted`; `world/remap.rs` `TrackRemap`, `TrackRemap::Hand`, `TrackRemap::Home` | I1; `world/impact_tests.rs` |
| R33 | A line the edit touched is routed again, or marked broken and not running when no cycle remains. | rule | `world/reroute.rs` `apply_rerouted` | I1; `world/impact_tests.rs` |
| E35 | A direction change that would leave a line with no way to run is refused, naming the line; lines that would take another way are listed first, before you confirm. | exception to R33 | `app/src/game/oneWay.ts` `confirmWays`, `wasm/oneway.rs` `track_way_effects` | `wasm/oneway_tests.rs` `a_line_with_no_other_way_refuses_it_naming_the_line` |
| R34 | An edit lists the lines it affects without asking for confirmation. | rule | `world/impact.rs` `LineImpact` | `world/impact_tests.rs` |
| R35 | Removing a stop, platform or station always succeeds, from every run that stopped there, even if the line then stops running. | rule | `wasm/crossovers.rs` `run_line_turnbacks_core`; `wasm/lines.rs` `removal_runs` | `wasm/stop_edit_tests.rs` `t6094_removing_a_stop_takes_it_out_of_both_runs` |
| R36 | A preview is a dry run of the real edit, so the preview and the edit always agree. | rule | `wasm/edits.rs` `dry`; `world/history.rs` `dry_apply`; `wasm/route_search.rs` `turn_offers`, `close_offer`; `wasm/lines.rs` `loop_tiers`, `click_path`, `best_runs` | I4; `runs_tests.rs` `t5416_can_equals_click_and_dry_is_clean`, `t5475_previews_leave_the_game_as_it_was`, `t5416_group_b_asymmetric_exact_and_stop_tiers`; `world/impact_tests.rs` `t5496_removal_report_parity`; `wasm/turn_tests.rs` `t5682_loop_marker_parity_on_teardrop_tail`, `t5794_stop_tiers_equals_marker_tiers_overlaid_with_loop_tiers`; `wasm/stop_edit_tests.rs` `t5685_click_path_is_the_commit`, `t6345_click_reuses_hover_pick`; `wasm/lane_preview_tests.rs` (`t5858_previews_draw_the_trial_rails`); `wasm/tests/route_tests.rs` `t6102_plain_ring_with_midpiece_stations_closes_at_either_end` |
| E25 | Stop markers away from the pointer come from the line's stored route only; whether a click there would reverse or be refused shows on hover. | exception to R36 | `wasm/lines.rs` `tiers_in` | `wasm/tests/route_tests.rs` `stop_tiers_follow_the_line_tool` |
| E26 | A ring set both ways whose return lap can't be routed shows as broken (`NoLapBack`), keeping its setting, not as a one-way loop, except when an older save loads (R76). | exception to D3 | `net/cycle.rs` `route_cycle_in`; `net/validate.rs` `check_route_with` | `wasm/loop_way_tests.rs` `t6122_both_ways_ring_on_one_way_track_is_broken`, `t6122_broken_ring_mends_when_track_allows`; `world/impact_tests.rs` `t5668_ring_without_partner_return_loaded_with_none_and_stale_lap1_loads_broken` |

### Drawing and stand points

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R37 | The map draws lines and track only along the sim's per-track paths, and the track tool snaps to those same paths. | rule | `wasm/polylines.rs` `rail_polylines`, `line_polylines`, `wasm/draw.rs` `trial_drawn`, `preview_route_pieces`, `drawn.rs` `corner_spots` (reshape squares), `net/stations.rs` `station_slot_offs`, `app/workers/railPolylines.ts` `lineRailsOf`, `app/map/networkLines.ts` `rowStrokes`, `app/map/drawnJoins.ts` `drawnJoinBreaks`, `app/map/networkEdges.ts` `railPoints`, `app/map/trackStrokes.ts` `railHit`, `app/map/snapIndex.ts` `edgePad` | I5; `wasm/polylines_tests.rs` (`t5857_station_offsets_are_the_drawn_rails`), `wasm/lane_preview_tests.rs` (`t5858_previews_draw_the_trial_rails`, `t6028_corner_squares_sit_on_the_drawn_middle`), `app/map/railHit.test.ts` |
| E19 | One line stroke follows both rails from their middle as they part and close unless platforms separate them or one track is planned. | exception to R37 | `wasm/polylines.rs` `line_polylines_in`, `stroke_groups`; `compile.rs` `shares_line_stroke` | I5 (`wasm/polylines_tests.rs` `check_strokes`); `wasm/polylines_tests.rs` `t6004_two_way_plain_double_is_one_stroke_on_the_middle`, `t6004_out_and_back_over_a_double_is_one_stroke`, `t6004_pushed_apart_double_keeps_a_stroke_per_track`, `t6364_loop_pair_closes_onto_single`; `app/map/strokeWidth.test.ts`, `checks/drawn-joins.mjs` |
| R38 | A piece of n tracks is drawn exactly as n single tracks at their true offsets, each one width per view, zoom and track kind. | rule | `app/map/strokeWidth.ts`, `app/map/rendererParts.ts` `laneState`, `app/map/rendererShaders.ts` `STROKE_VS` | `app/map/strokeWidth.test.ts`, `app/map/railHit.test.ts`; walk.mjs |
| R39 | Lines sharing a track are drawn side by side, each slot one line stroke wide, around one middle per place that every line of the ribbon reads. | rule | `app/map/bandConstants.ts` `slotShift`, `bandWidth` | `app/map/bandConstants.test.ts`; `app/map/ribbonSlots.test.ts`; walk.mjs |
| R40 | A train's stand point at a stop lies on its platform's track. | rule | `net/paths.rs` `start_stand`, `arrive_stand` | I5 |

## Part C: Keeping the table

- **Rows change only with behaviour.** A bug fix makes the code match an existing row and does not touch this page.
- **Enforcement.** `checks/gates.mjs` runs `checks/track-rules.mjs` (row shape, and every Code and Check link resolves)
  whenever track code, app code, or this page changes, and refuses a landing on any problem.
