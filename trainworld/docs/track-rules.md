# Track rules

This page is the model of track, stations and lines. Rows marked `(target: T-…)` become true when that stage lands;
every other row names code that exists today. `docs/track-and-service.md` section 6.1 is the detail behind these rows.

**Core principle (Anita, 2026-12-05).** Follow standard rail sims (NIMBY Rails, Transport Fever 2) and physical
reality closely. Every place we differ is a planned divergence with its own row; there are no unplanned ones.

**Rule precedence.** When two rules disagree, the higher one wins:

1. An explicit player act: a clicked end or track, a picked platform, a bought Terminal, a removal.
2. Existing things staying put: placed rails, crossovers, other lines' routes.
3. The cheapest automatic choice: the shortest full cycle, the fewest new crossovers.
4. Looks: uniform width, tight packing.

**What the player set stays; the rest is cheapest (Anita, 2026-12-09).** Each stop is either set by the player (its
station, platform, direction of arrival, and its place in the order when the act named one) or left to the game. On an
exact line every stop is set, where clicked or where the line first ran (`R48`). On a normal line, what the player sets
by hand counts as set too: a clicked platform or a shift-clicked one-way stop, and a waypoint, which
stays on the route or the line shows broken (target: T-6022). A set stop is kept at any cost. A click that can't be
honoured is refused with its reason; an edit elsewhere that makes a set stop impossible is applied and the line shows
as broken. Nothing the game does moves, drops or adds a set stop.
Everything not set goes by cost: the cheapest full round trip in real seconds, plus the stated prices: a new crossover
must save more than 20 s (`D1`), wrong-way running costs 20 s per 450 m past a station's throat, and changing ends
costs one price, partway or at an end. An Auto stop leans 1.5 s toward the platform fewest other
lines use, so lines spread over platforms about equally quick; the 1.5 s is Anita's for now (2026-12-09). On a normal
line a partway reversal is priced like any other turn and taken when it is quickest. Existing stops keep their order,
and a tie keeps what the line had (an Auto stop leans 0.05 s to where it was).

## Part A: The model

**Track.** A single track is the only real unit. Every disambiguation, every connection and every complex behaviour
works on single tracks. A piece (a bundle of side-by-side tracks: single, double, quad or more) is how tracks are saved
and drawn, and the player may draw and think in pieces, but a quad is four singles and a double is two. Each track keeps
its own offset profile, set when it is placed, so a placed rail never moves because something was built beside it.
Tracks connect end to end at nodes through stored moves (switches); flat crossings, ramps and levels are properties of
tracks, not of pieces.

**Station and platforms.** A station sits on one or more adjacent single tracks. A platform touches the tracks beside
it and serves them; side, island and one-side layouts shift the station's own tracks to make room. A platform serves
both directions unless all of its tracks run one way. A platform's edges are saved as left or right of its own piece's
drawn direction, so dragging or reshaping track never moves a platform to the other side of its track; only joining
pieces that run opposite ways swaps them, with the piece.

**Line and stop list.** A line is a closed stop list: run 0 out and run 1 back, each stop naming a station, a single
track and a side. The router finds the cheapest full cycle (run 0, turn, run 1, turn) in effective seconds, and the line stores it. The stop order is the player's: an edit routes it as given, and only Sort stops reorders it. Out-and-back is an
editor convenience that writes run 1 as run 0 reversed; it is not a second model.

**Editing and turnbacks.** An edit is applied first. Lines it did not touch keep their stored cycle unchanged; lines it
touched are routed again, or marked broken and not running when no cycle exists. Edits never ask for confirmation; they
report the affected lines. A train turns back only where real track lets it: at a track end, through a crossover, or by a
stub move. A separate proposer runs after the plain search: it lays the crossovers the cheapest cycle needs where none
closes on existing track, or one that makes it more than 20 s faster. A stop edit that closes no cycle on existing
track lays the proposer's crossovers first and is then routed; a new Terminal end gets its scissors once the line has
a route. A stop click ranks every slot by the cycle its commit builds, turnbacks an end-moving slot would lay included
at `D1`'s 20 s each when crossovers are built automatically, so crossovers left by earlier ends never decide the order. Those two auto-laid crossover rules, the proposer (`D1`) and Terminal scissors (`D2`), are the only crossover divergences.

**Two-way rings (`D3`).** A ring set both ways runs two independent laps in one line, one each way around: the third planned divergence.

**Quickest slot (`D4`, Anita 2026-12-09).** A clicked stop goes in the slot where the line's round trip is quickest; in
NIMBY Rails and Transport Fever 2 it goes where the player puts it in the list. The fourth planned divergence.

## Part B: The rules table

Each row is one plain sentence of at most 30 words with at most one condition. `exception to Rn` names its parent rule.
Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `checks/`.

### Track placement, offsets and spread

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R1 | Every track is its own unit; a piece only groups side-by-side tracks for saving and drawing. | rule | `compile.rs` `compile_piece` | `wasm/quad_piece_tests.rs` |
| R2 | A piece holds any number of tracks from one up to the track limit. | rule | `tracks.rs` `MAX_TRACKS` | `wasm/addtrack_tests.rs` `t4024_side_and_refusals` |
| R3 | A placed rail never moves when other track is laid, split, joined or branched beside it. | rule | `drawn.rs` `track_pos_at` | I3; `wasm/offset_tests.rs` `assert_rails_kept` |
| R4 | A rail's drawn path depends only on the offset profile stored on its own track record. | rule | `drawn.rs` `track_off_at`, `ends.rs` `end_eases` | I3, I5 |
| R5 | A new track starts exactly at the clicked end and finishes exactly on the rail it joins. | rule | `wasm/route.rs` | `wasm/connect_tests.rs`, `wasm/anchor_tests.rs` |
| R6 | Between its two ends, a new track tapers, then shifts sideways, and is refused when neither fits. | rule | `ends.rs` `end_eases`, `lateral.rs` `taper_lens`, `fits`, `world/reroute.rs` `end_ops` | `wasm/offset_tests.rs` |
| R7 | Splitting a track cuts its stored offset profile at the cut, and joining two tracks concatenates their profiles. | rule | `lateral.rs` `slice_lateral` | I3 |
| R8 | Station spread is worked out only on platform edits, track-count changes, or plain continuations a push reaches (non-crossover branches/narrowings there are refused); undo restores stored spread. | rule | `net/stations.rs` `set_station_spread`, `ends.rs` `opened_spreads`, `world/ops.rs` `apply_spread_updates` | `wasm/spread_tests.rs` |
| E1 | A station's spread moves that station's own tracks apart. | exception to R3 | `net/spread.rs` `station_spread` | `wasm/spread_tests.rs`, I3 |
| E2 | The move tool moves the track the player picked. | exception to R3 | `wasm/move_plan.rs` | `wasm/move_plan_tests.rs` |
| E3 | Deleting a track removes that rail. | exception to R3 | `wasm/oneway.rs` `delete_track` | `wasm/trackedit_tests.rs` |
| E16 | A single track's end linked onto a track of a wider piece is drawn where that track is drawn. | exception to R4 | `drawn.rs` `linked_end_offs`, `track_off_at` | `wasm/polylines_tests.rs` |

### Switches, crossings and levels

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R9 | Tracks connect end to end at a node through stored moves, and a train may take only a stored move. | rule | `compile.rs` `moves_from`, `move_ok`; `ends.rs` `leads_at` | I1, `wasm/mend_tests.rs` `t6098_bastioni_last_stop_round_trips` |
| R10 | Two tracks crossing on one level without a move between them form a flat crossing that trains pass straight over. | rule | `wasm/stroke.rs` `trial_crossings` | `wasm/diamond_tests.rs` |
| R11 | Tracks on different levels never meet unless a ramp joins them. | rule | `lv.rs` `levels`, `wasm/flyover.rs` `plan_flyover` | `wasm/flyover_tests.rs`, `wasm/ramp_tests.rs` |
| R12 | Setting a track's direction never re-lays any track. | rule | `wasm/oneway.rs` `set_tracks_way` | `wasm/oneway_tests.rs` |
| R55 | A track at any count is set by the player, or automatic: singles follow their ends, doubles keep the running side, and 3+ tracks follow their connections. | rule | `tracks.rs` `TrackRec::set`; `bundle_ways.rs` `takes_way` | `wasm/exact_tests.rs` `t6080_reversed_double_keeps_its_way`, `t6080_exact_flip_sets_the_track`; `wasm/bundle_ways_tests.rs` `t6080_a_level12_save_runs_as_it_did` |
| D5 | An exact-stop click on an automatic 2+ track's opposite circle adds that direction, dropped once no line uses it; only arrows set a track (Anita 12-10, target: T-6119). | divergence | `wasm/platforms.rs` `place_flexible`, `flex_way_ops_for` | `wasm/exact_tests.rs` `t6080_exact_flip_sets_the_track` |
| R57 | A route of 2+ tracks drawn onto several pieces across meets them one to one in compiled lateral order, around any track end the pointer names. | rule | `net/conns.rs` `bundle_pick`, `nearest_pairs`; `app/src/map/trackSnap.ts` `pointerJoin` | `wasm/lane_preview_tests.rs` `t6081_quad_rejoins_loose_ends_one_to_one`, `t6081_a_quad_into_a_junction_pairs_one_to_one`; `wasm/conns_tests.rs` `t5186_bare_quad_defaults_wwee_and_double_merges_preserve_directions` |
| R58 | A paired track end or one-way single that no move uses at a two-sided non-station node shows the converging or diverging badge. | rule | `compile.rs` `node_unusable`, `one_sided` | `wasm/lane_preview_tests.rs` `t6081_opposite_ways_join_shows_unusable_badge`; `wasm/lanes_tests.rs` `t3164_one_way_pieces_no_train_can_use`, `t6081_a_loose_node_of_several_pieces_shows_no_marker` |
| R13 | A crossover is an ordinary single track joining two tracks, laid by the player wherever it fits. | rule | `wasm/crossovers.rs` `plan_manual_crossover` | `wasm/crossover_tests.rs` |

### Stations and platforms

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R14 | A station sits on one or more adjacent single tracks, such as the middle two of a quad. | rule | `wasm/stations.rs` `anchor_plan`; `world/remap.rs` `TrackRemap::Home` | `wasm/trackplat_tests.rs` |
| R15 | A platform serves the tracks it touches. | rule | `net/stations.rs` `platform_tracks_of`, `net/stations.rs` `home_track` | `wasm/platpic_tests.rs` |
| R16 | Choosing island, side or one-side platforms shifts the station's own tracks to make room. | rule | `net/spread.rs` `station_spread` | `wasm/spread_tests.rs` |
| R17 | A platform serves one direction only when every track it touches runs one way. | rule | `net/stations.rs` `platform_one_way` | `wasm/onetrack_tests.rs` |
| R41 | A platform runs on across a joint where all its tracks continue in line onto one piece of the same kind and building state. | rule | `Network::platform_walk`, `net/stations.rs` `anchor_continues_across` | `wasm/lanes_tests.rs` `t5603_a_joint_made_joinable_under_a_platform_stays_in_the_edit`, `t5602_drawn_loop_at_an_offset_joint_is_laid_on_load`, `t5418_unjoinable_inline_node` |
| R42 | A station is refused where its platform would reach a joint it cannot run on across, naming what changes there (`Meets`). | rule | `Network::platform_clear`, `net/stations.rs` `check_anchor`, `room_issue`, `anchor_continues_across`; `world/join.rs` `unjoin_near` (bare-end and node stations until T-5861) | `wasm/lanes_tests.rs` `t5418_unjoinable_inline_node`; `wasm/tests/platform_tests.rs` `a_joint_that_cannot_be_merged_says_so`, `a_platform_with_no_spot_that_fits_says_how_long_one_fits`; `her_cases_tests.rs` `her_p1_station_stays_where_clicked_near_a_joint`; `wasm/tests/reach_tests.rs` `platform_room_refusals_name_what_is_reached` |
| R43 | A station click places the station at the clicked point of a track under the pointer, or is refused with its reason. | rule | `app/src/map/stationTool.ts` click (`firstAccepted` over `tk.alts`), `wasm/stations.rs` `anchor_plan` | `her_cases_tests.rs` `her_p1_station_stays_where_clicked_near_a_joint`, `wasm/station_sweep_tests.rs` `t5787_station_stays_where_clicked_near_a_joint`; `checks/t671-station-snap-check.mjs` |
| E14 | A click within 5 m of a loose track end, or up to 30 m past it, places an end station on that end. | exception to R43 | `wasm/stations.rs` `bare_end_at`, `anchor_clear_of`; `app/src/map/trackSnap.ts` `danglingEndSnap` | `wasm/tests/reach_tests.rs` `a_station_near_a_bare_end_goes_on_the_end_and_a_junction_still_refuses` |
| E15 | A click over another station's platform adds platforms to that station at its middle. | exception to R43 | `wasm/stations.rs` `anchor_joined`, `beside_level` | `wasm/station_join_tests.rs` `t5067_merge_only_within_twelve_percent_and_snap_pick_to_station` |
| R54 | A station on a joint keeps its platforms on its home piece, whatever track counts the pieces there have. | rule | `net/stations.rs` `home_of`, `home_track`; `net/validate.rs` `check_node_with`; `world/remap.rs` `TrackRemap::home` | `wasm/trackflip_tests.rs` `t5861_a_station_where_the_count_changes_stays_on_the_joint` |

### Line routing, cycles and stops

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R18 | A line is a closed stop list of run 0 out and run 1 back, each stop naming station, single track and side; an open line's runs share each end. | rule | `runs.rs` `Runs`, `RunStop`, `share_ends`; `net/cycle.rs` `CycleRuns` | I1, I2 |
| R19 | Out-and-back is an editor shortcut that writes run 1 as run 0 reversed. | rule | `wasm/turns.rs` `CycleInput::of` | `net/cycle_tests.rs` |
| R20 | A line's cycle is written by one writer, routed by one router and stored once. | rule | `net/cycle.rs` `route_cycle` + `apply_runs` | I1 |
| R21 | The router takes the cheapest full cycle, counting running, dwell and turnaround time in seconds. | rule | `net/cycle.rs` `route_cycle`, `cycle_cost` | `net/cycle_tests.rs` |
| R22 | At a shared open-line end, the arriving copy holds the pin, the departing mirrors it unpinned, and a line of one stop stores it once, in run 0. | rule | `runs.rs` `is_pinned`, `share_ends`, `end_pin`, `settle_auto`; `world/remap.rs` `TrackRemap::Hand`, `TrackRemap::Home` | I2; `runs_tests.rs` `t6030_share_ends_one_stop_collapses_same_plat`; `wasm/exact_tests.rs` `t6017_exact_station_click_pins_and_breaks`, `t6019_exact_end_click_keeps_far_end`, `t6019_exact_platform_click_allows_partway_reversal`, `t6030_shared_end_pin_stored_once`; `wasm/stop_edit_tests.rs` `t5685_click_path_is_the_commit` |
| R48 | Once an exact line has run, every stop of it is pinned (a shared end once, R22), and opening or turning a loop keeps its way-back pins. | rule | `runs.rs` `settle_auto`, `autofill_in`, `opened`; `wasm/lines.rs` `open_loop` | `wasm/exact_tests.rs` `t6017_exact_station_click_pins_and_breaks`; `wasm/turn_tests.rs` `t6017_exact_loop_turn_keeps_return_pins`, `t6030_open_loop_keeps_return_pins` |
| R49 | A stop the player sets one way stays in its run until she sets it both ways or it becomes an end. | rule | `runs.rs` `RunStop`, `autofill_in`; `wasm/lines.rs` `one_way_stop` | `runs_tests.rs` `t6029_one_way_keeps_picked_platform`; `wasm/exact_tests.rs` `t6029_exact_one_way_survives_order_stops` |
| R50 | Which run serves a station only one run can stop at is read from the line's cheapest cycle through its other stops, or from the cycle it runs now. | rule | `runs.rs` `autofill_in`; `net/cycle.rs` `plain_cycle` | `wasm/oneleg_tests.rs` `t3672_lines_saved_before_the_rule_load` |
| E23 | A one-way station the cycle passes on neither run goes in the run whose cycle then turns back fewer times, then costs less. | exception to R50 | `runs.rs` `autofill_in` | `wasm/oneleg_tests.rs` `t3651_passing_tracks_click_order_never_matters` |
| R44 | An Auto stop whose station does not serve its run's way stands at the complex station it last stood at while that still serves, else the nearest. | rule | `runs.rs` `autofill`, `perdir.rs` `serving_station` | `runs_tests.rs`, `wasm/stand_in_tests.rs` |
| R45 | A tap on another node of a stop's station puts that node in the stop's place. | rule | `perdir.rs` `stand_in`, `wasm/standin.rs` `stand_in_tap` | `wasm/stand_in_tests.rs` |
| D4 | A stop click places a station where the router's cycle costs least, breaking ties by click order (after the last stop), then stop spread, then earlier slot in run 0. | divergence | `wasm/platforms.rs` `choose_runs`, `choose_runs_cost`; `wasm/lines.rs` `best_runs`, `sort_stops`, `one_way_stop`; `wasm/route_search.rs` `slot_orders` | `wasm/stop_edit_tests.rs` `t5685_click_path_is_the_commit`, `t5970_branch_stop_on_turned_exact_line_lands_on_way_out`; `wasm/stop_pass_tests.rs` `a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each`; `wasm/perdir_tests.rs` `t5686_shift_click_fresh_matches_add_then_one_way` |
| R47 | A stop edit keeps the order it is given; the line's other stops are reordered only by Sort stops. | rule | `wasm/lines.rs` `edited_stops`; `wasm/platforms.rs` `simple_split` | `wasm/stop_edit_tests.rs` `t5684_stop_edits_keep_the_order_given` |
| R51 | Sort stops puts each station in again as a click would (stations on one-way track last), and keeps the order only if quicker. | rule | `wasm/lines.rs` `sort_stops`; `wasm/platforms.rs` `choose_runs_cost` | `wasm/stop_edit_tests.rs` `t5686_sort_stops_picks_quickest_round_trip` |
| E22 | A stop click prices the four slots nearest in a straight line, plus the slot where the line passes the station. | exception to D4 | `wasm/route_search.rs` `shortlist`, `SHORTLIST_K`, `slot_orders`; `wasm/lines.rs` `stopped_at`; `wasm/platforms.rs` `plan_click` | `wasm/scan_tests.rs` `edit_scans_real_nyc` |
| E17 | A tap on a node a run of the line already stands at takes the stop out. | exception to R45 | `perdir.rs` `stand_in`, `wasm/standin.rs` `stand_in_tap` | `wasm/stand_in_tests.rs` |
| E18 | At a through stop, a tap on a node serving only the return run's way makes it that run's stand-in. | exception to R45 | `perdir.rs` `stand_in`, `wasm/standin.rs` `stand_in_tap` | `wasm/stand_in_tests.rs` |
| R24 | A train stops only at a platform serving the track and direction it arrives on. | rule | `runs.rs` `stand_at` | I2, `wasm/exact_tests.rs` `t6013_circle_on_ring` |
| R25 | A train passes each waypoint in order, on the waypoint's own track. | rule | `vias.rs` `vias_now`, `set_via_runs`; `net/cycle.rs` `route_cycle_in`, `search` | `wasm/vias_tests.rs` `t6022_unreachable_waypoint_breaks_line`, `t6022_runs_once_moves_or_refuses_return_via`, `t6022_one_way_by_track_loop_with_forward_via_stays_running`, `t6040_route_cycle_blocks_wrong_way_via_loop` |
| R52 | A reorder that runs a one-way waypoint's stops the other way moves it to the run that passes them in its order, else the reorder is refused. | rule | `vias.rs` `set_via_runs`, `hop_vias`; `wasm/platforms.rs` `settle_edit` | `wasm/vias_tests.rs` `t6040_one_way_waypoint_moves_on_reverse_or_refuses` |
| R53 | A waypoint goes in the hop and place where the line's cycle costs least, run 0's hops first when its track has a partner. | rule | `wasm/vias.rs` `via_slot` | `wasm/vias_tests.rs` |
| E24 | A waypoint prices the four hops nearest in a straight line, plus the hop the line passes it in, and the hop it was in when moved. | exception to R53 | `wasm/vias.rs` `run_hop_cands`; `wasm/route_search.rs` `SHORTLIST_K` | `wasm/scan_tests.rs` `edit_scans_real_nyc` |
| R26 | A tram line runs only on tram track, and a train line never does. | rule | `world/reroute.rs` `check` | `wasm/tram_tests.rs` |
| E4 | A loop set to run one way has run 0 only. | exception to R18 | `wasm/turns.rs` `CycleInput::of` | `wasm/loop_tests.rs` |
| E5 | Deleting a waypoint's track takes the waypoint out. | exception to R25 | `vias.rs` `vias_now` | `wasm/vias_tests.rs` `a_waypoint_moves_the_route_and_the_save_keeps_it` |
| D3 | A ring set both ways runs two independent laps in one line, one each way around. | divergence | `net/cycle.rs` `route_cycle_in` | `net/cycle_tests.rs` |
| E10 | A rerouted exact loop keeps no more partway reversals than its handed lap when a lap of its kind exists. | exception to R21 | `net/cycle.rs` `CycleInput::route` | `net/cycle_tests.rs` `t6021_exact_loops_keep_no_partway` |
| E12 | A balloon loop runs one way around its loop with run 0 only, until bidirectional balloons (T-5723). | exception to R18 | `net/cycle.rs` `CycleInput::of`, `apply_runs`; `net/edit.rs` `set_line`; `net/paths.rs` `runs_once` | `wasm/balloon_tests.rs` |
| E9 | A loop runs once when it is set one way, is a balloon, or has no stored lap 1. | exception to D3 | `net/paths.rs` `runs_once` | `wasm/loop_way_tests.rs` |
| E11 | Out-and-back leaves a station out of a run its platforms cannot serve, unless another station of its complex serves that way. | exception to R19 | `runs.rs` `autofill`, `resplit_routed`; `world/load.rs` `settle_lines` | `runs_tests.rs` |
| E20 | A re-split of a line's stops per run takes effect only where its cycle then costs no more than with the stops it has. | exception to R19 | `runs.rs` `resplit_routed` | `wasm/tracksel_tests.rs` `t3662_one_kerbside_piece_switched` |
| R56 | A rail line runs only when all its track, stations and platforms are built; until then it is planned. | rule | `service/build.rs` `build_line` | `tests.rs` `a_partly_built_line_waits_for_construct_and_runs_once_whole`, `an_unbuilt_station_keeps_a_line_planned`, `a_wholly_planned_line_previews_its_plan_without_running` |

### Turnbacks and auto-laid crossovers

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R27 | A train turns back at its stop (whose arrival track exact stops accept), track end, lent turn point, or shunting train length + 40 m past a switch. | rule | `platgoal.rs` `reachable_places`; `shunt.rs` `shunt_back`, `shunt_m`, `shunt_walk`, `shunt_span`, `steps_on_at`; `compile.rs` `shunts_from`, `shunt_ok`; `stubturn.rs` `stub_at`, `stub_shunt_in`, `stub_shunt_out`, `wrong_cost`; `net/cycle.rs` `next`, `search`; `net/validate.rs` `end_turns_on` | `her_cases_tests.rs`, `wasm/stubturn_tests.rs`, `wasm/turns_tests.rs`, `wasm/balloon_tests.rs` |
| R28 | Turning back takes at least the minimum turnaround time. | rule | `params.rs` `TURN_MIN_S` | `timing/tests.rs` |
| R29 | A train never turns back at a waypoint. | rule | `net/cycle.rs` `search` | `wasm/vias_tests.rs` |
| R31 | No track's direction changes to let a train turn. | rule | `wasm/turns.rs` `lay_turn` | `wasm/wrongway_tests.rs` |
| D1 | A separate proposer lays the crossovers the cheapest cycle needs when none closes on existing track, or one saves more than 20 s. | divergence | `net/propose.rs` `propose_cycle`, `cands`; `wasm/turns.rs` `lay_input`, `lay_turn`; `wasm/platforms.rs` `choose_runs`, `choose_runs_in` | `net/cycle_tests.rs`; `wasm/turns_tests.rs`; `wasm/tests/route_tests.rs` `t6073_ring_clicked_in_order_keeps_its_order`; walk.mjs |
| D2 | A Terminal station always gets arrival-side scissors, whatever the cycle needs. | divergence | `wasm/turns.rs` `ensure_terminal_scissors` | `wasm/crossover_tests.rs`, `wasm/turns_tests.rs` |
| E7 | Short throat turn legs leave track sections, so the station's Turning resource sets the turn's rate: 30 tph at Terminals, 15 at plain ends, +25 s on another line's platform. | exception to R27 | `capacity.rs`, `throat.rs` | `capacity/tests.rs`, `wasm/stubturn_tests.rs` |

### Track edits under lines

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R32 | An edit applies first, and lines it did not touch keep their stored cycle unchanged. | rule | `world/reroute.rs` `apply_rerouted`; `world/remap.rs` `TrackRemap`, `TrackRemap::Hand`, `TrackRemap::Home` | I1; `world/impact_tests.rs` |
| R33 | A line the edit touched is routed again, or marked broken and not running when no cycle remains. | rule | `world/reroute.rs` `apply_rerouted` | I1; `world/impact_tests.rs` |
| R34 | An edit lists the lines it affects without asking for confirmation. | rule | `world/impact.rs` `LineImpact` | `world/impact_tests.rs` |
| R35 | Removing a stop, platform or station always succeeds, even if the line then stops running. | rule | `wasm/crossovers.rs` `run_line_turnbacks_core` | `wasm/stop_edit_tests.rs` |
| R36 | A preview is a dry run of the real edit, so the preview and the edit always agree. | rule | `wasm/edits.rs` `dry`; `world/history.rs` `dry_apply`; `wasm/route_search.rs` `turn_offers`, `close_offer`; `wasm/lines.rs` `loop_tiers`, `click_path`, `order_gap` | I4; `runs_tests.rs` `t5416_can_equals_click_and_dry_is_clean`, `t5475_previews_leave_the_game_as_it_was`, `t5416_group_b_asymmetric_exact_and_stop_tiers`; `world/impact_tests.rs` `t5496_removal_report_parity`; `wasm/turn_tests.rs` `t5682_loop_marker_parity_on_teardrop_tail`, `t5794_stop_tiers_equals_marker_tiers_overlaid_with_loop_tiers`; `wasm/stop_edit_tests.rs` `t5685_click_path_is_the_commit`; `wasm/stop_order_tests.rs` `t6024_drag_hint_is_the_drop`; `wasm/lane_preview_tests.rs` (`t5858_previews_draw_the_trial_rails`) |
| E25 | Markers away from the pointer read only the line's stored route and the track; a reversal or a refused click shows on hover. | exception to R36 | `wasm/lines.rs` `tiers_in` | `wasm/tests/route_tests.rs` `stop_tiers_follow_the_line_tool` |
| E6 | An edit that would put a train line on tram track is refused. | exception to R33 | `world/reroute.rs` `check` | `wasm/tram_tests.rs` |
| E13 | A both-ways ring with no stored lap 1 is routed by the writer on load and after any track edit so it regains lap 1 when track allows. | exception to R32 | `world/load.rs` `reload_with`; `world/impact.rs` `affected_lines`, `rederive_ops` | `wasm/loop_way_tests.rs`, `world/impact_tests.rs` |

### Drawing and stand points

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R37 | The map draws each line along the sim's per-track polylines and works out no geometry itself, and the track tool snaps to them as drawn. | rule | `wasm/polylines.rs` `rail_polylines`, `line_polylines`, `wasm/draw.rs` `trial_drawn`, `preview_route_pieces`, `drawn.rs` `corner_spots` (reshape squares), `net/stations.rs` `station_slot_offs`, `app/workers/railPolylines.ts` `lineRailsOf`, `app/map/networkLines.ts` `rowStrokes`, `app/map/networkEdges.ts` `railPoints`, `app/map/trackStrokes.ts` `railHit`, `app/map/snapIndex.ts` `edgePad` | I5; `wasm/polylines_tests.rs` (`t5857_station_offsets_are_the_drawn_rails`), `wasm/lane_preview_tests.rs` (`t5858_previews_draw_the_trial_rails`, `t6028_corner_squares_sit_on_the_drawn_middle`), `app/map/railHit.test.ts` |
| E19 | A line's rows over one window of a piece are one stroke: on their rail, or on a double's middle unless platforms push it apart or a track is planned. | exception to R37 | `wasm/polylines.rs` `line_polylines_in`, `stroke_groups`; `compile.rs` `shares_line_stroke` | I5 (`wasm/polylines_tests.rs` `check_strokes`); `wasm/polylines_tests.rs` `t6004_two_way_plain_double_is_one_stroke_on_the_middle`, `t6004_out_and_back_over_a_double_is_one_stroke`, `t6004_pushed_apart_double_keeps_a_stroke_per_track`; `app/map/strokeWidth.test.ts` |
| R38 | Every track stroke and line has one width per look, view, zoom and kind, whatever its track count, each track at its centre line plus `spread` times its offset. | rule | `app/map/strokeWidth.ts`, `app/map/rendererParts.ts` `laneState`, `app/map/rendererShaders.ts` `STROKE_VS` | `app/map/strokeWidth.test.ts`, `app/map/railHit.test.ts`; walk.mjs |
| R39 | Lines sharing a track are drawn side by side, each slot as wide as one line stroke. | rule | `app/map/bandConstants.ts` `slotShift`, `bandWidth` | `app/map/bandConstants.test.ts`; `app/map/ribbonSlots.test.ts`; walk.mjs |
| R40 | A train's stand point at a stop lies on its platform's track. | rule | `net/paths.rs` `start_stand`, `arrive_stand` | I5 |

## Part C: Keeping the table

- **Rows change only with behaviour.** A bug fix makes the code match an existing row and does not touch this page.
- **Enforcement.** `checks/gates.mjs` runs `checks/track-rules.mjs` (row shape, and every Code and Check link resolves)
  whenever track code, app code, or this page changes, and refuses a landing on any problem.
