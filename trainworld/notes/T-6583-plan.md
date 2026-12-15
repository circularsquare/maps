# T-6583 plan: tests lay track only the way the game does

Written against master 78c97d2af, before T-6551 lands (the task is {after:T-6551}; re-grep the sites once it has, since it edits the fixtures its diagnosis names). Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Read only; nothing was run.

## Simplest model and invariant
- **Invariant:** every track record a test puts on the network arrives as the game's laying step puts it: in a forward edit whose `Op::Laid` names exactly the records the piece gains (every end of a new or reshaped piece or of a single made wider, else both ends of each key it didn't have), with the records it keeps unchanged in their stored ends, base offset and eases. Any other write is a marked old-save shape.
- **Store the rule once.** "What an edit marks laid" is today three hand copies in the game (wasm/crossings.rs:293-299, :543; wasm/rebuild.rs:863-866) and nothing in tests. It moves to one owner, `LaidEnds::gained(net, piece, &data)` in ends.rs; the three game sites and the test helper call it.
- **What a raw write misses.** Master's `TrackWorld::apply` (world/history.rs:59) is the checked forward edit (commit, apply_checked_core, apply_rerouted_inner with `rerouted` on), so `a.w.apply` and `a.run` lay alike, and after T-6551 both store joins. A raw `Op::Edge` misses only the `Op::Laid` mark (no end eases, no carried spreads) and, written with fresh records, overwrites the stored ends and eases of tracks it keeps. The diagnosis's section 8 line that apply "skips apply_rerouted_inner" doesn't match the code.
- **Why nothing simpler works:**
  - The edit could derive laid ends itself from what records it adds, so no caller marks anything. But game writes that add records with no mark today (loops.rs:401, passing.rs:336, wasm/oneway.rs:464, wasm/stations.rs:1790, wasm/crossovers.rs:807, :1169, legacy.rs:442) would start easing, old-save conversion on load included: a game change for the track rework, not a checks task (see "Not asked for").
  - Player tools alone, no helper: right for fixtures that change ways or counts, but the bare-world networks (tests.rs, overtake/tests.rs, capacity/tests.rs) build new pieces from literals with no tool path; those keep their literal, through the helper.
  - `Op::Laid` written by hand per fixture (T-6551's fix form) repeats the rule at every site, which is how the 11 failures came about.

## Two landings
- **T-6583 (this plan, about 90 min, Astra):** the owner and its three callers, the helper, the gate, and every raw write the helper takes with no test moving.
- **Follow-up, {after:T-6583}, "Test fixtures that rewrite a piece's records use the player's tools":** the sites T-6583 puts back (the helper refused them, or their test moved), plus the 12 `w.net.set_edge`/`edge_recs` writes. New ways on the same tracks: `set_tracks_way` (in place with `recs_mut` on a bare world). A count change: drawn at its count (`add_route`), or `set_parts_tracks`/`add_track`. An old save's shape: `from_old_save`. Expected values change only with the orchestrator's OK, per test. About 60-90 min by the list's length, Astra. Ends with no unmarked raw write.

## Changes, T-6583
1. **ends.rs `impl LaidEnds`:** `gained(net, piece, data)`: `LaidEnds::of(&[piece])` when the piece is not live, its stored count is 1 and `data` has 2 or more, or its nodes or corner points (`pis`, `thru`, levels included) differ from the stored ones; else `LaidEnds::tracks(piece, keys)` for the keys `data` has and the stored records don't (`slot_of` is None); else empty. `is_empty()`. Doc: the one rule for what a write of a piece marks laid.
2. **Fold the three copies (no behaviour change):**
   - wasm/crossings.rs `segment_ops`: compute `gained` before `widened` moves into the op; push `Op::Edge` and `Op::Laid(gained)` for every count, in place of the `n >= 2` branch and `Op::lay`.
   - wasm/crossings.rs `drawn_added_track`: compute `gained` before the first push of `widened`; push it where the `n >= 2` conditional is now.
   - wasm/rebuild.rs `edge_ops_strip`: no change gives no ops; any change gives `Op::Edge` plus `Op::Laid(gained)` only when it names something, so a count drop or a retype stays a plain `Op::Edge` as now. The `laid` and `level_changed` locals go. Keep `old_n` (T-6551's single-only end reset reads it).
   - Stop rule: after steps 1-2, before any test edit, `agent_cargo.py test` passes whole, as on master. Any failure: stop and report; the fold is not the same rule.
3. **wasm/tests/util.rs (`crate::track::wasm::test_util`):**
   - `lay_piece(net: &Network, id, data) -> Op`: `Op::Batch` of `Op::Edge` and, when non-empty, `Op::Laid(LaidEnds::gained(..))`. It drops in wherever a test built `Op::Edge { .., data: Some(..) }`: in `a.run`, `w.apply`, `w.sketch`, a batch or a fuzz op. Unless the whole piece is laid, it panics when a kept key's `end`, `off` or eases differ from the stored record, naming the fix: change the record in place (`edge_data`, then `recs_mut`) or use the player's tool (`set_tracks_way`, `set_parts_tracks`, `add_track`).
   - `from_old_save(id, data) -> Op`: the raw `Op::Edge`, on purpose. Doc: only for a shape the game no longer lays, from an older save or a break a rule check must catch; never for one the player's tools make. (Not `old_save_*`: deletes.mjs refuses a new `old_*` name as a rename dodge.)
4. **Migrate the sites.** Each `Op::Edge { .., data: Some(d) }` write becomes `lay_piece(&<its net>, id, d)`, or `from_old_save` where the test's name or doc says it loads or converts an older save (t6080_a_level12_save_runs_as_it_did, t4932_old_drawn_and_auto_loops_get_saved_links_on_load, legacy_auto_conns, an_older_save_reads_as_built_before_recording, legacy_merge_tests.rs) or that a check catches a break (`i3_on_split_then_delete_or_downgrade`). When in doubt, `lay_piece`.
   - Stop rule: rerun `agent_cargo.py test`. For each test that fails, put its sites back to master's text (a shared fixture helper such as trackpaths_tests.rs `lay` goes back whole, with all its callers' tests) and rerun that test. Passes: list it in notes/T-6583.md (file, fn, line, the panic or expected/got) for the follow-up. Still fails: stop and report. Never change an expected value or an assert in this landing.
5. **trainworld/checks/gates.mjs:** `rawTrackWrites(text)` and a ratchet `trackWriteGate` beside `swapGate` (only what a change adds, per file, via `sourcePairs`).
   - Files: `trainworld/sim/src/**.rs` that `isTest` (line-limit.mjs:19) matches, except wasm/tests/util.rs.
   - Counts, after blanking Rust comments, strings and char literals: an `Op::Edge {..}` construction whose own braces hold `data: Some(`; `w.net.set_edge(<id>, Some(`; `w.net.edge_recs[..] =`. A pattern doesn't count: `let`/`if let`/`matches!(x, ` before it, or `=` (not `==`), `=>`, `if` or `|` after its closing brace, or `Some(_)`/`ref` inside. Bare `net.set_edge` (save-format tests on a bare Network) doesn't count.
   - Error names the helper: lay track in a test with `test_util::lay_piece(&net, id, data)` or the player's tools (`add_route`, `set_tracks_way`, `set_parts_tracks`, `add_track`); an older save's shape on purpose, `test_util::from_old_save(id, data)`.
   - Summary gains ", no raw track writes"; the header comment lists the gate.
6. **Tests.**
   - gates.test.mjs, copied from :66-72: constructions count (one-line, multi-line literal, inside `vec![..]`, `a.w.net.set_edge(e, Some(d))`, `a.w.net.edge_recs[e] = r`); patterns, `data: None`, `lay_piece(..)`, `from_old_save(..)`, comments, strings and bare `net.set_edge(0, Some(d))` don't. Extending :22-64: a sim test file that adds one is refused with "lay_piece" in the message; one master already had passes. :43's summary regex takes the new phrase.
   - wasm/addtrack_tests.rs `t6583_laid_ends_are_what_a_piece_gains`, from `scenes::straight` (scenes.rs:413): `gained` gives every end for a new piece, a single made double, and a level change; the new key's two ends for a double given a third key; nothing for a way change.
7. **Docs.** trainworld/docs/test-scenes.md, under the scene rules: track a test lays outside a scene goes through `lay_piece` or the player's tools; `from_old_save` only for an older save's shape; gates.mjs refuses others. trainworld/docs/track-rules.md R90 Code: `LaidEnds::gained` in place of `LaidEnds::tracks`.

## Readers, from a search
- **The laid-ends rule (owner after: ends.rs `LaidEnds::gained`):** wasm/crossings.rs:293-299, :543; wasm/rebuild.rs:863-866; new: wasm/tests/util.rs `lay_piece`.
- **`LaidEnds::tracks` (ends.rs:63, stays):** crossings.rs:296, :543, rebuild.rs:865, all through `gained` after; docs/track-rules.md R90, E29.
- **`Op::lay` (world.rs:162, unchanged):** crossings.rs:298 and rebuild.rs:866 lose their calls. Kept: bench.rs:352, net/move_plan.rs:305, wasm/bridges.rs:126, copy.rs:321, crossings.rs:826, crossovers.rs:808, :1172, :1610, edits.rs:582, :707, flyover.rs:299, rebuild.rs:335, :366, route.rs:1051, wasm.rs:676, offset_tests.rs:2100.
- **The mark's reader (owner world/reroute.rs):** `marked` :659, called at :82, feeding `end_ops` :397 and `opened_spreads` :98. Unchanged: no empty mark is pushed.
- **`sourceGates` (gates.mjs):** checks/agent-tree.mjs:628, gates.mjs:179, gates.test.mjs:43 (summary text; changes), :53, :59, :63 (still match). **`isTest` (line-limit.mjs:19):** overlap.mjs:285, and gates.mjs new.
- **trackpaths_tests.rs `lay` (:35, a records-replacing fixture helper):** conns_tests.rs:5, :53, :54, :80, :81, :106, :107, :126, :127, :144, :145, :168, :169, :1364; trackpaths_tests.rs:62, :108, :159, :160.
- **The raw writes:** 149 grep hits of `Op::Edge {` in 42 test files; 8 are patterns (invariants_tests.rs:231, :234; lanes_tests.rs:1486; limits_tests.rs:114, :117, :142; offset_tests.rs:2383; oneleg_tests.rs:95), leaving 141 writes in 41 files. Rough kinds: new piece from a literal 27, attribute only 19, way changed in place 14, shape 7, preview (`sketch`) 7, records replaced 30, other 39. Plus 12 `w.net.set_edge`/`edge_recs` writes in 6 files, counted by the gate, left to the follow-up.
- **Open trees on these files:** t6551 first (rebuild.rs, ends.rs, 24 test files). t6542 (capacity/tests.rs, crossover_tests.rs; adds 1 raw write), t6570 (offset_tests.rs, spread_tests.rs; adds 3), t6522 (adds 1), t6534 (spread_tests.rs), t6553 (exact, vias, impact tests). Each rebases one-line site edits; one that adds a raw write gets the gate's message at landing.

## Deletes
symbols: level_changed
(also gone: the `n >= 2` branches at crossings.rs:293-299 and :543, rebuild.rs edge_ops_strip's three-way expression and its `laid` local, and every raw write migrated in step 4)

## What the player will see
Nothing. The three game sites mark the same ends as before, and the rest is tests and a source check. No player text, no changelog item.

## Not asked for
None of these is in the build.
- Should the track rework have an edit mark laid whatever records it adds, so neither game code nor a test can forget the mark? Old saves converted on load would then ease the ends of track they add.
- Tests also write a node's joins directly (`Op::Conns`, 11 in 5 test files). Now that joins are stored when track is laid, should the follow-up route those through the player's tools too?

## Edit time
`gained` reads one piece's records and corner points per call, as the branches it replaces did; no whole-world scan, no skipped cache, no whole-save work per edit or preview. The gate reads only a landing's changed test files.

## Derived state
None. The laid set is worked out per edit from the stored piece and the new records, as before.

## Production files
```
trainworld/sim/src/track/ends.rs#LaidEnds::gained#LaidEnds::is_empty
trainworld/sim/src/track/wasm/crossings.rs#segment_ops#drawn_added_track
trainworld/sim/src/track/wasm/rebuild.rs#edge_ops_strip
trainworld/sim/src/track/wasm/tests/util.rs#lay_piece#from_old_save
trainworld/sim/src/track/wasm/addtrack_tests.rs#t6583_laid_ends_are_what_a_piece_gains#t4024_double_to_four_tracks_in_two_adds#t4024_side_and_refusals
trainworld/checks/gates.mjs#rawTrackWrites#trackWriteGate#sourceGates
trainworld/checks/gates.test.mjs#*
trainworld/docs/test-scenes.md
trainworld/docs/track-rules.md
trainworld/notes/T-6583.md
```
Test files with write sites (each `path#fn...` holds the functions with a site; prefix `trainworld/sim/src/track/`):
```
capacity/tests.rs#blueprint_extension_does_not_change_dead_end_turnaround_capacity#double_track_blueprint_cannot_double_single_track_terminal_capacity#random_op#a_tram_section_takes_about_40_trains_an_hour#high_speed_behind_ordinary_trains
derived_tests.rs#fixture#t4032_cut_ids_kept_by_edit_and_undo#t4032_place_kept_when_single_is_doubled
invariants_tests.rs#i3_on_split_then_delete_or_downgrade
legacy_merge_tests.rs#t3961_ramped_and_flat_pieces_stay_apart#t3961_own_ways_stay_a_node
merc_tests.rs#edge_ll
overtake/tests.rs#shinkansen#passing_off#passing_tracks_refused_on_joint_loop_station#passing_tracks_where_express_never_catches_local_change_nothing#joint_station_with_uneven_layouts_refused_passing_tracks#t4796_four_track_aabb_anchor_becomes_six_tracks#t4796_four_track_aabb_joint_station_becomes_six_tracks#t4858_rush_hour_overtakes_pass_at_tight_headways
save/tests.rs#standin_plat_scene#t5481_home_station_carried_by_split_join_and_relay
tests.rs#edge_with#unused_blueprint_extension_preserves_running_service_but_planned_lines_preview_it#a_partly_built_line_waits_for_construct_and_runs_once_whole#a_built_arc_of_a_planned_loop_waits_for_construct#a_partly_built_one_way_line_waits_for_construct#t6111_a_split_beside_a_narrowed_corner_keeps_the_centre_line#t6145_a_crossover_split_on_a_curve_keeps_every_corner#bad_edits_are_refused_and_change_nothing#crossings_flat_separated_or_invalid#two_separated_edges_make_no_crossing_and_the_flag_is_saved#blueprint_quote_accounts_for_partial_junctions_and_flyovers#hsr_world#curves_cap_high_speed_trains_below_the_track_cap
wasm/anchor_tests.rs#t4517_two_islands_on_four_tracks_keep_every_platform#four_platform_anchor#t4517_a_planned_track_beside_four_platforms_keeps_the_price_on_four#t4517_a_track_gone_beside_four_platforms_repeats_no_track#t4870_removal_spans_are_what_goes
wasm/branch_tests.rs#t5232_branch_bare_northern_tracks_beside_staggered_lower_station
wasm/built_day_tests.rs#built_edge#blueprint_is_dated_the_day_it_is_built_not_the_day_it_was_drawn#a_redrawn_or_upgraded_edge_keeps_its_day#undo_of_a_construct_clears_the_day_and_redo_restores_it#an_older_save_reads_as_built_before_recording
wasm/bundle_ways_tests.rs#quad#t4775_stations_and_junctions_change_no_way#t6080_a_level12_save_runs_as_it_did
wasm/conns_tests.rs#convert#t4914_oneway_moves_single_pair_at_converted_junction
wasm/crossover_tests.rs#drawn_crossover_carries_a_line_across
wasm/double_tests.rs#the_stretch_ends_in_a_plain_join_and_a_plain_one_way_piece_goes_double#a_loose_end_goes_double_one_way_or_not#a_piece_with_a_planned_track_keeps_its_count_and_says_why
wasm/exact_tests.rs#detour#diamond#t5249_remove_platform_with_stopping_lines
wasm/lanes_tests.rs#unjoin#t3951_track_ids_stay_put#t5722_ramp_on_far_piece_under_platform_refused#t5722_preexisting_turnout_on_far_piece_allows_nearby_edit#t5418_unjoinable_inline_node#t5418_platform_across_an_inline_node_pushes_the_piece_past_it
wasm/offset_tests.rs#t5230_spread_quad_extend_and_outer_delete_preserve_positions#t5343_taper_placed_track_spacing_to_existing_rails#t5427_reverse#t5427_overfull_joint_is_not_joinable#t5474_set_records_are_stored_as_given
wasm/oneleg_tests.rs#legacy_auto_conns
wasm/oneway_tests.rs#force_way#a_broken_line_never_refuses_the_switch#a_line_does_not_run_while_its_way_back_is_blueprint
wasm/passloop_tests.rs#blueprint_track_at_a_built_end_station_moves_nothing_built#t4932_old_drawn_and_auto_loops_get_saved_links_on_load#t4932_node_station_both_sides_loop_pairs_straight_through_only
wasm/platpic_tests.rs#t5431_move_home_end_platform_to_another_track
wasm/plats_tests.rs#t4772_two_lines_end_on_two_platforms_of_a_four_track_terminal#quad_stations#t5244_interior_return_side_ones_never_forces_outbound_run#t5280_long_line_stop_tiers_and_platform_reach_match
wasm/polylines_tests.rs#drawn_crossover#t5770_platform_way_2_to_3_track_single_platform_follows_far_offset#t5796_spread_over_an_earlier_crossover_keeps_it_joined#t5796_crossover_laid_in_a_spread_stays_joined_when_the_station_goes#t6004_double_with_own_ways_is_one_stroke#t6004_double_with_a_planned_track_keeps_a_stroke_per_track
wasm/rebuild_tests.rs#t5009_wider_track_to_double_and_single
wasm/spread_tests.rs#t4941_add_and_remove_track_preserve_island_faces_and_spread#t6443_tracks_between_two_stations_curve_in_all_or_none#t6554_wide_spaced_track_keeps_pitch_and_clears_platform
wasm/station_join_tests.rs#t5066_delete_blueprint_track_keeps_built_face0_platform_across_reload
wasm/station_sweep_tests.rs#kinked
wasm/stubturn_tests.rs#t5415_stub_two_way_in_part
wasm/t1898_tests.rs#t5749_unchanged_commit_changes_nothing
wasm/tests/drag_tests.rs#t079_track_keeps_its_shape_until_reshaped
wasm/tests/platform_tests.rs#t5789_platform_continues_matches_r41_and_r42
wasm/trackdraw_tests.rs#four_tracks
wasm/trackflip_tests.rs#t6146_a_track_reversed_past_a_branch_keeps_the_single_on_its_track#t4797_one_track_of_four_removed_a_station_keeps_the_rest#t5041_removing_track_from_three_platform_station_keeps_other_two#t5041_removing_track_at_double_track_anchor_keeps_passing_place#t4039_flip_double_checks_lines_on_joined_single
wasm/trackpaths_tests.rs#lay#t4033_relaid_tracks_keep_their_lines
wasm/trackplat_tests.rs#triple#build
wasm/trackrec_tests.rs#loosen#t4031_a_loose_end_at_a_station_a_line_runs_through#t4031_what_the_model_cannot_hold_yet_is_refused
wasm/vias_tests.rs#single_edge#single_bypass_line#t6022_runs_once_moves_or_refuses_return_via#t6022_one_way_by_track_loop_with_forward_via_stays_running
wasm/wrongway_tests.rs#t5424_two_way_piece_free
world/impact_tests.rs#t5417_manual_xo_scoped#t5417_no_silent_change#t5417_carried_line_not_edited
```
Read only: world/reroute.rs, world/history.rs, world.rs, tracks.rs, lateral.rs, checks/line-limit.mjs, checks/deletes.mjs.

## Done command, tests, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` after steps 1-2, and after step 4 (each run 3-7 min).
- `node trainworld/checks/gates.test.mjs`, then `node trainworld/checks/gates.mjs --change refactor --deletes trainworld/notes/T-6583-plan.md`.
- Fixtures: the helper's rule from rebuild.rs:863-866 and world.rs:162 `Op::lay`. The site form from the diagnosis's section 8: `a.run(Op::Batch(vec![Op::Edge {..}, Op::Laid(LaidEnds::of(&[e]))]))` becomes `a.run(lay_piece(&a.w.net, e, d))`. The gained test starts from `scenes::straight` (wasm/tests/scenes.rs:413). The gate tests copy gates.test.mjs:66-72 and :22-64.
- Budget: "Trip figures, sim" without `--full` and without a figure diff (nothing moves routes or capacity). No WASM build, no typecheck (no app change), no game checks, no benchmarks.

## Estimate and builder
- Similar finished work: T-6185 (the raw-swap gate and its migration, +178/-68 lines) took 27 min from launch to landing (launches.jsonl 20:34, landings.jsonl 21:01, 12-11); T-6551's Astra run on the diagnosis's fixture steps took 13.5 agent minutes (agent-tokens.jsonl).
- T-6583: the owner and folds about 15 min, helper and gate with tests about 25, about 110 one-line site edits about 30, two suite runs and put-backs about 20: **about 90 min**. The follow-up: 60-90 min by the length of the put-back list.
- Builder: **Astra (GPT)**, per the brief. It runs `node trainworld/checks/gates.test.mjs` directly (allowed: `checks_scripts`, worker_allowlist.py:281-283); `node --test` is not on its list.

edit time ok
derived state: none
visible: nothing; no player text, no changelog item
gaps: the sites the helper refuses or whose test moves, and the 12 `w.net` writes, go to the follow-up task with the orchestrator's OK on any expected value; the edit marking its own laid ends is a question for the rework
VERDICT: simplest
