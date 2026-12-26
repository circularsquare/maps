# T-7878: platforms as narrow as 4 m, and less room needed past them

**Call made mid-build, 12-26 (track lead, on the seven failures at 5 m):** Closing before a loose end 30 m past a platform is wrong, and so is closing before tracks that part there. The tests are right and stay as they are.
- **Rule: 5 m is for closing before something in the way. Whether the tracks close at all or stay apart is decided as on master, with its 20 m.** A loose end is nothing in the way: on master its 20 m never refuses, it only decides between closing and staying apart.
- **Why:** closed, the tracks squeeze from 10 m to 4 in a sharp, slow bend no one asked for, and track drawn on from that end keeps it. Open, the new track carries straight on (Anita 12-13, T-6414: new track goes straight from its real start) and closes later, or never. This task makes refused places fit; a place that fits today keeps its shape.
- **20 m, one constant of its own, as on master:** `seam_choice` `Stop::Loose`; `spread_group` `Stop::Loose(end) if !open`; `first_even`; both uses in `even_stop` (the `Stop::Hard` test and `reach`); the search distances in `spread_group` (`reach`, the beside lookup, `station_reach`), so an end or a fork is still seen. `LOOSE_LEVEL_M` stays separate.
- **5 m (20 while `spreads_known` is false):** `spread_group` `Stop::Hard` and `Stop::Station`; `even_profile`; `throat`; `spread_affected_by`; `platform_shift`; `piece_reach`.
- **Expected:** the seven pass with no change to them or to `quad_end`, and `t4940`'s 130 -> 145 m stays the only changed number from the 20 -> 5. One of the seven still failing is a stop: report it.

**Call made mid-build, 12-26 00:04 (orchestrator, answering t7878's question 1):** Option 2: with only SPREAD_CLEAR_M at 5, run every track test module by name filter that places stations or spreads track (spread, beside, offset, edit_table, station, addtrack, across, throat, and the wasm tests module), not the full suite. The gate on --full stays. List each failure with expected and got: only changed numbers means go on with the whole plan; anything else, report it before writing more. Then Code written for the review as usual. Question: "The Decision says to run the full Rust tests with only SPREAD_CLEAR_M changed to 5 first, but agent_cargo.py test --full exits with Full suite needs a review first. Report Code written and stop. Options: (1) proceed directly to implementing the full plan and report Code written for review before running --full, or (2) run filtered tests (e.g. spread_tests, beside_tests, offset_tests, edit_table_tests) with only SPREAD_CLEAR_M=5 first. I would pick (1) or (2) - probably (2) to check spread_tests quickly then implement the full plan and report Code written. Which do you prefer?"

**Call made mid-build, 12-26 00:29 (orchestrator, to t7878):** T-7878, two things in one round, in this order. (A) Read the TOP of notes/T-7878-plan.md on master again (84e75783d): 5 m is only for closing before something in the way; whether tracks close at all or stay apart keeps master's 20 m as its own constant, in the places the plan lists. This also answers review finding 3 (way.rs even_stop's reach). The seven tests in your notes (t6121, t6183, t6414 four times, t6433) and quad_end stay unchanged; run them by name after the fix. If one still fails, stop and report it. Only t4940's 130 -> 145 m is a changed number. (B) Then the review, C:/Users/anita/projects/maps/artifacts/trainworld/review/t7878-T-7878-code-written-20261226002458581334-opus.md, read it in full: findings 1 and 2 (net/spread.rs: Before must hold the laid platforms, station_plats(m, false), and the stored pushes of every cluster member; a wrong refusal in both scenes; one test scene for each that fails without the fix), 4 (lanes.rs: a gap of 8 m or more keeps gap.min(TRACK_PITCH_M + PLATFORM_STRIP_M) on the 4 m retry too, with the 9, 4, 9 m case), 5 (ui-map.md, ui-building.md, the comment in wedge.rs). Check each against the code; name any that is not real. Update notes/T-7878.md. Other landings need the cores: run only the tests named here and the ones you add, no --full. End with Fate.

**Call made mid-build, 12-26 00:43 (orchestrator, to t7878):** Your notes explain each rerun, so carry on. Run the seven, t4940, t3976, t6769 and t6566 as one module run (spread_tests), not one by one: each start costs a minute. If t3976 or t6769 still fails after that, stop and report with expected and got, instead of a fourth change.

**Call made mid-build, 12-26 01:03 (orchestrator, to t7878):** T-7878, second review: the 5 m / 20 m rule and your four fixes hold. Two things left; read C:/Users/anita/projects/maps/artifacts/trainworld/review/t7878-T-7878-final-20261226005741909017-opus.md, check them against the code, fix them. (1) net/spread.rs Before::combined still drops a push equal to one it has (the fault you fixed in spread_before), so joining two stations can be refused where master accepts it. Fix at the cause: keep the pushes by owner in Before, and let combined skip an owner it already has, for both places. Test scene: the 6-track case of t6769, joined to a second station outside its group, which fails without the fix. (2) t6578: keep the 7 m case and add the 8 m one back, laid with spreads_known = false and init_legacy_spreads() as t6769's 9 m case is, expecting d = 1.0: saves hold such stations. Also the comments in t5088 that still give the old numbers (lines 679 and 690). Also add the missing changelog item with tools/changelog.py add, area track, --task T-7878 --by t7878, text exactly: platforms can be as narrow as 4 m where a full-width one doesn't fit. Run spread_tests and the tests you touch, gates; at most 2 cores, no --full. Update notes/T-7878.md, end with Fate. The save proof, game run and edit-work come after that.

**Call made mid-build, 12-26 02:53 (orchestrator, to t7878):** T-7878: the full Rust run fails two tests with your change, both in track/wasm/tests/reach_tests.rs (your tree is rebased on master a1fb7c35c). Run them in your own tree first. (1) t6315_bay_ghost_and_placement_choose_the_end_before_a_station_beside_it, line 115: the refused place beside the main station is now accepted. If that is only 4 m fitting where 6 m didn't, move the scene closer so it still tests a refusal, and list old and new. (2) t7329_island_blueprint_lengthen_over_built_crossover, line 926: set_station_props gives NoRoomToSpread where master accepts it, for a built island lengthened from 80 to 340 m over a crossover. That looks like a real wrong refusal: find the cause and fix it there, don't change the test. If it passes in your tree alone, say so at once and stop: it was run stacked with T-7847, T-7806 and T-7789. Then grep for other tests with a station beside track or lengthened, by module: run reach_tests, spread_tests, stations and edit_table_tests. At most 3 cores, no --full. Update notes/T-7878.md, end with Fate.

**Call made mid-build, 12-26 05:44 (orchestrator, to t7878):** T-7878: the close check refused it for one thing in net/spread/lanes.rs, spread_delta: kept_need drops a laid gap that works out below 8 m (the '(laid >= TRACK_PITCH_M + PLATFORM_STRIP_MIN_M - 1e-6).then(..).flatten()' part) and falls back to the usual need. The plan (points 4 and 47-48) doesn't describe that. (1) Say in one line why you added it. (2) Take only that condition out, so kept_need is again Some(laid.min(8..10 m need)) as before; keep the stored_rel change. (3) Run reach_tests, spread_tests, beside_tests and edit_table_tests with filters, at most 3 cores, no --full. If all pass: leave it out. If one fails: put it back exactly as it was and report which test, its scene and the laid figure that is below 8 m. Change nothing else. Update notes/T-7878.md, end with Fate.

Anita 12-25: "yeah lets look into why we keep 20m clear. i think we could also potentially go with that 4m min width. i guess applied to all platforms, so also like side platforms in bundles." and "we dont have to
solve their exact case, just trying to generally get this to be a bit more forgivign." Her yes to this plan, told in plain words, 12-25 23:31: "ok soudns good. lets do it :)". Checked 12-25 (`notes/T-7878-check.md`: pass with fixes, taken in; three Helium reads: saves and readers taken in, undo found nothing). Background and figures: `notes/T-7878.md`. One landing. It waits for nothing: T-7868 is on master, and T-7863 and T-7864 change no function named here (read 12-25).

## Why 20 m

It has no recorded reason. It came in with the first draft of platforms that push tracks (T-4758 W1, "Refused where an S would come within 20 m of a node, platform or ramp", then `params.rs` in f8c4dbec0), the same number as
`BRANCH_CLEAR` for crossovers beside branches. T-4940 and T-5089 kept it while loosening everything else. What it could protect is checked elsewhere: `spread_clear` refuses a moved track that comes within
4 m of any other along the platforms and both bends, and `room_out` stops a bend before the junction, platform or end itself. The bend's own curves end straight and on the track's own line, so nothing has to follow it.
Automatic crossovers keep 5 m from a platform (`PLAT_TURNOUT_CLEAR`), so 5 m is the number the game already uses for "not touching".

## The rule

**A platform between two tracks takes 6 m where the tracks can make room, and never less than 4 m; tracks already far enough apart for 4 m stay where they are. A laid platform keeps the room it has.**

In numbers, centre to centre: a gap of 8 m or more is left alone. A smaller one goes to 10 m. If the station is refused with `NoRoomToSpread` at 10, the whole station is tried once more at 8. Nothing simpler: a flat 4 m would
make every new island on a normal double narrower, and one number can't tell a station laid at 8 m from one laid at 10.

## Changes

1. `params.rs`: `PLATFORM_STRIP_M` stays 6; new `PLATFORM_STRIP_MIN_M` 4; `SPREAD_CLEAR_M` 20 -> 5, only where tracks close before something in the way (the call at the top lists where).
2. `net/spread/lanes.rs` `deficit`, `solve_shifts`: the need of a gap with a platform comes from one function of (gap, width being tried): 0 short from 8 m up, else 4 m + the width. Spare room above 10 m absorbs movement as now.
   `strips_clear` keeps its number: it compares rail centre to rail centre with 6 m, which a gap of 8 m passes.
3. `net/spread.rs` `spread_groups`: tries 6, then 4 only after `NoRoomToSpread`. It is the one place every solve goes through (`solve_cluster`, so the click, the check, `held_price` and Construct, and `spread_of_with_nodes`, the refused hover).
   The accepted hover has its own shortcut, `spread_shifts_with_nodes` (`wasm/across.rs` `pick_shifts`), which would draw 10 m where the click lays 8. The ghost draws the pushes the trial placement (`trial_check`) already laid, and the shortcut
   goes. If the trial can't hand them over, the hover calls `pick_pushes`, one more solve.
   Saves from before stored pushes open with the tracks where they are now: while `spreads_known` is false (the load's own mark, also read by `station_track_shift`) the need is today's (6 m, no gap left alone) and the clear distance is 20 m, from one
   function. `Room::Own` is not that mark: `world/ops.rs` uses it to ask whether a blueprint moves built track, and there the new rule holds.
4. `spread_delta`: the shift subtracted for the old platforms is read from the stored pushes (a laid gap's need is the gap plus the difference of its two tracks' stored pushes), not worked out again at 6 m. A kept platform keeps that need
   in the new solve too, and the last check in `spread_delta` compares with each gap's own need, so a kept 4 m platform isn't widened. `beside_delta` leaves every kept track's stored push alone and works out only the added track's gap. Without this, taking a platform off a narrow station pushes the tracks 1 m too far each, and off a station laid before this on tracks 8 to 10 m apart leaves them pushed.
5. `net/beside.rs` `beside`, `carry_platform_strip`: same function for the need, so a passing track beside a platform is left where the spacing is already 8 m. No second try there: it draws new track, which has no fixed place yet.
6. `net/spread/parting.rs` `Ahead::together`: its 20 m asks whether two loose ends are level with each other. It gets its own constant, value unchanged.
7. `wasm/wedge.rs`: `ISLAND_MIN_WIDTH_M` becomes the same least width, 4 m and over instead of over 5 (`<` in both comparisons). Facing platforms on tracks 8 to 9 m apart in existing saves then read as one island (0 fixed minutes to change).
   The builder counts them on both saves in `checks/player-saves.json` and gives the number.

Readers of the two numbers (grep 12-25): beside.rs 80, 128; lanes.rs 336, 399; wedge.rs 15-21, 318, 432, 442, 473, 582; addtrack.rs 218; parting.rs 15, 116, 153, 211; way.rs 237, 243; spread.rs 197, 805, 1188, 1238, 1241, 1322-1327;
stations/shift.rs 158. `addtrack.rs` and `shift.rs` 158 measure the same clear length for a track drawn or a station moved, so they follow the new 5.

## Deletes

`spread_shifts_with_nodes` and the `fast` branch of `pick_shifts`, if the trial hands over its pushes. The 6 m re-solve of old platforms inside `spread_delta`, replaced by the stored gap.

## What the player will see

- Tracks that end or part soon after a platform stay apart up to there, as today.
- Islands, and side platforms between tracks, fit in places that were refused. On a normal double about 19 m past the platform is enough at the tightest bend, 37 m today; on tracks 6 m apart about 15 m, 34 m today.
- Tracks drawn 8 m or more apart no longer move for a platform.
- New islands on ordinary double track with room look as they do now. Where 6 m doesn't fit, the platform is drawn narrower.
- Bends near a junction or another station can be up to 15 m longer, so trains there run a little faster. Existing stations change only when the player edits them. A platform change planned but not constructed yet is worked out by the new rule, so its price can drop.

## Not asked for

Nothing.

## Rules and goals

No track rule row is added or changed (R3, R8, R59, R85, R91 are the ones to keep). It takes away refusals and adds none.

## Saves, edit time, derived state

No save field: the pushes are stored (`Station::spread`). A refused hover works the station out twice; an accepted one once. Nothing new is derived.

## Tests

First run, 10 minutes: on master, the new cases below fail, and the full Rust tests with only `SPREAD_CLEAR_M` at 5 show what relied on 20. A failure there that isn't a changed number is a stop: report it.

Every rule row these belong to already has its 5 tests, so they extend tests that are there and add none:

- `t4940_short_of_room_the_s_is_shorter_and_slower`: an island on a double with 25 m to the next station is laid at 8 m, with 100 m at 10 m, and the hover's shifts equal the click's in both.
- `t3976_side_on_a_quads_middle_two_pushes_the_outer_two_6_m`: tracks 8 and 9 m apart don't move, for islands and side platforms.
- `t6769_station_edits_keep_or_take_the_room`: taking a platform off a station laid at 8 m, and off one laid at 10 m from tracks 9 m apart with a stored push, puts the tracks back where they were drawn. Changing another platform keeps the 4 m one.
- `t6566_island_on_built_double_holds_until_construct`: the same with only room for 4 m: held, quoted at what Construct charges.
- The load tests for saves with and without stored pushes: every track where master puts it.
- `wasm/edit_table_tests.rs`: one table row for an island that fits only at 4 m; `overlap` takes the least width.
- Four singles 5 m apart that fan out 5 m past a 200 m station, as in `artifacts/trainworld/scratch/narrow/d.mjs` "tight, fanning" (read its geometry): refused on master; the result goes in the report either way.
- Changed expected results are listed old -> new.

Screenshots for Anita: an island squeezed in at 8 m, beside a normal one.

## Production files

- trainworld/sim/src/track/params.rs#PLATFORM_STRIP_M#SPREAD_CLEAR_M#PLATFORM_STRIP_MIN_M
- trainworld/sim/src/track/net/spread.rs#spread_groups#spread_shifts_with_nodes#spread_of_with_nodes#throat#spread_affected_by#spread_group
- trainworld/sim/src/track/net/spread/lanes.rs#deficit#solve_shifts#strips_clear#spread_delta#beside_delta
- trainworld/sim/src/track/net/spread/parting.rs#together#seam_choice#even_profile#first_even
- trainworld/sim/src/track/net/spread/way.rs#even_stop
- trainworld/sim/src/track/net/stations/shift.rs#platform_shift
- trainworld/sim/src/track/addtrack.rs#piece_reach
- trainworld/sim/src/track/wasm/across.rs#pick_shifts#station_pick_with
- trainworld/sim/src/track/wasm/stations.rs#preview_station_pick
- trainworld/sim/src/track/net/beside.rs#beside#carry_platform_strip
- trainworld/sim/src/track/wasm/wedge.rs#island_stretch#is_narrow_wedge
- trainworld/sim/src/track/wasm/spread_tests.rs#t6661_island_keeps_room_along_the_whole_taper#assert_island_room#t6443_tracks_to_loose_ends_stay_wide_all_or_none#t6769_both_orders_give_the_same_gap#t6554_passing_window_half_m_from_neighbor_platform_accepted#t7207_a_platform_facing_a_beside_track_moves_nothing#t7197_a_blueprint_platform_between_new_tracks_pushes_the_outer_one#t4940_short_of_room_the_s_is_shorter_and_slower#t3976_side_on_a_quads_middle_two_pushes_the_outer_two_6_m#t6769_station_edits_keep_or_take_the_room#t6566_island_on_built_double_holds_until_construct
- trainworld/sim/src/track/wasm/offset_tests.rs#passing_count_joint
- trainworld/sim/src/track/wasm/edit_table_tests.rs#overlap
- trainworld/sim/src/track/wasm/beside_tests.rs#t6904_beside_past_a_branch_keeps_the_start_side
- trainworld/docs/track-and-service.md (Platforms take room; Joined island platforms)

## Estimate

About 140 minutes, Gemini Neon. T-3976 and T-4940 were the same functions at a larger size.

VERDICT: simplest
