# Why the track tests grew back, 2026-12-24

Read-only diagnosis. Counts are `#[test]` under `sim/src/track` at d996aafc6 (evening of 12-17) and f8aaff1f4 (12-24).

**Short answer.** The cut was real: 2,246 to 1,058. It is 1,462 now because nothing takes a test out. The gate asks that
a new test is named in a rule row; when the row is full, its own message says to "leave the rest unnamed", so the old
test loses its name and stays in the suite. The other big source is the areas the gate skips. Most new tests are good
ones, and few old ones can go without a loss. One test, not the number of tests, is what makes a full run long.

## 1. Where the new tests came from

| Day | 12-16 | 12-17 | 12-18 | 12-19 | 12-20 | 12-22 | 12-23 | 12-24 |
|---|---|---|---|---|---|---|---|---|
| Tests | 2,246 | 1,058 | 1,104 | 1,162 | 1,219 | 1,362 | 1,394 | 1,462 |

423 tests written since the cut are still there; 19 older ones went (net +404).

| The 423 new ones today | Tests |
|---|---|
| named by a rule row | 205 |
| in files the gate skips (`UNKEYED`) | 193 |
| named to pass the gate, already pushed out of their row by a later test | 25 |

- **New rows did not add them.** Rows went from 107 to 104 and named tests from 401 to 413. 206 names came in, 18 of them
  in the five new rows; 194 names went out, and those tests stayed.
- **Skipped files:** places +45 (the new line layout), buses +23, t1071 +20, gaps +15, scope +11, daily +10, inactive +10,
  the rest 4 to 6 each.
- **Other files:** answer +23, reach +16, spread and mend +12 each, turns and tram +10 each.
- **By task:** 124 commits. The 0.5.0.6 merge (9e389c2c4) brought 130 from the release branch, first come first served on
  full track (8d74f8ea4) 21, T-7112 10, bus route ends 8, why a line can't run 8. All others 6 or fewer.
- **By kind, 60 picked at random:** 38 a rule a player notices, 19 internal detail, 3 a repeat, 0 a case that can't happen.
  On 12-16 the whole suite was 32%, 46%, 17% and 4%.

The suite today, 1,462 tests (43 of them ignored, run by hand):

| Group | Tests | Lines |
|---|---|---|
| Named by a row | 412 | 20,286 |
| In skipped files | 556 | 16,320 |
| Pushed out of a row (185 of them had a name at the cut) | 236 | 9,708 |
| Never named (undo, saves, prices, bridges, related lines) | 258 | 6,569 |

**Why the gate didn't stop it.** It checks only that a new test has a name today. Nothing asks what happens to the name it
replaces, 38% of the suite is in skipped files, and nothing looks at the total.

## 2. What it costs

- **Building:** 73,608 of 197,747 lines are test code (37%), and about 36% of the machine code. New tests average 43
  lines, so 58 a day adds about 1.3% to the code a build compiles, every day.
- **Running:** 294, 300, 469 and 503 s in four full runs, depending on what else the machine was doing.
- **One test decides the end.** `t3651_passing_tracks_click_order_never_matters` takes 384 s of one core. In the T-7691
  landing it ran on alone for the last 3 minutes of a 5 minute run. It ran on alone in 10 of 24 suites (build-waits note).

The 20 slowest I found, in seconds. How chosen: the 69 tests that finish latest for their place in the list in four logs,
timed on the seed's 12-24 build with 2 threads on a busy machine, so they read high. Logs hold no time per test or per
file, so a slow test that never finished late could be missing.

| s | Test | s | Test |
|---|---|---|---|
| 384.3 | oneleg t3651_passing_tracks_click_order_never_matters | 4.5 | timing t7192_count_pairs_wait_both_ways_at_every_phase |
| 20.1 | boarding past_day_moved_along_through_local_midnight_and_an_opening | 4.1 | turns t7443_a_train_turns_past_a_switch_before_a_dead_end |
| 15.6 | edit_table berlin_steps | 3.5 | bridge long_route_through_close_corners_bridges_mid_route |
| 15.3 | stroke_direct t7617_strokes_are_the_direct_curve | 1.9 | crossover t7401_line_through_a_one_way_join_gets_its_crossover |
| 13.3 | capacity incremental_equals_global | 1.8 | run a_run_owed_together_ends_as_one_edit_making_all_of_it |
| 10.6 | transition count_edits_on_one_line_move_no_train | 1.7 | overtake t7404_locals_keep_off_the_express_track |
| 10.0 | runs t5416_can_equals_click_and_dry_is_clean | 1.6 | move_train a_moved_local_keeps_its_own_waits |
| 9.0 | impact t5417_no_silent_change | 1.2 | bridge bridges_on_curves_hold_the_shape_wherever_the_water_is |
| 8.7 | transition count_edits_on_shared_track_move_no_other_train | 1.1 | answer t7422_a_joint_keeps_planned_junctions_planned |
| 7.7 | timing counted_expresses_never_run_through_locals | 1.1 | addtrack t7389_edits_near_blueprint_node_keep_all_track |

All 69 together took 531 s of core time, so t3651 is 72% of it.

## 3. The smallest change that holds the number

| Change | Closes | Costs builders |
|---|---|---|
| A. A name taken out of a row: delete that test or name it in another row | 194 swapped-out names | a minute or two per swap |
| **B. Tests no row names may not go up in a landing (recommended)** | that and the skipped files | the same, plus bus and service work must extend or delete a test |
| C. A fixed ceiling per skipped file | the 193 only | a list to keep |
| D. A line in each plan naming tests it deletes | only what people remember | paperwork on every plan |

**B in detail.** In `trackRulesGate`: (tests after - tests before, in the changed files) minus (names in Check cells after -
before) must be 0 or less. It replaces `UNKEYED` and `unnamedNewTests`, so the gate gets no longer. Change the "leave the
rest unnamed" message (`checks/track-rules.mjs`) to "delete the one it replaces, or add its case to a named test". A merge
of a release branch is let through. The suite can then grow only with the rows, five names each.

- **Gain:** it stops about 1.3% more to compile per day, roughly 10 of the builders' 770 compile minutes, adding up daily.
- **Cost, my estimate:** up to 20 landings a day stop for 2 to 5 minutes each. It is a loss in week one and pays after.
- **Risk:** builders put more cases in one test, so lines can grow while the count holds. Fine for table tests.
- Bus, service and boarding rules have no rows yet, so real new cases there need an existing test to go into. If that
  bites, give those areas rows; don't bring the skip list back.

## 4. What to cut now

I read a short form of all 494 unnamed tests outside the skipped files (doc comment and assertions), and the whole body
where a test looked like a repeat. **Only 8 are safe to delete without judging again.** The rest mostly each hold a case a
player can meet, so "drop everything unnamed" would lose cover. I could not confirm T-6768's "about 140".

First, the one that matters:

- **`wasm/oneleg_tests.rs` `t3651_passing_tracks_click_order_never_matters`: keep it, change the last number in the three
  layouts from 80, 80, 60 to 4, 4, 4.** All 24 orders of the four-stop case stay, and each bigger layout still gets
  forward, reverse and 4 random orders, on both running hands. By stops clicked that is 13% of the work: about 50 s, from
  384. What is lost: the other random orders. `t6283_click_order_does_not_change_the_round_trip` (R77) also checks order.
  This does more than splitting it in six (build-waits, item E), which keeps all the work; do one of the two.

Then delete these 8 (358 lines):

| File | Test | Lines | Why nothing is lost |
|---|---|---|---|
| wasm/connect_tests.rs | t6452_a_stroke_lays_each_track_as_a_single_would | 258 | `t7617_strokes_are_the_direct_curve` and `t7617_tracks_never_all_slide_one_way` (R6) check the same over more shapes |
| wasm/spread_tests.rs | t6554_add_first_row_side_platform_keeps_old_rails | 27 | `add_a_track` (R2) adds on both sides at 2, 4 and 6 tracks; `t6769_both_orders_give_the_same_gap` (R16) checks the 10 m, undo and redo |
| wasm/stop_edit_tests.rs | t6342_bounded_pick_matches | 21 | `t7618_a_bound_drops_no_winner` (D4) compares the same search with and without the bound; the rest is an internal tie |
| wasm/turns_tests.rs | t6667_a_dropped_scissors_leg_leaves_its_partner_free | 14 | `t5834_a_terminal_scissors_leg_stays_dropped`, same scene, goes on to a later stop edit. Keep that one |
| params.rs | regular_and_high_speed_rows_are_the_old_constants | 14 | compares a table with the constants it is made of |
| wasm/join_tests.rs | t7118_an_edit_joins_rails_that_meet | 11 | `t7118_a_merge_that_meets_is_joined` (R9), same edit on a harder joint |
| wasm/turns_tests.rs | t5951_a_turnback_past_the_platform_steps_past_a_junction | 7 | `t6313_a_line_turns_back_past_a_junction` (R80) |
| tests.rs | a_320_section_takes_16_trains_an_hour | 6 | arithmetic on two constants, no game code run |

**After it:** 1,454 tests. A build saves about 0.2%, under a second of a 5 minute compile. A full run saves about 330 s of
core time from t3651: 1 to 3 minutes of the wait when it runs on alone (10% to 30% of a 10 minute full suite), less otherwise.

**Not on the list:** 21 more (1,138 lines) look like repeats from their assertions, but the test covering them either
misses a case or I did not read it: t7117, t3955, t7195, three t6554, two t6671, t6390_a_line, t6889_offer, t5186_bare_quad,
two t6108, t3976, t6710, t5399, t5230, t4067, an_old_quad, t5416, t6283_table. Deleting all of them saves 0.6% of a build.

**The 556 in skipped files** were not judged one by one. I read the new ones in the sample and a one-line form of about
half; those read as rules players notice. The 12-16 review left them until the track cuts were in, which they are.

**Getting back to 1,100** means deleting about 360 tests, most of which hold a real case. At 36 lines each that is 13,000
lines, about 7% of the code compiled. Deleting all 494 unnamed ones would be 8%.
