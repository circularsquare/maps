# T-8078 trial: does a junction have to stop a train running back?

Cloud builder, 2026-12-28, inside the 40 minutes, on master merged as a458c7e5. All code was throwaway and is taken out again (the patch is in this branch's history, commit bee77d31).

**Answer: some limit has to stay.** Without any, the table comes out right, but two things you named happen: lines run up to 7.7 km against the
direction, and one such run leads into another, which leaves 14 tests' lines with no route. A narrower limit avoids both, but a new
crossover can then still stop a line without a word. **I would build landing 1 as planned.**

## What I tried
`stub_walk` goes on past a single, built or not, and pays for the whole length. The plan's rule "a run must not lead into another one"
can't be kept by just letting go: two turns facing each other share the track between them, and a train can enter by one and leave by the
other without turning. The search picks that because it is cheap, `stubs_use_single` then throws the route away, and no other is looked for.
So there are four versions:
- **free**: past every single.
- **strict**: never past a single whose own turn runs back towards us.
- **nearer**: where two turns would run through each other, only the one nearer its turning point goes on.
- **nearer, 600 m**: the same, and a walk past a single may be at most 600 m long. (1,000 m was tried too.)

## 1. The table (a line running on built track; 6 cases each with planned lines and partial Construct counted)
| Put across the turn | today | free | strict | nearer | nearer, 600 m |
|---|---|---|---|---|---|
| crossover, one way round | stops | keeps | keeps | keeps | keeps |
| crossover, the other way round | stops | keeps | **stops** | keeps | keeps |
| branch from the west | stops | keeps | keeps | keeps | keeps |
| branch from the east, same track | stops | keeps | keeps | keeps | keeps |
| branch from the east, other track | keeps | keeps | keeps | keeps | keeps |
| station, automatic crossovers off | stops | stops | stops | stops | stops |
| crossover, the other way round, with a station 150 m behind the join | stops | keeps | not run | **stops** | **stops** |

Automatic crossovers on or off made no difference for track. "Keeps" is on the same way, 500 m against the direction, in all 6 cases.
The last row is why "nearer" doesn't replace landing 1: the new crossover's own turn is shorter there, so it wins and the line stops silently.

## 2. Tests
**The two old chain tests are no longer in the code.** I took them from the commits of 12-12 and ran them: `t5415_stub_turn_facing_manual` and
`t5169` cases 1 and 2 pass on today's code and in every version; with "free" the routes are the same as today's. So the chain they found is gone.

Full suite, plain and with demand; both builds give the same counts, and for "free" and "nearer, 600 m" I checked that they are the same tests:

| | today | free | strict | nearer | nearer, 600 m | nearer, 1,000 m |
|---|---|---|---|---|---|---|
| tests that change | 0 | 27 | 8 | 18 | 9 | 10 (plain only) |

Every changed test, by version (F free, S strict, N nearer, 6 and 10 the two limits). Each stops at its first failure, so later values in it aren't known.

| Test | In | Old | New |
|---|---|---|---|
| 12 tests: `a_nudge_moves_its_row_alone_and_holds_it`, `a_nudge_stops_at_half_a_headway_and_zero_releases_it`, `a_weekday_pattern_line_has_its_own_weekend_phase_once_set`, `a_weekend_row_shows_what_runs`, `weekends_have_their_own_offsets`, `held_rows_last_through_a_save_and_a_removal_undone`, `autospace_noop_reason_reports_why_nothing_moved`, `express_behind_local_takes_about_its_time`, `lines_on_shared_track_leave_apart`, `t7237_open_ground_click_does_no_train_work`, `t7315_former_mates_are_timed_again`, `t7409_each_trip_names_its_next` | F | line made | `NoWayBack` |
| `t6560_a_runs_clicks_undone_answered_put_back_the_run` | F | planned line runs | broken |
| `t5674_resplit_invariant_across_leg_flips` | F S N | line 3 runs | broken, `LinePath` |
| `t6567_line_delete_and_new_are_answered` | F | trains still owed | not owed |
| `t5475_previews_leave_the_game_as_it_was` | F S N | second line broken by the delete | still runs |
| `sikora_branch_between_platform_and_crossover_marks_turn_place` | F S N 6 10 | line stops when a branch is built at 3,030 m | still runs (what we want) |
| `t6313_a_line_turns_back_past_a_junction` | F S N | one crossover laid, used | none laid |
| `t7401_line_through_a_one_way_join_gets_its_crossover` | F S N 6 10 | the planned line gets a crossover | none laid |
| `t7118_her_warsaw_joints_heal_on_load` | F S N 6 10 | line 4 has the same path healed and unhealed | the paths differ |
| `t3662_one_kerbside_piece_switched` | F S N | kept runs have a price after the switch | none |
| `t6124_wrong_way_cost_scales_past_throat` | F S N | 0 s extra at 300 m | 124.9 s |
| `t7227_one_drawn_leg_gets_its_x` | F N | F 1,130.5 m; N 1,318.3 m | F 1,128.1 m; N 1,128.2 m |
| `t7227_terminal_end_turns_over_blueprint_scissors` | N | 4 crossovers | 5 |
| `t7326_anchor_terminal_turns_over_blueprint_scissors` | N | 1,325.6 m | 1,132.8 m |
| `t7326_blueprint_branch_between_platform_and_scissors` | N | 1,314.2 m | 1,128.2 m |
| `t7326_running_terminal_x_keeps_second_platform_past_blueprint_station` | N 6 10 | 620 m | 201.3 m |
| `t5121_s4_non_adjacent_crossover_conflicts_only_crossed_slot` | F N 10 | outbound uses the crossed track | doesn't |
| `t7319_blueprint_station_waited_crossover_lifecycle` | F N 6 10 | 6: running line uses [3]; F: length and round trip unchanged; N 10: keeps running | 6: [6, 3]; F: changed; N 10: doesn't |
| `t7319_oneway_double_shunt_and_far_turn_run` | N 6 10 | 0 waiting legs built | 1 |
| `t7329_blueprint_lengthen_leaves_built_crossover_until_construct` | F N 6 10 | `with_waited` holds | doesn't |
| `t7334_built_route_first_through_construct_and_delete` | N 6 10 | "built and charged" holds | doesn't |
| `t7443_a_train_turns_past_a_switch_before_a_dead_end` | F 6 10 | F: the hover shows a way; 6 10: answer isn't 0 | F: no way; 6 10: 0 |

With `t6124`, a short turn is charged for a longer one: walks that share a piece keep the longest slow stretch, and more walks share pieces now.
The `t7319`, `t7329` and `t7334` changes are in how lines wait for planned stations and crossovers, which landing 1 also touches.

**Longest run against the direction where the trial changed it:** 7,702 m in `pick_removes_joint_station_whole_and_from_non_home_side`, 105 m today
(free, strict and nearer). Then 7,631 m (105 today, `t3092`), 5,788 m (2,554, `t7118`) and 4,631 m (105, `t6551`). These tests still pass. My reading,
not traced: the extra time at 40 km/h costs less than what the search charges for laying a crossover (360 s in `T-5424.md`), so it takes the far one.
With the 600 m limit no test's longest run grew by more than 100 m, bar the table's own scenes. (Runs of up to 23.9 km already happen today, where no single is in between.)

## 3. Saves
**The held saves aren't in the repo here, so that count is yours.** I ran the 13 saves that are (587 running rail lines), as they load and with each line's stops set again:

| | free | strict | nearer | nearer, 600 m |
|---|---|---|---|---|
| on load | 3 | 2 | 3 | 3 |
| stops set again (570 lines) | 7 | 3 | 7 | 7 |

No line stops, and the longest run on any save stays 2,554 m. The biggest changes on load, which are the only ones:
1. and 2. Warsaw day 357 and day 378, line 4: round trip 36.0 to 20.0 km, longest run against the direction 230 to 248 m.
3. Helsinki day 105, line 35: 3.0 to 1.7 km, 415 to 251 m (not with strict).

So on these saves today's limit costs three lines a longer way round, and lifting it cost none.
Not complete: setting stops again hit the test-only check `assert_price` in both Warsaw saves and São Paulo, on today's code too (Warsaw line 5:
router 2,174.1 s, stored 2,178.7 s; São Paulo: 1,150.5 and 1,151.7 s), so the lines after it in those three weren't tried. **That difference is there without the trial**; it may want its own task.

**For the held saves:** apply `trainworld/notes/T-8078-trial.patch` from commit bee77d31 at the root, in a throwaway tree. The version is chosen when the WASM is built:
set `T8078` to `go` (free), `one` (strict) or `near` (nearer), and for the limit also `T8078_CAP` to `600`, then `npm run wasm:agent:track`. Unset, it is today's
code: all 1,442 plain tests pass (9 of them are the trial's own scenes). I checked that the switch works when set at build time, and that the WASM builds with it; I didn't load a save in that WASM.

## What I would do
1. **Keep the limit and build landing 1 as planned.** Stations need the relay anyway, and no version covers every crossover.
2. **"Nearer, 600 m" could come later, on its own**, if you want built track to take away fewer turns: 9 tests to settle, and it mends the three lines above. It
   doesn't make landing 1 smaller, because of the table's last row. Your held-save count would decide it.
3. T-8074's mark stays in both cases.

## Not checked
- `update_stub_turns` works out again only the singles near an edit. Longer walks reach further, so a real version must check that an edit far along the walk still refreshes the turn.
- Time taken by the longer walks, the game itself, and trams or four-track layouts beyond what the suite has.

## Questions
1. Do I build landing 1 now, or wait for your count on the held saves?
2. Should the `assert_price` difference on Warsaw and São Paulo get a task?
