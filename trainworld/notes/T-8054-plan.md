# T-8054 plan

**Call made mid-build, 12-28 08:41 (orchestrator, answering stack20's question 1):** A: run agent_cargo.py check once, it changes nothing the landing agent uses (it waits by itself if cargo is busy). Then report. Question: "Report rejected by runner hook because stack20 has uncommitted-vs-master sim/ changes in HEAD (ff6311441) without a tw-sim-checked stamp. Decision says never build there because the landing agent uses stack20. Options: (A) run venv/Scripts/python.exe trainworld/tools/agent_cargo.py check once to stamp tw-sim-checked (no edits, no WASM build), or (B) orchestrator takes the report directly / stamps it after landing agent finishes. I recommend (A) only if the landing agent is not currently holding cargo on stack20, else (B). Which should I do?"

**Call made mid-build, 12-28 08:46 (orchestrator, to stack20):** Your look is good; the close check's point was about maglev, not you, ignore it. One thing left: cases 1, 3a and 5 end in a broken line, and you compared them with master by reading only. Run those three once on master itself with the same script: a page server on the main tree C:/Users/anita/projects/maps (trainworld/checks/dev-nowatch.mjs on a free port, not 8800; the main tree's WASM is current, build nothing). Report only: same or different, per case, with both results. Fate: done.

**Call made mid-build, 12-28 08:47 (orchestrator, to stack20):** Your look is good; the close check's point was about maglev and is wrong (the fare is in its plan), ignore it. One thing left: cases 1, 3a and 5 end in a broken line, and you compared them with master by reading only. Run those three once on master itself with the same script: a page server on the main tree C:/Users/anita/projects/maps (trainworld/checks/dev-nowatch.mjs on a free port, never 8800; build nothing; if the main tree's WASM isn't current, say so and stop). Report only: same or different, per case, with both results. Fate: done.

**From the check (12-28, notes/T-8054-check.md; these win over the text below):**
- **Only landing 1 is built.** Landings 2 and 3 are not: T-8106 and T-7783 can do without them, and they are about 145 minutes for about 50 lines with four waypoint traps and no fault fixed. T-8054 closes with landing 1.
- **`promoted_stand_in`** (wasm/platforms.rs, about 1351) also calls `pin_with_twin` and `with_runs` on open normal lines; the leaving copy's pin can get lost there. Move it to `move_visit` / `change_stop` like step 2, or say in the report why it stays.
- **`OpenEnd::open`** still clears the pin of `(r, 0)` on a balloon once `twins` is gone, and **`copies`** asks `arrival(1 - r, 0)` only when run `1 - r` isn't empty (lines with no way back).
- `t6205_real_saves_invariant_every_lit_platform_has_visit` is ignored in `--full`: run it by name, here (it needs the saves).

12-28. Read against C1's code (`tw/t8050`, 19f6a5a70) and T-8115's diff (`tw/t8115`, 1e79b1ab0). Neither is on master. Nothing was built or run: every "never reached" and every count of new lines below is from reading. Paths are under `trainworld/sim/src/track/` unless whole.

**Said first**
- **Still worth doing, but smaller in lines and longer in time than section 15 says.** About 80 lines shorter in all (280 out, 200 in), not 130 (220 out, 90 in). About 200 minutes, not 170, so it is split into three landings.
- **T-8054 becomes landing 1: no edit on an open line looks for a second copy of an end.** About 50 min, clearly worth it.
- **Landings 2 and 3 (new tasks) take out `Ring` and `cut`.** They fix no fault. They pay off only through T-8106 (simpler waypoint rule) and T-7783 (one message for a stop or waypoint), which both need one list that an edit changes at a place. If neither will be built, close after landing 1.
- The player notices nothing. No goal in GOALS.md gets less true. Track rules: 0 rows added, 0 removed; only code names in R48 and R93 change.

## 1. Section 15 against C1's code

| Step | Now |
|---|---|
| 1. `Ring` goes, places by counting | True, all of it left. Landings 2 and 3. **One correction:** place 0 must stay the way out's first stop. Section 1's circle (lap 0, then lap 1) starts one stop later, which would change which of two visits a click takes off (R71) and which place wins a tie |
| 2. `cut` goes, its tidying stays with exact edits | True. Landing 3. The tidying (an end isn't one-way, a stop no longer an end isn't open to any platform) must not go into `join` or `runs_of`: normal lines would change |
| 3. End twins go for open lines | Half done. C1 left `end_twin`'s open half, but storage no longer needs it: `join` makes the leaving copy. Landing 1 |
| 4. Loops' half of `drop_stops_where`, `remove_at`, `put_in` changes the lap's entries | **Drop from C2.** T-8055 would write it again if a loop's first stop is stored once. `behind` in `near` can't go anyway: a loop given a whole new list still needs it. `drop_stops_where` also serves a line with no way back, not only loops |
| 5. Doubled end cases | Mostly gone or never real. `slot_price.rs` has none. `one_way_variants`, `one_way_slot`, `slot_fits` and `end_past_turn` ask real questions and stay. Left: `click_visit`, the one-stop pair in `plan_click`, `exact_stops_has_new_dup` |
| 6. `recut` says where each stop went | True, landing 3 |

C1 also did: `end_pin`, `departing` and `run_mut` are gone; `arrival`, `arriving`, `change_stop` and `change_stops` name one stop; a click on an end's other-direction platform moves the end on normal lines too.

**T-8115 overlaps no function here.** In platforms.rs it changes `route_on_track`, `route_base`, `route_existing`, `plan_removal_ops`, `commit_order_body` and the import lines. The imports are its only code conflict with C1, for whichever lands second. This plan edits none of its other files.

## 2. The model

**Invariant: an edit on an open line names a stop by its place in the running order, counted from the way out's first stop, and changes the one stored list there. Only `circuit.rs` knows that a run starts at a copy of the other run's last stop.**

Nothing simpler works: `runs` must keep both copies for its many readers and for the messages to the app (until T-7783), so one function has to turn a run and index into a stop. That is `Circuit::arrival`, which exists.

## 3. Landing 1 (T-8054): no edit looks for an end's second copy

1. **Count first** (temporary probe over the held saves, decoded only): open exact lines where running the stored runs through `ring` and `cut` with the same ends changes a stop. Expect 0. Moving a stop does that tidying today and `change_stop` doesn't. If it isn't 0, report the lines and stop.
2. **Moving a stop is `Circuit::change_stop` on every open line**, exact or normal. `move_visit` takes the line and chooses: open line, that door; loop, `pin_with_twin` as now. `plan_click` loses its ring branch there, `Ring::with` goes, and `add_stop_in` calls the same function.
   - **The trap:** a click may name the leaving copy (`click_visit` can return run 0, index 0). Pinning only that copy in plain `Runs` is lost when the arriving copy is already pinned, since `join` prefers the arriving one. So a move never goes through `update_runs`.
3. **`end_twin` answers for loops only.** `plan_click`'s `pinned` pins the one copy it found (the station is new, so nothing competes) and asks "between the ends" by index. `beside` already gets a twin only on loops.
4. **`OpenEnd.twins` goes.** `copies` stays, since the A button and the row numbers need both copies in both runs. It asks `arrival` for an open line and the lap's first stop for a balloon. Same rows, same order.
5. **`remove_at` loses its twin branch.** The game calls it only where `ring` is None: a loop, or a line without a way back, which has no twin. Only `t7155_turn_stop_removal_keeps_runs_joined` still uses the open half; it calls the ring's `without` instead, as `t7165_removal_keeps_two_platforms_of_one_station` does.
6. **`click_visit`:** "do both copies share a platform" is always yes once joined. It becomes one test over the two ends, returning the same run and index. The balloon branch stays.
7. **`exact_stops_has_new_dup`:** the two "not the shared end" conditions go; `arrival` already leaves those copies out.
8. **The one-stop pair in `plan_click`:** by reading never reached (exact lines leave earlier through the ring, normal ones through the move or the new-station branch). Put a panic there for one full test run, then delete both. If it fires, keep the block and say which test.

## 4. Landing 2 (new task): "The line itself says where a stop is in its running order"

The circuit gives a place for (run, index), the way back, the stops in order and the places of the two ends. `Ring` and `ring()` go; `RingEdit` stays for now and is made from the line. Two cases to keep: one stop, and one station with a stop each way (not joined; ends are places 0 and 1). `recut` reads waypoints from the circuit. Callers: `turn_stops`, `cut_at_turns`, `stop_at_turns`, `drop_*`, `put_in`, `ended_at`, `end_line_at`, `ring_places`, `one_way_slot`, `add_exact_stop_after_in`, `plan_click`. About 55 min, Opus.

## 5. Landing 3 (new task): "An edit changes a line's one list, waypoints and all"

- The edit holds the entries, stops and waypoints together, each old stop with the place it had. A new stop goes in among its hop's waypoints: at the row clicked, else by `passed_before`. Removing one leaves the waypoints where they are.
- Goes: `RingEdit.stops` and `.to`, `cut`, the waypoint loop in `recut`. `Circuit::insert_stop` puts its entry in the lap directly, as `insert_via` does.
- `cut`'s tidying becomes one function that exact edits end in.
- **Traps:** when the last stop merges into the first, its waypoints come before the first one's; when the first stop goes, its waypoints pass to the end of the list; an end taken off passes on by today's rule (T-7993); an edit that keeps both paths still ends in `sync_kept`.
- `only_after` reads the old places from the entries.
- **Stop rule: if the sim code without tests isn't shorter, stop and say why.** C1 planned 90 in, 130 out and came to 293 in, 265 out.

About 90 min, Opus. {after: landing 2}, before T-8106 and T-7783.

## 6. Lines by function (today's from the code, new ones estimated)

| Landing | Out | In |
|---|---|---|
| 1 | `end_twin` 11 of 20, `remove_at` 6 of 25, `Ring::with` 6, ring branch of the move 5, `click_visit` 10 of 72, one-stop pair 9, `OpenEnd` and `open_end` 8, `new_dup` 4: about 60 | about 28 |
| 2 | `Ring` 11, `ring` 34, callers about 15: about 60 | about 40 |
| 3 | `RingEdit` 6, `cut` 31, `insert` 16, `insertions` 16, `past_end` 12, `without` 30, `stays_open` 4, `recut` 33, `only_after` 25, less what stays word for word: about 160 | about 130 |

## 7. Readers (grep in 19f6a5a70, tests left out)

- **`end_twin`**: runs.rs:531; wasm/platforms.rs:153, 599, 1440, 1503. Owner after landing 1: loops only.
- **`pin_with_twin`**: wasm/platforms.rs:588, 592, 1351, 1439. **`move_visit`**: wasm/lines.rs:1040, wasm/platforms.rs:1401.
- **`OpenEnd.copies`**: wasm/platforms.rs:161, 1592, 1609. **`.open`**: wasm/lines.rs:167, wasm/platforms.rs:1345 or near.
- **`remove_at`**: ring.rs:286. **`drop_stops_where`**: ring.rs:260.
- **`.ring()`**: ring.rs:270, 292, 373, 430, 432; wasm/lines.rs:229; wasm/platforms.rs:537, 539, 872, 1358; wasm/stop_places.rs:239. **`ring(`**: ring.rs:255, 276. Owner after landing 2: `circuit.rs`.
- **`cut(`**: ring.rs:220. **`recut`**: ring.rs:264, 278, 294, 311, 404; wasm/platforms.rs:541, 875, 1398, 1423; wasm/stop_places.rs:241.
- **Tests that call these:** runs_tests.rs:1335-1366; stop_edit_tests.rs:45-51; exact_tests.rs:1348, 1495-1499, 1516, 1548-1550, 1592, 1649-1654; balloon_tests.rs:330, 470; plats_tests.rs:133, 141.
- **App:** none changes. `exactRows.ts` still merges the two copies.

## Deletes

- **Landing 1:** `end_twin`'s open half, `OpenEnd.twins`, `remove_at`'s twin branch, `Ring::with`, the one-stop pair, the shared-platform tests in `click_visit`, two conditions in `exact_stops_has_new_dup`.
- **Landing 2:** `Ring`, `ring`, `LineData::ring`. **Landing 3:** `cut`, `RingEdit.to` and `.stops`, `recut`'s waypoint loop.
- **Left for T-8055, loops only:** `end_twin`, `pin_with_twin`, `remove_at`, `leave_copy`, `reclose_exact_loop`, `share_ends`. No save changes, so nothing to convert.

## 8. What the player will see

Nothing. No text, no changelog item. What could change by mistake, and what guards it:

| Row | Risk | Guard |
|---|---|---|
| R67, a click on another platform moves the stop | the leaving-copy trap in section 3, step 2 | `t4773_a_click_on_another_platform_moves_the_line_s_end_to_it`, `t7165_opposite_side_of_chosen_end_adds`, `t7517_a_line_rerouted_onto_full_track_takes_nothing` |
| R71, numbers and lit circles | an end loses its number, or the wrong one of two visits comes off | `t6205_real_saves_invariant_every_lit_platform_has_visit`, `t7864_a_click_changes_one_stop` (its last part) |
| R93, the A button | lit in one run only | `t6901_any_marks_the_platforms_it_uses`, `t6543_exact_end_uses_all_turning_room` |
| R48, R110, one click one stop, ends where trains turn | another place wins a tie (landings 2, 3) | `t7864_ends_are_where_trains_turn` |
| R49, one-way stops | an old one-way mark isn't tidied on a move | the count in step 1 |
| R25, R52, waypoints (landing 3) | a waypoint lands on the other side of a stop | `waypoints_keep_their_place`, and `waypoints_keep_their_order_without_a_stop` in exact_tests.rs |

**Not asked for:** none needed.

## 9. Edit time and worked-out state

- Edit time: no whole-world scan, no cache skipped, no whole-save work. Landing 3 works out a waypoint's side for a few candidates `ring_places` then drops: straight distances on one line's waypoints.
- Worked-out state: none added.

## Production files

**T-8054 (landing 1)**
- `trainworld/sim/src/track/runs.rs#end_twin#remove_at#exact_stops_has_new_dup`
- `trainworld/sim/src/track/ring.rs#with`
- `trainworld/sim/src/track/wasm/platforms.rs#OpenEnd#open_end#lights#click_visit#move_visit#pin_with_twin#plan_click#station_platforms#promoted_stand_in`
- `trainworld/sim/src/track/wasm/lines.rs#add_stop_in`
- `trainworld/sim/src/track/runs_tests.rs#t7155_turn_stop_removal_keeps_runs_joined`
- `trainworld/sim/src/track/wasm/plats_tests.rs#real_auto_beats_departing_copy`
- `trainworld/sim/src/track/wasm/balloon_tests.rs#stop_after_turning`

**Landings 2 and 3** aren't built: T-8106's plan makes them unneeded (12-28).

## 10. Done when

- **Landing 1:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, no expected value changed (a test may call the replacement function). `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`, against master in the same run. Gates, typecheck. No new test: the rows above cover it.
- **One game run**, exact line: click an end's other platform, open an end to any platform, take an end off, undo each; one picture. If it can't be played in 2 runs, stop and report the shape you need.
- **Landings 2 and 3 add a temporary probe**, removed before the report: the old `ring.rs` kept beside the new, and on every open line of the held saves (normal ones switched to exact on a copy) each stop put in, taken off and made an end. Same runs, waypoints and pick up or drop off only stops. C1 found the nine biggest saves too slow to load in the test build, so decode those only.
- **Landing 3:** also `held-saves.mjs` against master, since the ends also move when a line is routed again.

## 11. Estimate and builder

50 + 55 + 90 min. T-8031, a plain clean-up (+90 -148), took 23 min from launch to landing; T-7993 (+99 -96) took 203; C1 was at 110 min and four reruns before landing. **Opus** for all three, as TASKS.md says: a mistake here is quiet.

## 12. The tasks after it

- **T-8055 (C3): still makes sense, as its 20-minute first step only.** Landing 1 leaves it a clean list of loop-only code; section 15's step 4 moves there. It should wait for T-8054, not T-8050.
- **T-8065: still makes sense, and doesn't need C2.** `RoutedBack.stops` and `LineData.stops` aren't touched here; it can start once landing 1 is in.

VERDICT: simplest

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/ring.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/circuit.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs
