# T-8021: a shunt is measured from the same switch in the search and as stored

**Call made mid-build, 12-29 19:37 (orchestrator, to t8021):** The plan is written anew: trainworld/notes/T-8021-plan.md in the main checkout, with 'After the check', which wins. Your finding was right: search and stored route measure the shunt from different switches. Build that. Leave the full Rust run to the landing if it doesn't get cores within ten minutes.

**Call made mid-build, 12-29 21:04 (orchestrator, to t8021):** Review: trainworld/notes/T-8021-review.md in the main copy (Opus, FIX 3). All three are yours. 1: wrong_cost charges nothing on moves inside a shunt, through one shared helper with for_each_past_step's test at net/cycle.rs:1779. Then see whether Sao Paulo's line 17 agrees (print wrong_cost at k=31 for removal 1757 first); if its ten removals agree, say so: T-8384 then closes with this task. 2: no unbuilt-station guard in reversal; for_each_past_step doesn't count a shunt as waiting when a nearer switch also fits. 3: the tests named there: a routed line that returns through both switches with its price and length checked, fix 1's shape with slow_s above 0, fix 2's shape before and after the station is drawn. No expected result of an existing test changes; if one would, stop and say which. Then the filtered tests (t8021, t7443, t6124), the 41 saves again, compile check and gates. Leave the full Rust run to the landing. If cores don't come within ten minutes, report Code written with the commands under Left.

**Call made mid-build, 12-29 21:41 (orchestrator, to t8021):** Review 2: trainworld/notes/T-8021-review-2.md in the main copy (Opus, FIX 2). Points 1 and 3 are mended; the mend of point 2 breaks two neighbouring cases. 1. net/cycle.rs, the look for a nearer switch past an unbuilt station: skip the station only if every step between it and the nearer switch is an ordinary move, in and back (move_ok on path[i..k-n] and path[k+n-1..2k-i], also allowing shunt_out_ok on the first step back). Same condition in the sentence in docs/track-and-service.md. Test: the double-track shape in the review (X1, station, X2 a two-way branch, at least 220 m past it); it must read as waiting. 2. shunt.rs: reversal takes the line's view. A running line walks past unbuilt stations, a planned one stops at them, so the stored price and the planned search measure from the same switch. Test: call check_shunt_price again at the end of the station case, after the planned search. Every other expected result stays. Then the focused tests (t7443, t6124, t7359), compile check, gates. If cores don't come within ten minutes, report Code written with the commands under Left. The ten Sao Paulo removals and the 41 saves stay under Left too, now also counting waypoints and waiting lines.

**Call made mid-build, 12-29 22:31 (orchestrator, to t8021):** Redo it smaller, as trainworld/notes/T-8021-diagnosis.md section 4 says; read the whole file first. Keep: reversal picks the first switch with room, shunt_spans returns the remaining length, shunt_move in both readers, the converted tests, the hand-made path, the return through both switches with settle_owed, the slow move case. Take out: the view argument everywhere (eight files leave the diff), the nearer-switch exception in cycle.rs, the two unbuilt-station tests and their sentences in the docs. Put in: the one station condition inside reversal's loop. Bring the tree up to master first. Then the named tests (t7443, t7359, t6124, t5348, t5951) and the Warsaw replay in one run. The 41-save count and Sao Paulo's removals stay with the landing round; write their commands under Left. This is the last design round: if the one condition doesn't hold, stop, say what broke it and change nothing more. The task is then shelved, because no player notices the difference.

**Call made mid-build, 12-29 23:36 (orchestrator, to t8021):** The five named tests pass (11 of 11, run by the orchestrator at 23:40). Opus passes the code: trainworld/notes/T-8021-review-3.md. Small things to finish: 1. The cheap test for the new condition: an unbuilt station between the switches in t8021_return_through_both_switches, expect span 1. 2. Half a sentence on the station exception at track-and-service.md:2132. 3. In notes/T-8021.md the two leftovers the review names: a running line returning through both switches gets a few seconds longer when a station is drawn between them, and the layout with three switches. Then the Warsaw replay, the held count on 41 saves and Sao Paulo's removals from your own Left, with --min 2 and up to 40 minutes of waiting for cores; the probes out again. The full Rust run is the landing's.

Rewritten 12-29 after the build stopped (`T-8021.md`): the cause is the switch a shunt is measured from, not the wrong-way charge. Read on master 567a3631f; nothing was run. The old plan's price per piece is dropped.

## The rule afterwards
**A shunt is measured from the first switch on the way in that leaves the train room to turn on the piece it turns on.** `reversal` in `shunt.rs` alone decides it for a stored path. It is what the search picks already, since it tries every switch and keeps the cheapest.

## Cause [read, and it matches the builder's figures]
- The search (`net/steps.rs#train_steps`) offers a shunt from every switch (`shunts_from`), each run E = 220 m in (`shunt_walk`). Where the train goes back the way it came, two of them give the same list of pieces. The one from the earlier switch is shorter, so it wins.
- The stored path keeps no switch. `shunt.rs#shunt_span` guesses: on a mirrored return, the switch **nearest** the reversal. It doesn't know E. On Warsaw line 5 that is the 658/656 joint, so the train runs 72.7 m farther each way: 4.52 s.
- Nearest was chosen in T-5951 because the only alternative then was the far end of the mirrored stretch, often much more than E away. Asking which switches fit E answers that case too.
- The timetable, the drawn train, waypoints, the line check and the price all read `reversal` or `shunt_spans`, so one change moves them together. **So the timetable is 4.5 s long today too**; the old diagnosis said it agreed with the search.

## Steps
1. **On master first**, a temporary test: `route_cycle` on line 5 of `t7118-warsaw-day-357.save` (fails in `assert_price` today: 2,174.14 against 2,178.66 s). Then load `t7253-sao-paulo-day-925.save`, `take_stop` each stop of line 17 on a fresh load, catch the panic, and print both prices with each shunt's `k`, span and the switches that fit. This is the original case (T-7993: 10 removals fail, one 1150.53 against 1151.74 s). The last build only priced the line as loaded, where the 0.01 s gap is the allowed platform lean.
2. `shunt_span` becomes `shunt_starts(path, k)`: the same walk back along the mirrored stretch, giving **every** span whose switch may start a shunt (`shunts_from`), nearest first, at most `WALK_LEGS` pieces (the search's own limit). `nearest` goes.
3. `reversal` picks among them: go through the spans while the legs before the last are together shorter than E and none ends at a stop of the run (`shunt_walk` refuses those too), and keep the last span whose rest fits the turning piece. Once one fits, don't go back across an unbuilt station (`at_cut`): the search takes such a shunt last on planned lines, and `for_each_past_step` would call the line waiting. No start: `Other`. Starts but none fits: `ShortShunt` or a track end, as today.
4. `shunt_shape`: any start. `steps_on_at`: any start whose span covers the step, since it has no E.
5. `shunt_spans` gives `(k, span, rem)`, so `service/build.rs#build_run` takes `rem` from it. Delete `shunt_len_at`: it ignores the run's stops, so it could pick another switch. `stubturn.rs#wrong_cost` and `net/cycle.rs#for_each_past_step` only unpack one more value.
6. Tests that call `shunt_span` or `shunt_len_at` (`her_cases_tests.rs`, `wasm/tram_tests.rs`, `wasm/turns_tests.rs`, `wasm/wrongway_tests.rs`) ask `reversal` instead, with the same expected spans and lengths.
7. Run step 1's test again, and count over the held saves the lines whose shunts get another span (a temporary test comparing old and new choice). Remove both.

**Stop and report** if Warsaw's two prices still differ. If Sao Paulo removals still fail, land this and report what the prints show; don't widen the change.

Production lines: `shunt.rs` about 10 fewer, the others even. **Edit time:** no new search and no search step changes. The walk back is now at most 16 pieces where it ran the whole mirrored stretch; inside it `shunts_from` is asked at each piece, not only up to the first hit.

## Tests
- **New**, `cycle_price_tests.rs#t8021_a_shunt_is_measured_from_the_first_switch_with_room`: laid the game's way (`add_route`), single two-way track with two switches 72 m apart (at each a second track joins from behind, so both may start a shunt), 1 km of track past them, and at least two pieces before the first switch, or the mirrored stretch is too short to show it. E = 220: the mirrored path must read as span 2 with 148 m left; master gives span 1 with 220 m. E = 60: span 1. With a stop of the run at the second switch: not span 2. Then a line over it: `assert_price`.
- **Fails today:** that test, and step 1's Warsaw call, which stays temporary (old saves test only conversion). `assert_price` itself stays as it is.
- **Must stay as they are:** `t5951_a_shunt_continues_across_two_single_track_pieces`, `t7443_a_track_end_is_a_turn_of_its_own`, `t7435_a_run_shunts_onto_a_piece_ending_at_a_stop_it_skips`, `t6124_shunt_through_plain_joint_not_capped`, `t6348_*`, `t7326_shunt_turn_keeps_throat_length`, `t7319_*`. No changed expected result is approved here; report any, old and new.

## For players
- **Which lines:** those that turn back past two switches less than a train length plus 40 m apart and return on the same track. Their trains turn a little earlier and the round trip is a few seconds shorter: 4.5 s in 36 minutes on Warsaw line 5 (0.2%). Never longer.
- **Routes:** the search is unchanged, so clicks give the same routes. A stored price a few seconds lower can only settle a near tie differently (a crossover offer, a stop's place). Expect no route changed on load; the landing's `held-saves.mjs` shows it.
- **How many of the 55 saves:** a guess, 2 to 5, a line or two in each. Warsaw is the only one shown. Boston (lines 251 and 258, 1.2 to 2.4 s, `T-7935.md`) looks alike but isn't traced. Step 7 gives the count.
- **A waypoint** on the last metres the train no longer runs would not be passed. The doc has that rule ("they never shunt farther to reach it"). Step 7 lists any line that loses one; if there is one, stop and ask, since old lines keep running.
- Nobody would notice: no changelog line.

## Left over, on purpose
Two rarer cases can still differ by a few seconds, and neither stops a line: an unbuilt station between the two switches on a running line (stored is longer), and a fork past them where the search from the first switch takes the other branch (stored is shorter).

## Docs
- `docs/track-rules.md`: R27's words stay (it says "past a branch", still true). Add `reversal` to its code column and the new test. R73 stays, `wrong_cost` is kept.
- `docs/track-and-service.md`, "Reversing partway": name `reversal` for `shunt_span` and `shunt_len_at`, and add the rule sentence above.

## Worth it, order, cost
Yes, as a small fix: the timetable is wrong by seconds, and the test build's price check stops unrelated work (T-7993, T-7935). Waits for nothing: T-8217 changes only `wasm/vias.rs` and its tests, `stack90` none of these files. T-8210 shares no file with this plan, so it needn't wait. Astra, about 60 minutes.
Proof, from the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t8021`, then `test --full`. The landing runs `held-saves.mjs` and the figure comparison; no `edit-work.mjs`, as this is no speedup.

## After the check (this wins over the steps)

- R27 already names five tests, the most a row may have: put the new case into R27's `t7443_a_train_turns_past_a_switch_before_a_dead_end` instead of a new name in the row.
- `turns_tests.rs` unpacks `shunt_spans` as `(k, m)`: it changes to `(k, m, _)` with the others.
- The built scene comes from a builder in docs/test-scenes.md; if it doesn't show the fault in two runs, stop and report the shape you need.
- Left over on purpose, named in the notes and not mended here: a waypoint on the tail between the two switches, and a second shunt that starts on the first one's way out.

## Production files
- `trainworld/sim/src/track/shunt.rs#*`
- `trainworld/sim/src/track/stubturn.rs#wrong_cost`
- `trainworld/sim/src/track/net/cycle.rs#for_each_past_step`
- `trainworld/sim/src/track/service/build.rs#build_run`
