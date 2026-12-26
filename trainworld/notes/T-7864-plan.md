# T-7864: an exact line is one ring of stops, and a click changes one of them

Written 2026-12-25 by the track lead. Takes over T-7863's landing 2. Two landings, each Claude Opus, budget row "Trip figures, sim". After T-7863 landing 1 (same files, and landing 2 here needs its stop places). Cause and Anita's words: `notes/T-7864.md`. Ready to build: third check PASS 12-25 (`notes/T-7864-check3.md`; the first two FAILs are settled below). Keep `pin_with_twin`'s balloon branch, which `balloon_tests.rs` calls directly. Both landings go in the same release: until the second is in, a line cut badly before can still be offered the longer way. Replays: `artifacts/trainworld/scratch/loopstop/` (`ring*.mjs`, `ends2.mjs`, `helper-click/`).

Anita, 12-25: "every click in exact mode changes literally just one stop. every other stop is fixed." Zoomed out, a click on a station of the line still takes off all its stops there ("exception: yeah thats fine").

## The unused crossover, and the next best place (track lead, 12-26, newest; the 06:06 build replayed)

**The cleanup after an edit stays out of this landing.** Another test's result changed (`t6827`), which was the limit set for it. It becomes a task of its own, in the same release as this one.
- `t5199`, the exact one-way case only: past C it is **1 after C is taken off, 2 after the click on C's other platform, 1 after the undo**. Every other case keeps 0, 1, 0, and so does the text of the test. A comment by the exact counts names the new task. T-7892 puts 0, 1, 0 back. Any other assert of that test failing: stop.
- What a player sees until then: one blueprint crossover too many near the end, which goes when Edit stops closes (replayed: `artifacts/trainworld/scratch/t7864lead/stray.mjs`).
- **Why it can't wait long: Construct all while Edit stops is open builds the unused one too**, 40.1 instead of 20.1 in the replay, and a built one is never taken off again. "Construct" on the line alone leaves it out. Master lays no unused one in this scene, so this landing brings it.
- **The new task is T-7892, and its plan has replaced what follows here**: the edit lays again without the spare, so the spare never reaches the map (`notes/T-7892-plan.md`). First idea, dropped: not after every stop edit but when paying. `construct_all` first takes off automatic blueprint crossovers no line uses or waits for (`turnbacks_unwanted`), as closing Edit stops does, in the same undo step; the quoted cost leaves them out too. No built piece then changes its id on a stop click; closing Edit stops joins those pieces already. The second one beside it, laid by a second click, goes the same way. Whether a click should also lay on top of an unused one there: not now.

**The next best place (step 2 of the first order) is needed after all: yes, build it.** As first ordered: places in order of price, the first that stands is taken, an offer counts as standing, one function for all three clicks. Where none stands, it answers as a station's click does there. In the case found (West, East, automatic crossovers off) that gives the offer master gives. The other step, ends as they are first on a tie, stays unbuilt.

## The circle with two numbers (track lead, 12-26, from the Krakow run; in this landing)

**A click on a circle that shows more than one number takes off the stop with the highest number shown.** The numbers are the player's, so the app says which stop it means; the sim doesn't know that the list is shown from the other end, and doesn't need to.
- `platformStop` (`lineTool.ts`), when its turn comes: on an exact line, a circle that is lit for two or more rows of the stop list sends `dropExactStop` with the run and index of the last of those rows. That is the edit the list's own x sends. Any other click sends `platformStop` as now. Work it out from a fresh `linePlatformVisits` and the line's visits, not from the circle drawn at the click: after a quick first click the second one finds one number left. Ask only where the circle showed two numbers at the click.
- The rows and their order come from the function that numbers the circles (`exactRows` with its `flip`, joined as `platNumbers` does), so one place decides what "highest" is.
- The sim's pick in `plan_click` stays as it is, for a caller that names no stop.
- Checks: a case in `exactRows.test.ts`, one platform stopped at twice, `flip` on and off: the last row's stop each time. The Krakow run once more: click "2, 4", 4 goes and 2 stays; click again, 2 goes.
- Over about 30 lines: stop, then it is a task of its own.
- Waypoints: each has a marker of its own, so nothing there.

## The last two tests (track lead, 12-26, third round; the tree's build replayed)

**`t5199`: the crossover past C is the fault, and the test goes back to what master expects: 0 past C after C is taken off, 1 after the click on C's other platform, 0 after the undo.** This replaces point 2's counts below; its extra `lay_test_turnback` comes back too. Turning just past B is right: both of B's stops stay, and the way is shorter.
- Cause, by reading and by the piece ids in a replay (`artifacts/trainworld/scratch/t7864lead/off2.mjs`; the one past C has the lower id, so it is laid first): `lay_input` lays the one past C, then `lay_far_end` finds a spot nearer the end, beside B, and returns the better trip. Nobody takes the first one off again: `sketch_cleanup_turnbacks` only looks at `old_xos`, the crossovers the line ran over before the edit. No line ever runs over the stray, so no later edit looks at it either, and the next click lays its own beside it. The code is the same on master; this edit is the first seen to reach it.
- The rule, D1: a crossover laid in an edit stays only if a line runs over it when the edit is done. Best place: that same cleanup after `lay_edit` in `run_line_turnbacks_core`, given this edit's own singles as well (`laid.placed`; they are not in `placed_turnbacks` yet). Not for the leg of a Terminal's scissors (D2), nor one a running line waits for, which `turnbacks_unwanted` knows. If another caller of `lay_edit` or `relay_broken` has the same gap, the same line there.
- Over about 25 lines, or any other test's result changes: stop. Then it is a task of its own, and this test waits for it.
- With nothing built past B (all blueprints), one past C is right, and the click on C's other platform uses it: there trains can only turn at the end of the track. Seen in the same replay (`off.mjs`). No test needed.

**`t7863_a_stop_is_where_the_train_can_stand`: yes, for the three clicks First, Mid, Back.** Run 0 is First, Mid; run 1 Mid, Back, First. That is landing 2's rule: Mid is the stop nearest the middle of the loop. The test is there to show each stop stands after the loop, so keep that for all three: Mid on run 0 past `loop_out`, Back found on run 1's way, before and after the waypoint. The two cases with two clicks stay as they are.

**The two steps not built (ends as they are first on a tie, one function for the next best place): agreed.** They were only for tests that still failed. (Later on 12-26 the second one is needed after all, see above.)

## Answers on the six tests (track lead, 12-26, second round; master's build tried, the tree only read)

**1. `t6348_router_price_is_the_stored_price`: yes.** The same words as `t6030_shared_end_pin_stored_once`: C was one stop, the end. Only the runs change, to A C D, D A. The price assert stays.

**2. `t5199_explicit_platform_pick...`, exact on one-way tracks: yes, and no question for Anita.** Taking a stop off already lays a crossover on master, in both modes: A - B - C on one-way double track, C off, puts one beside B (`artifacts/trainworld/scratch/t7497/takeoff.mjs`). It is D1: "The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s." On built track it is a blueprint, and the line keeps its route until it is constructed (R33). What changes is where: master also takes off B's stop on the way back, which nobody clicked. With both of B's stops kept, trains change track past C. That is her sentence, "every other stop is fixed". R33's wording stays out of it.
Expected, for the exact one-way case only: one crossover past C after C is taken off, still one after the click on C's other platform, one after the undo. The extra `lay_test_turnback` is not needed there. A second crossover anywhere: stop and report.

**3. The four that turn on the cut.** Landing 2 settles most of it: once a route is stored, `cut_at_turns` puts the ends where trains turn, whichever cut of that ring won. So a tie in price needs no judging of ends. In this order, each step only if tests still fail after the one before:
- Run them with landing 2 in.
- On a tie in price, the cut with the ends as they are goes first. It broke `t6017` before landing 2; if it still does, take it out again.
- A place that can't be built: do what a station's click does already (`stop_places.rs`, the loop with `left_out` and `stands`): the next best place is tried when the first doesn't stand. An offer counts as standing. Make that loop one function, used by a platform's click and "Add a stop after" too, not a second copy. It costs nothing when the first place stands, and the hover goes the same way. It is not limited to ties: a dearer place that runs beats a broken line. If a test that expects a broken line then runs, stop and report it.
- `t6030_open_loop_keeps_return_pins` still refused: report the ring, the turns found and why `turn_end` says no.

**4. The addition in `nearest_runs`: keep, for exact lines.** With no route there are no turns, so the farthest apart is the nearest thing to the rule she approved, and it measures with `passage_m` as `cut_at_turns` does. Level there too, as with a second platform at the end's own station: the ends as they are.

**5. `t7155_reload_syncs_and_routes_unjoined_line`: the ends move, also while a save opens.** One rule: the ends are put right whenever a route is stored. "Loading changes no run" is for a line that opens with a route that holds. This one opens without a route, and gets one there: nothing ran on it whose times or riders could shift. Leaving its ends would take a flag through `put_on` and `on_track`, for a line that the next click changes anyway. So take the default out.
Expected: run 0 Bukhara, Mirabad, Turn; run 1 Turn, Mirabad, Bukhara; `line_stops` follows run 0; routed and not broken, as now. Add to `t7864_ends_are_where_trains_turn`: a line cut badly, with its route, saved and opened, keeps its runs and its way. On the held saves, ends may differ only on lines that got a route while opening (`load_routed`, or no route before); on any other line: stop and report.

## Answers to landing 1's builder (track lead, 12-26, from reading the tree, nothing run)

**1. A station's click past an end, zoomed out: the exception for a station the trains already pass both ways is not enough. Replace it.** It is there because one stop is always cheaper than a stop each way, so the "as that end" candidates win on price wherever they are offered. That also holds for a station the trains do not pass: M on a track of its own between A and B. `ring_places` offers A > M > B > A with M as an end, it costs less than going by M both ways, and M ends up served one way in the middle of the line. This plan says a new station gets a stop each way, "as now".

- First prove it: a line A - B, exact, with M on a second way between them, built and not passed. Zoomed out, click M. On master M is served both ways. If the tree does that too, I am wrong: keep the code as it is, keep the test, and say so.
- If M is served one way: **choose the place as today, then store it as one stop.** First price the same places as master, each with the stop as master serves it: between two stops, a stop each way; past an end, the new stop as the end and the old end both ways (its copy on the way back open to any platform; this line is only priced, never stored). If a place between two stops wins, it goes in. If an end wins, price the one-stop lines beside that end (`insertions`, at most two) and store the cheaper. The `passed` test goes. An end whose one-stop lines are all in `left_out` is out of the first round too.
- A one-way station keeps its one stop anywhere, as written. Platform clicks don't change: they are one stop, wherever it is cheapest.
- Stop and report if this grows past about 40 lines in `stop_places.rs`, or if `t6017_exact_station_click_pins_and_breaks` changes.

**2. A platform the line stops at twice: one stop goes, the one with the higher number.** The circle already shows both numbers ("3, 9"), and so does the stop list. Taking the later one leaves "3", and no stop before it is renumbered; a second click takes that one too. The hover shows nothing new. Today's code takes the first in run order. Go by the place in the ring, not by run and index: the line's first stop is stored at the end of the way back but is number 1. To take the other one, the player uses its row in the list.
This is also the everyday case of a station with one platform on single track, where both ways stop at the same circle: one click now leaves one way. That is what her sentence says. Add the case to `t7864_a_click_changes_one_stop`: two clicks, the later stop first.
`guessPlat` (`stopMarkers.ts`) will show the circle off until the answer is in, then on again. Look at it in landing 2's game run; if it blinks, no guess for a circle with two numbers.

**3. `t5685_click_path_is_the_commit` case 1: yes, the same words as case 6.** T is that exact line's end when B3 is clicked, so afterwards it is served toward B3 only. Only the assert "t is in run 1" changes, to say it is not. All the rest of case 1 stays: the order of the stops, T's side and pin in run 0, no reversals. B1, B2 and S1 are clicked between two stops, so assert that each is in both runs. Anything else that changes there: stop and ask.

## Causes

Her line, as the ring its trains run: K-sw, L-sw, (turn), L-ne, (loop), back to K-sw. It is stored cut in two at K-sw and L-sw. She clicks D, past L where the trains turn.

1. **An extra stop.** `plan_click` (`wasm/platforms.rs`) offers "end extensions", which keep the old end's stop in both runs, and `share_ends` (`runs.rs`) copies a stop put in at a joint into both runs. Either way K-ne appears, which nobody clicked.
2. **The good place loses on price.** It is offered (`run_inserts`) and runs. But `cycle_cost` charges a turnaround at each of the two joints (R100, her 12-15), and D's turn inside a run is charged on top. Trains drive straight through both joints there. Proven by replay: the pick flips exactly where that extra (turnaround minus dwell) outweighs the longer way: 180 s picks the double loop, 120 s picks right. Real round trips: 475.9 s for the right place, 813.4 s for the one picked.
3. **Wrong ends on the page.** The cut stays where the clicks left it, and the page reads its two joints as the line's ends.

R100 stays as it is: two ends, one turnaround each. The fault is that the ends aren't where trains turn.

## Landing 1: the click

One pair of functions in `runs.rs` owns the ring: `ring(&Runs)` lists an open exact line's stops in running order, each joint once, and `cut(ring, a, b)` makes the two runs from it with ring stops `a` and `b` as the joints, pins stored as R22 says. Every change of an open exact line's stops goes ring, one change, `cut`:

| What | Today | After |
|---|---|---|
| platform click that adds (`plan_click`) | `run_inserts`, `end_exts`, shared-end pairs | the candidates below |
| "Add a stop after" (`add_exact_stop_after`) | inserts in one run | the candidates below, for its one gap |
| "stations passed" (`stop_passed`, exact branch) | inserts in run 0 by its place in the list, also when `stopped_at` found the pass on the way back (since T-7764) | the one gap where the line passes it |
| taking a stop off (`remove_at`: the list, a lit platform) | takes the end's twin, then `share_ends` can add another stop | off the ring; a joint passes to the stop before it |
| a platform or station deleted (`drop_stops_where`) | the same | the same as taking off, for each of its stops |
| moving a stop to another platform (`move_visit`, `pin_with_twin`) | at a joint, pins both copies | changes that one stop; `cut` pins the arriving copy only (R22) |
| shift-click on a station, zoomed out (`one_way_stop_in`) | takes a stop out of one run or puts one in, then `autofill` or `share_ends` can change others | the same one stop off or on, through the ring; which way it keeps is chosen as now |
| station click, zoomed out (`add_stop_with`, `StopPlaces`, `slot_cand`) | the station goes in each way | see "Zoomed out" |

**Candidates of a click.** For each gap of the ring, the new stop with the joints as they are. Where the gap touches a joint, also with that joint moved to the new stop: her click then gives K-sw > L-sw > D, back D > L-ne > K-sw. `choose_runs` prices them as today and the cheapest goes in. None runs: the nearest goes in and the line breaks, as today. For a ring of N stops that is at most N + 4; today it is up to N + 6 (plan check), so a click does no more work than now.

**`share_ends` stays as it is.** `CycleInput::of` and others need both runs to meet at both joints, and it makes sure of that when an old save loads and when a normal line becomes exact. After `cut` the runs already meet, so it finds nothing to add. No flag, and no second way of doing it.

Deleted: `end_exts`, the shared-end and broken-line pairs, and `run_inserts` for exact lines.

- **One-way loops and balloons** (first stop = closing stop): the ring is run 0 without its closing copy. The balloon's stem growth keeps the old first stop once, on the platform it arrives at.
- **Loops both ways**: two rings. A click changes one lap only, as now (`t6013_circle_on_ring`).
- **One stop**: the second click pairs both runs, as now.
- **An end open to any platform** (Any) that is no longer an end keeps its one stop, on the platform trains arrive at.
- **Waypoints** name a run and hop, and "pick up only / drop off only" (`only`) is kept per direction. `cut` returns where each ring gap and stop went, and both are renumbered from that. T-7782 later makes waypoints follow a stop.

**Zoomed out.** A click on a station works on the station as a whole. On a station of the line it takes off all its stops (hers, 12-19 and 12-25). On a new one it puts a stop in each way (`t6017_exact_station_click_pins_and_breaks`), as now, or one stop, one way, at a one-way station, as T-7764 has it on master (`add_stop_with`, `StopPlaces::new`). Both stay (Anita 12-25: "yes exception fine"). It goes in through `ring` and `cut` like the rest, so it adds that station's stops and no other.

**Tests.** One helper compares the ring before and after an exact edit and fails unless one stop was added, moved or taken off (for a station: only that station's). It also fails if `share_ends` would still change the runs. It is called where the exact tests' edits go through, so every one of them checks it. New cases, in place of the end-extension tests that go: her line with its four stops (`teardrop` with `loop_tracks: 1`), the same with K clicked last, and taking off a joint.

Changed expected result, approved by Anita's words above: `t6030_shared_end_pin_stored_once` (Mid is served toward East only). `t5685_click_path_is_the_commit` case 6 only if it goes through an exact line's end. Any other: stop and ask.

Checks: `agent_cargo.py test --full`, then `edit-work.mjs <tree> --saves typical` once. Changelog: one item, that a click with exact stops never adds a second stop.

Docs: `docs/track-and-service.md` "Exact stops", the sentences on a shared end. `docs/ui-building.md` already says it.

## Landing 2: the ends

`cut_at_turns` puts the joints where trains turn. It runs in two places: in `CycleInput::apply_runs` (`net/cycle.rs`), the one place a new route is stored for an exact line, and on the line's copy at the start of a click, so a line cut badly before is offered the right places too. Not at the other callers of `settle_auto`: loading a line with its route, switching Exact on, and `impact.rs` promise to change no run. It searches nothing and changes no route.

**A turn** is a stretch of the round trip between trains passing a piece of track one way and next passing the same piece (either of its tracks) the other way, with no smaller such stretch inside. Reversing at a platform is a stretch of no length; a loop is a long one. **Its stop is the one nearest the middle of the stretch**, along the trip; level, the one trains make first.

- Her line: the stretch from the stem round the loop to the stem. Klonowa is nearest its middle, whichever of its platforms is a stop. Not Lipowa, which the plan's first version picked.
- A loop with stops P1, P2, P3: P2, whichever way trains go round.
- A turnback past the last station: that station.
- One-way tracks apart from each other: the stretch starts where they join, and the middle is still the loop's.

**Which two are the ends:**

- With two turns, those are the ends. With fewer, or on a true ring, nothing changes. (Fewer can only happen where the whole line runs on separate one-way tracks.)
- With more than two (Anita: "sometimes when people have reversals part way, how do we define ends? we do have to pick one sometimes"): count each ring stop once, even when two turns fall to it. Then leave out the stations where two different ring stops are turns (trains turn there on the way out and on the way back), as long as two others are left. A line A - F - Z that reverses at F both ways ends at A and Z, however far away F is. Of the rest, the two farthest apart on the map, in a straight line. A tie keeps the ends it has.
- So on A - S - B with reversals at S and B on the way out only, S can be an end when it is farther from A than B is. That is the rule she approved, and it is only a name.
- Not by time or distance along the trip: with F near the middle, its two visits are as far apart as A and Z, so a few seconds would decide, and the ends would change with the timetable.
- The first of the two stays the end that was first, else the one nearer the old first stop, so numbers in the list move as little as they can.

**What moves with the cut**, all through what `cut` returns: `vias`, `only`, and the stored way (`path` and `back`), which is sliced again at the new joints. The stops' places on the way come from T-7863's `serve_walk`. A stop open to any platform (`Pin::Any`) that is no longer a joint is pinned where trains arrive, as in landing 1. A waypoint edit holds the new waypoint in `placed` (`wasm/vias.rs`) while the route is stored; it takes the renumbered one from the stored line, or its crossover offer looks for it in the wrong run.

**Hand-set departures and moved trains** (`line_daily`, `line_moves`) keep their times and count from the new first stop. That is what every edit that gives a line a new first stop does now, and it needs no code. What a player could see: on an exact line with its own timetable or a moved train, and with ends that were wrong, trains run some minutes earlier or later after its next edit, once. The run that was first stays first, so nothing swaps direction.

**Saves:** nothing is converted on load; a line that gets a new route while the save opens gets its ends then. A line not touched since keeps its cut, its timetable and its riders, and shows the right ends once it is next edited or routed. That is how routes work already (R33).

Then every reader of a line's first and last stop is right: names, "to X", the diagram's bullets, stop 1.

**Tests**, in one table test on scenes: her four stops clicked in four orders (`ends2.mjs`) give the same two ends; A - F - Z reversing at F both ways ends at A and Z, with F nearest the middle and with F farthest out; a branch reversed at once on the way out only; reversing at F on the way back without stopping, with F a stop on the way out only: still A and Z; a loop with three stops, both ways round; a true ring keeps its own. The scenes are laid in the test the game's way (`teardrop`, `straight`), added to `docs/test-scenes.md` if new; a scene that doesn't show its case after two runs: stop and report. One more: a waypoint and a "pick up only" stop keep their place when the cut moves, and the way is the same before and after.

Checks: as landing 1, plus one game run, which the brief has to allow on top of the budget row: her Krakow save (`C:/Users/anita/Downloads/trainsworld-1-poland-day-15923.save`, line 70) through `checks/play.mjs`, the four clicks, then the ends in the line's name and on the diagram. On master the fourth click gives five stops. Changelog: one item, the wrong terminus.

## Track rules (hers; both approved 12-25: "yes new rules ok.")

- R48 on master: "Running an exact line pins all stops except ends open to any platform, and every stop edit keeps the pick of each stop it keeps."
  A longer version for T-7863, never landed, with her 12-25 yes: "Running an exact line pins all stops except ends open to any platform, and every stop edit keeps the pick of each stop it keeps and adds only the stop the player clicked." (33 words; the check allows 30.)
  New: "Running an exact line pins all stops except ends open to any platform, and every click changes just one stop."
- New, with landing 2: "An exact line's ends are the stops where its trains turn around, reversing or looping; with more, the two farthest apart, leaving out stops trains turn at both ways." (her yes, 12-25: "ok that rule for picking ends is fine.")

One row more in a table meant to shrink (goal Track 8); she approved the row itself. T-6334, which folds the rows, takes it in with R22.

New functions in `runs.rs`: `ring` and `cut`, not in the list below because an unknown name counts as the whole file. The list is landing 1's; when it is in, the one under "Files of landing 2" takes its place.

## Production files

- trainworld/sim/src/track/runs.rs#remove_at#drop_station#drop_stops_where
- trainworld/sim/src/track/vias.rs#rehop_vias
- trainworld/sim/src/track/wasm/platforms.rs#plan_click#add_exact_stop_after#remove_exact_stop#move_visit#pin_with_twin#slot_fits
- trainworld/sim/src/track/wasm/lines.rs#stop_passed#stopped_at#one_way_stop_in#slot_cand#removal_runs_in
- trainworld/sim/src/track/wasm/stop_places.rs#new#best_runs
- trainworld/sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change
- trainworld/sim/src/track/wasm/exact_tests.rs#t6030_shared_end_pin_stored_once#t6017_exact_station_click_pins_and_breaks#t7152_exact_toggle_unrouted_and_stop_passed
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t5685_click_path_is_the_commit
- trainworld/sim/src/track/runs_tests.rs#t7155_turn_stop_removal_keeps_runs_joined
- trainworld/docs/track-and-service.md (Exact stops)
- trainworld/docs/track-rules.md (R48)

## Files of landing 2

- trainworld/sim/src/track/runs.rs#cut_at_turns
- trainworld/sim/src/track/net/cycle.rs#apply_runs
- trainworld/sim/src/track/wasm/platforms.rs#plan_click#add_exact_stop_after#remove_exact_stop
- trainworld/sim/src/track/wasm/stop_places.rs#best_runs
- trainworld/sim/src/track/wasm/exact_tests.rs#t7864_ends_are_where_trains_turn
- trainworld/sim/src/track/runs_tests.rs#t7155_reload_syncs_and_routes_unjoined_line
- trainworld/sim/src/track/wasm/cycle_price_tests.rs#t6348_router_price_is_the_stored_price
- trainworld/sim/src/track/wasm/exact_tests.rs#t7863_a_stop_is_where_the_train_can_stand
- trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core
- trainworld/app/src/map/lineTool.ts#platformStop
- trainworld/app/src/game/exactRows.ts#platNumbers
- trainworld/app/src/game/exactRows.test.ts#*
- trainworld/sim/src/track/wasm/turns.rs#sketch_cleanup_turnbacks
- trainworld/docs/test-scenes.md
- trainworld/docs/track-and-service.md (Exact stops)
- trainworld/docs/track-rules.md (the new row)

`cut_at_turns` and the test are new.

## Stops and waypoints

Waypoints already change one at a time. Nothing else is needed.

## Not here: normal lines

Anita: "ideally treating exact and nonexact lines both as circles might be nice... idk." `ring` and `cut` are written so normal lines can use them. First count what reads run 0 and run 1 as out and back; then a task of its own.
