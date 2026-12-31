# T-8487: a station on other tracks doesn't stop trains turning just past a switch

**Call made mid-build, 12-31 00:21 (orchestrator, to t8487):** The Opus review found one turn that was legal and is now refused: C:/Users/anita/projects/maps/artifacts/trainworld/review/t8487-T-8487-final-20261231001753663900-opus.md. The plan on master (notes/T-8487-plan.md, first block) settles it: a reversal without room for a shunt is not a shunt and is judged as an ordinary reversal, and free_turn stops counting a too-short shunt as free. Build that with its two test scenes, no exception for West. A changed expected result anywhere else: stop and report. Then the filtered tests, the compile check, and report Code written for a second review before the full run.

**Call made mid-build, 12-31 00:23 (orchestrator, answering t8487's question 1):** Your first way: ShortShunt stays as a description of the shape, no line is refused for it alone, free_turn asks for a stop, a track end or a loan there, shunt_at takes only Shunt, every assert stays. If shunt_short then has no caller left outside tests, remove it and let the test read reversal. On E: leave each caller's length as it is on master. Widening it is another change; if one of the two scenes shows the router and check_line using different lengths, name the callers and the scene in your report rather than mending it here. Question: "T7443_a_track_end_is_a_turn_of_its_own explicitly expects Reversal::ShortShunt and shunt_short Some for a short mid-piece reversal. I propose keep this classification as geometry only, remove the check_run blanket rejection, let free_turn use reversal (ShortShunt requires a stop or loan unless track end, even for a stub move), and shunt_at accept only Shunt. This keeps every assert. Alternative delete ShortShunt and change t7443 expected to Other, requiring a separate shape check in free_turn. Also E must use both runs but many callers know only one. I propose pass E from both wherever availab"

**Call made mid-build, 12-31 00:37 (orchestrator, answering t8487's question 2):** Yes: split the assertion and rerun. If confirmed, mend it, on one condition: check_line and the service build must give the same answer from the same code. So let both ask one function whether a reversal is covered (its own stop, a free turn, or a turn the starting station lends, fresh or not), instead of a second record in the service build. No cost changes, and a turn on bare track that no station lends stays refused in both. Add the service assertion for that refused case beside the new one. If one function turns out not to fit both callers, stop and report why. Then report Code written; the second review reads this part closely. Question: "New Tallinn case without West reached ShortShunt, turnless and turn_point as expected, but combined check_line ok and service running assertion failed. Likely service reversals_ok accepts borrowed (Turn::Lent) only while TurnState::reverse calls the first reversal RunEnd when fresh, also legal if lent by a turnless start. No old expected results changed. May I split this assertion for diagnostics and rerun, then if confirmed allow that loan in service by recording fresh RunEnd when the starting station lends (without changing costs), or stop for review now?"

**Call made mid-build, 12-31 00:57 (orchestrator, answering t8487's question 3):** Yes, move West to 180 m on the same added pair; it is setup only. It must still prove what it is for: assert that West has a platform on the other pair only and stands between the crossover and R, so that the refusal on master would have come from it. Keep the case without West too. If 180 m has no room either, use your alternative. When this test passes, go straight on to the other filtered tests and report Code written. Question: "The shared matcher passes both new acceptance and refusal assertions without West. With West the fixture stops before routing: West at 100 m on the added pair gives NoRoomToSpread, R at 200 m, both 80 m stations, E 240. I propose move West to 180 m on the same pair for spread room, still between X and R. Alternative put its single platform on the outermost track of the other pair only. May I mend the setup?"

**Call made mid-build, 12-31 01:05 (orchestrator, answering t8487's question 4):** Keep the pointer and the slot 1 it picks. Assert what matters instead of a slot number: every platform of West is on the added pair and none on the train's own pair. That holds for either slot, so the scene needs no more moves. Then the other filtered tests, and report Code written. Question: "180 m on both tracks got NoRoomToSpread. The approved outside single at 180 m placed, but pointer y=14 picked slot 1 instead of asserted slot 0. Slot 1 is also on the added pair. I propose move pointer y to 40 to pick outermost slot 0 keeping assert. Alternative assert slot 1 on the added pair. Which?"

**Call made mid-build, 12-31 01:06 (orchestrator, to t8487):** The run limit stopped the seventh run of t7435, though each failure had another cause in the setup. I am running it myself now with your last change, and I write you the result. Meanwhile run the other filtered tests your change touches, and don't edit turns_tests.rs until I write.

**Call made mid-build, 12-31 01:09 (orchestrator, to t8487):** t7435 passes with your last change (my run, 01:1x, 1 passed). turns_tests.rs is yours again. When the other filtered tests pass, write in your report that the loan rule is now one function for check_line and the service, name it, and report Code written; no full run before the second review.

**Call made mid-build, 12-31 01:18 (orchestrator, to t8487):** The second Opus review confirms the first finding is mended and that check_line and the service now agree. One finding is left, and I accept it. Read it whole in artifacts/trainworld/review/t8487-T-8487-code-written-20261231011525757140-opus.md. Decision, which replaces my 00:23 call to leave each caller's length as on master: the shunt length belongs to the line, so shunt_at, stop_reversals and run_turns take it from the caller, always the length from both runs, and the versions that work it out from one run go. Callers to change: TurnState and line_price through run_turns, stop_platforms_built, stop_turns and way_runs, reroute_against_ways, gap.rs. Where a caller holds only one run, pass the length down from the one that holds both. Do not bring back a shape-only test beside reversal. Test: the review's scene (W - M - E, way out W to E, 80 m platform at M on the westbound track only, a plain joint 150 m past W), asserting that the turn past W is in own_turns and that the search's cost equals the stored route's cost. Then rerun the turn, shunt and t7435 filters, the compile configurations and gates, and report Code written. No full Rust run: the landing runs it after a short look at this change.

**Call made mid-build, 12-31 01:20 (orchestrator, answering t8487's question 1):** Approved as you propose. The rule behind it: E is the length the path at hand was laid with, so take it from both runs of the line that path belongs to. That gives: legacy migration, both listed directions, the reversed list where no way back is saved, then both derived stop lists for run 1's return; autofill_in, both old runs on Run0 hints, both keep lists on Search, the single lap on Stops. No deferring of legacy edits and no guessing from the new line. If a caller has a path but no old runs at all, pass its own stops for both and name it in the report. Question: "way_runs has only one caller via way_stops in legacy migration, before the two runs exist. I propose take E from both listed directions (stops and saved.back, reversed same list where absent), then use both derived stop lists for derive_run_exact_stops once the return is known. For autofill_in use both old runs on Run0 hints, both keep lists on Search, and the actual single lap on Stops. Alternative defer legacy edits or infer from the new line after deriving. Approve?"

**Settled after the Opus review (12-31), wins over the text below:** a reversal without room for a shunt is not a shunt. It is judged like any other reversal: legal at a stop, a track end or a turn point lent to an end stop that can't turn trains (R27), refused elsewhere. So the router and `check_line` agree again on a lent station just past a switch, with or without a station of the other pair in between. `free_turn` stops counting a too-short shunt as free, through `shunt_at` and `stub_move_ok`. No exception for West in `shunt_starts`. Tests, in the listed regression test: the review's scene is accepted; the same scene whose end stop turns trains itself is refused.

**Call made mid-build, 12-30 23:04 (orchestrator, to t8487):** The failure is your own test setup, not the code: with nothing left to build, construct_all() has nothing to do. Drop that call, or place it before the line where something is still planned; a setup mend like this needs no question. Run the filtered test again. If the regression then passes, report Code written again for the review, with the mend named; if a planned result differs, stop and give expected and got. No full run yet.

**Call made mid-build, 12-30 23:29 (orchestrator, to t8487):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t8487-T-8487-code-written-20261230232625409733-neon.md). Finish the tests, notes and changelog.

**Call made mid-build, 12-30 23:30 (orchestrator, answering t8487's question 1):** Neither in your tree: leave the changelog file alone and put the new c301 wording in your report under Changelog. The landing rewords c301 on master, as it did for c213. Go on with the rest. Question: "Changelog c301 for T-8476 is unpublished on master but absent from this worktree (ends at c300). I propose you reword c301 on master to trains can turn around at a station or just past a crossover even when another station serves the other two tracks, keeping one item per plan. Alternative I add a local item with --note supersedes c301 for merging later. Which?"

**Call made mid-build, 12-31 00:15 (orchestrator, answering t8487's question 2):** Defer both counts to the landing, which rebases and runs the full Rust tests itself; you need no further run. Say in your report that the counts are left, then report done. Question: "Typical edit-work t8487 completed all 93 steps but the base child crashed in StateRows.lines with Invalid array length li.length / 26. Master moved to 9bc892ccc with sim changes while queued. The checker now requires rebase. Please rebase t8487 from your side or explicitly authorize agent-tree.mjs rebase t8487 (it commits WIP, forbidden otherwise), then I would rebuild WASM and rerun counts. Alternative defer both counts to landing. Which and do you need another full Rust run after rebase? Full run already passed 1456 with 42 ignored."

Checked 12-30 (`T-8487-check.md`: pass, its three fixes are in).

**From T-8476's builder (12-30):** `t5249_remove_platform_with_stopping_lines` part 5 now has a station N past M whose platforms start 310 m from J, more than the 240 m a train needs to turn, so A-B may get a route there once this task lands. That route is right (a train turning just past the switch): change the test's setup then, not the rule. J-M at 110 m doesn't help: A-M-B can't run with it.

After T-8476, on its code (line numbers are from `.tw-trees/t8476`, 12-30 evening). One landing.

## What happens today

A train can turn back by running a train length plus 40 m past a switch and reversing there (R27; the code calls it a shunt). On a quad, that walk ends at any station on the piece, also
one whose platforms are only on the other two tracks. So trains can't turn there, although nothing is in their way.

Run on master, `artifacts/trainworld/scratch/track-lead/t8487/shunt.mjs`: a quad, East at 2000 m on the line's pair, a crossover on that pair at 1800 to 1690, automatic crossovers off.
- No other station: trains turn just past the crossover.
- West (80 m) on the **other** pair at 1600 or 1450: they don't. They go back the wrong way on their own track for about 17 km, to the crossover at the line's other end. No issue is
  shown. West at 1000, out of reach of the turn, changes nothing.
- West constructed there after the line runs does the same to the running line. While West is planned the line keeps its turn.
- Same for a crossover laid either way round.

With automatic crossovers on (`shunt_auto.mjs`) it doesn't show in these scenes: the game lays its own crossover before East and trains turn there. So it is for players who lay
crossovers themselves. How many lines in saves have it is not counted.

## The rule

The one T-8476 made for the other way of turning: **a station without a platform on a track is no station for that track** (R14). Where the train's own track has a platform the shunt ends,
as today; a platform there that is only planned is passed until it is constructed, as today for a whole planned station (R33). No rule row changes its words; R14's and R27's code columns
get `shunt.rs` `shunt_next`.

Nothing simpler: the walk has to ask per track somewhere, and T-8476 has the question already (`stub_platform`, `station_ends_walk`). No second copy of it.

## The change

1. `shunt.rs` `shunt_next`: at a cut (`at_cut(h)`), the walk goes on into the next part of the piece where
   - `stub_platform(h)` is None: no platform on this track, in both views, on built and planned track; or
   - the view is not `planned_stations` and `station_ends_walk(h, arrival)` is false: the platform there waits for Construct. This is what `past_cut` asks today for a whole unbuilt
     station, now also for a planned platform on a built one.
   All its readers follow: `shunt_walk`, `shunt_starts`, `far_turn_run`, and `push_shunt_legs` in `stubturn.rs`.
2. One helper beside `stub_platform` for "passes a station that will end it once constructed": at a cut, a platform on this track, and `stop_needs_construction` for it. It gives the node.
   - `net/steps.rs` 109: `past` is any leg but the last for which it gives one, in place of `at_cut`. A station passed on other tracks isn't `past`, so such a turn is no last choice.
   - `net/cycle.rs` 1712: the closure `cut` becomes this helper. Then a line waits for the platforms that will really stop it, and T-8476's `turned_past` finds it at Construct.
3. `shunt.rs` 420, `reversal`: `at_cut(p)` becomes "at a cut with a platform on this track". The router walks from the first switch across such a cut now, and the line check has to
   measure from the same switch.
4. `far_turn_run` (is there room to turn past a crossover the game wants to lay) has never crossed a cut, and two lines in it assume that:
   - `seen` holds pieces, so the next part of the same piece ends the walk. It has to hold piece and part.
   - `start` is the piece's end for every piece after the first. For a part it is the cut the train came over.
   With only step 1 it would still answer None.

`shunts_from` stays: a switch is never at a cut. Timing, booking and drawing stay: legs over a planned station's cut are run whole already.

## Left alone

- A shunt past a built platform on its own track: today's rule.
- Old saves' stations that sit on a node: `shunt_onward` never looked at them.
- Running lines keep their route until something edits them (R33). A line already sent the long way in a save turns sooner after its next edit.

## Tests

One new function in `wasm/turns_tests.rs`, `t8487_shunt_past_another_pair`, called from `t7435_a_run_shunts_onto_a_piece_ending_at_a_stop_it_skips` (R27's row is at its five tests, so no
`#[test]` of its own), with the scene of `shunt.mjs`. Crossovers off with `auto_off`. `place` as in `t8476_turn_beside_another_pair`: move it to `wasm/tests/util.rs` with the platform length
as an argument (300 m there, 80 m for West here), don't copy it.
- (a) For both ways round of the crossover: the line without West has one shunt (`shunt_spans`) in its way back. With West on the other pair at 1600, and at 1450, laid before the line: one
  shunt too, the same pieces in the same order (West cuts its piece in two parts, so drop repeats), the round trip within 1 s, `check_line` ok, and the turn is not `past`. On master each of these has no shunt.
- (b) The line first, then West at 1600 on the other pair, planned and then constructed: the shunt stays, `waited_ends` is empty.
- (c) West built on the other pair at 1600, then platforms planned on the line's pair there. Planned: the shunt stays and the line waits for West. If placing them is refused for room, use
  another spot within reach, and say which. What happens at Construct with crossovers off isn't asserted.
- (d) West at 1600 on the line's own pair, constructed: no shunt past it, as today.
- (e) `far_turn_run` asked directly, from the crossover's far end toward West, with `slots` of the line's pair: the same distance with West on the other pair as without it; None on master.

`t7359_*`, `t8021_*` and `t7435_*` keep every expected result; `t8021_return_through_both_switches` ends with a planned station on the train's own track, which still counts.
`t7359_shunt_before_an_unbuilt_station` has its U on the walked track since T-8476, planned only, which stays as it is. If one of them changes, stop and report.

## What the player will see

With their own crossovers, trains turn just past a crossover also where another station stands on the tracks beside theirs, and constructing such a station no longer sends a running line far
along the wrong track. No text changes. Changelog: if T-8476's item isn't published yet, widen it to cover this; else one item.

## Edit time and state

No stored state. Each cut on a shunt's walk is asked one question more, and the walk goes on past stations on other tracks, at most a train length plus 40 m and 16 pieces.
`edit-work.mjs --saves typical`: stop at over 1% more.

## Done command

In the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, and
`--saves big` before the report. At landing the orchestrator runs `node trainworld/checks/held-saves.mjs --new <tree's track WASM folder>` once by name, about 10 minutes, as for T-8476; only
failures master doesn't have count.

## Production files

- `trainworld/sim/src/track/shunt.rs#shunt_next#reversal#far_turn_run`
- `trainworld/sim/src/track/stubturn.rs#stub_platform#station_ends_walk` (made visible to `shunt.rs`, and the helper of step 2)
- `trainworld/sim/src/track/net/steps.rs`, `trainworld/sim/src/track/net/cycle.rs#for_each_past_step`
- `trainworld/sim/src/track/wasm/turns_tests.rs`, `trainworld/sim/src/track/wasm/stubturn_tests.rs` (its `place` moves), `trainworld/sim/src/track/wasm/tests/util.rs`
- `trainworld/docs/track-rules.md`, the code columns of R14 and R27
- `trainworld/docs/track-and-service.md`, the paragraph on shunts: "also walking past unbuilt stations' cuts" becomes "past stations with no platform on the train's track, and past planned
  platforms on built track"

## Deletes

The `station_built` question in `shunt_next` and the `built` question in `for_each_past_step`'s `cut`, both replaced by T-8476's per track one.

## Stop and report

- A leg after the cut has no way back (`shunt_back` gives None) although the one before it has.
- The router and `check_line` disagree on a shunt over a cut.

About 60 minutes, one landing. Opus or Astra with an Opus review: a mistake here is quiet, trains only take a longer way.

VERDICT: simplest
