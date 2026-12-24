# T-7618 plan: adding a station doesn't stop a running line

Revised 12-24, four times: the second after notes/T-7618-check2.md, the third to end two trips that got longer (step 6), the fourth after the joint check (notes/T-7618-check3.md). The cause was proved on 12-23 on Connor's own save. The fix below was tried in a
scratch copy of the crate and measured natively on a busy machine: step counts are exact, seconds are rough. The 80 clicks and master beside them were measured on 80fbad913
(T-7617 in). Nothing in the shared trees was changed. The trial is `artifacts/trainworld/scratch/orchestrator/orch15/connor7618/trial.patch`. It has switches and printouts in it, so read it, don't apply it.
Its switch value for this plan with T-7639 is 6961 (0 is master), except step 5's yes-or-no question, which came later.

**Goal (orchestrator, 12-24):** no trip longer than master's, no hover over 10 s, no click more than about twice master's. Exceptions are named under "What is left".

## In plain words

Nothing is wrong with his track. The game looks for a line's whole round trip in one search and gives up after 200,000 steps. The Vermonter needs
204,251. The game takes "gave up" for "no way", so it stops the line and says no track joins the stations. A place in the stop order whose search
gave up is passed over too, so the stop lands in an odd place.

**The choice: two answers, no third one.** The search gets a better estimate of the time left, so it needs far fewer steps. It gets a quick test
that proves "no way", and then it runs until it has an answer. No new sentence, no new rule row, no caller has to handle "gave up".

**And, last and on its own (step 6), one price for every place in the stop order:** its quickest round trip, with a new crossover wherever it saves more than 20 s. That is what rule D1 says. Today only a new end of the line is priced
so. This deletes the exception E34.

## What it does

| | Today | New |
|---|---|---|
| Vermonter with Montreal first | 204,251 steps, over the limit | 44,300 |
| New York, New Haven, Portland | 235,265, over | 18,259 |
| New Haven, Portland | 228,278, over | 10,298 |
| New York, New Haven, Quebec | no answer after 1,000,000 | runs, 71,143 |
| Korean save (level 41), load with its repair | 64.9M steps, 242 searches cut off, 420 s | 31.7M, none, 441 s |
| The same save's 159 lines after the load | all run | all run, every trip time the same |

40 random stop clicks per save, the same list for both, with T-7639 in (they land together). Seconds summed:

| Save | Hovers, today | New | Clicks after them, today | New | Clicks that stop a running line | All trips that run in both, today | New |
|---|---|---|---|---|---|---|---|
| Connor | 320 | 187 | 70 | 72 | 10 -> 4 | 276,223 s | 264,593 |
| Seoul (level 94) | 153 | 160 | 52 | 59 | 3 -> 1 | 299,433 s | 287,632 |

No search is cut off (today 208 and 34). The four Seoul clicks of T-7103, hover then click: 14 Yongsan 3.6 + 0.6 today, 7.8 + 1.5 new; 14 Geumjeong 2.4 + 0.6, 2.2 + 1.4; 15 Yongsan 7.6 + 0.7 (it stops the
line today), 7.1 + 1.3; 14 Daebang 3.4 + 0.8, 1.4 + 1.8. Without step 6, Daebang's click took 21 s: the stop went to a worse place, and a better order then needed five new crossovers.

- **Same answers.** All lines on six saves cost the same under the old and new estimate.
- **No trip is longer than today's on the 80 clicks.** 20 are shorter, 8 lines run that today's click stops, the rest are equal.
- **Two were longer without step 6, both for one reason:** Connor's line 95 to stop 7542 (4,084 s today, 5,328 without step 6, 3,850 with it) and Seoul's 14 to 134 (8,380, 8,616, 8,380). The estimate and the search
  are right, and the later stop-order step has no part in it (I had guessed that; tracing shows it changes nothing there). The good place lies in the middle of the line and needs a new crossover. Today a middle place gets one only if
  no trip exists without one. Its search on existing track gave up at the limit, the game took that for "no trip", and so priced crossovers: 4,149 s, right by luck. A search that finishes finds a slow trip on existing track
  (8,230 s), so the crossover is never looked at, and the stop goes to the end of the line. The player got no crossover offer either.
- **A real "no way".** 3,000 random lines on five saves (2,998 usable), with and without new crossovers: 2,100 have no way. Stations no track joins cost 0 steps; on Connor's save, with the test on, no other took over 20,000. Without
  the test the worst took 5.9M steps and 17 s, and the Vermonter with one stop made impossible took over 10M and 75 s; with it 0.4 to 0.5 s.
- **The test never said "no way" wrongly:** those same 2,998 lines, tested from the first step, against searches that ran without it.
- **Largest searches that do find a way:** 0.87M steps in the Korean repair, 0.6M in a click. Made-up lines with new crossovers: 14 of 300 on
  Connor's save are over 1M, the worst 15.2M and 66 s.
- **The crate's `track::` tests** with all six steps: the only failures are the five tests listed under "How to prove it". The checks on the estimate, the "no way" test and the floors stay silent.
- **Old saves load as before step 6:** seven saves loaded with the old-save repair, 1,187 lines, every trip time the same with and without it.

## The fix, in this order

Steps 1 and 2 change no answer and can land first. Steps 3 to 5 land together: without step 4, taking the limit away makes the 14 Yongsan click stop a running line. **Step 6 comes last, on its own, and waits for Anita's yes.**
Without it steps 1 to 5 and T-7639 stand: on the 80 clicks 8 lines run that master stops, 5 trips are shorter and the two named above are longer; hovers 320 -> 155 s and 153 -> 119 s, clicks 70 -> 75 and 52 -> 49.
The table under "What it does" has step 6 in it.

1. **A better estimate** (`net/cycle.rs`). One table per hop, searched backward from the next stop over the track taken both ways, filled only as far as it is asked. A
   node's state is the side it is arrived at by. Turning costs the bare-end turnaround, except 0 on stretches where a run begins or a stop lends its turnaround
   (`lends[k] != 0`). A stop charges `change_ends` where the train must leave by the side it came in on. Use it in `Pass::rest` and `cycle_floor`; keep the
   tables in `HopBounds`. Only a node the table has finished with may be read, never one still waiting: that was Neon's point, and it holds. `HopBounds::scoped` must return at once
   when it is already open for this network, so that a scope inside a scope keeps the outer one's tables.
2. **The "no way" test** (`net/cycle.rs`). When a search has looked at 20,000 states, work back from the end of the trip: which arrivals at each stop
   can reach a good arrival at the next. None at some stop means "no way". Leave out costs, waypoints and the starting track, and allow every turn a stop could lend, so that it
   can only err towards "maybe". Check the closing hop again at the end.
   With new crossovers allowed, a train can also cross in behind a stop's platform and leave without having arrived on a track that stops (`into_cands`). So
   before saying "no way" at a stop, ask whether any arrival there can do that. If one can, answer "maybe" for that hop. The 20,000 only decides when the test runs, never the answer.
3. **Take the third answer out.** Delete `Cycle::capped`, `Pass::capped`, `Reach::Capped` and the `capped` branch in `vias.rs`. In `search_one`, "built track first, then again with
   blueprints" stays tied to the memory stop below: a search that ends by itself has already looked at blueprints after built track.
   `CYCLE_SETTLE_MAX` stays only so that the browser doesn't run out of memory. Count `labels.len()`, the thing that fills it, and stop at **3,600,000**. That is four times the
   largest search seen on a save (0.87M) and fills about 0.8 GB of the module's 4 GB (about 1 GB at the worst moment, while a list grows). At 5,000,000 the growing lists would double once more. Labels are about as many as states (at most
   1.12 times over 957 searches), so the check's 2 to 4 times doesn't hold. On made-up lines with new crossovers 1 or 2 in 300 reach it, as before.
   **It answers "no way" there, in one place, and I would keep it so.** The honest version (a flag that refuses the edit) is cheap in code, but it needs a new sentence
   for the player, and a flag that each new caller must remember to read: the third answer again, for a case no save has.
4. **A click settles on a place that can be built** (`wasm/lines.rs`, `add_stop_with`, `best_runs`). Today, if the picked place can't be built, the line is stopped. Instead leave
   that place out and pick again. In that second pick also skip places that route but fail `on_track_ok` (they were priced with crossovers the commit often can't lay). Keep the new pick in
   `stop_memo.pick`, or the click repeats the hover's work (49 s on one line in my trial). When no place is left, do what today does, and show the
   first failure's issues: clear `self.issues` before each retry and put the first ones back. Mark a pick that came from a retry, so that `Bound::Check` doesn't
   compare it with a fresh first pick ("stale stop pick").
5. **Work out each place only while it can still win** (`best_runs`, `price_slots`). Take the places in order of their floor (`cycle_floor`), stop at the first
   whose floor is over the best so far, and search each only up to that best. Do this before
   `slot_cands` fills in a place's stops: that makes searches of its own, 97 of the 100 s on one click. The floor there may count an inner stop only if both runs make it at its own station:
   leave it out if `way_limited`, or if it is on the line and either run lacks it or stands in for it (`node != serves`). Ends always count: `autofill_in` always puts an end at its own station.
   Leaving out every stop in a multi-station complex isn't needed, and it took one click from 3 to 30 s. If no track joins the clicked stop to the line (`joined`), skip the floors: hover and click of one such stop go from 1.8 to 0.5 s, as today. If a place's search is cut by that bound, ask one yes-or-no question: can any trip here, **with new crossovers free**, beat the best so far? No: skip it. Yes: do today's full work for it, without a bound. Without this step Connor's worst clicks take 62 to 105 s. Don't cut under `Bound::Off`. The tables are shared between places already (one `HopBounds::scoped` around the loop): on player-big 23,283 lookups found
   one and 9,556 made one. What is left there is 0.6 s over 40 hovers, about 15 ms each.
   **The bound never goes into a search that lays crossovers** (`propose_cycle` stays as it is). My trial did that, and it was a fault: such a search charges 20 s at each use of a new crossover (`Pass::search`), and `recount` takes the
   repeats off only after the trip is found. A trip often runs over the same new crossover on the way out and on the way back, so it was dropped without a sign when it was within 20 s a repeat of the bound. The `track::` suite shows it once, in the scene of
   `t6080_reversed_double_keeps_its_way`: the trip costs 1,003 s, the best so far 1,007 s, and the trial answered that there is none.
   With the question instead, over 16,000 "no" answers in the suite were checked against the full work and none was wrong; the same five tests change as before.
   Free crossovers can only make a trip cheaper than it is, so a "no" is certain. It is one `Pass::search` with the charge set to 0, not the loop in `with_cands`. For a loop line ask only about its first lap (as a circle and as a balloon,
   as `lap` allows), since the second lap depends on which first one is picked. A search stopped by the memory limit counts as "yes". `Bound::Off` asks nothing and skips nothing; `Bound::Check` does the full work after each "no" and
   asserts that it finds nothing under the bound. **Cost, 80 clicks run again:** every trip the same, search steps in hovers up 2% on Connor's save and 7% on Seoul's (29.0M -> 29.7M, 23.4M -> 24.9M), in clicks 0 and 1.5%. That run also asked before
   the two searches that lay crossovers; the answer was yes 165 times of 172, so the plan leaves those two questions out.
6. **One price for every place, last and on its own** (`price_slots`; `lay_edit` in `turns.rs`). Price each place with every kind of new crossover, at 20 s each as now, whether or not it moves the line's end and whether or not a trip on existing track exists.
   Let the commit lay the same ones: `lay_edit` passes `MidRun::Lay` (it exists) instead of `UntilClosed`. The two must change together, or the pick is built differently from its price. Keep `not_partway: through.is_some()` in `price_slots` (T-7460). This deletes the `end_move` branches,
   `propose_cands`'s use in pricing, the skip counters, and row E34. Repairs on load and after track edits keep `UntilClosed`, so old saves convert as before.
   **What the player sees:** where a line would take a long way around, the game now lays the crossover with the stop click, as it does for turnbacks. Until now it asked ("A crossover would save Line 1 2 min here"). With Auto-build
   crossovers off it still asks. The text stays the same. No new string. Building it costs money when the player leaves Edit stops, as for a turnback, and a crossover the player deletes isn't laid again (R63).
   **It also lays crossovers nobody was asked about.** Today's question comes only when the way is 1.5 times as long or 2 minutes slower (`DETOUR_LEN_RATIO`, `DETOUR_TIME_S`); step 6 lays from 20 s (D1).
   **On the 80 clicks step 6 lays 23 crossovers, in 16 clicks. One of them saves less than 2 minutes, and that is the smallest: 90 s** (Connor's 39 to 2200). The next are 165 s (two), 175 and 247 s; 16 save over 15 minutes. A crossover's saving
   is the trip without it, everything else kept, minus the trip with it. Counted are those in the middle of a run laid though the line already had a trip; the others the click lays (turnbacks, and those without which there is no trip) are laid today too.
   If Anita wants another number for a middle stop, it is **one constant**, `MID_XO_S` in `params.rs`, equal to `XO_TIE_S` until she says so: one function gives the charge for a new crossover by its kind (turnback or mid-run), and `Pass::search` and
   `recount` both read it, so pricing and laying can't differ. By these savings, 120 would leave out that one crossover of the 23.
   This changes a rule players reason about and turns around `docs/track-and-service.md` line 646 ("Detour offers are never auto-built"), which changes with this step. It needs Anita's yes. If she says no, steps 1 to 5 stand, and those two trips are longer.

**Tried and dropped.** Asking for a trip with new crossovers first, before the search on existing track: no quicker. Skipping "routes but not allowed" places in the first pick too: quicker, but line 15 to stop 197 gets 18 minutes longer. Laying the priced crossovers in the commit: the same line gets 15 minutes
longer, and laying after the planner doesn't help Yongsan. Pricing a cut place with crossovers without redoing it: trips on two lines get longer.

## The findings

First check (notes/T-7618-check.md): the third answer's findings are gone with it. Reading only finished nodes, the blueprint retry, a test row, a scene test and counting steps are covered above.

Second check. I put each claim to the code, then ran the whole `track::` suite with three checks on: the estimate against every step of every search, the "no way" test after every found
trip, and the floor against every place's real price. No check failed, over 21 million steps. With a fault planted in
each on purpose, all three did fail, so they can.

- **1, the estimate too high at a stop: doesn't hold, dropped.** A train that shunts past a stop stays in the same hop, so it hasn't stopped there. The table already lets a train turn at that node for `turn`,
  which is 0 in the case Neon gives, so the trip is priced in full.
  The suite never has this exact shape, so this rests on reading; the first scene under Tests covers it.
- **2, the floor too high: holds for a one-way stop a player set, from reading.** None of the 8,192 places priced in the suite showed it (4,096 on lines whose runs differ, 1,024 with stand-ins). Stand-ins are covered
  by the same rule. Step 5 has it.
- **3, a wrong "no way" when a train crosses in behind the platform: possible from reading, never seen.** In 131,072 found trips, over 2,048 steps that cross in this way and a scene built for it, the test never said a wrong "no way". Step 2 has it, since it costs nothing unless the answer is about to be "no way".
- **4, 5 and 6 hold** and are in steps 1, 3, 4 and the tests below. The memory stop's 2 to 4 labels a state doesn't hold (step 3).

Joint check (notes/T-7618-check3.md): its fault in step 5 holds and is fixed there; its other points are in step 6, the tests and T-7639's plan.

## Production files

- trainworld/sim/src/track/net/cycle.rs
- trainworld/sim/src/track/net/propose.rs
- trainworld/sim/src/track/params.rs
- trainworld/sim/src/track/wasm/lines.rs
- trainworld/sim/src/track/wasm/platforms.rs
- trainworld/sim/src/track/wasm/vias.rs
- trainworld/sim/src/track/wasm/turns.rs#lay_edit
- trainworld/sim/src/track/net/cycle_tests.rs
- trainworld/sim/src/track/wasm/stop_edit_tests.rs
- trainworld/sim/src/track/wasm/detour_tests.rs
- trainworld/sim/src/track/wasm/crossover_tests.rs
- trainworld/sim/src/track/wasm/tests/route_tests.rs
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md (step 6)

**Open trees (12-24).** t5900 also changes lines.rs. t7631 changes track-rules.md, and five trees track-and-service.md; here it is one sentence of "Crossover offers". The build rebases onto T-7645 (d5a32f27e, one line in
`plain_cycle`, cycle.rs): it only acts while a 0.4 save converts. Keep it and T-7460's `not_partway` and `cands_for`.

**Builder:** Claude Opus. A wrong estimate or test loses a route without any sign.

## How to prove it

- **Estimate, test and floor change no answer:** keep my three checks under `Bound::Check`, so that the whole `track::` suite runs them. (1) At each step of a search the estimate before is at most the step plus
  the estimate after. That tests every step, not only the winning trip. (2) After each found trip `broken_hop` says nothing. (3) No place's floor is over its price.
- **Three new tests, all on D4** (2 of 5 today, so it is full then). Everything new goes in these three:
  1. `t7618_no_way_is_proved` (`cycle_tests.rs`, step 2). Two stations joined by track with no legal turn for the trip: "no way", in fewer states than the search without the test. Assert states, never seconds. Then two scenes where the answer must stay a trip,
     as my 2,998 random lines weren't made to have these shapes: a pass and return at a stop (`double_line()` with the platform at Mid on one track only and an end that can't turn trains; check 1), and a double-track end stop with a
     platform on one track only, so that a train crosses in behind it (check 2).
  2. `t7618_a_bound_drops_no_winner` (`stop_edit_tests.rs`, step 5). A one-way stop set by the player on a loop off the main track, so that the other run doesn't go by it: its floor is not over its price (check 3), and the
     cut and uncut picks (`Bound::On`, `Bound::Off`) are the same.
     **The per-use charge is caught by a test that exists**, `t6080_reversed_double_keeps_its_way`, through the assert `Bound::Check` makes after each "no" (step 5): in my copy it was the only test in the suite that fired with the faulty bound,
     and none fires with the question. Shapes I tried by hand (two stations on a double, platforms on one track, a reversed double) don't show it, so don't look for a smaller scene.
  3. `t7618_a_click_takes_a_place_it_can_build` (`stop_edit_tests.rs`, step 4). From `y_junction()` (docs/test-scenes.md): line M runs Trunk, Main; click Branch. A `#[cfg(test)]` switch in `add_stop_with`
     refuses the first place once, before the hover and again before the click: no click in the whole suite needs a second pick, so no scene there does it by itself. Tried in my copy: the first pick is Branch, Trunk, Main and the second Trunk, Main, Branch; and
     the "stale stop pick" check fires there until a retry's pick is marked, as step 4 says. That a priced crossover can't be laid is shown by the Seoul clicks at landing.
     The line still runs with no issue left over, and the hover's path is the click's.
     Step 6 adds its part to this test: a line whose best place for a new stop is in the middle and needs a crossover, and that also has a slow trip on existing track. The stop goes in the middle, the crossover is laid, and the
     trip is no longer than for any other place.
- **`capped_search_repeats_only_over_blueprint`** (`cycle_tests.rs`) sets its limit from settled states and compares exact counts. With the limit on `labels.len()`: `SEARCH_COUNTS` reports the most labels of a search beside the settled states; the test's limit is the
  labels the quickest search over the drawn way makes, plus 1. It then asserts that all built gives no trip after one search, stopped once, and that with the drawn way the first search stops once, a second finds the way and the line waits
  (`Some(true)`). The two exact settled counts go. (In my copy the quickest search makes at most 5 labels and the one on built track 14, so the limit falls between them.) It has no `#[test]` of its own: `t7199_last_stop_stays_in_bounds_on_loops_and_open_lines` calls it. Take `assert!(!p.capped)` out of the same file.
- **Expected result that changes with step 5:** `t6342_bounded_pick_matches` counts the slot cuts and end skips of today's shortcuts. Those counters go; it keeps that the cut and uncut picks are the same, and stays on E34 until step 6.
- **Expected results that change with step 6 (whole `track::` suite run):**
  - `t5055_detour_1_5x_length_offer_accept_and_decline`: the long way and an offer -> the crossover is laid and the trip is 4,416 m. Run its offer part with Auto-build crossovers off, and add this result for on.
  - `t7401_join_crossover_is_offered_and_only_where_needed`: its two-stop line "runs as before" with no crossover -> it gets one, as it saves over 20 s. The other parts of the test should stand once the scene is set up without it.
  - `t7352_no_offer_for_a_crossover_onto_blueprint_track` (in `t7352_stop_edits_keep_a_running_line_on_built_track`): offered once the leg is built -> laid.
  - `t6283_hover_leaves_out_the_reorder`: compares piece ids of the hover and the click, and the click now splits pieces. Compare the routes; the rule stays.
  - `t6342_bounded_pick_matches` loses its row with E34. Leave it in the suite, named by no row.
- **Rules:** no new row. D4 gets the three tests above. E34 goes with step 6. D1 and R21 are full (5 of 5) and stay as they are.
- **Edit work:** `node trainworld/checks/edit-work.mjs <tree>` once (New York, against master), after building the tree's WASM. The verdict goes in the report.
- **On the saves (orchestrator, at landing):** Connor's Vermonter clicks put Montreal first and leave the line running; the four Seoul clicks. My scripts are in the scratch folder above; a worker
  can't reach it, so copy what it needs into its own.

## What is left after this

- `lay_far_end` is T-7639 (notes/T-7639-plan.md). It lands with or before this. The next best place of step 4 isn't in its loop, so it stays here.
- **14 Yongsan's hover:** 3.6 s today, about 8 new (accepted). Its first place can't be built, so a second pick is needed.
- **Seven hovers stay over 10 s** (ten today). Seconds, today -> new. Connor: 50 to 4991 36 -> 36, 83 to 14857 26 -> 21, 52 to 12481 42 -> 17, 57 to 3625 9 -> 13 (its trip falls from 10,719 to 4,420 s), 245 to 4961 26 -> 12, 184 to 4901 17 -> 11.
  Seoul: 7 to 981 9.6 -> 10.6. I found nothing cheap. For 50 to 4991, 26 of 40 s goes to working out, for each of 45 places, which way the line stops at stations on one-way track (`autofill_in`); that is a task
  of its own. In the others it is the searches themselves, then laying the crossovers.
- **Clicks over twice today's:** 224 to 20713 0.3 -> 2.3 s, 83 to 14857 0.2 -> 6.5, 245 to 4961 0.5 -> 5.2, 106 to 4887 0.9 -> 2.2 (all four stop the line today, now it runs), Seoul's 15 to 56 1.2 -> 4.1 (shorter trip), and a few of 2 s or less.
- T-7103 can close when this lands: a "no way" is then proved without a limit. That also answers its open question to Anita about a lower limit (ask a-2026-12-19-55).

## Settled after the first review (orchestrator 23, 12-24)

- **Only stop edits lay crossovers partway to save time** (`MidRun::Lay`), since only their pricing counts them. Waypoint edits, turn offers and load repair keep
  `MidRun::UntilClosed`: `lay_edit` is told which by its caller. What a hover offers is what the click builds, for every kind of edit.
- A search that lays crossovers takes built track first, for every line; unbuilt track only where nothing else serves the stops (row D1). This replaces a changed result in t7352.
- Step 5's question is asked whenever there is a best place to beat. After its "yes", the searches keep the bound of the best place so far.
- When every place tried can't be built, a running line keeps running and the click is refused with the first place's reason.
