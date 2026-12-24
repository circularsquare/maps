# T-7618 plan: adding a station doesn't stop a running line

Revised 12-24. The cause was proved on 12-23 on Connor's own save. The fix below was tried in a scratch copy of the crate (master at
d739066e3) and measured natively on a busy machine: step counts are exact, seconds are rough. Nothing in the shared trees was changed.
The trial is `artifacts/trainworld/scratch/orchestrator/orch15/connor7618/trial.patch`. It has switches and printouts in it, so read it, don't apply it.

## In plain words

Nothing is wrong with his track. The game looks for a line's whole round trip in one search and gives up after 200,000 steps. The Vermonter needs
204,251. The game takes "gave up" for "no way", so it stops the line and says no track joins the stations. A place in the stop order whose search
gave up is passed over too, so the stop lands in an odd place.

**The choice: two answers, no third one.** The search gets a better estimate of the time left, so it needs far fewer steps. It gets a quick test
that proves "no way", and then it runs until it has an answer. No new sentence, no new rule row, no caller has to handle "gave up".

## What it does

| | Today | New |
|---|---|---|
| Vermonter with Montreal first | 204,251 steps, over the limit | 44,300 |
| New York, New Haven, Portland | 235,265, over | 18,259 |
| New Haven, Portland | 228,278, over | 10,298 |
| New York, New Haven, Quebec | no answer after 1,000,000 | runs, 71,143 |
| Korean save (level 41), load with its repair | 64.9M steps, 242 searches cut off, 420 s | 31.7M, none, 441 s |
| The same save's 159 lines after the load | all run | all run, every trip time the same |

40 random stop clicks per save, the same list for both (hover seconds, summed):

| Save | Today | New | Searches cut off | Clicks that stop a running line |
|---|---|---|---|---|
| Connor | 325 s | 452 s, or 168 s without one click (below); today without it 291 s | 245 -> 0 | 10 -> 4 |
| Seoul (level 94) | 154 s | 126 s | 29 -> 0 | 3 -> 1 |
| player-big | 4.4 s | 6.0 s | 0 | 24 -> 24 |

The four Seoul clicks of T-7103, hover: line 14 Yongsan 3.9 -> 9.9 s, 14 Geumjeong 2.5 -> 1.9, 15 Yongsan 7.7 -> 10.9 (today that click stops the
line, now it runs), 14 Daebang 6.4 -> 3.5. The click after the hover stays at 0.4 to 1 s.

- **Same answers.** All lines on six saves cost the same under the old and new estimate.
- **Changed clicks.** On Seoul each changed trip is quicker than today's, or runs where today's stopped, except line 14 to stop 134: 8,380 -> 8,616 s. Two of today's
  searches there were cut off. I think the game then laid crossovers it had no reason to lay (D1); I didn't trace it.
- **A real "no way".** 3,000 random lines on five saves (2,998 usable), with and without new crossovers: 2,100 have no way. Stations no track joins cost 0 steps; on Connor's save, with the test on, no other took over 20,000. Without
  the test the worst took 5.9M steps and 17 s, and the Vermonter with one stop made impossible took over 10M and 75 s; with it 0.4 to 0.5 s.
- **The test never said "no way" wrongly:** those same 2,998 lines, tested from the first step, against searches that ran without it.
- **Largest searches that do find a way:** 0.87M steps in the Korean repair, 0.6M in a click. Made-up lines with new crossovers: 14 of 300 on
  Connor's save are over 1M, the worst 15.2M and 66 s.
- **The crate's `track::` tests:** 1,349 pass, 1 fails (`t6342_bounded_pick_matches`; step 5 says why).

## The fix, in this order

Steps 1 and 2 change no answer and can land first. Steps 3 to 5 land together: without step 4, taking the limit away makes the 14 Yongsan click stop a running line.

1. **A better estimate** (`net/cycle.rs`). One table per hop, searched backward from the next stop over the track taken both ways, filled only as far as it is asked. A
   node's state is the side it is arrived at by. Turning costs the bare-end turnaround, except 0 on stretches where a run begins or a stop lends its turnaround
   (`lends[k] != 0`). A stop charges `change_ends` where the train must leave by the side it came in on. Use it in `Pass::rest` and `cycle_floor`; keep the
   tables in `HopBounds`. Only a node the table has finished with may be read, never one still waiting: that was Neon's point, and it holds.
2. **The "no way" test** (`net/cycle.rs`). When a search has looked at 20,000 states, work back from the end of the trip: which arrivals at each stop
   can reach a good arrival at the next. None at some stop means "no way". Leave out costs, waypoints and the starting track, and allow every turn a stop could lend, so that it
   can only err towards "maybe". Check the closing hop again at the end. The 20,000 only decides when the test runs, never the answer.
3. **Take the third answer out.** Delete `Cycle::capped`, `Pass::capped`, `Reach::Capped` and the `capped` branch in `vias.rs`. In `search_one`, "built track first, then again with
   blueprints" now starts when built track has no way, not when it ran out of steps. `CYCLE_SETTLE_MAX` stays only so that the browser doesn't run out of memory:
   5,000,000, nearly six times the largest search seen on a save (about 200 bytes a state is my estimate, so about 1 GB). It still answers "no way" there, in one place.
   Only 2 of the made-up lines reach it, none on existing track.
4. **A click settles on a place that can be built** (`wasm/lines.rs`, `add_stop_with`, `best_runs`). Today, if the picked place can't be built, the line is stopped. Instead leave
   that place out and pick again. In that second pick also skip places that route but fail `on_track_ok` (they were priced with crossovers the commit often can't lay). Keep the new pick in
   `stop_memo.pick`, or the click repeats the hover's work (49 s on one line in my trial). When no place is left, do what today does.
5. **Work out each place only while it can still win** (`best_runs`, `price_slots`). Take the places in order of their floor (`cycle_floor`), stop at the first
   whose floor is over the best so far, and search each only up to that best. Do this before
   `slot_cands` fills in a place's stops: that makes searches of its own, 97 of the 100 s on one click. The floor there leaves out inner stops that trains can pass on another track. For a place that moves the line's end: if its search is cut by that bound, ask for a trip with new crossovers (the
   full filter) under the same bound. None: skip it. One: do today's full work for it. Without this step Connor's worst clicks take 62 to 105 s. `t6342` counts cuts inside `price_slots`; they now happen one level
   up, so move its counters.

**Tried and dropped.** Skipping "routes but not allowed" places in the first pick too: quicker, but line 15 to stop 197 gets 18 minutes longer. Laying the priced crossovers in the commit: the same line gets 15 minutes
longer, and laying after the planner doesn't help Yongsan. Pricing a cut place with crossovers without redoing it: trips on two lines get longer.

## The findings

- **Gone, since there is no third answer:** repair of old saves (`mend.rs`), re-routing (`world/load.rs`), the hover (`stopMarkers.ts`), waypoints (`vias.rs`, only a
  deletion now), crossover laying (`turns.rs`, `crossovers.rs`), and goal T8 (no new rule).
- **Doesn't hold:** removals clearing Redo. After `take_back` the removal is always committed right after, so clearing Redo is right.
- **Hold, and are covered:** the estimate must read finished nodes only (step 1), the blueprint retry (step 3), a test row, a scene test, steps counted instead of seconds, scripts a worker can run (below).

## Production files

- trainworld/sim/src/track/net/cycle.rs
- trainworld/sim/src/track/net/propose.rs
- trainworld/sim/src/track/params.rs
- trainworld/sim/src/track/wasm/lines.rs
- trainworld/sim/src/track/wasm/platforms.rs
- trainworld/sim/src/track/wasm/vias.rs
- trainworld/sim/src/track/net/cycle_tests.rs
- trainworld/sim/src/track/wasm/stop_edit_tests.rs
- trainworld/docs/track-rules.md

**Open trees.** t5900 also changes lines.rs. No other open tree touches these files (12-24). Master has moved since my copy: T-7460 replaced
`MidPieces::AndBareEnds` with `not_partway` and added `cands_for` in `price_slots`; keep both.

**Builder:** Claude Opus. A wrong estimate or test loses a route without any sign.

## How to prove it

- **Estimate and test change no answer:** in `Bound::Check`, run each search a second time with the straight-line estimate and without the test, and assert the same cost or the same "no way". Run the test
  from the first state in that mode. The whole `track::` suite then checks both.
- **Scene test, step 4** (`stop_edit_tests.rs`, from the scene library): a running line, and a clicked stop whose quickest place routes but can't be built. The line
  still runs, and the hover's path is the click's. If it doesn't reproduce in 2 tries, stop and report the shape you need.
- **Unit test, step 2** (`cycle_tests.rs`): two stations joined by track with no legal turn for the trip. "No way", in fewer states than the search without the test. Assert states, never seconds.
- **Rules:** no new row. Add the step 4 test's name to D4 and keep `t6342` on E34. R21 is full (5 of 5).
- **On the saves (orchestrator, at landing):** Connor's Vermonter clicks put Montreal first and leave the line running; the four Seoul clicks. My scripts are in the scratch folder above; a worker
  can't reach it, so copy what it needs into its own.

## What is left after this

- **One click in 120 is very slow:** Connor's line 245 to station 4961, a 284 s hover (33 s today, which then stops the line; now it runs). It isn't the search limit. `lay_far_end` (`turns.rs`)
  lays a trial crossover at each spot along a line's far end and routes the whole line again for each, about 290 times (seen in a stack trace). The code is on master, so from reading, any click that gets that far does this today too. It needs its own task: rule a spot out by its floor
  before laying it.
- 14 Yongsan's hover is 6 s slower than today, because the first place picked can't be built and a second pick is needed.
- T-7103 can close when this lands: a "no way" is then proved without a limit. That also answers its open question to Anita about a lower limit (ask a-2026-12-19-55).
