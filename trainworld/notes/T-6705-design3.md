# T-6705 design round 3: one distance rule for every reversal

Written 12-16 against master d2aa94837 and tree t6705b (last full run: 29 failures, its sim/target/agent-test.log).
Read, not run. Revised the same day after Fable's review (artifacts/trainworld/claude-reviews/T-6705-design3-fable.md).
Anita chose this model at 14:15 ("sure, 450m fine."). Paths under `trainworld/sim/src/track/` unless they start with
`trainworld/` or `docs/`.

## In plain words (for Anita)

**The rule.** A train turns back or reverses only at a stop, or at a track end or just past a branch that is within
450 m of one of its line's stops. Turning back at a line's end and reversing partway follow the same rule, so the game
no longer has to work out which turn is which. That was what kept breaking in round 2.

**What players will notice:**
- Lines no longer run on past their last stop to turn back (up to 87 km on your saves). With auto crossovers on, a
  crossover is laid near the end station, as today when nothing turns there.
- A line that has to reverse partway, far from all its stops, stops working. Your 12-06 case is one: Spur sits 800 m up
  a branch, and Spur to East reverses just past the branch's switch. It now needs a stop within 450 m of that switch.
  A crossover there doesn't help. Clicking Spur, then East is refused; Spur, a stop near the switch, then East works.
- Removing the stop that a line reverses near can break the line, even though no track changed.
- Loops follow the rule too: a ring line that reverses far from its stops breaks.
- A station that can't turn trains itself (one-way single track, like Heathrow T4) runs again if a turn lies within
  450 m of another of the line's stops. That partly brings back the "lent" turns you agreed to remove on 12-15. The
  test cases we have still come out broken, because their turns are further away.
- Where a track past a branch is longer than a train plus 40 m, trains now reverse that far past the branch instead
  of running on to the buffer stop. This is R27's own wording, and it is what lets a crossover laid near the end
  station work when the track carries on for kilometres. Those turns get a little quicker.
- Old saves: lines that break the rule get a crossover where one fits, else v0.4 turning at the end station, else
  show broken. A partway reverse has no v0.4 fallback, so it shows broken.
- How many lines on your held saves this changes: the probe below counts it before anything is built.

**What it undoes from earlier today:** round 2 had ruled that the T-3595 headshunt line (9 km out to reverse) and one
case of test t3952 should keep running. Under this rule both stop.

**Risk, fairly.** The core change is small, but the shunt rule above changes figures in an unknown number of tail
tests, and partway tests flip. Round 2's alternative carries its own risk of a fourth repair round.

## Probe brief (landing 0, for a Sonnet builder, about 30 min; step 0 took 12 min of tests plus 8 of compile)

- Fresh tree from master. Copy from tree t6705b: `Network::end_reach` and `turn_near` (net/validate.rs) and
  `anchor_of`'s clamp (net/stations.rs). Add one `#[ignore]` test `t6705_zone_measure`, modelled on step 0's removed
  `t6705_measure` (method in artifacts/trainworld/scratch/t6705/T-6705-step0.md). Use the same 17 saves
  (`saves.txt` there), loaded the same way. Production code is unchanged apart from the copied helpers.
- For each running rail line (open, balloon and ring), take its stop list as stored (`line_stops`) and both stored
  run paths. For each reversal (`path_reversals`) that is not at a stop visit, measure from the branch for a shunt
  (`shunt_span`'s switch entry) or from the reversal's node otherwise. Call it far when `turn_near` is false against
  the `end_reach` of every listed stop.
- Write a row per far reversal: save, line id, loop kind, nearest listed stop, its track distance in km (the same walk
  with a 100 km limit, probe-only), and "end" if the reversal lies between an end stop and its neighbour, else
  "partway". Rows go to artifacts/trainworld/scratch/t6705/zone-NN.txt. The summary is
  artifacts/trainworld/scratch/t6705/T-6705-zone-count.md: per save, lines with any far reversal, split end / partway
  / ring, the list over 1 km, and which of step 0's 37 lines reappear.
- Then remove the probe and the copied helpers. Commit nothing. agent_cargo claims its own cores.

## Models weighed

- **(a) Store each end's turn point:** not simpler. The stored route already holds the turn. A second copy needs
  repairing after track edits, and the router still has to choose it under the bound.
- **(c) Round 2's owed end turn:** the least state for R27's old wording, but it adds 2 state bits, a `leaves` argument
  through 5 functions and about 14 conditions.
- **(b) One zone per line (chosen):** no new `TurnState` bits (master's minus lending), 3 gates calling one helper
  pair, plus the shunt rule.

## Invariant

Every reversal on a line's route that is not at one of its stops happens at a track end, or a train length plus 40 m
past a branch, where that track end or branch (a crossover's near switch) lies within 450 m along track of the
platform end of one of the line's listed stops.

## The zone and the gates

- **Stop list, pinned:** the line's stops as listed: `stops` in `check_route_with`, `c.runs` in the search, the
  table's station set. Stand-ins are not added. A reversal at a stop visit (a platform turn, stand-ins included) is
  always allowed and never tested. This avoids the three stand-in sources (layer stands, `stand_list`,
  `served_nodes`), which would drift.
- `turn_zone(stops)`: the sorted union of `end_reach(s)` (round 2's walk, `platform_reach + 450`, built and planned
  track). Built lazily, once per search pass, table preparation or check. That is one short walk per stop, and only
  when an off-stop reversal is first tested.
  - Not once per edit, as Fable suggests: crossovers laid during an edit add nodes the zone must see.
  - If `edit_bench` shows a cost, add a memo keyed on the network's edit count.
- **Gate 1, route search** (`cycle.rs` `search`): `allowed` also needs `at_stop || turn_near(zone, n)`. This covers
  track-end turns, shunts (tested at their switch) and stubs.
- **Gate 2, order table** (`order_table.rs` `search`): a reversal at node `n` is offered only where
  `turn_near(zone, n)`, for forward and reverse searches alike.
  - Cache: a stop-set change keeps cached hops that never reversed, and drops reversing hops and all misses
    (`prepare_with`). Fable is right that a straight hop can no longer be trusted blindly, but rebuilding every
    click loses the warm reuse.
  - What this gets wrong: a kept straight hop can cost a little too much when a new stop opens a free turn nearby.
    The cycle search sets the final route and price.
- **Gate 3, saved routes** (`validate.rs` new `far_reversal`, called from `check_route_with` under `!cycle_lenient`):
  it walks both runs' reversals and tests the same node as gate 1 (a shunt's switch from `shunt_span`).
- **Dropped: the fourth gate.** `reversals_ok` loses only its lending argument. A line that `check_route_with` refuses
  is broken, so a second test in the service build adds nothing.
- **Gap:** a line is re-checked when its own route or stops change. An edit elsewhere that moves a distance across
  450 m shows up at the next load.

## The shunt rule (the 15 refused-inside-450-m failures)

- **Cause, read from the code:** Fable judged this right; I had blamed round 2's state.
  - All 15 are `LinePath` from `check_run`, which never reads `TurnState`. Take `i1_quiet_on_crossover_turnbacks`:
    S2 at 2,500 m, a drawn crossover at 2,580-2,650 and the track end at 2,700, so the last part is 50 m.
  - Round 2 removed `shunt_back`'s refusal on a part that ends at a track end. But `shunt_span` and `shunt_at` use
    `shunt_back` to recognise a shunt, so the plain track-end turn now reads as a shunt shorter than E, and
    `shunt_short` refuses the line.
  - t5140's "router 634.26, stored 634.99" fits the 13:35 crossover-only limit: the router can't shunt a single
    tail, then the stored path prices a shunt there.
- **Rule, one for both sides:** a reversal on a part that ends at a track end counts as a shunt when a train length
  plus 40 m fits before the end, otherwise as the track-end turn.
  - Keep round 2's `shunt_track` (planned track allowed), `shunt_back` (no track-end refusal) and `far_turn_run`
    (13:32 order).
  - Drop round 2's crossover-only condition in `compile.rs` `shunt_ok`. This overturns the 13:35 call.
  - `shunt_short` does not count a reversal on a part ending at a track end. `path_time` already prices only shunts
    that fit.
  - The test of the rule: t5140's router-equals-stored check, and the 15 cases passing.

## Round 2's failures under (b)

- **Run-past fixtures** (scene 8's 640 m tail, six t5417, t3662, t5415 tie-break, t5674, t6400, t5009, Tallinn dead
  end, her_t5348 layout 5): round 2's table and the 13:14 and 13:15 calls stand.
- **Arrivals** (t3565 x3, t3651, t4748, t3711): the 13:23 and 13:25 outcomes stand, with no approach state.
  `end_line_at` stays a removal.
- **Pricing:** master's `TurnCosts` minus `Lent`, with no `Far` arm. t5415_costs keeps path_time (13:36).
- **Order table (t6283):** gate 2.
- **Partway flips:** where the far reverse is the test's point, the line is refused or broken:
  `a_line_reversing_at_a_bare_track_end_runs`, the three route_tests `reversal_fixture_with(false)` tests, and
  t3952 [M, B]. Where it is only setup, T becomes a stop: the `reversal_fixture` users in the capacity, transition
  and tests.rs files.
- **her_r3:** Spur moves 300 m from the switch and still reverses right past it, and a refused case is added at
  today's 800 m.
- **Stop rule:** a test whose only change is a tail turn becoming a shunt (fewer seconds, reversing E past the switch)
  is updated and listed old -> new. The orchestrator approves that as a class. Any other failure is reported (test,
  expected, got) before any edit. held-saves changes must be the probe's lines.

## Landings (after the probe)

1. **Delete lending, about 45 min, Neon:** `Turn::Lent`, `Lends`, `turnless`, `match_lent`, the `lent` arrays and the
   START/END/SEG bits, using round 2's hunks. Tests drop their `turnless` asserts only.
2. **Zone and shunt rule, about 90 min, Neon:** the kept hunks, gates 1-3, the shunt rule, the flips, docs. Build it in
   a fresh tree from master and copy hunks from t6705b.
   - Keep: `anchor_of`'s clamp, `end_reach`, `turn_near`, the shunt.rs changes, cycle_tests path_time and design speed,
     scene 8 First at 500, the T-4811 crossover, the fixture moves, D6 text, and the t6705 test.
   - Drop: `FAR0`, `FAR_IN`, `approach`, `arrives_far`, `Turn::Far`, the `leaves`/`arriving`/`approaching` threading,
     the `far` closure in `check_route_with`, the order table's reverse-search difference, `shunt_ok`'s new
     condition, and the oneleg test edits (redo them to the same outcomes).

## Production files

- trainworld/sim/src/track/net/validate.rs#Turn#TurnState#Lends#turnless#end_reach#turn_near#turn_zone#far_reversal#end_turns_on#run_turns#open_end_turns#check_route_with
- trainworld/sim/src/track/net/cycle.rs#Pass#new#search#of#price_visits#lap_price
- trainworld/sim/src/track/wasm/order_table.rs#prepare_with#search
- trainworld/sim/src/track/runs.rs#reversals_ok
- trainworld/sim/src/track/perdir.rs#match_run_passable#match_lent
- trainworld/sim/src/track/service/build.rs#build_run#rail_line
- trainworld/sim/src/track/shunt.rs#shunt_track#shunt_back#far_turn_run#shunt_short
- trainworld/sim/src/track/compile.rs#shunt_ok
- trainworld/sim/src/track/net/stations.rs#anchor_of
- trainworld/app/src (the Issue's message, wherever `NoWayBack`'s text lives)
- Tests:
  - wasm/turns_tests.rs#t6705_a_line_turns_back_within_450_m_of_its_end
  - her_cases_tests.rs#her_r3_reverse_right_past_a_switch#her_t5348_turn_past_crossover
  - tests.rs#a_line_reversing_at_a_bare_track_end_runs
  - wasm/tests/route_tests.rs (the three `reversal_fixture_with(false)` tests)
  - wasm/tests/scenes.rs#teardrop
  - the tests in round 2's table
- trainworld/docs/track-rules.md (R27, D6), trainworld/docs/track-and-service.md ("Reversing partway"), trainworld/docs/test-scenes.md

## Rule wording (1 row reworded, 0 added, 0 removed)

- **R27** old (master): "A train turns back only at a stop, a track end, a turn point an end stop lends, or a train
  length plus 40 m past a branch."
- **R27** new (Fable's wording, 30 words, one sentence): "Trains turn back or reverse only at stops, or at a track
  end or a train length plus 40 m past a branch within 450 m of their line's stops."
  - The 450 m binds the branch or track end, not the point where the train reverses (about 700 m out for a
    crossover at 440 m).
  - Code column adds `net/validate.rs` `end_reach`, `turn_near`, `turn_zone`, `far_reversal`, `check_route_with`;
    `wasm/order_table.rs` `search`; `shunt.rs` `shunt_short`. Drop `end_turns_on`'s lending role.
- **D6:** as in the tree.
- **track-and-service "Reversing partway":** the 450 m sentence covers every reverse, and the measure is from the
  platform end to the near switch or track end. The T-3595 sentence gains "within 450 m of a stop".

## Player text (for her review)

- New, for a far reverse (an `Issue` variant beside `NoWayBack`): "Trains on this line reverse more than 450 m from
  its stops. Add a stop near where they reverse."
- Reused unchanged: "Trains can't turn back at the end of this line. Add a crossover near the end station." (no way
  back at all) and "No way back from this station on one-way track."
- Changelog (track): "Trains no longer run far from their stops to turn back or reverse. Where nothing turns within
  450 m of a stop, the line shows broken." The orchestrator files the big-design ack.

## Review findings

All accepted, except two details: the zone uses the listed stops with stop-visit turns exempt (not stand-ins added),
and it is built per pass, not per edit. Both reasons are under "The zone and the gates".

## Not settled

- The size of the shunt repricing in tail tests (bounded by the stop rule).
- Whether reading track-end parts by length can disagree with the router where a shunt is barred (`shunt_ok`'s way
  out, `barred`). t5140's check is the test of it.

VERDICT: simplest (b): no stored turn point, no new state, three gates calling one helper, one shunt rule for both sides
