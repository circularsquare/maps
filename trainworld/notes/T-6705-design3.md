# T-6705 design round 3: one distance rule for every reversal

Written 12-16 against master d2aa94837 and tree t6705b (its last full run: 29 failures, sim/target/agent-test.log).
Read, not run. Paths under `trainworld/sim/src/track/` unless they start with `trainworld/` or `docs/`.

## In plain words (for Anita)

**What went wrong.** Round 2 kept two kinds of direction change apart: the turn back at a line's end (now limited to
450 m from the last stop) and a reverse partway between two stops (still allowed anywhere). To tell them apart, the
route search has to remember which turn is "the end one", and it gets this wrong in new ways each round: a turn made
before reaching the last stop, the first stop's turn that the search only learns about at the very end of a round
trip, and the price table that picks stop order. Each fix added another special case. Three full test runs: 27, about
49, then 29 failures, 13 of them lines that turn well inside 450 m and are refused anyway.

**The simpler rule.** Don't tell them apart. *A train turns back or reverses only within 450 m of one of its line's
stops.* The search checks one thing at every direction change: is it near a stop of this line? Nothing to remember,
and the same check works for the route search, the stop-order table and the check on saved lines.

**What it costs.** Reverses far from every stop stop working too:
- Your R3 case (12-06, "reverse right past a switch"): a line from Spur, a station 800 m up a branch, to East reverses
  just past the branch's switch. Under this rule it needs a stop within 450 m of that switch, or it shows broken. The
  test keeps your point (reverse right past the switch) with Spur moved 300 m from the switch.
- Old T-797 headshunt lines that run 9 km out to reverse at a track end and back stop running.
- How many lines on your held saves this breaks beyond the 13 end turns already counted: not known yet; a 15-minute
  count comes first.

**If you'd rather keep reverses anywhere**, round 2's rule stays and its search code gets rebuilt around one shared
"which turn is the end one" walk (about 2 hours and another full test run, with real risk of a fourth round).

## Models weighed

| Model | What is stored or carried | New conditions | Rule change | Landings |
|---|---|---|---|---|
| (a) Store each line end's turn point | a turn node per line end, saved; repaired on every track edit near an end | the router must still pick it under the bound, so all of (c), plus repair and save migration | none | 3+ |
| (b) One zone per line (recommended) | nothing: the zone (track within 450 m of each stop's platform end) is worked out when asked | 4: one gate each in the route search, the order table, the saved-path check, and `reversals_ok` | R27 bounds partway reverses too | 1 probe + 2 |
| (c) Round 2: an owed end turn in `TurnState` | 2 more state bits (`FAR0`, `FAR_IN`), a `leaves` argument through 5 functions | about 14 (approach, arrives_far, close Far, `approaching`, `arriving`, switch lookup, last-turn fix-up, order-table reverse asymmetry, check closure, Far price arm) | none | 1 more, at risk |

- **(a) is not simpler.** The turn point depends on the route (which platform the train arrives at, which candidate
  crossover is quickest), so the router chooses it; storing it adds a saved field that every track edit near a line's
  end must repair. It saves nothing in the search.
- **(c) is the least state that keeps R27's current wording**, and it can't drop further: telling the end turn from a
  partway reverse needs "turn owed after leaving the end stop", "far reverse on the way in", and the round trip's
  first-stop deferral. Any rule that looks at one reverse at a time (no memory) refuses R3 or keeps run-pasts.
- **(b) is simpler by every count**: same 9 files as round 2, mostly deletions; `TurnState` goes back to master's minus
  lending (no new bits); 4 gates call one helper pair, so the search and the saved-line check can't drift (round 2's
  13 in-reach refusals look like that drift: the router finds a route the check then refuses).

## Invariant

Every direction change on a line's route (at a platform, a track end, a stub, or a train length plus 40 m past a
switch) lies within 450 m along track of the platform end of one of that line's stops, measured to the crossover's near
switch or the track end, as R80 measures.

## What the player will see

1. A line ending at a station with a crossover or track end within 450 m: unchanged.
2. A line ending where nothing turns within 450 m: auto crossovers on, one is laid at the end station (R80, as today);
   off, the edit is refused ("No way back from this station on one-way track." where that applies, else the existing
   "Trains can't turn back at the end of this line. Add a crossover near the end station."). Today it runs on, up to
   87 km on the held saves; round 2 the same as here.
3. A line that must reverse partway (a branch facing the wrong way) far from its stops: refused, or broken after a
   track edit, until a stop or crossover is within 450 m of where it reverses. Today and round 2: it runs.
4. A line ending on a one-way leg whose only turn is past the far end: refused when added, broken when ended by
   removing stops (13:23 call). Same as round 2.
5. A station that can't turn trains (one-way single track, like Heathrow T4) borrows no turn: its line runs only if a
   turn lies within 450 m of one of its stops. Same as the original plan.
6. Old saves: lines over the limit get a crossover where one fits, else v0.4 turning at the end station (D6), else
   show broken. A far partway reverse has no v0.4 fallback: it shows broken. The probe counts both.

Changelog (track): "Trains no longer run far from their stops to turn back or reverse. Where nothing turns within
450 m of a stop, the line shows broken." Changes how lines route: the orchestrator files the big-design ack.

## Round 2's failures under (b)

- **Run-past fixtures** (scene 8's 640 m tail, six t5417, t3662, t5415 tie-break 580 m, t5674, t6400, t5009, Tallinn
  dead end, her_t5348 layout 5): geometry, the same outcome in any model. Round 2's table and the 13:14 and 13:15
  calls stand (First at x 500, T-4811's drawn crossover, tails within reach).
- **Shunts (11)**: also model-independent. `shunt_track`'s built-only test and `shunt_back`'s track-end refusal assumed
  a far bare end would always turn the train. Keep round 2's lift with the 13:35 limit (crossover shunts only on
  planned track or toward a track end) and the 13:32 pricing order in `far_turn_run`.
- **Arrivals (t3565 x3, t3651, t4748, t3711)**: no approach state. A turn past the far end is out of every stop's zone,
  so the outcomes are the 13:23 and 13:25 ones (added or priced edits refused, `end_line_at` removals broken).
- **end_line_at**: stays a removal, unchanged.
- **Pricing**: master's `TurnCosts` minus `Lent`; no `Far` arm. t5415_costs keeps its path_time (13:36).
- **First-stop deferral (`FAR0`, her_r3)**: gone; the zone doesn't care which turn is the end one. her_r3 changes setup
  (Spur 300 m from the switch) and gains a refused case at today's 800 m.
- **Order table (t6283)**: the table takes the line's zone in `prepare_with`; forward and reverse searches gate alike.
- **The 13 in-reach LinePath refusals and t5140's price mismatch**: should go with round 2's state; any left are
  reported, not re-expected.
- **Partway tests that flip**: `a_line_reversing_at_a_bare_track_end_runs`, the three route_tests T-3595/T-797 tests,
  t3952 case [M, B] (W 2,400 m from M): refused or broken where the far reverse is the test's point; where it is only
  setup (`reversal_fixture` users in capacity, transition and tests.rs), T becomes a stop so the reverse is in reach.

## Landings

0. **Probe, about 15 min, Sonnet** (before her answer is needed): on the 17 held saves, count lines with any reverse
   more than 450 m from every own stop, split end turn / partway, with save, line, station and km.
1. **Delete lending, about 45 min, Neon**: `Turn::Lent`, `Lends`, `turnless`, `match_lent`, the `lent` arrays, the
   START/END/SEG bits (round 2's hunks for these, as they are). Tests that assert `turnless` drop that assert only.
2. **The zone, about 90 min, Neon**: the kept hunks below, then the 4 gates, the flips listed above, docs. Stop rule:
   a failure outside the listed groups is reported (test, expected, got) before any edit; held-saves changes must be
   the probe's lines.

## Production files

- trainworld/sim/src/track/net/validate.rs#Turn#TurnState#Lends#turnless#end_reach#turn_near#turn_zone#far_reversal#end_turns_on#run_turns#open_end_turns#check_route_with
- trainworld/sim/src/track/net/cycle.rs#Pass#new#search#of#price_visits#lap_price
- trainworld/sim/src/track/wasm/order_table.rs#prepare_with#search
- trainworld/sim/src/track/runs.rs#reversals_ok
- trainworld/sim/src/track/perdir.rs#match_run_passable#match_lent
- trainworld/sim/src/track/service/build.rs#build_run#rail_line
- trainworld/sim/src/track/shunt.rs#shunt_track#shunt_back#far_turn_run
- trainworld/sim/src/track/compile.rs#shunt_ok
- trainworld/sim/src/track/net/stations.rs#anchor_of
- Tests: wasm/turns_tests.rs#t6705_a_line_turns_back_within_450_m_of_its_end; her_cases_tests.rs#her_r3_reverse_right_past_a_switch#her_t5348_turn_past_crossover; tests.rs#a_line_reversing_at_a_bare_track_end_runs; wasm/tests/route_tests.rs (the three `reversal_fixture_with(false)` tests); wasm/tests/scenes.rs#teardrop; the round 2 table's tests
- trainworld/docs/track-rules.md (R27, D6), trainworld/docs/track-and-service.md ("Reversing partway"), trainworld/docs/test-scenes.md

What the gates are: `turn_zone(stops)` is the sorted union of `end_reach(s)` for the line's stops, built lazily once
per search, table or check. The search folds `at_stop || turn_near(zone, n)` into `allowed` (covers track-end turns,
shunts at their switch, stubs). `far_reversal` walks a saved path's reversals (a shunt's node is its switch, from
`shunt_span`: the node the search tested) and `check_route_with` gives `Issue::NoWayBack`; `reversals_ok` calls it
under `!cycle_lenient`, as the original plan says. Edit time: a few 510 m walks per search, no whole-world scan.
Derived state: none.

## Rule wording (1 row reworded, 0 added, 0 removed)

- **R27**, master: "A train turns back only at a stop, a track end, a turn point an end stop lends, or a train length
  plus 40 m past a branch." Round 2: "Trains turn back only at stops, track ends or a train length plus 40 m past a
  branch, and at a line's end within 450 m of its platform." (b): "Trains turn back or reverse only at stops, track
  ends or a train length plus 40 m past a branch, within 450 m of a stop of their line." (29 words, one sentence.)
- **D6**: as the tree has it. track-and-service "Reversing partway": the 450 m sentence covers every reverse; the
  T-3595 sentence (a station at a track end turned at without stopping) gains "within 450 m of a stop".

## Keep from round 2's tree

Keep: `anchor_of`'s clamp; `end_reach` and `turn_near`; all lending deletions (validate.rs, perdir.rs, build.rs,
cycle.rs `hop_start`); compile.rs `shunt_ok` and shunt.rs `shunt_track`, `shunt_back`, `far_turn_run`; cycle_tests
`t5415_costs` path_time and `tail_cycles` design speed; scene 8 First at 500 and the T-4811 crossover; the fixture moves
in round 2's table; D6 text; t6705's new test. Drop: `FAR0`, `FAR_IN`, `approach`, `arrives_far`, `Turn::Far`, the
`leaves`/`arriving`/`approaching` threading, check_route_with's `far` closure, order_table's reverse-search asymmetry,
and the oneleg test edits (redo them to the same outcomes). Best as a fresh tree from master, copying the kept hunks.

## Not asked for

- Single tails could shunt wherever a train length plus 40 m fits, dropping the 13:35 crossover-only limit: one rule,
  but every tail over about 160 m reprices. Worth it?
- A partway refusal with its own message: "Trains on this line reverse more than 450 m from any stop. Add a stop or a
  crossover near where they reverse."?

## Not settled

- How many held-save lines reverse partway far from every stop (landing 0 answers it).
- Whether the 13 in-reach LinePath refusals all come from round 2's approach state; read, not run.

VERDICT: simplest is (b), if she accepts bounding partway reverses; otherwise (c) is already the least state.
