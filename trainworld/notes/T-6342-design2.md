# T-6342 design 2: one cycle coster, then the plain bound

Read-only design round, 12-12, tree t6342 (its diff) and master. No runs. Answers the L1 review's finding 2 (artifacts/trainworld/claude-reviews/t6342.md).

**The one coster is the train's own accounting: `end_turns_on` over each run's own stops.** The sim already uses it (service/build.rs:187, and a turn it lists stands 0 s at build.rs:295), and so does `cycle_cost` (open_end_turns, lap_price). The router is the odd one out, so the router changes to match.
**Invariant (R21 made true):** every cycle the router returns on existing track has `cost_s = cycle_cost(runs) + its stops' tie penalties` (all ties are 0 or more). Then the plan's bound (best + 0.002 s + the slot's tie sum) is admissible by construction for loops and open lines, with no reversal term.

Why not the other two:
- Score routed slots by the router's `cost_s`: admissible, but the picks would then follow a turnaround no train stands. t5348 slot 3 runs in 877.69 s and the router prices it at 1057.69 s, so D4 ("the quickest slot") would pick a slower line. `sort_stops` also compares `choose_runs_cost` with `line_cycle_cost` (lines.rs:183-184), so its units would mix, and the 1.5 s unaimed tie would start ranking slots.
- `cycle_cost` matches the router (T-6348 as filed): `end_turns_on` is shared with the sim, so trains would stand two turnarounds for one turn back. That breaks R28 ("each turn back costs the line's turnaround"), slows round trips and lowers riders. It is a rule change, and a worse game.
- The router's extra charge has no train behind it. It is the kind of old number her 12-09 note asks us to flag.

## The concrete case (confirms the review's admissibility claim)
- In the router, `bare` (cycle.rs:780, tree) and the FRESH clear (:883) test `Pass::stop_nodes`. That set is every stop layer's `node` and `serves` across the whole cycle (:592). `end_turns_on` tests only its own run's stations (validate.rs:615, :624, :627, :630).
- The case: an open line `[A,X,C],[C,A]`. Run 1 leaves its end C fresh, runs on to X (a station only run 0 stops at) and turns back there. `end_turns_on` calls this run 1's own end turn (off its stops, fresh, platform there), so `cycle_cost` adds 0 (cycle.rs:1214) and the sim stands 0. The router finds X in `stop_nodes`, so `bare = change_ends(false) = terminus_s`.
- t5348's gap is 1057.69 - 877.69 = 180.00 s, exactly its `terminus_s`. That is consistent with this case; which branch produced it was not traced by a run.
- Loops have the gap too: a lap's `stop_nodes` adds Auto stand-ins' `serves`, and `lap_price`'s `end_turns` (c.runs[r]) does not. So `slot_bound`'s 0 for loops is not admissible, and nothing bounds the open-line term either.

## Readers (master file:line, from grep; one owner each)
| Thing | Owner | Readers |
|---|---|---|
| router's run-end turn price (`cost_s`) | net/cycle.rs `Pass::search` | cycle.rs:1018, :1028, :1079; runs.rs:534; detour.rs:98, :113; platforms.rs:640, :642, :664; turns.rs:332; vias.rs:288, :364; impact.rs:53, :281 |
| router's chosen cycle | net/cycle.rs `route_cycle` :931 | cycle.rs:240, :246, :969, :994; `CycleInput::route` at platforms.rs:525, lines.rs:31, :40, crossovers.rs:2155, :2224, bin/lanes_parity.rs:215; propose.rs:264; turns.rs:77, :81, :533; vias.rs:206-211; impact.rs:279 |
| `cycle_cost` (unchanged) | cycle.rs:1174 (tree), `lap_price` :1231 | route_search.rs:25 `line_cycle_cost` (read at platforms.rs:634, lines.rs:183), :33 `line_real_cycle_cost` (route_search.rs:117, :132); runs.rs:935, :939; impact.rs:280 |
| `end_turns_on` (unchanged, the shared accounting) | validate.rs:609 | cycle.rs:1140, :1170; service/build.rs:187; lines.rs:1136 `line_end_turns` |

## What moves for the player
- **D4 prices:** `cycle_cost` values don't change. A pick changes only where a slot's routed cycle changes, toward the slot trains really run faster. t5348 keeps slot 3, the reference pick.
- **Line figures:** a line whose quickest round trip turns a run end at a station only its other direction stops at (or at an Auto stand-in's station) may now route that way. Its round trip gets up to one turnaround quicker (180 s by default), and trip figures follow. This happens only when the line is rerouted (an edit or a nearby track change); stored lines don't move on load. The NYC figure diff at landing gives the size. My guess is few lines or none.
- **Other router readers:** D1's 20 s, the detour's saving and Bridged's 1 s now compare like with like. An offer whose margin was the phantom 180 s can flip.

**T-6348 folds into T-6342's L1 redo.** The bound needs it, and its goal ("the router and `cycle_cost` price an open end's reversal the same way") is met from the router side. Close T-6348 with the landing, and note that its "make `cycle_cost` match" approach was rejected.

## Changes in the tree (on top of the L1 diff)
- `trainworld/sim/src/track/net/cycle.rs#Pass::new#search`: the `bare` test and the FRESH clear use the current layer's run's own stations (c.runs[0] up to k0, c.runs[1] after, a lap its own), as `end_turns_on` does. `stop_nodes` stays only for `shunt_walk`. Rewrite the comment at the `bare` line.
- `trainworld/sim/src/track/net/cycle.rs#slot_bound#route_under#route_with`: drop the reversal term. `route_under` also returns the cycle's `cost_s`, for the check below.
- `trainworld/sim/src/track/wasm/platforms.rs#route_on_track#price_slots#choose_runs_in`: skip only `Err(_) if cut` (review finding 1). An `Ok` that fails `on_track_ok` goes to the proposer as today.
- `trainworld/sim/src/track/net/validate.rs#end_turns`: doc comment only (it is now the router's accounting too).
- `trainworld/DECISIONS.md`: one line on the router pricing a run end's turn as the train stands it, and the extra charge removed. No change to the R21, R28 or E34 wording.

## The test that proves admissibility
1. Under `Bound::Check` (the default in every test), `price_slots` asserts for each routed slot that `0 <= cost_s - line_cycle_cost <= tie sum + 1e-6`. On failure it prints the line, the slot, both costs and `ub`. The full suite (`agent_cargo.py test --full`) runs it on every fixture.
2. `stop_edit_tests.rs#t6342_end_turn_at_other_runs_stop_priced_once`: on the t5348 corridor (copy `exact_tests.rs` `t5348_passed_through_return_platform_and_reach_parity`'s setup), adding D to L2 [A,C] gives slot `[A,D,C],[C,A]` a `cost_s` equal to its `line_cycle_cost`, and the same pick bounded and unbounded.
3. `t6342_bounded_pick_matches` also checks that the bound cut at least one slot (review nit 4).
- **Stop rule:** if check 1 fails on a gap other than the stop-set one, stop and report the slot and both costs. Never add slack.
- **L1's own stop rule is unchanged:** the probe compares bounded with `Bound::Off` in the same run. Removing 360 s of slack per bound should beat 17-25x, but that is not promised.

**Astra run: about 45 min.** The first L1 Astra run took 20.2 min (agent-tokens). T-5695, the last run-end accounting fix, took 39.7 min on Sonnet. This run adds a small router change, the check, two full suites and a probe rerun.

**For Anita (an ack, not an ask; no rule wording changes):** "A line can now turn back at a station that only its other direction stops at, when that makes the round trip quicker. Trains already took one turnaround there, but the route planner charged two, so it avoided that route. Affected lines get up to one turnaround (3 min) quicker when they are next rerouted." Add the NYC figure diff's numbers once the orchestrator has run it.
