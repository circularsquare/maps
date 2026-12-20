# T-7161 plan: the router starts optimistic, the close owns stop 0's turnaround

**Call made mid-build, 12-19 20:30 (orchestrator, to t7161):** review findings: artifacts/trainworld/review/t7161-review.md. Its PLAN CHANGE is settled as a mid-build call at the top of notes/T-7161-plan.md on master: open's guard is port_count(start) != 1, and add the anchor stop-0 test. Fix every finding, run your full tests (agent_cargo.py test --full) and report. A failing test: fix your own code and keep going; ask (question.py) only before changing an expected result, loosening or skipping a check, or changing a rule.

**Mid-build call (orch 20, 12-19 21:00, from the Opus code-written review artifacts/trainworld/review/t7161-review.md
finding 1, and the Neon check's gap 1):** `TurnState::open` sets FRESH when `can_start && net.port_count(start) != 1`
(not `> 1`), so anchor stations (0 ports) keep master's FRESH and only a 1-port end starts not-FRESH. Add the review's
anchor stop-0 case (router price equals the stored price).

Planned 2026-12-19 against master after T-7119 (BEND_TIE_S is in `Pass::next`, which this plan does not touch).
Diagnosis: notes/T-7161-diagnosis.md. One landing, one Neon run.

Nothing here differs from what Anita asked, breaks a goal or adds a refusal.

## Invariant

For every cycle the router returns, its price equals `cycle_cost` of the stored runs within the tie window.
Whether stop 0's turnaround covers the first departure's reversal is decided once, by the cycle's actual closing move
(`TurnState::close(rev)` in the router; `came_in` in stored pricing and the sim), never by the shape of stop 0.

## Why this is the simplest model

Today it is decided twice in the router: `TurnState::depart` guesses `fresh = !turn_end(start)` when it has no
`came_in`, and the close then charges a second turn if the close reverses and the departure already used the
turnaround (FRESH_USED0). The guess is right only when stop 0 is a real track end. Where stop 0 is an end only because
its other port is blueprint, the guess charges 180 s that nothing refunds.

Alternatives and why not:
- Look ahead for the closing move at the start: needs the answer the search is computing. No.
- Keep the guess and add a refund at the close: a second flag that must stay in sync with the first (her 12-03). No.
- Optimistic start: FRESH is set whenever the start can start (as it already is at every start that is not a track end),
  and the close charges the turn if and only if it reverses. At a real track end the close always reverses, so the
  total is the same as before (RunEnd at the departure turn + Bare at the close, instead of Bare + RunEnd). A* stays
  admissible, since the close only adds.

Track rules: adds 0 rows, removes 0, rewrites 0. This is the code catching up with the rows already there (a turnaround
is counted once per end of a line); no wording changes.

## What changes

- `net/validate.rs#TurnState`: add `TurnState::open(net, start, can_start) -> Self`: FRESH iff `can_start` and
  `net.port_count(start) > 1`, no lends (the router starts with `[false; 2]`). A node with one port, built or not,
  can only be closed on by reversing, so there the old not-fresh start is exact, not a guess, and stays. This keeps
  master's pricing where it was right: with FRESH set at a one-port start, a 2-stop open line whose far stop is
  `turnless` (END lent) would take `RunEnd` instead of `Lent` at its first reversal (`reverse` tests FRESH before
  `can_lend`), leave END unspent, and then charge `close(true)` Bare, +180 s over `cycle_cost` (Neon check). `depart` stays unchanged for its other callers (`run_turns` at validate.rs:820,
  which has a real `came_in` except for empty paths and the `end_turns_on` caller at validate.rs:796, which may pass
  None). Only its comment is reworded: the `None` guess is for a caller with no return path, not the router.
- `net/cycle.rs#search` (the start loop at cycle.rs:889): use
  `TurnState::open(net, self.c.runs[0][0], !self.circle && net.track_of(p).is_some())` in place of `depart(... None, [false; 2])`.

(Where stop 0 has more than one port, built or not, an old blueprint-end start with a turnless far stop is the same
case the master already has at any non-end start; not widened.) Nothing else moves. `reverse`, `close`, `stopped` and `passed` are unchanged.

## Readers of what moves

The start state of a router label (`State.lend`, keyed in `best_at`) and the `FRESH` bit at a track-end start:
- cycle.rs:918 `needs_stop` (own): FRESH now set at a track-end start; cleared by `passed` at the first own node. Same
  as every non-end start today.
- cycle.rs:920/922 `reverse`: first reversal in layer <= first_stop at a turn_end/platform/shunt now returns RunEnd and
  sets FRESH_USED0 (was Bare at track-end starts).
- cycle.rs:925 `end_turn` via `close(true)`: with USED0 set, a turn at the stop 0 or the close layer is no longer free
  under `no_partway`. This already holds for every non-track-end start, so it is the one place the full suite must show
  no route moves; see stop rule.
- cycle.rs:990 `close(rev)`: charges Bare for a reversing close after USED0, as today.
- Stored side (`run_turns`, `open_end_turns`, `cycle_cost`) and the sim (service/build.rs `end_turns_on`) are untouched.

Owner of the choice: `TurnState::close` in the router; `came_in` for stored and the sim.

## Deletes

None. (`depart`'s None guess stays: validate.rs:796 can still reach it; deleting it would need those callers to pass a
return path, a separate change.)

## What the player will see

Nothing in a normal game. A planned line (preview or proposal) whose first stop is at the end of built track with
blueprint beyond, and whose cheapest turn is past that stop on built track, is priced 180 s less, now equal to what
it will cost once built. A preview that used to prefer laying a needless crossover at that stop may now prefer the
existing track. Running lines are unaffected. No changelog item (too minor to describe to a player).

## Not asked for

None.

## Edit time

No new scans, loops, caches or per-edit work: one constant-time constructor replaces another at each start entry.

## Derived state

None.

## Production files

- `trainworld/sim/src/track/net/validate.rs#TurnState`
- `trainworld/sim/src/track/net/cycle.rs#search`
- `trainworld/sim/src/track/wasm/cycle_price_tests.rs#t7161_router_prices_a_blueprint_end_start_once` (test only)

## Test and done command

Test: new in `wasm/cycle_price_tests.rs`, copying the world helpers of `unused_blueprint_extension_...` (tests.rs:234:
a--b built single two-way, b--c a blueprint double via `lay_piece` with `built: false`) plus a planned crossover at c
so the cycle closes on existing track with no candidates. It calls `net.route_cycle(&cr)` directly for runs [[b, c], [c, b]] with
`line: None` (turnaround 180 s), as `t6348_router_price_is_the_stored_price` does (`plain_cycle` falls back to
`propose_cycle` when `route_cycle` is None, skipping the assert). It must show: the router returns a cycle, and its `cost_s` is within `slot_ties` of
`cycle_cost` for the same runs (`assert_price`). On master this fails with the diagnosed message
(router 180 s over stored); after the fix it passes. If the planned crossover does not make the cycle close without
candidates, the Neon worker adds a second assertion of the same invariant: the same cycle priced with b's other port
built as well must equal the blueprint-port price (the node's shape does not change the price).

Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (planned routes can move by ties), then
`node trainworld/checks/gates.mjs --change fix`.
A second test case keeps the one-port guard honest: an open line [A, B], A a one-port built end, B a turnless
station, must still price router = stored (it would be 180 s high with FRESH set at A).
`end_turn` check (Neon): `no_partway` is set only on exact loops, which route one-way laps where stop 0 and the close
layer coincide, so USED0 pruning is safe for current callers.
Stop rule: if any existing test in the full run changes a route or price, stop and report it with master's figure from
the same run (the `no_partway` row above is where it would show); do not edit expectations.

## Estimate

30-45 min for a Neon builder (two small edits, one test, one full cargo run, which dominates). No benchmarks;
the orchestrator may run one NYC route-figure diff at landing as for any sim change.

VERDICT: simplest
