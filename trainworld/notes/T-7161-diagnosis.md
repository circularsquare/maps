# T-7161 diagnosis: router and stored cost one turnaround apart

Read-only diagnosis, 2026-12-19, from the code (no runs). Source: report r-755ec018 (T-7112), failure text in
T-7112's agy log: `line None, slot None, router 982.125, stored 802.125, ties 6.24, stops [[1, 2], [2, 1]]`.

## What happens

Test `unused_blueprint_extension_preserves_running_service_but_planned_lines_preview_it` (tests.rs:234), single-track
round: a--b built two-way single, b--c a **blueprint** double (one-way tracks T1 b->c, T2 c->b), new line [b, c]
routed by `plain_cycle` with `line: None` (turnaround 180 s). T-7112's draft seeded stub turns at station b, so the
cycle closed on existing track with no candidates and `route_cycle_search` ran its test-only `assert_price`.

The cycle (rotated to its start): b->a single, **turn at a**, a->b, b->c (onto the double), stop c, turn at c, c->b,
stop b, close onto b->a. The close runs straight through b: no reversal there.

- Stored (`cycle_cost` -> `open_end_turns` -> `run_turns`, validate.rs:811-852): `TurnState::depart` gets
  `came_in` = run 1's last entry (arriving b from c); it does not turn back into b->a, so the departure is fresh and
  the turn at a is `Turn::RunEnd` (0 s, covered by the turnaround stood at stop b). Right, and the sim agrees
  (service/build.rs:84 passes the real `came_in` to the same `end_turns_on`).
- Router (`search`, cycle.rs:885): `TurnState::depart(..., None, ...)`. With no `came_in`, depart guesses
  `fresh = !turn_end(start)` (validate.rs:67, "only a track end forces the arrival to reverse"). b has two ports
  but only one built, so `turn_end(b)` is true and the departure starts not fresh. The turn at a becomes
  `Turn::Bare`: +180 s. The close then adds `close(rev=false)` = RunEnd, 0 s. Total one turnaround too many.

## The cause

Whether the first departure's reversal is covered by stop 0's turnaround is counted twice in the router: once by
the shape guess at depart (`!turn_end(start)`), and once at the close by `TurnState::close(rev)` (cycle.rs:986,
FRESH_USED0: charges the second turn when the close reverses and the departure already used the turnaround). When
the guess is right (a real track end: the close always reverses) the two give the same total. When it is wrong
(a node that is a "track end" only by built ports while the route runs on through its blueprint port) the guess
overcharges and nothing refunds it. Stub turns have nothing to do with it; they only made this cycle close without
candidates, which is the only case where the assert runs.

## Invariant

For every cycle the router returns, its cost equals `cycle_cost` of the stored runs within the tie window: each
change of ends is charged once, and whether stop 0's turnaround covers the first departure's reversal is decided by
the cycle's actual closing move, never by the node's shape.

## Fix (one owner: the close)

Owner: `TurnState::close` in the router, `came_in` in stored pricing and the sim. Delete the second count: the
router's start state is optimistic, `fresh = can_start` (FRESH set), as it already is at every start that is not a
track end. E.g. a `TurnState::open(can_start)` used at cycle.rs:885, leaving depart's `None` guess for callers that
truly have no return path (balloon_tests.rs:314). Total is unchanged at real track ends (RunEnd at the departure
turn + Bare at the reversing close = Bare at the turn + RunEnd at the close); A* stays admissible since the close
only adds. Test: a--b built single, b--c planned double with a planned crossover at c, plan line [b, c]: it closes on
existing track with no candidates, so the existing `assert_price` trips today; no new assertion needed.

## Could a player meet it

Only planned lines (previews and proposals; `propose_on` uses the same start state) whose first stop sits at the end
of built track with blueprint beyond, and whose cheapest turn is past that stop on built track. Such a route is
priced 180 s too high, so the preview may prefer laying a crossover at the stop, which is then built with the line.
Once the blueprint is built, `turn_end` is false and the guess is right again. Running lines are unaffected. No
player report; a player would hardly notice.

## Estimate

Neon builder: 30-45 min (two small edits in cycle.rs/validate.rs, one test, `agent_cargo.py test --full` since
planned routes can move by ties). Not urgent; worth doing with the next stub-turn or cycle.rs landing, since it also
unblocks seeding stub turns at stations, which T-7112 had to step around.
