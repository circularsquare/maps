# T-8099 plan: a platform can be picked whenever trains can get to it

Track lead, 12-28, from `notes/T-8098.md` section 2 and master's code. Read only, nothing run. One landing, one run, Opus. **After T-8017** (same
files), **before T-8050**, and beside T-8078's first landing (no shared function). Paths are under `trainworld/sim/src/track/`.

## Settled after rerun 8 (track lead, 12-28 evening; by reading, nothing run)

**What the panel says when each pair can be reached but the whole line can't.** Name the one-way track, by the rule the router already follows: **a train passes through a middle stop, it doesn't turn there.**
`hop_way` breaks it in two places, and each is one condition:

1. **A stop on the same piece counts as reached only if it lies ahead** the way the train runs. Today it counts either way, so on a plain double with both tracks pointing at A, "A reaches B". Compare the two stops'
   places along the piece (`anchor_of`). This is the "kept check" in `notes/T-8099.md`. A train running away from B may still reach it round a loop: the search goes on, as for any other track.
2. **`route_faults`, only where it would say "no route" (reason 6, `turn` false):** `CycleInput::reach` already names the hop that fails. If that hop leaves a middle stop (`stop > 0`), ask `hop_way` for that one hop
   again, this time without the turn a train standing there could start. If it says `Against`, the row is reason 2 for that hop, marked on that track as reason 2 is today. If not, or if the hop leaves the
   run's first stop, where trains do turn, it stays "no route".

No second search of the line: one more look along the track, for a broken line that would otherwise get no named reason. The first pass over the hops stays as built.

**Expected**
- `one_way_marks_against_track`: reason 2 again, now from **B to C** where it was A to B. **Approved**, with the mark on the track the player turned.
- A plain double, both tracks pointing at A, no crossover, line A, B: reason 2, A to B. Add it as a case to that same test.
- `t6139`'s new case and `t7736`'s row "stops on two tracks" keep reason 6: both fail leaving a first stop.
- `one_way_before_gap_reports_one_way` keeps the gap, as approved.

**One try.** If one general run doesn't give exactly this, or another test changes, take both conditions out again and land with "no route, B to C" for the first test (approved in that case). Then the message is a
task of its own, and the report says what came out.

Condition 1 also reaches `hop_refusal`: where both tracks point at A and trains can't turn, a click adding B is refused as one-way again, not added without a route. That is the refusal this plan keeps where it is true.

## The fault

On an exact line, a platform whose track runs the other way can be picked **while the line ends there**, because trains can turn on it. Take the stop off
and the same circle is dimmed and refused, though nothing about the track changed. So a player can't put back what ran a moment ago (Nagoya, platform 6).

`exact_places_for_side` (`wasm/platforms.rs`) asks `reachable_places` where the line ends and `side_places` everywhere else. The others who judge a stop's
platform (`platgoal.rs:385`, `wasm/onetrack.rs:222, 256`) always ask `reachable_places`. This one is the odd one out.

## The rule

**On an exact line, a platform can be picked if trains can get to it: along its track, or by turning there. What the line had before doesn't matter.**

Whether the whole line then runs is the router's answer, and a click that leaves it without a route applies, as today.

## Steps

**1. Find out why platform 5 had no turn (first, 30 minutes at most).** Lay the scene in `notes/T-8098.md` section 2 "The test": three tracks with a station near
a dead end, tracks 1 and 2 joined by singles, then 3, then a double with a crossover to a second station. For each track, each way, print the ways of the
singles, `reachable_places` and what the router says; once with the singles left automatic, once set two-way by hand.
**Report the table to me and go on with steps 2 and 3; fix nothing for it here.** What I expect to see:
- a single that isn't two-way, because its direction followed the track (R55): the game does what its rules say;
- the turn stops at the next single: that limit stays (T-8078's trial);
- reachable but no route: a router fault, its own task.

**2. The circle.** `exact_places_for_side` loses `at_end` and always asks `reachable_places`. `open_end` keeps `at_end` for the A button (any platform), which still
needs the line to end there (R93). `wrong_way` follows by itself.

**3. The reason given.** `hop_way` (`wasm/lines.rs`) looks from station to station for one-way track in the way, but knows no turns on one-way track. So it blames
the track where trains can in fact turn. A step the router may take in a turn (`StubTurns`, through `Network::steps_on`) costs 0 there too, including
leaving the platform against its track. Its two readers, the refusal (`hop_refusal`) and the panel (`route_faults`), follow.

## Where I differ from the diagnosis

- **"One-way track runs the wrong way between these stations" stays a refusal** where it is true. With every platform track pointing in and no turn, one-way track
  is what's wrong, and making one two-way is the cure, as the player found. `track-rules.md` allows that refusal by name, and `t6139` holds it. Only the false
  ones go (step 3).
- **Circles partway along a line are offered too,** without trying each one's route first. Trains can get there and turn, which an exact line allows, and trying
  every circle would cost time on each hover.
- The readings of R27, R73 and R55 are right.

## What the player will see

- Take a stop off a platform and you can put it back, also where trains turn on one-way track.
- On an exact line, some circles that were dimmed can now be picked: those trains reach by turning there. Picked partway along a line, trains turn round at that stop.
- The one-way message no longer shows where trains can turn. The panel then gives the real reason.
- Which tracks trains can turn on doesn't change.

No new text, no rule row changes. One changelog item. Normal lines stay as they are: clicking the station there already picks a platform.

**Stops and waypoints:** the circle is only for stops, since a waypoint has no platform. The reason given is shared, and is right for both.

## Readers

- `exact_places_for_side`: `wasm/platforms.rs:143, 145`.
- `open_end`: `wasm/platforms.rs:657, 1361, 1611`, `wasm/lines.rs:167`. (`wasm/route_search.rs:228` is another function of that name.)
- `wrong_way`: `wasm/platforms.rs:532, 1414, 1614`.
- `hop_way`: `wasm/lines.rs:1316, 1323`, `wasm/gap.rs:982`. `hop_refusal`: `wasm/lines.rs:1292, 1322`.

## Edit time and stored state

`reachable_places` is a lookup in a sorted list (`stub_arrivals`). `hop_way` runs only after a click found no route. Nothing new is stored.

## Tests

- `t6018_platform_edit_keeps_stub_turn_pinned_stop` (`wasm/stubturn_tests.rs`) already has an exact line stopping at a platform reached by a turn. Extend it: take the stop off, the same circle is
  still offered and not dimmed, and picking it brings the same route back.
- In `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`: a platform with no turn is still refused as wrong way.
- `t6139_one_way_single_refusal_marks_track` unchanged. One case where trains can turn but the line has no route for another reason: `hop_way` doesn't blame one-way
  track, and the click applies.
- No new test functions (the gates refuse one no rule row names). `agent_cargo.py test --full` once. **A changed expected result: stop and report it.**
- `docs/track-and-service.md`: the sentence on platform buttons in exact stops mode ("plus on the side the line ends by at that station") loses that condition.

## Deletes

The `at_end` parameter of `exact_places_for_side` and its `side_places` branch.

## Production files

- `trainworld/sim/src/track/wasm/platforms.rs#exact_places_for_side#open_end`
- `trainworld/sim/src/track/wasm/lines.rs#hop_way#track_steps`
- `trainworld/sim/src/track/wasm/hop_way.rs#*` (new: `hop_way` moved out of `lines.rs`)
- `trainworld/sim/src/track/wasm/gap.rs#route_faults`
- `trainworld/sim/src/track/wasm/stubturn_tests.rs#t6018_platform_edit_keeps_stub_turn_pinned_stop`
- `trainworld/sim/src/track/wasm/exact_tests.rs#t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`
- `trainworld/sim/src/track/wasm/gap_tests.rs#*`
- `trainworld/docs/track-and-service.md`

VERDICT: simplest
