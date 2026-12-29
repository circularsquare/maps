# T-8232: a station on an end loop's stem gets one stop each way

On `claude/t-8232-stem`, from `claude/t-8239`. Exact end loops run both ways; A is the first station, B on the stem.

**Rule:** a station that trains of both laps pass twice, out and home, is on the stem. The first lap takes its first such pass, the second its last. Read off the laps' stored routes (`stem_stops`, `lap_passes`), so no time is compared and there is no threshold.

## Why the longer stem competed at all
`grow_stem` makes the new stop the loop's first and last: `A K A` becomes `B K A B`. That is for a station past A. For one between A and K it is the trip `A B K A` started somewhere else, so their times say nothing about where the stop belongs (I did not trace the 60 s between them). It also put both laps at the way out's platform, and a click off left `K A K`.
So a stem station never reaches that comparison now: `quickest` tries its one place first, and asks the times only if that place can't be routed or was refused. A station past A, on the loop, or passed one way is chosen as before.
The same place was offered to a click on one platform of B (`platforms.rs`): the way out's platform gave two stops and moved the start. It gives one stop now.
`loop_lap_insert` had the same walk over a lap's route for loops without Exact stops; it reads `lap_passes` too.

## Before and after, B's station clicked, then clicked again
- `A K A`, stem 3600 m, B at 1300 or 3000; stem 2100, B at 1900; stem 9000; K past the middle, B at 1200: was `B K A B` in both laps, then `K A K`. Now `A B K A | A K B A`, then `A K A`.
- `A M K M A`: was `B M K M A B` in both. Now `A B M K M A | A M K M B A`.
- B's platform for the way out on `A K A`: was `B K A B` in both. Now `A K A | A B K A`, as it was already with B near A.
- The same with one-way loops, Exact off, one-way stations, stations on the loop's legs or past A: 188 clicks in a one-off probe, no change.

## The row whose change was approved
The approved value (`X B K A X | X K B A X`) holds for the click it is about: B clicked on a loop whose laps are both `X K A X`. The test got to that loop by clicking B, X, B on `A B K B A`, and X is on the stem as well, so the rule no longer starts the loop at X. Those three clicks give `A X B K A | A K B X A` now. The test makes the loop `X K A X` directly instead, and the approved value stands.

## Checks
- Rust: 1434 passed, 41 ignored; with `demand` 1774, 50; the same before. Expected results changed: the approved one.
- Found, not mine: on a one-way Exact end loop a click on the way out's platform of a stem station trips the test-only check `assert_visits` (`cycle.rs`, router against walk). The same without this change. The check isn't in the game's build; whether the route it doubts is wrong I did not look into.

## Past the last stop (`claude/t-8232-d`, from `claude/t-8232-stem`)
On `A C A` with no stop on the loop itself, trains pass D, between C and the loop, out and home on the one hop from C to A. The first version counted hops, so D was no stem station and both laps stopped at its outbound platform.
It counts passes now. Where the home pass shares its hop with the one out, the second lap's stop gets the home platform (`RunStop::pinned`), as an exact stop has once the line is saved: **no change to saves**. `StopPlaces::stem` holds the chosen place, so the hover and the click read the same one.
- `A C A`, D past C: was `A C D A | A D C A`, both on the way out's platform. Now the same order, out in the first lap and home in the second.
- The loop `C A C` with its one stop at A on the way home, D past A: was `D A C D` in both laps, with the start moved to D. Now `C D A C | C D A C`, D out and then home, and a click on D's home platform no longer moves the start.
- The 188 clicks of the earlier probe: no change. The new row is in `clicks_on_an_exact_end_loop`. No expected result changed.

## A waypoint in the same hop (Opus's review)
`lap_passes` also tells how many of the hop's waypoints a pass comes after, and the stops go in with `Circuit::insert_stop`; nothing is guessed by distance. `loop_lap_insert` (loops without Exact stops) had the same guess and takes the same path now.
- `A C A`, the second lap at C on the way out, waypoint W on the loop in that lap, D clicked: was `A C D W A`, D home before W. Now `A C W D A`. New row in `clicks_on_an_exact_end_loop`; it fails on the old code. No expected result changed; Rust counts as above.
