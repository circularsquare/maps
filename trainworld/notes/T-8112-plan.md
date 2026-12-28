# T-8112 (board request g376): a stop on a loop bus line that serves both directions on some roads and one on others

Report 1797939303-f1e4d50f (0.5 beta, 2026-12-22, New York, line NJTB 11, One way loop, Manual stops). Read on master, 2026-12-28.
Not reproduced in the game.

## What the pictures show

- Union Avenue, near the line's start: one click made two stops, at 1 min 12 s and 43 min 39 s of the lap. The dot is full.
- Broadway, further along: one click made one stop, at 4 min 19 s of a 45 min lap. The dot is half full (served one way).

So one click does stop both directions, and it is meant to: `on_route_at` puts a hand stop on every pass of its road. Ordinary bus
lines run out and back on one route, so every stop of theirs serves both ways too. The player is right; this is a fault.

## Cause (sure from the code; that this line's route has this shape is a guess that fits both pictures)

A route whose last points are its first ones in reverse "loops back" (`bus.rs#loop_back_at`). For it `on_route_at` uses
`Poly::project_passes`: the way out, the loop and the way back, one nearest point in each. The way out ends at the first point
that differs between the two directions, for example where a street splits in two. All that lies beyond counts as "the loop",
also where the bus comes back along the same road, and gets one stop. A route that doesn't loop back uses `near_passes`, every
pass within 25 m of the nearest, and has no such gap. `passes` (stations) has the same gap for Manual lines.

## The rule

A stop placed by hand is on every pass of the route over its place, whatever the route's shape.

## The change, in `sim/src/track/bus.rs`

1. `on_route_at`: only `poly.near_passes(net, x, y)`. The `loop_back_at` branch and its 1 m rule go.
2. `passes`, for a route that loops back: `project_passes` as now, and each of `passes_within(.., STATION_REACH_M, sep)` that is `sep`
   or more along the road (`road_gap`) from all of those. `sep` is infinite for Auto and spaced lines, so they stay as they are.
   Without this, a stop placed at a station would be the station's one way and a plain street stop the other way.
3. docs/track-and-service.md, "Looping back": a hand stop is on every pass, on the loop's part too where the bus uses a road twice.

Not changed: Auto lines (one stop per station past the way out, as on any route), kept stops, how the way out is found.

A saved Manual line keeps its stops as places, so a line like this one gains the missing direction when the save is opened. A
stop within 25 m of where the loop starts now also gets one on the way back, as on other loops today.

## Checks (row "Trip figures, sim")

- In `wasm/loop_tests.rs#stops_by_hand_on_a_route_that_loops_back_serve_the_way_out_both_ways`: a second route whose first and last
  points agree only up to 1,000 m, then runs out and back 10 m apart to a loop. A click at 2,000 m makes two stops; one click
  takes both off; a click on the loop itself still makes one. The same with a station at 2,000 m: both stops are the station's.
- The existing loop tests pass unchanged.
- `python trainworld/tools/agent_cargo.py test loop_tests`, then `test --full`, since stops of bus lines move.

## What the player sees

A click on Broadway gives a stop in both directions, with a full dot. No text.

## Stop and report if

- An existing test's expected stops change, or a held save's Auto line changes.
- It needs a change in `lines.rs` (T-7781 has it). `route_stop_ways` there should already read the two stops as one place.

## Production files

- `trainworld/sim/src/track/bus.rs#on_route_at`
- `trainworld/sim/src/track/bus.rs#passes`
- `trainworld/docs/track-and-service.md`
