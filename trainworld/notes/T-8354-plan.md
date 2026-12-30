# T-8354 plan: one way to place a bus stop by hand

**After the check (12-29):** follow section 6 of notes/T-8354-check.md, its three points win over the text below: docs/track-and-service.md names `bus_stop_edit` and gets `put_bus_stop`; `bus_stop_try` takes `Option` types; the tests' helper sits in a `#[cfg(test)] impl TrackApi`.

Read from master 031b352c6 on 12-29; nothing was built or run. Source: notes/code-health-2026-12-29-track.md, finding 1.

**Worth doing**, before the bus update (T-8320 would add to it). Four functions put a stop on, each added for one more kind
of click, and all four end in `put_bus_stop`. Every hover of a Manual bus line's route sets up the route, its stations and
its present stops twice, once for what a click does and once for a shift click. About 25 lines fewer, where the finding said 40.

**The rule afterwards:** the simulation decides once what a click and a shift click do at a place, and hover and click both ask
that one function. There is one call to put a stop on, one to take it out, one to turn it.

## Claims checked

- `set_bus_stop(on)`, `set_bus_stop_exact`, `set_bus_stop_at` and `shift_bus_stop` (wasm/bus.rs) all reach `put_bus_stop`,
  which already takes where (`HandAt`) and which way (`toward`): right.
- Each hover query calls `bus_stop_try` and then `bus_stop_shift_try` (clockQueries.ts, `busStopTry`), and each runs
  `Poly::new`, `served_stations`, `HandRoute::new` and `hand_stops`: right. "Half the work" is a little high: the shared
  setup is done once afterwards, but trying the place itself still happens once per answer.

## Steps

1. wasm/bus.rs, `try_put_bus_stop(id, x, y, at, toward)`: after the setup it answers the click, and the shift click too when
   `toward` is given and the buses drive both ways there (`ways_from`). It returns `(click, Option<shift>)`. The body of
   today's loop becomes the closure both go through. `BusStopPut::one_way` goes: having a shift answer says it.
   The early return for the route's removed start gives a click answer and no shift answer, as today.
2. `put_bus_stop(id, x, y, exact, station: Option<u32>, toward: Option<f64>)` is the one exported call that puts a stop on. It
   takes the shift answer when there is one, else the click's, and refuses `StopNotStation` as now.
3. `remove_bus_stop(id, x, y)`: today's `bus_stop_edit` without its first three lines.
4. `bus_stop_try(id, x, y, exact, station, toward)`: `[verdict, x, y]` for the click, then the same three for the shift click
   when there is one; empty when the click has no answer.
5. clockQueries.ts, `busStopTry`: one call, each three numbers with their longitude and latitude added. The page gets the
   same 5 or 10 numbers.
6. clockEdits.ts, `busHandStop`: put when `op.on` (`toward` only with `op.shift`), else turn with `op.shift`, else remove.
7. Tests: about 80 calls of `set_bus_stop(.., on)` stay, through a small test-only helper beside the other bus test helpers. The
   other calls are rewritten to the new ones.

Deleted: `set_bus_stop`, `set_bus_stop_exact`, `set_bus_stop_at`, `shift_bus_stop`, `bus_stop_shift_try`, `bus_stop_edit`,
`BusStopPut::one_way`. Production lines: wasm/bus.rs 670 -> about 645, clockEdits.ts -2, clockQueries.ts the same.

## What must stay the same

Every verdict, place and refusal, and the saved line. In loop_tests.rs only how an answer is read changes: a shift answer
is `[3..]` of the one list, and "no shift answer" is a list of 3 where it was an empty one. The figures stay. Tests:
`shift_click_makes_a_bus_stop_serve_one_direction`, `stops_by_hand_on_a_route_that_loops_back_serve_the_way_out_both_ways`,
`a_bus_stop_stays_at_the_station_it_was_placed_at`, `an_exact_stop_beside_a_station_stays_a_plain_stop_through_a_redraw_and_a_save`,
and on the page's side `busStops.test.ts`. No new test.

- Commands: `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `npm run test:ts --prefix
  trainworld/app src/map/busStops.test.ts`, then one game run on a Manual bus line: hover, click, shift click, removal.
- Docs: none; docs/track-and-service.md gives the behaviour, which stays. Two comments in the app name `bus_stop_try`, still right.
- Player: notices nothing. No strings, no changelog line.
- About 35 minutes. Astra. Waits for nothing; land it with T-8353. t7911c and t7791 each add other queries to clockQueries.ts,
  a plain merge. No open tree touches wasm/bus.rs or clockEdits.ts.

## Production files

- `trainworld/sim/src/track/wasm/bus.rs`
- `trainworld/app/src/workers/clockEdits.ts`
- `trainworld/app/src/workers/clockQueries.ts`
