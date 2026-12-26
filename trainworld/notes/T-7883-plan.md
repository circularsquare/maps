**Replaced 12-26 by notes/T-7883-track-design.md: cable cars are built as track, not as ferry routes. Don't build from this.**

# T-7883: cable car lines run and save in the simulation

The first of eight stages of T-4336 (landing 13 of notes/T-7581-plan.md; the design is notes/T-4334.md section 3, answered by
Anita 11-27, with her station price of 12-24). No player can make a cable line until stage C3 adds the button, so nothing
is visible and nothing goes behind the rules switch (T-7694).

**The rule:** a cable line is a ferry route whose vehicle runs in the air. What a vehicle does (speed, acceleration, room,
price, times at stops) is its row in one list, and air or water is asked only where the route's shape differs.

This is one list with a fourth row, in place of a separate "medium" beside the boat: a route could then say "air" and "Large boat" at once.

## The model

1. **`ferry::Boat` becomes `ferry::Craft`** with a fourth row, `Cabin` (code 3), and `air()`, true for it alone. Fields `FerryRoute::boat` and
   `LineSvc::boat` become `craft`. The wasm exports keep their names (`ferry_boat`, `set_ferry_boat`), so the app doesn't change.

   | Row | Cabin | Where it was |
   |---|---|---|
   | riders at crush | 10, a twenty-fourth of `CRUSH_PER_CAR` | `cars()` is a whole number, so `crush()` replaces it: 1, 2, 8 cars' worth (`BOAT_CRUSH` for Medium, as now) and 10 riders |
   | speed | at most 6 m/s (21.6 km/h) whatever the route says | `v` |
   | acceleration and braking | 1.0 m/s² | new `accel()`; the three boats give `BOAT_A`, 0.15 as now |
   | dwell / turnaround | 40 s / 60 s | `dwell_turn` |
   | fleet | 9 | `fleet` |
   | price, running cost | US$0.1M, US$0.30 a km | `price`, `run_km`; the three new constants (these two and `CABLE_STATION_COST`) stand in ferry.rs beside `BOAT_A`, so params.rs isn't touched (12-26) |
   | length | 4 m | `len_m` |

2. **`StationData::berth` and `Station::berth` become `Option<Berth>`**, `enum Berth { Water([f64; 2]), Air }`. About forty places ask only
   `is_some()` or `is_none()` (no track here), and stay right for a cable station unchanged. `Network::station_berth` still gives a
   point: the berth, or for `Air` the station's own place, so a station's place is stored once. `is_port` is `Water`; new `is_cable_station` is `Air`.
3. **A cable route** has only `K_PORT` points (its stations) and `K_WAYPOINT` points (angle stations): straight between them.
   `ferry::check` refuses a `K_ROUTE` point in an air route, and a stop of the other kind of station, as it refuses a rail station on a
   ferry line today (`StopNotStation`).
4. **A tower or an angle station.** A waypoint where the cable turns by 7 degrees or less is a tower: cabins pass at full speed. Where it turns more it is an
   angle station (12-26: real towers bend the cable 2 to 7 degrees, notes/T-4334.md 3.1; Anita calls every click a tower). An angle station is a slow stretch laid by `ferry::limits`: 15 m either side at 2 m/s, about 13 s, clipped at the
   route's ends; two that overlap make one stretch. Nobody boards, so `profile` doesn't stop there.
5. **`ferry::profile`, `segment`, `accel` and `brake`** take the acceleration. `build_ferry` and `ferry_quote` pass the craft's.
6. **Waiting room**: `LineSvc::waiting_cap` gives `BRT_STATION_WAITING` at a cable line's stops, not a port's 5,000.
7. **A station taken out of a cable line** (`without_ports`) leaves its point a `K_WAYPOINT`: the rope stays where it is, and a point on a straight stretch then costs no time (4). On a ferry it
   stays plain route, as now.

## Refusals

- **Water**: more than 1 km of unbroken water along the rope, waypoints in the water included, is refused in `check_drawn`, sampled every
  25 m against the network's mask as `bridged_water` does. `check_drawn` runs when a player draws, not on loads or on later checks of the line, so a newer
  water mask never stops a built line. T-4334 3.2 said edits and loads alike; this is the change from it.
- **A station on water** is refused by `add_cable_station` alone, for the same reason: coarse masks call some shores water (`check_station`'s own note).
- Both answer with issues that exist (`LinePath`, `PortBerth`). Stage C3, where a player can first meet them, gives them their own words.

They bound a new thing and take nothing away that works today. Track goals 4 and 9 are about track.

## Saves

`LFR4` takes the place of `LFR3` and `LFB1`:
- stations: a kind (0 port, then its berth's offset; 1 cable station, nothing more), then as now;
- routes: line, built, craft code, then the points as now.

It is written where `LFR3` was, since later blocks (the days block `LBD1` first) count built lines and need the routes by then. `LFR1` to `LFR3` and `LFB1`
are only read from now on. Every save with a ferry is written in the new form and reads back the same. One level file, `T-7883.level`, with `blocks: LFR4`.
`fleetCable` joins `FLEET_FIELDS` in the header, absent for none.

## Exports (their users are the tests here and stage C3)

`add_cable_station(x, y, name)`, whose node `last_port` then gives, as after `add_port`; `is_cable_station`, `set_cable_line` (as `set_ferry_line`, sharing its body), `is_cable`. `set_ferry_route`
redraws either kind and keeps the craft. `set_ferry_boat` refuses a cabin on a ferry and a boat on a cable line. `ports()` lists ports only.
`ferry_quote` prices every station of the route not yet constructed by `station_build_price`, in place of `PORT_COST` for
ports alone; for a ferry that is the same figure.

## Readers of what changes

| What | Readers | After |
|---|---|---|
| `Boat` | save/blocks/mid.rs (LFB1), service.rs, service/build.rs, wasm/ferry.rs, wasm/money.rs `fleet_kind`, tests, wiki/ferries.md's code line | renamed |
| `berth` as a point | net/stations.rs `check_station` (skips the reach test for `Air`), save/frame.rs (moves only `Water`), save/blocks/early.rs, wasm/ferry.rs, wasm/bus.rs `road_station`, wasm/tests/util.rs | the enum |
| `station_berth(n)` as a point | ferry.rs `check`, wasm/ferry.rs `port_berth` | same call |
| station price and upkeep | net/store.rs `station_base_price`; `upkept_port` | US$10M for a cable station too, by a constant of its own; upkeep a port's, as hers (12-24) has them at one rate |
| `FLEET_ROWS` (9 rows) | `FLEETS` sizes everything in the sim; app: `FLEET_FIELDS` (workers/clockPanic.ts compares the lengths) | 10 rows |
| `ferry_boat`'s code in the app | clockDemand.ts, game/boats.ts, boarding.ts, fleets.ts, map/networkLines.ts know 0 to 2 | not changed: a line with code 3 needs the tool of C3, so C3 or C4 adds the row before one can exist |
| `LineSvc.ferry` | 40 places meaning "no track, own route" | true for a cable line |

`line_mode` still says ferry for a cable line, since the app's lists hold five modes. Stage C6 gives it its own number with the lists.

## Not in this stage

Stage C2 (next, its own plan): the rope's price a km and the angle stations', what a redraw of a built line charges, the rope's upkeep,
and the Construct quote's rows for cabins, stations and rope. Until then a built cable line pays for stations and cabins only. No
player can build one, and no save players have can hold one.

## Edit time and derived state

An ordinary edit does nothing new: `check` compares one kind per point. The water samples run once per drawn cable route (400 for 10 km), never
for ferries. Derived state: none; the slow stretches are laid when a line is built, as its limits are.
No scan over stops, pairs or lines is added.

## Stops and waypoints

A cable station is a stop and an angle station a waypoint of the line's own route. They differ because nobody can board at an angle
station and the cabins only slow. A rail line's waypoints aren't touched.

## What the player will see

Nothing. No strings, no changelog item.

## Not asked for

Nothing beyond her design.

## Deletes

symbols: write_lfr3, write_lfb1

## Production files
- `trainworld/sim/src/track/ferry.rs#*`
- `trainworld/sim/src/track/net.rs#StationData#Station`
- `trainworld/sim/src/track/net/store.rs#is_port#is_cable_station#station_base_price` (new: is_cable_station)
- `trainworld/sim/src/track/net/stations.rs#station_berth#check_station`
- `trainworld/sim/src/track/service.rs#LineSvc#crush#waiting_cap`
- `trainworld/sim/src/track/service/build.rs#build_ferry`
- `trainworld/sim/src/track/save.rs#BLOCKS`
- `trainworld/sim/src/track/save/blocks/early.rs#write_lfr3#write_lfr4#read_lfr` (new: write_lfr4)
- `trainworld/sim/src/track/save/blocks/mid.rs#write_lfb1#read_lfb1`
- `trainworld/sim/src/track/save/frame.rs#convert_frame`
- `trainworld/sim/save-levels/T-7883.level` (new)
- `trainworld/sim/src/track/wasm/ferry.rs#*`
- `trainworld/sim/src/track/wasm/bus.rs#road_station`
- `trainworld/sim/src/track/wasm/money.rs#FLEET_ROWS#fleet_kind`
- `trainworld/app/src/workers/saveFile.ts#FLEET_FIELDS`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#t7299_owned_fleets_replace_all_counts`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/demand-kernel.md`
- `trainworld/docs/architecture.md`
- `trainworld/wiki/ferries.md`

`same_build` in service/build.rs names `boat:` in a pattern; the rename touches that one word, in a function T-7692 and T-7738 also change.

**Order** (12-26): T-7546 is in; only T-7777 landing 2 still holds a file of this (net.rs), so it starts once that is in, and waits for neither T-7692 nor T-7694. T-7692 and T-7694 share files with it but no function besides
that one word. T-7520's plan names workers/saveFile.ts whole; this adds one name to one list there. It raises the save level, and 0.5.2 is out,
so nothing holds its landing.

## Tests

All in wasm/ferry_tests.rs and ferry/tests.rs, their comments citing docs/track-and-service.md "6.10 Cable car lines" (new):

- **`a_cable_line_runs_its_cabins`**: three stations, one waypoint with a bend of 30 degrees and one on a straight stretch, which adds no time. The run time against the time worked out by hand (two hops at 6 m/s and
  1.0 m/s², the 30 m at 2 m/s, 40 s at the middle station), crush 10, 60 s at the ends, the cabins needed for a 12 s headway, out of fleet 9 alone.
- **`a_cable_line_is_refused_over_wide_water_and_on_ferry_ports`**: 1.2 km of water refused, 0.8 km taken, 1.2 km with a waypoint in it refused; a port as
  a stop refused; a cable station as a ferry's stop refused; a station on water refused. The water comes from `water` in the wasm tests, as rebuild_tests.rs `wet_run` lays it.
- **`cable_lines_save`**: one planned and one built cable line beside a Large ferry and a bus line, saved and loaded: both routes, crafts, the days, the
  one-way setting and the blocks after them the same. A middle station removed leaves a waypoint.
- Changed expected result: `t7299_owned_fleets_replace_all_counts` (wasm/tests/fleet_tests.rs) spells out 9 fleets and drops a tenth
  number; it spells out 10 and drops an eleventh.
- Changed expected results: tests that look for `LFR3` or `LFB1` in saved bytes look for `LFR4` (ferry_tests.rs near 312-343 and 435-458, buildings.rs near 513). Their old-save halves make
  the `LFR1` and `LFR2` bytes by editing a saved block, so they need an `LFR3` block written in the test. No ferry figure changes: every other ferry test passes as it is.

Run: `agent_cargo.py test --full` and `node trainworld/checks/held-saves.mjs --new <the tree's WASM>`, once each before the report. Master's
held-saves result goes at the top of this plan when the task is launched (the last full run is 12-25's, in the 0.5.2 plan). No benchmark.

**Done when** a cable line drawn through the exports runs at the times above, survives a save, and every ferry test gives today's figures.

## Docs

docs/track-and-service.md: a new 6.10 "Cable car lines" (the rule, the row, the two refusals, no way to build one yet), and in 6.9 `Craft` for `Boat`, as in docs/demand-kernel.md where it cites `Boat::cars`.
docs/architecture.md: `LFR4` and `fleetCable` where the blocks and header fields are listed. No wiki page until C8.

## Size

About 280 lines and 100 minutes. Opus or Astra: save blocks.
