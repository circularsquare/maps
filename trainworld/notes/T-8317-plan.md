# T-8317 plan: the road sets a bus's speed, and each stop costs it time

Rewritten 2027-01-01 against master a9fe873df, by reading; nothing built. Landings 6 and 10 of `bus-update-plan.md`. T-8595 is part of landing 6 and doesn't land on its own. Needs T-8318's table of bus types. Fixes from `T-8317-check.md` are in.
Anita, 12-31: yes to rule A as the design page shows it (`scratch/busdesign/index.html`): streets 25 in town and 50 outside, city buses up to 70.

**This landing moves existing lines**, on purpose. Figures at the end.

## Model
**Invariant: a bus's moving speed comes from the road under it, the place, and its own top speed. Stops only add their seconds.**

| Road | Plain bus | BRT |
|---|---|---|
| Street | the larger of 25 and 50 x openness | 35 in place of 25 |
| Highway (a marked stretch, `K_TRUNK`) | the larger of 35 and 110 x openness | 49 in place of 35 |
| Busway | 60, or 93.5 x openness if that is higher, as today | same |

- Openness is `streets::openness`: 0 in a dense center, 1 in open country.
- Every row stops at the bus's top speed: 70 for Standard, Articulated and Double decker. It is a new column of `BusSize::spec()`; `Pace` already holds the type after T-8318.
- **One function in `streets.rs`, `bus_speed_kmh(road, car_kmh, brt, top_kmh)`**, with `road` a street, a highway or a busway, gives km/h: `max(floor, fast x openness(car_kmh)).min(top_kmh)`. Numbers: streets `lane_kmh(brt)` and a new `BUS_STREET_KMH` = 50; highways `BUS_TRUNK_MAX_X x lane_kmh(brt)` (1.4 x 25 = 35, 1.4 x 35 = 49, so the constant stays with a new comment) and `CAR_OPEN_KMH` = 110; busways `BUSWAY_KMH` and a new `BUSWAY_OPEN_KMH` = 93.5. The trip, the speeds while drawing, BRT's town, the route tool's weights, the Modes window and the wiki figure all call it. Landing 7 divides by the hills in one line of it, before the floor.
- An empty `Pace` stays open country with no highway: streets at 50. A `Pace` told no type is a Standard bus.
- `hop_time(a, b)` becomes the drive plus the stop's seconds. `auto_time` keeps its stop cost for each `STREET_STOP_M` and reads the real road, so a marked highway counts on automatic stops too.
- Nothing simpler: today's rule needs the distance from the nearest stop and from the line's ends, a share of the car's speed, and a second cap for highways. T-8595 would have mended one of those and left the rest.
- Track rule rows: 0 added, 0 removed.

## What follows from it, settled
- **BRT's town gets smaller.** It is where a plain bus on a street is slower than 35: car streets under 36 km/h, now under 41. Lanes, their price, upkeep and the outline follow, as they share `brt_in_town`. 360 to 353 km on the 29 BRT lines scanned. Lanes already built stay paid for.
- **The route tool** weighs roads by the speeds in a dense town: 25, 35, 60. Highways keep their 1.4; busways pull harder, 2.4 against 1.6, so a new route can take a busway it didn't before. No drawn route changes.
- **While drawing**, the quote passes the line's own type (a new line is Standard), so it shows what the trip will take. The Speed view doesn't change: it colors each hop by its own average.
- **Track panel: a busway's range stays 60 to 94.** That is the road's speed, and a coach reaches it (landing 9). The earlier plan had 60 to 70.
- **Modes window:** bus 25 to 70, BRT 35 to 70, busway 60 to 70 (now 25 to 52, 35 to 52, 60). The figures change by themselves in landing 6. The hover "Bus speeds are for towns..." is then wrong and goes in landing 10.

## Landing 6: the rule (80 minutes, Astra, with an Opus review beside Neon's since it moves BRT's money)
Everything above but the hover and the text in landing 10. **The wiki's Buses page is in this landing**: it reads four of the deleted constants by name, so it would stop building. The page's "In the code" line names `bus_speed_kmh` in place of `bus_kmh`. New text for its "How fast" (numbers in braces are code markers, as `wiki/RULES.md` wants):
> **How fast.** The road sets how fast a bus moves. That's {25} km/h on streets in town and up to {50} outside it, or {35} to {70} on a highway. Each stop costs it {28} seconds. In a dense center, with a stop every {400} m, that comes to about {17} km/h. [[brt|BRT]] is faster.

## Landing 10: why a line is slow (60 minutes, Neon)
- **The hover on Average speed in a bus line's panel**, for one trip one way. Lines with nothing are left out:
  "One way" / "Streets: 21 min" / "Highways: 8 min" / "Busways: 5 min" / "Stops: 14 min"
  The first line is `lineInspector.oneWay`, or `lineInspector.lap` on a ring. Times through `duration`, in that order, as an optional `tip` of `AverageSpeed`.
- From one new read, `TrackApi::bus_minutes(line)`: seconds on streets, highways and busways, summed over `Pace` from run 0's first stop to its last, and the rest of run 0's time as stops. Where the drive comes to more than the run's time (very short hops), the three are scaled down to it, so the four always add up. `BusInspector` asks it as `linePeriods` is asked, only while the panel is open, so no edit does more work. Ferries share the panel and get no hover.
- Modes window: `modesSheet.speedTip` goes, from all 16 files in `i18n/messages/` and the 15 in `i18n/sources/` (the i18n check fails on a source with no message). No new text for it.
- The four new texts go to every language. Changelog, two items: "changed bus speeds: a bus goes as fast as its road, and each stop costs 28 seconds" and "a bus line's average speed has a hover with its time on streets, on highways and at stops".

## Readers (grep on master a9fe873df)

| Thing | Where |
|---|---|
| The speed functions | track/streets.rs:15-110 (owner); `town_outline` 189 through `brt_in_town` |
| `Pace` and the trip | track/bus.rs:1532-1735; `run_profile` 1779-1797 |
| `Pace` built for a line | service/build.rs:658; wasm/bus.rs:640 (the quote, gets the type); world/load.rs:1060 and bus/lanes.rs:75 (place only, no speed: no change) |
| BRT's town | bus/lanes.rs:82; bus.rs `town_m` |
| Route tool and busway range | wasm/bus.rs:78-86; map/busSpeeds.ts:13, 28 (no change) |
| Modes window figures | app_tables.rs:28-44 `bus_figures`; modeFigures.ts:62-67, 157 |
| A stranger's bus minutes | demand/kernel/effective_table.rs:92. Its home street is at the floor of 25, so the table comes out the same |
| Average speed | ui/inspector/schedule.tsx:624; ui/inspector/BusInspector.tsx:538 |
| Wiki and docs | wiki/buses.md:7; wiki/brt.md:5, 13 (still true); docs/track-and-service.md:3695-3713, 3744, 3805-3806 |
| Comments only | map/busDraw.ts:94; map/townArea.ts:1; map/roadGraph.ts:184 |

## Deletes
- Landing 6: `BUS_SHARE`, `bus_kmh`, `bus_kmh_at`, `bus_fast_kmh`, `bus_trunk_kmh`, `bus_open_road_kmh` (its busway use moves into `busway_kmh`), `car_main_kmh`, `CAR_LOCAL_M`, `CAR_END_M`, `BUS_STOP_LOCAL_M`, `CAR_TRUNK_KMH` in `streets.rs`; `street_bus_kmh_at`, `main_bus_kmh_at` and `hop_time`'s two line-end arguments in `bus.rs`.
- Landing 10: `modesSheet.speedTip`.

## What the player will see
Bus lines outside town get faster on streets, and slower on empty roads where they ran up to 94. Trip times follow on load, riders and fares at the first solve. **A player's own game pays for the extra buses its lines now need when it is opened**, with T-8016's notice (`buy_missing`); sandbox and shared maps pay nothing. So no later edit looks dear. Most lines need none; the worst needs a quarter more, at $0.6M a bus. **Not asked for:** nothing. Old saves: nothing stored changes. Highway marks can't be added on load, since they come from the map tiles along the route; redrawing a line adds them.

## Edit time and derived state
`Pace` samples the same steps; each hop does one pass where it did up to three. Derived state: none. Goals: none further away.

## Production files
- `trainworld/sim/src/track/streets.rs#*`, `trainworld/sim/src/track/bus.rs#BusSize#Pace#road_speeds#street_bus_kmh_at#main_bus_kmh_at#run_profile`, `trainworld/sim/src/track/wasm/bus.rs#bus_quote#bus_minutes` (`bus_minutes` new), `trainworld/sim/src/track/service/build.rs#build_bus`
- `trainworld/sim/src/app_tables.rs#bus_figures`, `trainworld/sim/src/demand/kernel/effective_table.rs#*`, `trainworld/app/src/game/trackSpecs.ts#*` (generated), `trainworld/app/src/game/modeFigures.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`, `trainworld/app/src/workers/clockQueries.ts#*`, `trainworld/app/src/workers/clockClient.ts#PANEL_READS`, `trainworld/app/src/ui/inspector/schedule.tsx#AverageSpeed`, `trainworld/app/src/ui/inspector/BusInspector.tsx#*`
- `trainworld/app/src/map/busDraw.ts#*`, `trainworld/app/src/map/townArea.ts#*` (comments), `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/app/src/i18n/messages/ar.json`, `trainworld/app/src/i18n/messages/ca.json`, `trainworld/app/src/i18n/messages/de.json`, `trainworld/app/src/i18n/messages/es.json`, `trainworld/app/src/i18n/messages/fr.json`, `trainworld/app/src/i18n/messages/id.json`, `trainworld/app/src/i18n/messages/it.json`, `trainworld/app/src/i18n/messages/ja.json`, `trainworld/app/src/i18n/messages/ko.json`, `trainworld/app/src/i18n/messages/pl.json`, `trainworld/app/src/i18n/messages/pt.json`, `trainworld/app/src/i18n/messages/ru.json`, `trainworld/app/src/i18n/messages/tr.json`, `trainworld/app/src/i18n/messages/zh-Hans.json`, `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`, `trainworld/app/src/i18n/sources/ca.json`, `trainworld/app/src/i18n/sources/de.json`, `trainworld/app/src/i18n/sources/es.json`, `trainworld/app/src/i18n/sources/fr.json`, `trainworld/app/src/i18n/sources/id.json`, `trainworld/app/src/i18n/sources/it.json`, `trainworld/app/src/i18n/sources/ja.json`, `trainworld/app/src/i18n/sources/ko.json`, `trainworld/app/src/i18n/sources/pl.json`, `trainworld/app/src/i18n/sources/pt.json`, `trainworld/app/src/i18n/sources/ru.json`, `trainworld/app/src/i18n/sources/tr.json`, `trainworld/app/src/i18n/sources/zh-Hans.json`, `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/docs/track-and-service.md` (6.7 Run, Money, Busways), `trainworld/docs/ui-inspectors.md`, `trainworld/wiki/buses.md`, `trainworld/wiki/brt.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: `trainworld/sim/src/track/bus/tests.rs`, `trainworld/sim/src/track/streets/tests.rs`, `trainworld/sim/src/track/wasm/bus_tests.rs`

## Tests and done
No new track test function. Changed expected results, approved here, each with the new rule's figure worked out by hand in the test:
- `bus/tests.rs`: `a_hop_is_the_cars_time_at_its_share_plus_the_stop`, `a_trunk_road_runs_at_highway_speed_even_on_a_short_hop`, `a_hop_takes_the_time_of_the_streets_it_crosses`, `a_trunk_road_is_capped_at_its_share_over_the_street_speed_and_brt_keeps_its_floor` (names follow the rule). Two cases of T-8595 go in here: 40 km of dense street runs at 25 however far the stops are, and a marked highway keeps its speed.
- `streets/tests.rs`: the first three functions, and the last line of `the_car_speed_is_demands` (it pins two deleted constants; the rest stays).
- `wasm/bus_tests.rs`: `a_bus_in_dense_streets_runs_slower_and_needs_more_buses` (548), `a_brt_line_runs_at_its_floor_is_paid_for_saved_and_undone` (799, 814), and the two busway tests (1225, 1293), where a Standard bus now tops out at 70.
- `trackSpecs.ts` written again: the four rows of `BUS_FIGURES` (T-8318 adds the double decker's) and `topKmh` in `BUS_TYPES`. `effectiveTable.ts` must not change.

Commands, landing 6: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bus` while working, `test --demand streets`, `test write_track_specs --ignored`, `test --full` once at the end, `wasm`, typecheck; `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `big`, no worse than master in the same run; `node trainworld/checks/gates.mjs --change feature`.
Landing 10: `wasm`, typecheck, `node trainworld/checks/i18n.mjs`, one game run on `artifacts/trainworld/perfbench/saves/sao-paulo-buses-day207.save` with a picture of the hover on the first line whose `bus_minutes` has highway time. The busway line is a case in `a_busway_costs_runs_buses_at_its_speed_and_saves`, where the four add up to the one-way time. If two runs don't show a highway line, stop and report.
Landing 6's figure diff moves bus lines and riders near them, nothing else. Landing 10's is empty.

## Existing games (632 lines of 12 saves, door to door)

| | Over 5% slower | Over 5% faster | Worst |
|---|---|---|---|
| Against master | 19 (17 in Belgrade) | 55 | 83 to 103 minutes |
| Against the released 0.5.2.1 | 3 | 75 | 13% |

All lines together: 0.6% less time. Streets up to 60 would spare all but 3 lines but speed up 210; she chose 50. Riders and money are measured once, after landing 10 (`bus-update-plan.md` section 3).

VERDICT: simplest
