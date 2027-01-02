# T-8319 plan: coaches, and how many sit as part of each vehicle's row

Planned 2027-01-01 against master a9fe873df, by reading; nothing built. Landings 9a and 9b of `bus-update-plan.md`. **9a needs only T-8318 on master; 9b needs 9a and the speed rule (T-8317, landing 6).**
Figures: the design page Anita called "ok in general" on 12-31. Tuned after she has played.

| | Full | 100% load | Seats | Each stop costs | Price | Running, a km | Top speed | Length |
|---|---|---|---|---|---|---|---|---|
| **Coach** | **55** | 55 | **55** | **60 s, 52 standing** | **$0.7M** | **$6** | **100 km/h** | 12 m |
| Double decker (T-8318) | 130 | 87 | **86**, 24 until 9a | as is | as is | as is | 70 | 13 m |
| Standard, Articulated | 70, 120 | 47, 80 | 13, 22 by a train car's share, as today | as is | as is | as is | 70 | as is |

A coach pays on a highway line with stops more than about 2 km apart and up to roughly 300 riders an hour; on town streets a city bus always beats it. That is the design, not a fault to fix.

## Model
**Invariant: how many a vehicle seats, how many it holds at 100% and how many at most are three numbers of its own row. Nothing works them out from what kind of vehicle it is.**

- Today every vehicle seats 44 of 240 by share, and the cable car is an exception by name in six places. A coach would be a second exception in each.
- **Buses:** `BusSize::spec()` (from T-8318) gets `seats` and `rated` beside the riders at crush. Standard's and Articulated's are written as today's shares, to the bit.
- **Trains, trams, boats, cabins:** `TrainSpec` gets one yes or no column, `all_seated`, true for the cabin only. `TrainType::room()` gives the three numbers from it and `riders_scale`.
- **The service** carries `car_rated` beside `car_crush`; `LineSvc::rated()` reads it and stops asking for a cabin.
- **Demand:** the network sent to it gets two lists, `seats` and `rated`, one number a line, beside `cars`. `demandPack.ts` fills both for every line or for none: none where every line has a car's shares, as `kind` is left out where every line is a train. `period_net` reads them and stops asking for a cable car.
- **Crowding costs nothing where nobody can stand**, that is where `rated` equals `crush`. That replaces the cable car's name in `crowd_factors`. A full coach makes people wait for the next, as a full cabin does.
- Nothing simpler: working seats out in demand from the bus type would put the table in two programs. Sending only a yes or no would leave the double decker at 24 seats of its real 86.
- **Demand row M134** becomes, 24 words: "A cable car cabin seats ten and a coach 55, each its rated load and limit, so crowding adds only a wait for room." M137 stands. Track rule rows: 0 added, 0 removed.

## Landing 9a: seats in the row (75 minutes, Astra)
No coach yet. Cable cars, trains, trams, boats, Standard and Articulated buses give the same figures to the bit. Only lines with double deckers change: crowding starts at 86 riders in place of 74.
The app's `vehicleRoom` reads the three numbers from the generated table, and its cabin branch goes. The load bar inside each drawn vehicle (`TRAIN_VS`) needs the seats and the 100% load: `VEHICLE_SIZE` goes from 4 to 8, two texels a line (`2 * line` and `2 * line + 1` through `tc`), the second holding seats, rated, crush and 0 in place of `held`. And `cabin ?` in the fill formula goes, since seats, rated and crush are then equal there.
`CABIN_FULL_SHARE` in `today.ts` goes by "nobody can stand" in place of the vehicle's name, so a coach is red only when full.

## Landing 9b: the coach (60 minutes, Neon; the double decker is the pattern)
`BusSize::Coach`, code 3, with its row and its fleet, number 13 and the fourteenth in all (T-8318's is 12). Everything that lists bus types reads the table after T-8318, so the rest is: a fourth picture in the Bus row, a Coach row in the Modes window with its own stop and speed figures in `BUS_FIGURES`, the money header's `fleetBusCoach`, and `sim/save-levels/T-8319.level` so a game without coaches refuses the save in place of reading Standard.

## Readers (grep on master a9fe873df)

| Thing | Where |
|---|---|
| Seats and rated in demand | demand/api/pass.rs:55-65 (by name); demand/kernel/assign.rs:731-743 (by name); demand/network.rs:141, 219, 449; demand/kernel/effective_table.rs:54-58, 110-115 (passes three numbers already); demand/mem.rs:40 |
| The network's lists | demand/api/service.rs:283-360 `NetIn`; demand/network.rs:751-766 and its test at 829; workers/demandPack.ts:99-122; workers/demandClusters.ts `SLICED`; workers/demandWorkerTools.ts:81; workers/demandProtocol.ts:69, 127 |
| A line's `cars` on the way there | workers/clockDemand.ts:570; workers/protocolDemand.ts:92; workers/demandClientCores.ts:166, 413; workers/demandCache.ts:158; workers/demandLodState.ts:321 and workers/demandSteps.ts:53 (compare it); workers/demandClientPublish.ts:262 (copies it) |
| Rated in the service | track/service.rs:221, 459-469 (by name); track/service/build.rs:587, 742, 797, 817, 830; track/boarding.rs:1006, 1244; track/boarding/day.rs:104, 145; track/boarding/hour.rs:105; track/wasm/crowding.rs:29 (all through `rated()`, no change) |
| The app | game/boarding.ts:231-259 (by name); game/modeFigures.ts:50, 65; game/today.ts:170 (by name); map/networkTypes.ts:16-25; map/networkLines.ts:775-779; map/renderer.ts:860; map/rendererShaders.ts:843-845, 1002-1004 (by name); map/logoNetwork.ts:281 |
| Shown with `vehicleRoom` | ui/inspector/TrainInspector.tsx:129; LineInspector.tsx:417, 540; CrowdingPanel.tsx:519; schedule.tsx:661; map/networkTips.ts:103; map/trackHover.ts:148: no change |

## Deletes
- The cable car by name in `period_net`, `crowd_factors`, `LineSvc::rated`, `vehicleRoom` and the fill formula; `CABIN_FULL_SHARE`'s test for a cabin.
- `SEATS_PER_CAR` and `RATED_PER_CAR` in `boarding.ts`, which copy the sim's, if nothing but `capacity` reads them by then.

## What the player will see
9a: a double decker feels less crowded; its panel gives its real seats. 9b: a fourth bus on the Bus row, in the Modes window and on the Money tab.
Strings, new (9b): "Coach"; its hover is T-8318's, "{riders} riders" and "Stops for {dwell} s", plus "Everyone sits" and "Up to {speed}"; "Coaches" (Vehicles list); "A coach costs {price}. Running one costs {rule}."; "Coaches cost {rule}".
Changelog, 9b: "added coaches: up to 100 km/h, a seat for everyone, and a minute at each stop". Show Anita one picture of the row: the coach is a new drawing.
**Not asked for:** nothing. Left out: nicer seats as a reason to ride, since a minute in any bus counts the same.

## Edit time and derived state
Two more numbers a line each time the network is sent, and one more texel a line. No new scan. Derived state: none. Goals: none further away. Old saves: nothing to convert.

## Production files
- `trainworld/sim/src/track/bus.rs#BusSize`, `trainworld/sim/src/track/params.rs#TrainSpec#CABIN#*`, `trainworld/sim/src/track/service.rs#LineSvc#rated`, `trainworld/sim/src/track/service/build.rs#*`, `trainworld/sim/src/track/wasm/money.rs#FLEET_ROWS`, `trainworld/sim/src/app_tables.rs#*`, `trainworld/sim/save-levels/T-8319.level` (new)
- `trainworld/sim/src/demand/api/pass.rs#period_net`, `trainworld/sim/src/demand/api/service.rs#NetIn#*`, `trainworld/sim/src/demand/kernel/assign.rs#crowd_factors`, `trainworld/sim/src/demand/network.rs#RealNet#*`
- `trainworld/app/src/game/trackSpecs.ts#*` (generated), `trainworld/app/src/game/boarding.ts#*`, `trainworld/app/src/game/buses.ts#*`, `trainworld/app/src/game/fleets.ts#*`, `trainworld/app/src/game/modeFigures.ts#*`, `trainworld/app/src/game/today.ts#*`
- `trainworld/app/src/map/networkTypes.ts#VEHICLE_SIZE#setVehicle`, `trainworld/app/src/map/networkLines.ts#*`, `trainworld/app/src/map/logoNetwork.ts#*`, `trainworld/app/src/map/rendererShaders.ts#TRAIN_VS`, `trainworld/app/src/map/renderer.ts#*`, `trainworld/app/src/map/icons.tsx#Icon`
- `trainworld/app/src/workers/clockDemand.ts#*`, `trainworld/app/src/workers/protocolDemand.ts#*`, `trainworld/app/src/workers/demandProtocol.ts#*`, `trainworld/app/src/workers/demandPack.ts#*`, `trainworld/app/src/workers/demandClusters.ts#SLICED`, `trainworld/app/src/workers/demandWorkerTools.ts#*`, `trainworld/app/src/workers/demandCache.ts#*`, `trainworld/app/src/workers/demandClientCores.ts#*`, `trainworld/app/src/workers/demandClientPublish.ts#*`, `trainworld/app/src/workers/demandLodState.ts#*`, `trainworld/app/src/workers/demandSteps.ts#*`
- `trainworld/app/src/workers/saveFile.ts#FLEET_FIELDS`, `trainworld/app/src/workers/protocolState.ts#MoneyState`, `trainworld/app/src/ui/MoneyTab.tsx#*`, `trainworld/app/src/ui/inspector/BusInspector.tsx#BusSizeRow`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/demand-rules.md` (M134), `trainworld/docs/track-and-service.md` (6.7 Riders, Run, Money, the `LBZ1` line), `trainworld/docs/ui-inspectors.md`, `trainworld/wiki/buses.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: `trainworld/sim/src/demand/api/tests.rs`, `trainworld/sim/src/demand/kernel/tests.rs`, `trainworld/sim/src/demand/network.rs`, `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`, `trainworld/app/src/game/buses.test.ts`, `trainworld/app/src/game/boarding.test.ts`, `trainworld/app/src/map/networkEval.test.ts`

## Tests and done
No new track test function. Changed expected results, approved here:
- 9a: `a_boat_is_two_cars_and_no_bus` gives the cable car its `seats` and `rated` in the call, same answers; the list test in `network.rs` gets the two names. One new demand test, citing M134, M135 and M137: a vehicle with a seat for everyone adds no crowding when full, and a double decker's starts at 86 riders. `a_cabin_every_twelve_seconds` and `effectiveTable.ts` stay as they are.
- 9b: `articulated_buses_carry_buy_run_save_and_undo` runs over the coach too, and the size it refuses becomes 4. `t7299_owned_fleets_replace_all_counts` holds 14. `buses.test.ts` adds 55 and 55.

Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand crowd`, then `test bus`; `test write_track_specs --ignored`; `test --full` once at the end; `wasm`; typecheck; `node trainworld/checks/i18n.mjs`; `node trainworld/checks/gates.mjs --change refactor` for 9a, `--change feature` for 9b.
One game run each: 9a a cable car, a train and a double decker with riders, load colors beside master's; 9b a coach line on a highway, its average speed, and pictures of the row and the Modes window.
9a's figure diff must be empty on both players' saves, which have no double deckers. 9b's too.

VERDICT: simplest
