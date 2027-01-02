# Seats in each vehicle's own row (landing 9a of the bus update, before the coach)

Planned 2027-01-01 against master f90e6e575, by reading; nothing built. Needs T-8318 (the table of bus types) and T-8778 (same demand tests) on master, and the round with `boardstop`. Split from `T-8319-plan.md`, whose check is `T-8319-check.md`; its fixes are in.
**Simpler than the version that was checked:** one new number a vehicle, its seats, in place of seats and 100% load. The 100% load follows from it.

## Model
**Invariant: a vehicle's row may say how many it seats; one that doesn't seats a train car's share. Where everyone sits, its 100% load is its limit, and crowding adds only a wait for room.**

- Today every vehicle seats 44 of 240 by share, and the cable car is an exception by name in six places. A coach would be a second exception in each.
- **The column:** `seats: Option<f64>`, a car, on `TrainSpec` (10 for the cabin, nothing for the rest) and in `BusSize::spec()` (86 for the double decker, nothing for Standard and Articulated).
- **One function in `sim/src/shared/mod.rs`, `room(crush, seats)`**, gives seats, rated and crush: seats as given or the share; rated is crush where seats reach it, else the share of 160 in 240. The service and demand call it. `vehicleRoom` in `boarding.ts` is its twin on the page, from the generated table.
- **The service** carries `car_rated` beside `car_crush`, set where that is set. `LineSvc::rated()` reads it.
- **Demand:** the network sent to it gets one list, `seats`, a number a line, 0 for a car's share, left out where all are 0 (as `kind` is). `period_net` works a line with 0 out from `cars` as it does today, to the bit, and passes any other to `room`.
- **Crowding** is skipped where a line's `seats >= crush`, in place of the cable car's name. Not "rated equals crush": a test network with no rated list falls back to crush there.
- Nothing simpler: a yes or no would leave the double decker at 24 seats of its real 86.
- Demand rows: none changed (M134, M135 and M137 already say this). Track rule rows: 0 added, 0 removed.

## The map's load bar
`TRAIN_VS` needs the seats and the 100% load. `VEHICLE_SIZE` goes from 4 to 8, two texels a line (`2 * line` and `2 * line + 1` through `tc`): length, count, kind, 0, then seats, rated, crush, 0 for the whole vehicle. `setVehicle` takes `vehicleRoom`'s three in place of the capacity.
In the fill formula `cabin ?` becomes `seats >= crush ?` with the same `aboard / crush`, so a vehicle where everyone sits fills evenly and turns red when full.

## Readers (grep on master f90e6e575)

| Thing | Where |
|---|---|
| Seats and rated in demand | demand/api/pass.rs:55-65 (by name); demand/kernel/assign.rs:731-743 (by name); demand/network.rs:141, 219 (no change); demand/kernel/effective_table.rs:54-58, 110-115 (three numbers already: no change) |
| The network's list | demand/api/service.rs `NetIn`, its `check` (one a line), and `same_layout` at 506, which must compare it; demand/network.rs:751-766 and its test at 829; workers/demandPack.ts:99-122; demandClusters.ts `SLICED` and `optParts`; demandWorkerTools.ts:81; demandProtocol.ts:127 |
| A line's `cars` on the way there; `seats` goes beside it, absent for a car's share | workers/clockDemand.ts:570; protocolDemand.ts:92; demandClientCores.ts:166, 413; demandCache.ts:158; demandLodState.ts:321 and demandSteps.ts:53 (compare both); demandClientPublish.ts:262 (copies both) |
| Rated in the service | track/service.rs:221, 257, 459-469 (by name); track/service/build.rs:587, 742, 797 (set), 817, 830 (compare) |
| A crowded stretch's mark on the map | track/boarding/hour.rs:193 (by name): where `rated() >= crush()` it starts at `(crush - 0.5) / rated`, which is the cabin's 0.95 |
| The app | game/boarding.ts:231-259 (by name); game/modeFigures.ts:50, 65; map/networkTypes.ts:16-25; map/networkLines.ts:775-779; map/renderer.ts:860; map/rendererShaders.ts:843-845, 1002-1004 (by name); map/logoNetwork.ts:281 |
| Through `vehicleRoom`, no change | TrainInspector.tsx:129; LineInspector.tsx:417, 540; CrowdingPanel.tsx:519; schedule.tsx:661; networkTips.ts:103; trackHover.ts:148 |

**Left by name, on purpose:** `today.ts:170`. It only decides when the tutorial's "short stretch" hint shows, and `crowdIn` gets the kind of vehicle and not its room; passing that through its callers isn't worth a hint. So a coach never shows that hint.

## Deletes
The cable car by name in `period_net`, `crowd_factors`, `LineSvc::rated`, `hour.rs` `line_hour`, `vehicleRoom` and the fill formula.

## What the player will see
Double deckers feel less crowded (crowding starts at 86 riders, was 74) and their panel gives their real seats. Cable cars, trains, trams, boats and the other buses: nothing, to the bit. No string, no changelog item (double deckers come out in the same update). **Not asked for:** nothing.

## Edit time and derived state
One more number a line when a network isn't all ordinary, one more texel a line. No new scan. Derived state: none. Goals: none further away. Old saves: nothing to convert.

## Production files
- `trainworld/app/src/game/demand.ts#LineDemand` (`seats`, found by the plan check). The check's other two fixes, notes/T-8779-check.md point 6, belong to this plan: `slicedOf`'s default for `seats` is 0, and seats against crush load is compared in f32 with a small margin.
- `trainworld/sim/src/shared/mod.rs#room` (new), `trainworld/sim/src/track/bus.rs#BusSize`, `trainworld/sim/src/track/params.rs#*`, `trainworld/sim/src/track/service.rs#LineSvc#rated`, `trainworld/sim/src/track/service/build.rs#*`, `trainworld/sim/src/track/boarding/hour.rs#line_hour`, `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/demand/api/pass.rs#period_net`, `trainworld/sim/src/demand/api/service.rs#*`, `trainworld/sim/src/demand/kernel/assign.rs#crowd_factors`, `trainworld/sim/src/demand/network.rs#GameNet#*`
- `trainworld/app/src/game/trackSpecs.ts#*` (generated), `trainworld/app/src/game/boarding.ts#*`, `trainworld/app/src/game/buses.ts#*`, `trainworld/app/src/game/modeFigures.ts#*`
- `trainworld/app/src/map/networkTypes.ts#VEHICLE_SIZE#setVehicle`, `trainworld/app/src/map/networkLines.ts#*`, `trainworld/app/src/map/logoNetwork.ts#*`, `trainworld/app/src/map/rendererShaders.ts#TRAIN_VS`, `trainworld/app/src/map/renderer.ts#*`
- `trainworld/app/src/workers/clockDemand.ts#*`, `trainworld/app/src/workers/protocolDemand.ts#*`, `trainworld/app/src/workers/demandProtocol.ts#*`, `trainworld/app/src/workers/demandPack.ts#*`, `trainworld/app/src/workers/demandClusters.ts#SLICED#optParts`, `trainworld/app/src/workers/demandWorkerTools.ts#*`, `trainworld/app/src/workers/demandCache.ts#*`, `trainworld/app/src/workers/demandClientCores.ts#*`, `trainworld/app/src/workers/demandClientPublish.ts#*`, `trainworld/app/src/workers/demandLodState.ts#*`, `trainworld/app/src/workers/demandSteps.ts#*`
- `trainworld/docs/track-and-service.md` (6.7 Riders)
- Tests: `trainworld/sim/src/demand/api/tests.rs`, `trainworld/sim/src/demand/kernel/tests.rs`, `trainworld/sim/src/track/boarding/tests.rs`, `trainworld/app/src/game/buses.test.ts`, `trainworld/app/src/game/boarding.test.ts`, `trainworld/app/src/map/networkEval.test.ts`

## Tests and done
No new track test function. Changed, approved here: `a_boat_is_two_cars_and_no_bus` gives the cable car `seats: [0, 10]` in the call, same answers; the list test in `network.rs` gets the name; `boarding/tests.rs:1355` sets `car_rated = 10` beside `car_crush`; `buses.test.ts` reads `vehicleRoom` in place of `capacity` and adds the double decker's 86 seats; `networkEval.test.ts` passes the new arguments.
One new demand test, citing M134, M135 and M137: a full vehicle with a seat for everyone adds no crowding, and a double decker's starts at 86 riders. `crowding_starts_near_full`, `a_cabin_every_twelve_seconds` and `effectiveTable.ts` stay as they are. Stop and report if another fails that passes on master in the same run.
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand crowd` while working, then `test bus`; `test write_track_specs --ignored`; `test --full` once at the end; `wasm`; typecheck; `node trainworld/checks/gates.mjs --change refactor`.
One game run with a cable car, a train and a double decker carrying riders: load bars beside master's, the first two the same. If two runs don't show a loaded cable car, stop and report. The figure diff must be empty on both players' saves.

## Estimate
75 minutes, Astra.

VERDICT: simplest
