# T-8072 plan: a tram's share of a train stands in one place

Written 12-28 by reading master b11793f8c and tree t7795. Nothing was run.

**Proposal: build, after t7795 lands.** Nothing a player sees, no new text, no track rule. It is worth landing before 0.6: see "Saved trip counts".

## Cause
The tram's 0.75 stands twice: `TRAM.riders_scale` in track/params.rs (which the app reads as `TRAIN_TYPES.tram.ridersScale`) and `TRAM_CARS` in demand/network.rs. So the app has a second function, `demandCars`, whose only job is to leave a tram's cars whole, because the trip model takes the share itself.

`TRAM_CARS` has a second use the task's context doesn't name: `Network::bus_line` calls a line a bus line when its vehicle holds less than a tram section. The trip model is built without the track model (Cargo.toml: `--no-default-features --features demand`), so it can't read the tram's row for that.

## The rule
**The cars a line sends to the trip model are already in ordinary train cars, by the riders they hold. The trip model never scales them.**

And a bus line is recognised by the buses: its vehicle holds no more than the largest bus (`BUS_SIZE_CARS`, half a car). Then 0.75 is nowhere in demand.
- Same answer for everything that runs today: buses are 7/24 and 0.5 of a car. The smallest others are one tram section (0.75) and a one-car train (0.875). Both 0.5 and 0.75 are exact in f32.
- It also mends one coming case. A one-car Maglev (T-7999, 0.625 of a car) would have counted as a bus under the old test.
- It doesn't mend cable cars: a cabin is 10/240 of a car, so it still reads as a bus. That is a decision for T-7883 stage 5 (trip model). Leave it.

## Changes
- **demand/api/service.rs**: `Service::build`'s `cars` is a plain copy. The comment on `NetIn::tram` loses the share and "boarding with no penalty": the flag only marks a station that only tram lines serve as a tram stop. (The stairs of a stop at grade are `NetIn::street`'s.)
- **demand/network.rs**: delete `TRAM_CARS`. `bus_line` compares with the largest of `BUS_SIZE_CARS`. Its comment follows.
- **demand/api.rs**: the import.
- **track/params.rs** `TrainSpec`: the comment on `riders_scale` drops "Demand applies TRAM_CARS independently." The share is applied once, before the cars are sent.
- **bin/frontier.rs** `snapshot`: a rail line's cars times its type's `riders_scale` (a study tool, it would otherwise lose the share).
- **app game/boarding.ts**: delete `demandCars`. **workers/clockDemand.ts** calls `accountCars`.
- **docs**: demand-kernel.md (bus line's definition), track-and-service.md (the two lines that say demand counts a tram car as 0.75, and that a bus holds less than a tram section).

## Readers
```
TRAM_CARS     demand/network.rs:174, demand/api.rs:26, demand/api/service.rs:289 :418, track/params.rs (comment, TrainSpec)
              tests: demand/api/tests.rs:1360, track/wasm/tests/fleet_tests.rs:550
bus_line()    kernel/assign.rs:705, kernel/search.rs:379, kernel/subzones.rs:139, network.rs:181 (unchanged, same answer)
demandCars    workers/clockDemand.ts:8 :555, game/demandCars.test.ts
accountCars   game/vehicle.ts:30, map/networkLines.ts:828, map/trackHover.ts:114, ui/inspector/LineInspector.tsx:412 :535 (unchanged)
svc.cars      demand/api/pass.rs:33 :34 (the only use of the value: rated and crush riders)
NetIn.tram    demand/api/service.rs:401 st_tram, bin/frontier.rs:330 (unchanged)
```
The owner of the number is `TRAM.riders_scale` in params.rs.

## Saved trip counts
The key of a stored trip count holds each line's cars (`demandCache.ts` lines, `demandClusters.ts` hashes). A game with a tram therefore calculates its trips again, once, the first time it opens, and gets the same figures. T-7795 already does that to every game with a Train line, so landing this before 0.6 costs players nothing extra. After 0.6 it would cost one more calculation.

## Tests
No new test. Changed setups, with the same expected results:
- `demand/api/tram_tests.rs` (four `with_line(.., 2.0)` for a tram) and the load test's `2.0`: send 1.5, still expect 1.5. `tram_sections_are_three_quarters_of_a_car` keeps its second half only (a stop shared with a metro is not tram-only) and is renamed for it.
- `demand/intercity/tests.rs:2940`: the first line sends 3 cars, still expects 3.
- `demand/api/tests.rs:1360`: cars come through as sent.
- `fleet_tests.rs`: the assert that the two numbers agree goes.
- `everyday_trips_see_the_tram_lines_as_commutes_do` ends by checking that the flag changes riders. Its cars were part of that difference: with 1.5 sent both ways only the tram-stop slots differ. If the riders come out equal, drop that last comparison (the asserts above it hold the claim) and say so. The market test of the same shape (tests.rs:2913) too.
- `game/demandCars.test.ts` is deleted; `buses.test.ts` already checks a two-section tram is 1.5.

## Proof
- `agent_cargo.py test --demand` on the changed modules, then `--full` once; typecheck; `node trainworld/checks/ts-test.mjs`; gates.
- The trip figures need no run of their own: `svc.cars` is the same number before and after, which the tests above check.

## Not here
`pack_save_net` (demand/network.rs) gives the figures tool raw cars for every kind of train. Since the new rules a Train car takes 0.9375 and High speed and Intercity 0.875, so `agent_cargo.py figures` judges changes with trains 7 to 14% roomier than the game's, and a tram a third roomier. One line (`LineSvc::car_crush` over a car's crush), but it moves the tool's figures, so it should land alone. Worth a small tooling task.

## Edit time and derived state
Edit time: no change. Derived state: none.

## Deletes
symbols: TRAM_CARS, demandCars
files: trainworld/app/src/game/demandCars.test.ts

## Production files
- `trainworld/sim/src/demand/api.rs#use`
- `trainworld/sim/src/demand/api/service.rs#NetIn#build`
- `trainworld/sim/src/demand/network.rs#TRAM_CARS#bus_line`
- `trainworld/sim/src/track/params.rs#TrainSpec`
- `trainworld/sim/src/bin/frontier.rs#snapshot`
- `trainworld/sim/src/demand/api/tests.rs#*`
- `trainworld/sim/src/demand/api/tram_tests.rs#*`
- `trainworld/sim/src/demand/intercity/tests.rs#*`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#t7691_type_rows_hold_todays_values`
- `trainworld/app/src/game/boarding.ts#demandCars`
- `trainworld/app/src/game/demandCars.test.ts#*` (deleted)
- `trainworld/app/src/workers/clockDemand.ts#buildSnapshot#use`
- `trainworld/docs/demand-kernel.md`
- `trainworld/docs/track-and-service.md`

## Waits for
t7795: it edits params.rs, `TRAM_CARS`'s comment, demandCars.test.ts, fleet_tests.rs and track-and-service.md. Before T-7999 if possible (the one-car Maglev above). No overlap with t7781, t7302c or t6906.

## Estimate
30 minutes, Sonnet: every place is listed and the expected numbers are known.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
