# T-7595: a tram section holds the same number of riders everywhere

Landing 2 of the new modes plan (notes/T-7581-plan.md). Starts once T-7694 (the switch) and T-7692 are in: it adds one field to T-7694's rows and stands
beside T-7692's `Motion` in `LineSvc`. Written 12-26 by reading; nothing was run.

**The rule:** a line's vehicle holds its type's share of a car, for the riders who choose a route and for the trains they board.

Today a tram section holds 120 riders (180 at crush) when riders choose a route, and 160 (240) when they board and in every load bar. So a tram can look a quarter
emptier than riders treat it, and leaves nobody behind until it is a third over. The sheet's number, 120 / 180, is the trip model's (Anita accepted the table 12-24).
It changes games people have, so it is under the switch: today's rules keep both numbers, the next rules have one.

## Steps

1. **params.rs**: `TrainSpec` gets `account_scale: f64`, "The share of a car's riders one of its cars takes in the boarding account; the same as
   `riders_scale` but for today's tram". 1.0 in every row of today's; the next set's tram row is `account_scale: 0.75`. `app_tables.rs` writes it as `accountScale`, so
   `NEXT_CHANGES` carries it. T-7795 (delete the switch) deletes the field and reads `riders_scale` in its place: one line added to its plan's list, in the report.
2. **service.rs**: `LineSvc` gets `car_crush: f64`, the riders one car takes at crush, set in service/build.rs where a rail line's type is read
   (`CRUSH_PER_CAR * spec.account_scale`). `crush()`'s rail arm is `car_crush * cars`. `same_build`'s pattern (service/build.rs:751) names every field: compare it there. A `LineSvc::default()` has 0 there, and `crush()` must not answer 0: give the field a car's crush as its default.
   **A kept account must notice the change**: `Boarding::key` (boarding.rs:717) hashes `cars` and not `crush()`, so add `h.f(ls.crush())`. The other keys have it. `rated()` follows it. The boarding account asks only these two
   (boarding.rs:1170, :1245, :1338, :1743; boarding/day.rs:104, :126, :190; wasm/crowding.rs:29), and its kept days are keyed by both.
3. **game/boarding.ts**: `accountCars(line)`: a rail line's cars times its type's `accountScale`, a bus's or boat's as `vehicleCarCapacity`. `vehicleCars` (game/vehicle.ts) calls it, so
   the train panel, schedule, crowding panel and network hovers follow. Three places work it out themselves and change to it: map/networkLines.ts:952 (the trains' fill on
   the map; pass `tram` and `fast`), ui/inspector/LineInspector.tsx:410 (the length hover's riders), map/trackHover.ts:114 (a stretch's load; `stretchLoad`'s `cars`).
   Only rail lines reach trackHover.ts:114 (a bus or ferry line's hover is `busLineTip`, which has no average load). The length hover passes the cars being picked (`{ ...st, cars }`).

**Left as it is, on purpose:** the trip model's side. The app sends whole cars and `demand/api/service.rs:399` takes `TRAM_CARS` of them. Sending scaled cars would change
the key of every kept answer with a tram in it (workers/demandCache.ts:158) and make those saves work out their trips again, for no gain. Landing 4 sends the type and moves it.
`fleet_tests.rs:433` already holds `TRAM_CARS` equal to the tram's `riders_scale`.

## What the player will see

Before 0.6: nothing. Under `?channel=next`: tram load bars and percents a third higher, "full at" 180 a section in place of 240, and riders left behind by crowded trams.
No new string: the hovers' numbers change.

## Goals and limits

No goal gets less true. No limit is loosened: a tram takes fewer riders. Track rules: none.

## Edit time and derived state

One multiplication when a line is built. No scan. Derived state: `car_crush`, set with the line's other figures at every build.

## Tests

- **`t7595_a_tram_section_boards_180`** (boarding/tests.rs, comment citing docs/track-and-service.md "Trains and lines"): one tram line of 2 sections and one train of 2 cars. T-7694 has only `live_rules_for_test()`: add its twin, `next_rules_for_test()`, in params.rs. Under today's rules both
  take 480; under the next (T-7694's guard) the tram 360, the train 480, and `rated()` two thirds of each. With 400 waiting for one tram, the next rules leave 40.
- In `fleet_tests.rs`'s table of rows: the new column, today's 1.0 for all, next's tram 0.75 and equal to its `riders_scale`.
- `buses.test.ts` or beside it: `accountCars` for a tram of 2 is 2 under today's and 1.5 under next's; bus and boat unchanged.
- No expected result changes under today's rules. Under `--next`, tests that load trams may: list them, change none, and ask.

Run: `agent_cargo.py test --full`, then the same once with `--next`; `agent_cargo.py test write_track_specs --ignored` (writes trackSpecs.ts); `agent_cargo.py wasm`;
`npm run test:ts --prefix trainworld/app src/game/buses.test.ts` (today's rules first in it: setting `next` changes the rows for good); typecheck; one game run on `?channel=next` with a tram line, its train panel and the
map's fill read at the same moment. No figure diff under today's rules beyond the landing's own (it must be zero).

**Done when** today's rules give today's figures to the last rider, and under the next rules the trip model, the boarding account and the bars all say 120 and 180.

## Production files
- `trainworld/sim/src/track/params.rs#*`
- `trainworld/sim/src/app_tables.rs#render_ts`
- `trainworld/sim/src/track/service.rs#LineSvc#crush`
- `trainworld/sim/src/track/service/build.rs#*`
- `trainworld/sim/src/track/boarding.rs#Boarding#key`
- `trainworld/sim/src/track/boarding/tests.rs#t7595_a_tram_section_boards_180` (new function)
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/app/src/game/trackSpecs.ts#*`
- `trainworld/app/src/game/boarding.ts#accountCars#vehicleCarCapacity` (new: accountCars)
- `trainworld/app/src/game/vehicle.ts#vehicleCars`
- `trainworld/app/src/game/buses.test.ts#*`
- `trainworld/app/src/map/networkLines.ts#*`
- `trainworld/app/src/map/trackHover.ts#trackTip`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#TrainLength`
- `trainworld/docs/track-and-service.md`

Doc: one sentence at "Demand counts a tram car as 0.75 of a car", that boarding does too from 0.6. The wiki waits for 0.6.

## Size

About 60 lines, 40 minutes. A sim builder (Opus or Astra), since it moves trip figures under the next rules.

Checked 12-26 (notes/T-7595-check.md): passed with fixes, all folded in above.
