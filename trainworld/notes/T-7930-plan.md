# T-7930: boats in the train type table, plan

Written 12-27 from reading master b289283db; nothing was run; checked 12-27 (notes/T-7930-check.md, pass with fixes), folded in. Design: notes/T-7581-simplify.md "T-7930, boats in the type table". Built after landing 4 (notes/T-7581-landing4-plan.md). Claims marked (after T-7928) rest on that plan's text and need a recheck against its code.

**The design holds.** A separate boat table was considered and dropped: it saves about three easy exceptions and leaves two answers to "what runs on this line". Six things the design doesn't say:
1. `BOAT_TOP` (45 km/h) is also the scale routes are searched and saved at. That use stays a constant of its own.
2. `ferry_quote` passes a dwell at the first port. Today's calculator ignores it; the trains' one would start 60 s late.
3. A train's acceleration halves above 60 km/h and a boat's doesn't. How it falls off becomes a value of the row (step 1), so small boats, which run at 65, keep today's times too. (Changed 12-27: the first draft let them lose 0.36 s a climb.)
4. The app's route code has its own 0.15 (ferry/route.ts:115).
5. wiki/ferries.md reads the constants that go, so the wiki build breaks unless it moves too.
6. Tests that work out times from `BOAT_A` must read the row, or they fail under `--next`.

## The rule

**A boat is a row of the type table, and its run is worked out as a train's, from its row's numbers.** Exceptions: a route keeps its own speed at each point, on the 45 km/h scale; a bus stays outside the table.

## What is there today (sim/src/track unless said)

- ferry.rs:27 `BOAT_TOP`, :31 `BOAT_A` 0.15, :55 `SMALL_TOP`; `Boat::cars` :76 (1/2/8), `fleet` :80 (5/3/6), `price` :84 and `run_km` :89 (no caller found), `dwell_turn` :94, `len_m` :98 (drawn length, stays), `v` :102. Own calculator :306-412: `push`, `accel`, `brake`, `segment`, `clip`, `profile`.
- Callers of that calculator: service/build.rs:694 `build_ferry` and wasm/ferry.rs:128 `ferry_quote`.
- service.rs:466 `crush()` has a ferry branch, the only reader of `ls.boat` (:252). wasm/money.rs:568 `fleet_kind` has one too, and :579 `run_costs` takes a boat's cost from its fleet row.
- wasm/money.rs:553 `FLEET_ROWS` and :55 `money_params` (places 18, 19, 24-27) read params.rs:315-319: `BOAT_CRUSH`, three `*RUN_COST_BOAT_KM`.
- App: game/boats.ts:13 `BOATS` (kmh, cars), read by boarding.ts:236, renderer.ts:880, BusInspector.tsx:358. boarding.ts:228 `BOAT_CARS` has no reader. Money state comes from the sim, so it is no copy.
- **The table's readers.** app_tables.rs:48 walks `ALL` and writes the three rows by itself. fleet_tests.rs:416 checks every row. No other loop over the table, no `Object.keys(TRAIN_TYPES)` in the app, and the type's place in the table is never saved. Tram and monorail are already rows a player can't pick.
- **Capacity.** One car of 240 x 1, 2, 8 = 240, 480, 1,920 crush, as today. The trip model's `bus_line` (demand/network.rs:173) is under 180, so a small boat is no bus. Ports' waiting room reads no boat number.

## The same run?

Compared line by line, `profile::run` against `ferry::profile`, with the row's `Motion {accel: 0.15, brake: 0.15}`:
- To 60 km/h both do the same sums, so medium and large boats keep their times. A hop too short to reach its limit finds its crossing point by another formula, and moves about 1e-12 s.
- Above 60 a train's acceleration halves (`BANDS`, profile.rs:49; its rates are read only by `Motion::rate`, its speeds by `band`, `acc_dist`, `acc_v2`, `accel` and `cross`). A boat's row says it holds, so small boats do the same sums above 60 too. Where a band ends without a change of rate, `push` joins the two phases into one, as today's single phase.
- A route has only (from, to, speed) limits, the form `Run.limits` already has. It has no holds, line speed limit or platform, and must not be widened by the boat's length as a train's limits are.
- The trains' run has no last phase standing at the final port. `state_at` and the app's `phaseArriveS` already read trains that way; phase counts aren't saved.
- So no published boat line needs a different number of boats: times move by rounding only (about 1e-12 s), and the fleet rule has half a percent of slack (`AUTO_SLACK`).

## Steps

1. **How acceleration falls off.** `TrainSpec` and `Motion` gain `pull: [f64; 3]`, the share of `accel` left in each speed band: 1, 0.5, 0.3 for every train type (today's `ACCEL_LOW`, `ACCEL_HIGH`, `ACCEL_TOP`, which become one const array), 1, 1, 1 for boats. `rate(k)` is `accel * pull[k]`; `BANDS` becomes `[f64; 3]`, only the speeds where a band ends. The test at profile.rs:1022 and wiki/train-speed.md:24 name the three old constants and change with them. A value in the row, no branch in the calculator. The trains' sums must stay bit for bit: `accel` is 1.0 times the share today and after.
   **params.rs.** `TrainType` gains `SmallBoat`, `MediumBoat`, `LargeBoat`, last in the enum, `ALL` and both tables (6 to 9 rows, after T-7929). Consts `SMALL_BOAT`, `MEDIUM_BOAT`, `LARGE_BOAT`, every field written, one a line (wiki_build.py reads them): top 65/45/45; accel and brake 0.15; dwell 60/60/300; turn 300/300/1200; riders_scale 1/2/8; max_cars 1; run_train_km 30/30/75; run_car_km 0; fleet 5/3/6. `NEXT_TRAIN_TYPES`: `TrainSpec { accel: 0.25, brake: 0.25, ..SMALL_BOAT }`, medium 0.2, large as today. `BOAT_CRUSH` and the `*RUN_COST_BOAT_KM` go; prices stay.
   Braking follows acceleration, as one number does both today. Hers names acceleration only: say so in the report.
2. **ferry.rs.** `Boat::kind() -> TrainType` is the one link to the row. `Boat::v` rescales from `BOAT_TOP` to the row's top, and returns `v` untouched when they are equal, so medium and large stay exact. `BOAT_TOP`'s comment says it is the routes' scale. Gone: `BOAT_A`, `SMALL_TOP`, `cars`, `fleet`, `price`, `run_km`, `dwell_turn`, and :306-412.
3. **net/edit.rs.** `line_type` gives a ferry line its boat's row; a bus still has none. `line_stands` then needs no boat case (after T-7928). wasm `line_type` keeps answering 255 for a ferry, since the app has `ferry.boat`. `set_line_type` refuses by its list of four picks, so a boat's code is refused (after T-7929).
4. **service/build.rs, wasm/ferry.rs.** Both call `profile::run` with the route's limits, no holds, dwell 0 at the first and last port, and the row's `Motion`. `build_ferry` also sets `Run.motion` and `car_crush = CRUSH_PER_CAR * riders_scale`.
5. **service.rs, wasm/money.rs.** The ferry branches of `crush` and `fleet_kind` go, and `LineSvc.boat` with them (`same_build`, service/build.rs:752, already compares `car_crush`; its `boat: _` goes). `run_km` is `None` for fleets 3, 5 and 6, so `run_costs` reads the type's row. `money_params` keeps its places and reads the rows too.
6. **App.** Regenerate trackSpecs.ts. `BOATS` becomes the three row objects themselves, never values copied from them: `setChannel` changes the rows later. Its readers use `topKmh` and `ridersScale`. `BOAT_CARS` goes. The type key now includes boats: `LineStats.type` stays none for a boat, and a map over every type must leave boats out (after T-7927).
7. **ferry/route.ts.** `ACCEL` and `runSeconds` serve only checks/t2192-ferry-routes.mjs:115. Move both into that check.
8. **Docs and wiki**, as listed under Production files. wiki/ferries.md reads `SMALL_BOAT.top_kmh`, `SMALL_BOAT.run_train_km` and so on.

## Saves, derived state, edit time, limits

- Saves keep their bytes: `LFR3` (routes and speeds), `LFB1` (boat size) and the three fleets are untouched, and no level file is needed. `LFR1` and `LFR2` still load against 45 km/h. A loaded line's times are worked out again, as now.
- Derived state: none added, one field gone. Edit time: one run worked out per changed ferry line, as now.
- Limits and refusals: none loosened or added. Goals: none further away; Saves 1 holds.

## What a player sees

- Published: nothing. No strings, no changelog item.
- Next rules: a stop costs a small boat 132 s in all (180 today) and a medium 122 (143). Large is unchanged.
- Nothing visible that wasn't asked for.

## Tests

All in place; no new `#[test]`, so the track test count doesn't grow. No track-rules.md row is about a ferry's run.
- fleet_tests.rs `t7691_type_rows_hold_todays_values` ("Trains and lines"): three boat rows, with accel and brake as columns and the track kind an `Option`. After `next_rules_for_test`: 0.25, 0.2, 0.15.
- wasm/ferry_tests.rs `a_ferry_line_runs_its_boats_...` and `boat_sizes_carry_buy_run_and_undo` ("6.9 Ferry lines"): times from the row. The small boat's expected time stays as it is, and its 0.5 s tolerance goes to 1e-6: that is the check that it keeps today's times. "Large runs at Medium's speed" holds only today, so that part runs under `live_rules_for_test`. Quote equals run stays: it guards the first-port dwell.
- wasm/ferry_tests.rs:211 `removing_ports_shortens_or_drops_the_line` reads the medium boat's row in place of `BOAT_A`.
- ferry/tests.rs (4 tests): call `profile::run` with the row's motion; the one that says 46 s and 160 m to reach 25 km/h (:39) runs under `live_rules_for_test()`, since the next rules give 35 s. `ferries_save_and_load_...` and `boat_sizes_save_...` must pass unedited.
- buses.test.ts already expects 8 for a large boat on both channels.

## Run

Budget row "Trip figures, sim". No benchmarks, no figure diff, no held-saves run (no save code changes).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test write_track_specs --ignored`, then `test --full`, then `test --full --next` once.
- `agent_cargo.py wasm`, typecheck, `npm run test:ts --prefix trainworld/app src/game/buses.test.ts`, `wiki_build.py`.
- One read of the typical save's ferry lines, master's WASM against the tree's: round trips and boats needed. None may change. If it has no small boats, say so and compare one 20 km line.

## Production files

- `trainworld/sim/src/track/params.rs#TrainType#TRAIN_TYPES#NEXT_TRAIN_TYPES`
- `trainworld/sim/src/track/profile.rs#Motion#BANDS#band#rate`
- `trainworld/sim/src/track/ferry.rs#Boat#profile`
- `trainworld/sim/src/track/net/edit.rs#line_type#line_stands`
- `trainworld/sim/src/track/service/build.rs#build_ferry#same_build`
- `trainworld/sim/src/track/service.rs#LineSvc#crush`
- `trainworld/sim/src/track/wasm/money.rs#FLEET_ROWS#money_params#fleet_kind#run_costs#line_type#set_line_type`
- `trainworld/sim/src/track/wasm/ferry.rs#ferry_quote`
- `trainworld/app/src/game/trackSpecs.ts` (generated)
- `trainworld/app/src/game/boats.ts#BOATS`
- `trainworld/app/src/game/fleets.ts#RAIL_FLEETS`
- `trainworld/app/src/game/boarding.ts#vehicleCarCapacity#BOAT_CARS`
- `trainworld/app/src/map/renderer.ts` (the one `BOATS` read)
- `trainworld/app/src/ui/inspector/BusInspector.tsx` (the boat picker)
- `trainworld/app/src/ferry/route.ts#ACCEL#runSeconds`, `trainworld/checks/t2192-ferry-routes.mjs`
- `trainworld/app/src/workers/protocolDemand.ts`, `trainworld/sim/src/demand/api/tests.rs` (a comment each names what goes)
- `trainworld/docs/track-and-service.md` ("Trains and lines", 6.8, 6.9), `trainworld/docs/demand-kernel.md`, `trainworld/docs/demand-worldwide.md`, `trainworld/docs/code-map.md`, `trainworld/wiki/ferries.md`, `trainworld/wiki/train-speed.md`

About 200 lines changed, about 60 fewer in all; 50 minutes. Sonnet can build it: the choices are made above.

**Done when** no `BOAT_A`, `SMALL_TOP`, `BOAT_CRUSH`, `RUN_COST_BOAT_KM`, `ferry::profile` or `Boat::cars` is left in sim, app, docs or wiki; all three boats keep today's times to 1e-6 s and every train's are bit for bit as before; the next rules give 0.25, 0.2 and 0.15; and saves come out byte for byte as before.

## Fixes from the second check (T-7930-check2.md, 12-27, against T-7928's code; they win over the text above)

1. net/edit.rs has no `line_stands`: T-7928 has `stands`, `line_stand_s`, `stands_on` and `stands_of`. `stands` takes a line not stored yet, so `stands_of` can't ask `line_type(id)`: it reads the boat's row, `boat.kind().spec()` (dwell_s, turnaround_s), in place of `boat.dwell_turn()`. `line_type` still gets the ferry check, so `fleet_kind` and `run_costs` lose their ferry branches.
2. app/src/game/fleets.ts joins the Production files: `RAIL_FLEETS` is keyed by the table's fleets and gets the boats' 3, 5 and 6 (or its key type is narrowed, whichever is smaller). T-7991 rewrites that file later.
3. boarding.ts: the function is `accountCars`; the comment there loses `BOAT_CARS` too. wasm/money.rs needs no edit: `line_type` and `set_line_type` already refuse boats.
4. wiki/ferries.md: capacities come from the rows too (`MEDIUM_BOAT.riders_scale`, `LARGE_BOAT.riders_scale`), no 2 and 8 by hand.
5. Run times of short hops may differ from today's in the last digits (about 1e-12 s): fine, as long as the held saves' boat lines keep their fleets and schedules. Say so in the report.
6. Starts once T-7928 is on master; it doesn't wait for the long trips switch (no shared files). T-7984 comes after it.

## Accepted by the orchestrator, 12-27

A departure within a billionth of a second of a period's edge can fall on the other side of it, because the two calculators round differently: helsinki-day-5's L9, switched to small boats for the test, leaves at 04:00 instead of 24:00 once a day. No line in the held saves changes (97 ferry lines, 1,694 others). No tolerance is added: it would touch every line's schedule, and no player hit it.
