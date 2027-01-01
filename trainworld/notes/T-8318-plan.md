# T-8318 plan: double deckers, and one table of bus types

Planned 2027-01-01 against master a3bb474fd, by reading; nothing built or run. First landing of `bus-update-plan.md`. It changes no existing line.

**Figures are settled (orchestrator, 01-01):** Anita said "ok in general" on 12-31, with the double decker rather cheaper than dearer; the looked-up figures below follow that. They are five numbers in one table row, tuned after she has played.

**After the check (01-01, T-8318-check.md: pass with fixes), the orchestrator's calls:**
- It lands on master now. Double deckers reach players only together with the speed rule, hills and coaches (landings 6 to 10 of bus-update-plan.md). If an update goes out before those are in, its release branch leaves the third icon out of the Bus row; that is one line, decided then.
- `t7299_owned_fleets_replace_all_counts` holds 12 fleets: it becomes 13, an approved changed expectation. `ClockBus.size` in protocolState.ts widens to `BusSize`. `vehiclesTip` in MoneyTab looks at all bus fleets. wiki/brt.md gives the double decker's stop times too.
- Languages: don't delete `busInspector.busSizeTip` and don't add a branch to the select in `moneyTab.fleetName`; the double decker's name there is a key of its own. The next translation pass tidies both.
- The two new passenger figures sit beside the bus types in `track/bus.rs`, or in `params.rs`, not in `shared/mod.rs`.
**Differs from her guess of 12-31** ("double decker is a bit cheaper and slower top speed and acceleration"): research/bus-types.md found
double deckers cost more than a standard bus everywhere, and nothing that says they are slower. She then said "bus speeds can be the same".

## Figures

| | Full | 100% load | Each stop costs | Price | Running, a km | Length |
|---|---|---|---|---|---|---|
| Standard (as today) | 70 | 47 | 28 s, 20 standing | $0.6M | $6 | 12 m |
| Articulated (as today) | 120 | 80 | 28 s, 20 standing | $0.9M | $8 | 18 m |
| **Double decker** | **130** | 87 | **40 s, 32 standing** | **$0.9M** | **$7** | 13 m |

- 130 riders is Mexico City's own bus (Metrobus Line 7, 86 seats, 12.9 m), her reference. $0.9M is 1.5 times a standard bus, what the sources give for this size.
  The page she saw 12-31 had 135 riders and $1.1M.
- 40 s and $7 are game choices: real ones are only a little slower at stops. "longer dwell time?" is hers (12-29).
- `scratch/busplan/best.py` (the page's small model of one line): with these it earns most on busy motorway lines with stops 3 km apart or more (by 2 to 13%), the articulated bus
  on close stops, standard on quiet lines. At $8 a km it almost never wins. Made smaller and cheaper (100 riders) it loses to the articulated bus nearly everywhere.

## Model
**Invariant: everything that differs between bus types is one row of one table in the simulation, and the app reads that table. A line stores only which type it runs.**

- `BusSize::spec()` in `track/bus.rs` replaces the three `match` functions and holds: riders at crush, length, fleet, seconds a stop costs over `BUS_STOP_S`. Price and running cost stay in that
  fleet's `FLEET_ROWS` row, as for trains. `app_tables.rs` writes the whole as `BUS_TYPES` into the generated `trackSpecs.ts`, as it does `TRAIN_TYPES`.
- `Pace` is told the type's extra stop seconds the way it is told BRT, and `reversed` keeps them. `auto_time`, `hop_time` and the stand inside a hop add them. 0 for both types there are, so every existing line times the same to the bit.
- A BRT station still takes 10 s off a BRT line's stop, whatever the bus, so a double decker there costs 30 s.
- The next two landings only fill the table: top speed (T-8317), then seats and the coach (T-8319).
- Nothing simpler: adding a third case to each place that says "1 or else Standard" is fewer lines today, but there are nine such places, and one of them (`clockDemand.ts:708`) would silently show a
  double decker as Standard. The coach would touch all nine again.
- Track rule rows: 0 added, 0 removed.

## What changes
- **Sim:** `BusSize::DoubleDecker`, code 2, fleet 12, `spec()`; `Pace`; `build_bus` passes the type. `money_params` loses its four bus price and running cost entries, since the app reads the table; the entries after them move up.
- **Demand:** no change to the model. `BUS_SIZE_CARS` goes; `frontier.rs` works a bus's cars out from `BusSize::spec()`.
- **Save:** `LBZ1` can hold 2, and the header gets `fleetBusDouble`. Needs `sim/save-levels/T-8318.level` (no new block): without it an older game would read such a line as Standard. Old saves: nothing to convert.
- **App:** `BusSize` is the table's keys; `BUSES`, `busFleet`, the lengths in `networkLines.ts` and the prices in `fleets.ts` read `BUS_TYPES`.
- **Panel, Bus row:** three small pictures with hovers, through `ModeIcons`, the control the Trains row uses, in place of `Segmented`: three names don't fit one row in every language. On the page she saw 12-31.
- **Modes window:** a Double decker row. Its stop figures come from a `doubleDecker` row in `BUS_FIGURES`.
- **Money tab:** the vehicles row, its hover and the running cost hover, made from a list of bus types in place of one line per type.

## Readers (grep 01-01; owner is the table)

| Thing | Places |
|---|---|
| Size in the sim | track/bus.rs:126-151, 342; service/build.rs:741-742; wasm/bus.rs:119-127, 195-206; wasm/money.rs:654; save/blocks/late.rs:338-343; bin/frontier.rs:280 |
| `Pace` built for timing | service/build.rs:658 (gets the type). wasm/bus.rs:640 and bus/lanes.rs:75 read speeds and lanes only: no change |
| `BUS_STOP_S` in `Pace` | track/bus.rs:1691, 1709, 1790, 1797; the stand on `street` stops, 1804 |
| Size in the app | game/boarding.ts:237-242; game/buses.ts; game/fleets.ts:14, 27, 42; game/modeFigures.ts:24-28, 65-69; game/money.ts:114 (compares sizes, no change); map/networkLines.ts:777; map/busAhead.ts:64 and map/buildSound.ts:29 (no change) |
| | ui/MoneyTab.tsx:258, 394; ui/inspector/BusInspector.tsx:351-371; workers/clockDemand.ts:570, **708**; workers/clockEdits.ts:389; workers/protocolEdits.ts:210; tools/old-save-survey.mjs:94 |
| Bus prices | clockState.ts:236, 246; protocolState.ts:84-90; fleets.ts:41-42; modeFigures.ts:69; MoneyTab.tsx:257-258, 394; format.ts:342 |
| `money_params` by place | wasm/tests/blueprint_tests.rs:750; wasm/tests/ground_tests.rs:339-352; clockState.ts `pricesOf` |
| Fleets by number | money.rs `FLEET_ROWS`; saveFile.ts:126 `FLEET_FIELDS` (clockSaveOpen, clockPanic and realJoin loop over it) |
| `BUS_SIZE_CARS` | network.rs:17; frontier.rs:21, 280; wiki/buses.md |

## Deletes
- `BUS_SIZE_CARS`; `BusSize`'s `crush`, `fleet` and `len_m` matches; `BUSES`' own figures; `artBusPrice`, `runCostArtBusKm`, `busPrice`, `runCostBusKm` in the money state and `money_params`; `[12, 18]` in `networkLines.ts`.
- String `busInspector.busSizeTip` ("{riders} riders"), replaced below.

## What the player will see
The Bus row on a bus line's panel has three pictures: Standard, Articulated, Double decker. A click changes the whole line, buys the buses it needs and can be undone. The Modes window and the Money tab list double deckers.
Nothing else moves. Until the coach landing the game counts 24 seats in a double decker, by the same share as any vehicle, and crowding starts at 74 riders; then it gets its real 86.

Strings, new: "Double decker" (picture's name); hover "{riders} riders" and "Stops for {dwell} s" under the name, for all three; "Double decker bus" (Modes); "Double deckers" (Vehicles list);
"A double decker costs {price}. Running one costs {rule}."; "Double deckers cost {rule}". Changelog, area `other`: "added double decker buses: more riders per bus, longer stops".
Show Anita one picture of the row: the articulated and double decker pictures are new drawings.

**Not asked for:** nothing.

## Edit time and derived state
No new scan, cache or work per edit: one more addition per hop. Derived state: none. Goals: none further away; no refusal added.

## Production files
- `trainworld/sim/src/track/bus.rs#BusSize#Pace#auto_time#hop_time#run_profile#reversed`, `trainworld/sim/src/track/params.rs#DOUBLE_BUS_PRICE#DOUBLE_RUN_COST_BUS_KM` (new)
- `trainworld/sim/src/track/service/build.rs#build_bus`, `trainworld/sim/src/track/wasm/money.rs#FLEET_ROWS#money_params`, `trainworld/sim/src/track/wasm/bus.rs#set_bus_size`, `trainworld/sim/src/app_tables.rs#bus_figures#render_ts`
- `trainworld/sim/src/demand/network.rs#BUS_SIZE_CARS`, `trainworld/sim/src/bin/frontier.rs#*`, `trainworld/sim/save-levels/T-8318.level` (new)
- `trainworld/app/src/game/trackSpecs.ts#*` (generated), `trainworld/app/src/game/buses.ts#*`, `trainworld/app/src/game/fleets.ts#FLEETS#busFleet#TABLE`, `trainworld/app/src/game/boarding.ts#accountCars`, `trainworld/app/src/game/modeFigures.ts#BUSES_SHOWN#busRow`,
  `trainworld/app/src/game/format.ts#busRunRule`
- `trainworld/app/src/workers/saveFile.ts#FLEET_FIELDS`, `trainworld/app/src/workers/clockState.ts#pricesOf`, `trainworld/app/src/workers/protocolState.ts#MoneyState#ClockBus`, `trainworld/app/src/workers/protocolEdits.ts#*`, `trainworld/app/src/workers/clockDemand.ts#*`
- `trainworld/app/src/map/networkLines.ts#*`, `trainworld/app/src/map/icons.tsx#Icon`, `trainworld/app/src/ui/MoneyTab.tsx#*`, `trainworld/app/src/ui/inspector/BusInspector.tsx#BusSizeRow`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/tools/old-save-survey.mjs`
- `trainworld/docs/track-and-service.md` (6.7 Riders, Run, Money, the `LBZ1` line), `trainworld/docs/ui-inspectors.md` (Bus row), `trainworld/wiki/buses.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- `trainworld/wiki/brt.md`
- Tests: `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`, `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs`, `trainworld/sim/src/track/wasm/tests/ground_tests.rs`, `trainworld/app/src/game/buses.test.ts`, `trainworld/app/src/game/fleets.test.ts`

Open trees with changes in these files: `takingturns` (saveFile, protocolEdits, protocolState, en.json), `t8438` (clockState, protocolEdits, docs 6.7's file), `platarrows` (protocolState), `wayback` (network.rs, en.json), `wikipass` (params.rs, docs). Small, separate places.

## Tests and done
No new track test function. Changed expected results, approved here:
- `articulated_buses_carry_buy_run_save_and_undo` runs over both bigger types. Each: its riders, price, running cost, undo, redraw and a save to the bit. "The same speed and stops" stays for the articulated bus; the double decker's hops are each 12 s longer.
  The size it says is refused becomes 3, was 2.
- The `money_params` lists in `blueprint_tests.rs` and `ground_tests.rs`: four entries fewer, the later ones moved up. No figure changes.
- `buses.test.ts` adds 130 and 87. `fleets.test.ts` loops over `FLEET_FIELDS` and should pass as it is.

Every other expected result stays, above all in `bus/tests.rs`. Stop and report if one fails that passes on master in the same run.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bus` while working; `test write_track_specs --ignored` to write the table; `test --full` once at the end
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then the typecheck and `node trainworld/checks/i18n.mjs`
- One game run with `checks/play.mjs`: a bus line set to each type, its average speed, and one picture of the panel and of the Modes window
- `node trainworld/checks/gates.mjs --change feature`

The landing's figure diff must show no line moved.

## Estimate
About 80 to 90 minutes to build (T-5565, which brought articulated buses and a speed change together, was 340 lines). If it runs long, the Money tab's texts can follow on their own. Builder: Claude Sonnet, as the articulated bus is a pattern to copy.

VERDICT: simplest
