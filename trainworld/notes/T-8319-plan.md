# T-8319 plan: coaches

Planned 2027-01-01 against master f90e6e575, by reading; nothing built. Landing 9b of `bus-update-plan.md`. Fixes from `T-8319-check.md` are in. **Needs on master: the speed rule (T-8317) and seats in each vehicle's own row (landing 9a, `T-8779-plan.md`).**
Figures: the design page Anita called "ok in general" on 12-31. Tuned after she has played.

| | Full | 100% load | Seats | Each stop costs | Price | Running, a km | Top speed | Length |
|---|---|---|---|---|---|---|---|---|
| **Coach** | **55** | 55 | **55** | **60 s, 52 standing** | **$0.7M** | **$6** | **100 km/h** | 12 m |

A coach pays on a highway line with stops more than about 2 km apart and up to roughly 300 riders an hour; on town streets a city bus always beats it. That is the design, not a fault to fix.

## Model
**Invariant: a coach is one more row of the table of bus types. No code asks whether a bus is a coach.**

- `BusSize::Coach`, code 3, fleet number 13 (the fourteenth; the double decker's is 12), with the figures above. Seats, full load, stop time, top speed, price and length are columns already after T-8318, T-8317 and 9a.
- At a BRT station a BRT line's stop takes 10 s less whatever the bus, so 50 s for a coach.
- Nothing simpler: it is a row. Track rule rows: 0. **Demand row M134** becomes, 24 words: "A cable car cabin seats ten and a coach 55, each its rated load and limit, so crowding adds only a wait for room."

## What changes
- **Sim:** the row and its fleet; `BUS_FIGURES` gets a `coach` row (streets 25 to highways 100, 60 s a stop).
- **Save:** `LBZ1` can hold 3, the header gets `fleetBusCoach`. `sim/save-levels/T-8319.level`, no new block: a game without coaches refuses the save in place of reading Standard. Old saves: nothing to convert.
- **App:** a fourth picture in the Bus row, a Coach row in the Modes window, the fleet in the Money tab's list, all through what T-8318 made for the double decker.

## Readers (owner is the table; grep on master f90e6e575, T-8318's list is the full one)

| Thing | Where |
|---|---|
| Codes of a bus type | track/bus.rs `BusSize`; track/wasm/bus.rs:195-206 (refuses 4, was 3); track/save/blocks/late.rs:338-343 |
| Fleets by number | track/wasm/money.rs `FLEET_ROWS`; workers/saveFile.ts `FLEET_FIELDS`; game/fleets.ts |
| Lists shown | game/modeFigures.ts `BUSES_SHOWN`; ui/MoneyTab.tsx; ui/inspector/BusInspector.tsx `BusSizeRow` |
| Its own copy of the sizes | tools/old-save-survey.mjs:94 (gets 55 / 240) |
| Stop times in words | wiki/buses.md, wiki/brt.md |

## Deletes
None.

## What the player will see
Strings, new: "Coach" (picture and Modes row); its hover is the double decker's, "{riders} riders" and "Stops for {dwell} s", then "Everyone sits" and "Up to {speed}"; "Coaches" (Vehicles list); "A coach costs {price}. Running one costs {rule}."; "Coaches cost {rule}".
Changelog: "added coaches: up to 100 km/h, a seat for everyone, and a minute at each stop". Show Anita one picture of the row: the coach is a new drawing.
**Not asked for:** nothing. Left out: nicer seats as a reason to ride, since a minute in any bus counts the same.

## Edit time and derived state
No new work per edit. Derived state: none. Goals: none further away.

## Production files
- `trainworld/sim/src/track/bus.rs#BusSize`, `trainworld/sim/src/track/params.rs#*`, `trainworld/sim/src/track/wasm/money.rs#FLEET_ROWS`, `trainworld/sim/src/track/wasm/bus.rs#set_bus_size`, `trainworld/sim/src/track/save/blocks/late.rs#*`, `trainworld/sim/src/app_tables.rs#bus_figures`, `trainworld/sim/save-levels/T-8319.level` (new)
- `trainworld/app/src/game/trackSpecs.ts#*` (generated), `trainworld/app/src/game/buses.ts#*`, `trainworld/app/src/game/fleets.ts#*`, `trainworld/app/src/game/modeFigures.ts#*`, `trainworld/app/src/workers/saveFile.ts#FLEET_FIELDS`, `trainworld/app/src/workers/protocolState.ts#MoneyState`, `trainworld/app/src/ui/MoneyTab.tsx#*`, `trainworld/app/src/ui/inspector/BusInspector.tsx#BusSizeRow`, `trainworld/app/src/map/icons.tsx#Icon`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/tools/old-save-survey.mjs`
- `trainworld/docs/demand-rules.md` (M134), `trainworld/docs/track-and-service.md` (6.7 Riders, Run, Money, the `LBZ1` line), `trainworld/docs/ui-inspectors.md`, `trainworld/wiki/buses.md`, `trainworld/wiki/brt.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`, `trainworld/app/src/game/buses.test.ts`, `trainworld/app/src/game/fleets.test.ts`

## Tests and done
No new track test function. Changed, approved here: `articulated_buses_carry_buy_run_save_and_undo` runs over the coach too, and the size it refuses becomes 4; `t7299_owned_fleets_replace_all_counts` holds 14; `buses.test.ts` adds 55, 55 and 55. Every other expected result stays.
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bus` while working; `test write_track_specs --ignored`; `test --full` once at the end; `wasm`; typecheck; `node trainworld/checks/i18n.mjs`; `node trainworld/checks/gates.mjs --change feature`.
One game run: on `artifacts/trainworld/perfbench/saves/sao-paulo-buses-day207.save` set a line with marked highway to Coach, and take pictures of the row and the Modes window. If two runs don't find such a line, stop and report. The figure diff must be empty.

## Estimate
60 minutes, Neon: the double decker is the pattern, and every figure is above.

VERDICT: simplest
