# T-7465 plan: an hour's fares are worked out once per line

Scope is findings 3 and 5 of `notes/code-health-2026-12-22-workers.md`. Written against master `bf2a7912f`, on top of `notes/T-7464-plan.md`. I read the code and ran nothing. One landing, one worker run. Launch after T-7464 lands, because both edit `clockMoney.ts`.

No goal gets less true, no refusal is added, and nothing differs from what was asked.

## 1. Model and invariant

**Invariant: `settle` works out each line's fares, rides and running cost once for an hour. The cash, day and hour ledgers, regions and line history only add up those numbers.**

- T-7463 already did this for running cost (`costs` in `settle`). Fares and rides now follow the same pattern.
- `cs.lineIncome` and `cs.lineRides` stay the only stored fare tables. The network-wide copies (`cs.incomePerHour`, `cs.ridesPerHour`) go, along with the code in `pay` that corrects them for each held line.
- For vehicles, the sim keeps one list owned (`fleets()`) and one list needed (`fleet_needed()`), with no function per vehicle kind.
- **Why nothing simpler works:** regions and line history need per-line amounts, so those can't go. The separate total is the only part that can.
- **Track rules:** 0 rows added, 0 removed. R96 names `running_cost_with`, which keeps its name.

### The findings against the code

| Claim | Result |
|---|---|
| Fares are worked out three ways | True: `localGroups`, `regionHour` and the history loop in `settle` |
| The total equals the lines added up | True: `incomeFor` builds `perHour` and `rides` from the same per-line terms, so only the last digits can move |
| A stopped line can leave the total but still pay its regions | True with several local times. With one local time the total still pays it, so master has two behaviours |
| `running_cost_period_in` has no caller | True |
| Eight `*_needed` functions have only Rust callers | True: tests, plus `edit_fuzz.rs` for `cars_needed` |
| Point the tests at `fleet_needed()` | Changed: tests use the free function `cars_needed(&a.w)`, which is what the deleted methods call. It needs no `mut` and skips the kept copy, so no expected value can move |
| `fleet()` stays | Changed: it loses its only app caller too, so it becomes a test-only helper |

Three more things lose their last caller and go too: `running_shifts`, `running_cost_in`, and the local-time argument of `running_cost_with`.

## 2. Changes

**`app/src/workers/clockMoney.ts`**
- `regionLines`: `lineIncome` and `lineRides` always hold the same lines (`pay` sets both), so return one entry per line with its id, local time, calendar, both tables and both region splits.
- `settle`: beside `costs`, work out each line's fares and rides once an hour. The totals are their sums. The history loop reads the same fares.
- `regionHour`: takes the worked-out amounts and only spreads them over regions. It no longer calls `fareHour` or `rideHour`.
- Delete `localGroups` and `CountryPart`, and the imports only they used.
- `moneyState`: read `fleets()` once, in the same order as `fleet_needed()`. The message to the page keeps its fields.
- Leave the points loop, `pastFare` and `lineFares` alone. Points are a different amount, and the past-24-hours figures cover other hours.

**`app/src/workers/clockWorked.ts`**
- `pay`: drop the network sums and the correction loop. A held line takes its stand-in's figures, any other its own, and a missing one zeros. `NO_MONEY` goes if nothing else needs it.
- `forgetWorked`: drop the two network resets.

**`app/src/workers/clockState.ts`**
- `cs`: drop the two fields. `holidayData` and `lineCountries` lose their only outside reader, so they stop being exported.

**`sim/src/track/wasm/money.rs`**
- Delete the eight `*_needed` methods, the seven fleet getters, `running_cost_period_in`, `running_cost_in` and `running_cost_at`.
- `running_cost` calls `running_cost_with` directly, which loses its local-time argument.
- `fleet` moves to the plain `impl` as test-only, beside `blueprint_cost_items`.
- Reword the `fleet_needed` comment, which refers to the deleted methods.

**Other sim files**
- `kept.rs` `fleets_and_running`: drop the argument.
- `world_data.rs`: delete `running_shifts`.
- `edit_fuzz.rs` `reads`: call `fleet_needed()`.
- Tests: `cars_needed(&a.w)[k]` for needed and `a.fleets()[k]` for owned. Numbers: 0 cars, 1 high speed, 2 bus, 3 medium boat, 4 tram, 5 small boat, 6 large boat, 7 articulated bus.

**`docs/track-and-service.md`**, "Local time": the money settles each line's running cost and fares by its own period and day.

## 3. Readers, from a search

| Thing | Readers on master | Owner after |
|---|---|---|
| `localGroups`, `CountryPart` | clockMoney.ts:298, 303, 318, 348 | deleted |
| `cs.incomePerHour`, `cs.ridesPerHour` | clockMoney.ts:308, 318; clockState.ts:359, 361; clockWorked.ts:71, 72, 263, 264 | deleted |
| `regionLines` | clockMoney.ts:146, 183 (`unsettleAfter`, costs only), 348 | clockMoney.ts |
| `regionHour` | clockMoney.ts:389 | clockMoney.ts |
| `cs.lineIncome` | clockMoney.ts:139, 306, 318, 489, 511, 529; clockWorked.ts:73, 265 | `pay` |
| `cs.lineRides` | clockMoney.ts:140, 306, 318; clockWorked.ts:74, 266 | `pay` |
| `running_shifts` | clockMoney.ts:305; comment money.rs:180 | deleted |
| `running_cost_in` | money.rs:158; comment :192 | deleted |
| `running_cost_at` | money.rs:184, 195 | deleted |
| `running_cost_with` | money.rs:306; kept.rs:1087 | money.rs |
| fleet getters (app) | clockMoney.ts:249, 251, 253, 255, 257, 259, 261, 263 | `fleets()` |
| fleet getters except `fleet()` (tests) | bus_tests.rs:84, 1736, 1744, 1750; ferry_tests.rs:68, 89, 97, 102, 104, 105, 269, 277; rebuild_tests.rs:678; fleet_tests.rs:307, 316, 329, 335, 380 | `fleets()` |
| `cars_needed()` method | edit_fuzz.rs:505; rebuild_tests.rs:661, 678, 711; t1071_tests.rs:290, 292, 294, 296, 299, 301, 631, 636, 641; blueprint_tests.rs:246; fleet_tests.rs:236, 305, 316, 334, 380; tram_tests.rs:87 | free `cars_needed` |
| `cars_needed_fast` | fleet_tests.rs:307, 315, 316, 380 | free `cars_needed` |
| `buses_needed`, `buses_needed_art` | bus_tests.rs:84, 1735, 1743, 1744, 1750 | free `cars_needed` |
| `boats_needed`, `_small`, `_large` | ferry_tests.rs:68, 89, 96, 105, 268, 276, 277, 285, 294 | free `cars_needed` |
| `trams_needed` | rebuild_tests.rs:678, 711; tram_tests.rs:87 | free `cars_needed` |

No file in `checks/`, `tools/` or `pipeline/` calls any of these. `realnet.py` and `realsave.rs` use `fleet_fast` and `fleet_tram` as their own field names, so those two are left out of the symbols below.

## Deletes

symbols: localGroups, CountryPart, incomePerHour, ridesPerHour, running_shifts, running_cost_period_in, running_cost_in, running_cost_at, buses_needed, buses_needed_art, boats_needed, boats_needed_small, boats_needed_large, trams_needed, cars_needed_fast, fleet_bus, fleet_bus_art, fleet_ferry, fleet_ferry_small, fleet_ferry_large
net lines: < 0

Not in the list, because the words live on elsewhere: the methods `cars_needed`, `fleet_fast` and `fleet_tram`. The Rust build and typecheck catch any leftover caller. By my count about 100 production lines go, against the task's 95. No save holds any of this, so there is nothing to convert and no fallback is kept.

## 5. What the player will see

Nothing. In a game with several local times, a line that has just stopped keeps paying its last fares into the cash until the figures are worked out again, as already happens in a game with one local time. That is a short gap. No text changes and no changelog item.

## Not asked for

Nothing in the build. One idea for the orchestrator: `running_cost(level)` and `line_upkeep(hours)` in `money.rs` are also called only by tests. Finding 5 doesn't name them, so they stay.

## 6. Edit time

Slightly less work. `settle` now works out each line's fares once an hour where it did so twice plus the groups, and `pay` loses a loop per held line. There is no new scan, no cache is skipped, and `fleets()` is a plain copy of nine numbers.

## 7. Derived state

None added. Two stored totals that had to be kept in step with the lines go away.

## 8. Production files

- `trainworld/app/src/workers/clockMoney.ts#regionLines#regionHour#moneyState#CountryPart#localGroups#settle`
- `trainworld/app/src/workers/clockWorked.ts#forgetWorked#pay#NO_MONEY`
- `trainworld/app/src/workers/clockState.ts#cs#holidayData#lineCountries`
- `trainworld/sim/src/track/wasm/money.rs#fleet#fleet_fast#fleet_bus#fleet_bus_art#fleet_ferry#fleet_ferry_small#fleet_ferry_large#fleet_tram#buses_needed#buses_needed_art#boats_needed#boats_needed_small#boats_needed_large#trams_needed#cars_needed#cars_needed_fast#fleet_needed#running_cost#running_cost_in#running_cost_period_in#running_cost_at#running_cost_with`
- `trainworld/sim/src/track/wasm/kept.rs#fleets_and_running`
- `trainworld/sim/src/track/wasm/world_data.rs#running_shifts`
- `trainworld/sim/src/bin/edit_fuzz.rs#reads`
- `trainworld/sim/src/track/wasm/bus_tests.rs#a_feeder_bus_stops_at_the_station_it_reaches_and_runs_at_its_speed#articulated_buses_carry_buy_run_save_and_undo`
- `trainworld/sim/src/track/wasm/ferry_tests.rs#a_ferry_line_runs_its_boats_at_its_speeds_and_pays_ports_and_boats#boat_sizes_carry_buy_run_and_undo`
- `trainworld/sim/src/track/wasm/rebuild_tests.rs#rebuilds_between_rail_and_tram`
- `trainworld/sim/src/track/wasm/t1071_tests.rs#the_fleet_is_the_most_of_either_kind_of_day#t7203_copy_and_construct_on_full_track_keep_counts_and_charge`
- `trainworld/sim/src/track/wasm/tram_tests.rs#a_tram_line_runs_onto_rail_track_and_a_train_line_keeps_off_tram_track`
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#blueprint_construct_run`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#headway_lines_follow_their_round_trip#high_speed_trains_are_a_fleet_of_their_own#t4485_monorail_cars_are_a_fleet_of_their_own`
- `trainworld/docs/track-and-service.md`

## 9. Done when

Budget row: "Trip figures, sim", without `--full`, since routes and capacity don't change. The New York figure diff at landing can be skipped for the same reason.

1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`. No expected value changes. If one seems to need changing, stop and report.
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`.
3. `node trainworld/checks/gates.mjs --change refactor --deletes trainworld/notes/T-7465-plan.md`
4. One game run with `node trainworld/checks/play.mjs` on `artifacts/trainworld/scratch/t6215/fetched/trainsworld-helsinki-day-114.save` (four countries, two ferries, used for T-7463).
   - Wait for the final trip figures, then move the clock on five days, as `artifacts/trainworld/scratch/t7463/run.js` does.
   - For each whole new day, show that the day's fares equal the lines' fares added up and the regions' fares added up, and that rides equal the regions' rides. The regions may differ by their rounding to a dollar.
   - Report how many local times the save's lines have. If it is one, say the several-local-times case rests on reading. Don't look for another save.
   - If a sum doesn't match after two runs, stop and report the day and both numbers.

- **New tests:** none. With one set of numbers the figures can't drift apart. There is also no new track test.
- **Existing game checks:** none are run, so no master result is needed.
- **Commands:** all are forms `worker_allowlist.py` lists. I read it but didn't run it.

## 10. Estimate and builder

**50-70 minutes, Opus.** Similar Opus runs: T-7464 took 40 minutes (app only), T-7396 took 42 (sim) and T-7463 took 14 (this same function). The extra is one Rust test build (10-15 minutes, per T-6521), one WASM build and about 40 mechanical test edits. No split needed.

VERDICT: simplest
