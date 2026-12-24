# T-7691 plan: every kind of train is one row in one table

Landing 1 of notes/T-7581-plan.md ("The type table"); the design is settled there and checked three times (notes/T-7581-check3.md).
This file adds what a builder needs. Written 12-24 against master e1ce6c859. Nothing here was run.
Paths in the tables are under `trainworld/sim/src/track/` unless they start with `app/` or `bin/` (`sim/src/bin/`).

Three places where the code asked for something slightly different from the design's one-line row:
- **Riders a car** moves into the table but gets no new reader here. `CarSpec.riders_scale` has no reader today. The two live tram
  numbers are demand's `TRAM_CARS` (0.75 of a car) and `LineSvc::crush` in service.rs (a whole car). Making one of them read the
  table is landing 2 (T-7595). Here a test holds the row equal to demand's number.
- **Car price** stays in `FLEET_ROWS` and the type names its fleet, since metro, train and intercity will share one pool (A3).
  **Running cost** moves from the fleet row to the type, since landing 4 needs it by type on that pool.
- check3's file list needs three changes: `save/decode.rs` is a reader it lacks; `service/build.rs` and `wasm.rs` `line_cars_cap`
  hold no type number (a platform's length only); `wiki/ferries.md` has no marker that moves.

## Simplest model and the invariant

**Invariant**: how a train runs (top speed, dwell, turning, riders a car, longest train, running cost, which fleet) is written once, in
its row of `TRAIN_TYPES`; a track kind's row says only what the track does.
- `TrainType` is an enum of four: Train, HighSpeed, Tram, Monorail. `TrainSpec` is its row. Both in params.rs, beside `TrackKind`.
- One function picks a line's type, `TrainType::of_line(family, fast)`: fast is HighSpeed, family 1 Tram, family 3 Monorail, anything
  else Train. `Network::line_type` calls it with the line's own data, checking fast first as `line_car` does.
- The enum's number is not saved and has no meaning outside the build. Landing 4 decides the saved numbers.

Nothing simpler works: keeping the figures on the track kind can't hold two types on one kind (metro and train), which is what the later
landings add. No track rule row is added, removed or reworded (0 and 0). No refusal is added or loosened.

**Family 2 (busway)**: `FAMILY_CAR[2]` gives a train line on a busway a tram's car. No line can have it: a train or tram station on a
busway is refused (`Issue::BuswayStation`, net/validate.rs), and a bus station has a berth, so `stop_family` answers 0 for it. It gets no
row, and `of_line` treats it as Train.

## The table, today's values

| Field | Train | HighSpeed | Tram | Monorail | Comes from |
|---|---|---|---|---|---|
| `top_kmh` | 160.0 | 320.0 | 75.0 | 80.0 | `v_cap_kmh` of the kind `line_car` picked |
| `dwell_s` (f32) | `DEFAULT_DWELL_S` (30) | same | same | same | `TrackSpec.dwell_s` |
| `turnaround_s` (f32) | `DEFAULT_TURNAROUND_S` (180) | same | 120.0 | `DEFAULT_TURNAROUND_S` | `TrackSpec.turnaround_s` |
| `riders_scale` | 1.0 | 1.0 | 0.75 | 1.0 | `CarSpec.riders_scale` |
| `max_cars` (u8) | 20 | 20 | 4 | 6 | longest platform over 20 m (`line_params`); `TRAM_MAX_CARS` |
| `new_cars` (Option) | None | None | Some(2) | None | `TRAM_NEW_CARS`; None: the length the player set last |
| `run_train_km` | 4.0 | 5.0 | 4.0 | 4.0 | `RUN_COST_TRAIN_KM`, `HS_RUN_COST_TRAIN_KM` |
| `run_car_km` | 2.0 | 3.0 | 2.0 | 2.0 | `RUN_COST_CAR_KM`, `HS_RUN_COST_CAR_KM` |
| `fleet` | 0 | 1 | 4 | 8 | `CarSpec.fleet` |

- Car prices by fleet stay 2.5, 3.75, 2.0 and 3.0.
- Each row is its own private `const` (`TRAIN`, `HIGH_SPEED`, `TRAM`, `MONORAIL`), one field a line, no `..base`: wiki_build.py reads a
  field only in that form. `TRAIN_TYPES` lists the four.
- Top speeds are plain numbers. `V_TOP`, `V_HSR`, `TRAM_V_CAP_KMH` and `MONORAIL_KMH` stay as the track's caps, because the design moves
  the train to 140 while the track keeps 160. Their comments stop saying they are also the train's.
- `DEFAULT_DWELL_S` and `DEFAULT_TURNAROUND_S` stay: net/store.rs, net/cycle.rs and many tests read them. Landing 4 takes them.
- No acceleration, fare, icon or colour yet: nothing would read them, and later landings add their own. No
  row for metro, intercity, rubber-tyred metro or maglev.

## Every reader, and where it goes

Searched on master 12-24 for each name; tests that only pass `DEFAULT_DWELL_S` as an argument are left out (they don't change).

| Read today | Reader | Becomes |
|---|---|---|
| `FAMILY_CAR` | net/edit.rs:170 `line_car` | `line_type`; `line_car` goes |
| `FAMILY_CAR`, dwell, turning, the 4 and the 2 | net/edit.rs:463-470 `fit_kind` | both types from `of_line`; "over `max_cars` becomes `new_cars`, where the type has one", the same outcome for all four |
| `line_car().v_cap()` | net/edit.rs:233 `line_top` | `line_type(l).spec().top_kmh / 3.6` (the same division) |
| `line_top` | net/edit.rs:238 `line_run_top`; wasm/lines.rs:862 `set_line_limit` | no edit |
| `line_run_top` | service/build.rs:154; wasm/money.rs:334 `line_stretch_speeds` | no edit |
| `line_car().spec().car.fleet` | wasm/money.rs:579 `fleet_kind` | `line_type(l).spec().fleet` |
| `fleet_kind` | wasm/money.rs:99, :541; wasm/edits.rs:1344; wasm/kept.rs:277 | :99 as below, the rest no edit |
| `FLEET_ROWS` running costs | wasm/money.rs:99-100 `line_run_rates` | new `run_costs(n, l)`: the type's pair, or the bus's or boat's fleet row with 0.0 a car |
| `FLEET_ROWS` price, vehicle | wasm/edits.rs:219, :307, :1344; wasm/money.rs:463, :594 | no edit |
| dwell, turning, platform, price by kind | wasm/money.rs:47 `kind_defaults` | deleted, its three callers read the table |
| `kind_defaults(3)` | app/src/workers/clockEdits.ts:413; app/src/workers/clockMoney.ts:249; bin/frontier.rs:186 | `TRAIN_TYPES.tram`; in frontier `TrainType::Tram.spec()` |
| four run cost constants | wasm/money.rs:64 `money_params`, :559-567 `FLEET_ROWS` | `money_params` reads the Train and HighSpeed rows, same order and length |
| the same | wasm/t1071_tests.rs:481; wasm/tests/blueprint_tests.rs:280 | read the row; the expected 4.0 and 2.0 stay written out |
| `spec()` dwell, turning | wasm/rebuild.rs:1053-1058 `family_ops` | `of_line(tram or not, false)` before and after |
| the same | save/decode.rs:715-719 `bump_tram_dwell` | the Tram row; the old 15 s stays written there |
| `line_params` | bin/realsave.rs:335, :366; params.rs tests | moves from `TrackKind` to `TrainType`, clamping to `max_cars` |
| own 30 and 180 | bin/frontier.rs:30-31 | the Train row |
| `TRAM_NEW_CARS`, `TRAM_MAX_CARS` | app/src/workers/clockEdits.ts:414, :590 | `TRAIN_TYPES.tram.newCars`, `.maxCars`; other lines keep their 255 |
| `NEW_LINE.train` dwell, turning | app/src/workers/clockEdits.ts:410 | `TRAIN_TYPES.train`; `NEW_LINE.train` keeps only its trains |

**Copies that stay, each with its landing**: demand's `TRAM_CARS`, `crush` and the app's `vehicleCarCapacity` (2); `TRAM_BRAKE` (3); dwell
and turning stored on each line, `line_fast` (4); 320 and 160 in LineTopSpeed.tsx and four hovers (5). Demand's source is not touched, so its
WASM and stored trip counts stay as they are. The comment on `TRAM_CARS` naming `riders_scale` stays true.
Found on the way, not done here: `ferry::Boat::price` and `Boat::run_km` have no reader and repeat the fleet rows.

## How the app gets it

From the same generated file as the track kinds, app/src/game/trackSpecs.ts: `render_ts` in app_tables.rs also writes `TRAIN_TYPES`, keyed
`train`, `highSpeed`, `tram`, `monorail`, with every field in the table above but the fleet number, plus `carPrice` read from
`FLEET_ROWS`. The one writer (`write_track_specs`) and the one check (`track_specs_file_is_current`) cover it, so the two can't drift.
`FLEET_ROWS` and `FleetRow` become visible in the crate for that. App code imports it straight from the generated file.

## Wiki and docs

Every page must read the same afterwards. The numbers under `wiki/read/` don't change; only names in "In the code:" lines do.

| Page | Markers that move |
|---|---|
| wiki/train-speed.md | the train's, high-speed train's and tram's top speed, the dwell. The two radius figures and the brake stay the track's or the constant's |
| wiki/train-length-and-cars.md | the five running-cost markers. The two car prices stay |
| wiki/line-capacity.md | the four top-speed markers in "Track", the dwell and turning ones in "Platforms" and "Turning" |
| wiki/stop-times.md | the dwell and the turning default |

New form: `{{sim/src/track/params.rs:TRAIN.run_train_km|0}}`. Fix the names in each "In the code:" line too.
Docs: docs/track-and-service.md (the table's name where the two train kinds, the tram's defaults, running cost and `NEW_LINE` are described) and
docs/code-map.md (the lines on params.rs and trackSpecs.ts). checks/reach-known.json names `line_car` in five entries: rename them to `line_type`.

## Steps, the crate compiling after each

0. In the fresh tree, before any edit: build the WASM and take the "before" reading (see the check below).
1. params.rs: add `TrainType`, `TrainSpec`, the four rows, `TRAIN_TYPES`, `of_line`, `line_params` on `TrainType`. Nothing reads them yet.
2. net/edit.rs: `line_type`, `line_top`, `fit_kind`. wasm/money.rs: `fleet_kind`. Then `line_car` goes.
3. wasm/money.rs: `run_costs`, `line_run_rates`, `money_params`, `FleetRow` down to price, one running cost per vehicle-km (buses and boats)
   and vehicle. With it the two tests and the four constants.
4. wasm/rebuild.rs, save/decode.rs, the two bin files.
5. app_tables.rs and wasm.rs visibility, then write trackSpecs.ts with its ignored test.
6. App: clockEdits.ts, clockMoney.ts, clockState.ts, newLine.ts. After this nothing calls `kind_defaults`.
7. Delete `kind_defaults`, `CarSpec`, `FAMILY_CAR`, `TrackSpec`'s `dwell_s`, `turnaround_s` and `car`, and `line_params` on `TrackKind`.
8. Wiki, docs, reach-known.json, then the checks.

Edit time: nothing new per edit. A line's type is one lookup where `line_car` was one. Derived state: none; trackSpecs.ts is generated
and checked by a test, as today.

## What the player will see

Nothing. No figure, string or save byte changes, so no changelog item and no strings to review.

## Not asked for

Nothing.

## Deletes

symbols: CarSpec, FAMILY_CAR, line_car, kind_defaults, RUN_COST_TRAIN_KM, RUN_COST_CAR_KM, HS_RUN_COST_TRAIN_KM, HS_RUN_COST_CAR_KM, TRAM_NEW_CARS, TRAM_MAX_CARS, TRAIN_DWELL_S, TRAIN_TURN_S

`TrackSpec`'s three fields go too, but their names live on elsewhere, so the check can't list them. No old model is left beside the new one.

## Production files

- trainworld/sim/src/track/params.rs#TrainType#TrainSpec#TRAIN#HIGH_SPEED#TRAM#MONORAIL#TRAIN_TYPES#CarSpec#FAMILY_CAR#TrackSpec#REGULAR#TRACK_SPECS#TrackKind#line_params#V_TOP#V_HSR#TRAM_V_CAP_KMH#RUN_COST_TRAIN_KM#RUN_COST_CAR_KM#HS_RUN_COST_TRAIN_KM#HS_RUN_COST_CAR_KM#kind_tests
- trainworld/sim/src/track/net/edit.rs#line_car#line_type#line_top#fit_kind
- trainworld/sim/src/track/wasm/money.rs#kind_defaults#money_params#line_run_rates#run_costs#FleetRow#FLEET_ROWS#fleet_kind
- trainworld/sim/src/track/wasm.rs#use
- trainworld/sim/src/track/wasm/rebuild.rs#family_ops
- trainworld/sim/src/track/save/decode.rs#bump_tram_dwell
- trainworld/sim/src/app_tables.rs#render_ts
- trainworld/sim/src/bin/realsave.rs#main#use
- trainworld/sim/src/bin/frontier.rs#build#use#TRAIN_DWELL_S#TRAIN_TURN_S
- trainworld/sim/src/track/wasm/t1071_tests.rs#a_periods_run_rate_has_the_trains_finishing_after_service_ends
- trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#blueprint_construct_run
- trainworld/app/src/game/trackSpecs.ts#*
- trainworld/app/src/game/newLine.ts#NEW_LINE
- trainworld/app/src/workers/clockEdits.ts#applyInner#use
- trainworld/app/src/workers/clockMoney.ts#moneyState#use
- trainworld/app/src/workers/clockState.ts#TRAM_NEW_CARS#TRAM_MAX_CARS
- trainworld/checks/reach-known.json
- trainworld/docs/track-and-service.md
- trainworld/docs/code-map.md
- trainworld/wiki/train-speed.md
- trainworld/wiki/train-length-and-cars.md
- trainworld/wiki/line-capacity.md
- trainworld/wiki/stop-times.md
- trainworld/wiki/read/train-speed.md
- trainworld/wiki/read/train-length-and-cars.md
- trainworld/wiki/read/line-capacity.md
- trainworld/wiki/read/stop-times.md

## Tests

New, both in `kind_tests` of params.rs, their comment citing `docs/track-and-service.md` "Trains and lines":
- `t7691_type_rows_hold_todays_values`: every field of the four rows against the figures in the table above, written out as numbers; the top speed
  equal to its track kind's cap, the longest train to its kind's longest platform; the tram's `riders_scale` equal to demand's `TRAM_CARS`.
  Landings 2 and 7 change this test on purpose.
- `t7691_a_lines_type_follows_its_stops_and_fast`: `of_line` for families 0 to 3 with and without fast.

Existing tests that hold the behaviour, expected results unchanged: `t4485_monorail_cars_are_a_fleet_of_their_own` and the high-speed
fleet test with `LHS1` (fleet_tests.rs), `blueprint_construct_run` (the whole `money_params` list in numbers), the tram dwell and turning
tests in tram_tests.rs and rebuild_tests.rs, `tram_rows_hold_annitas_prices` (calls `line_params` on the type now),
`track_specs_file_is_current`. No expected result changes: if one does, stop and report it.

## The check that nothing changed

**One comparison, bit for bit, by the builder**: a one-off script in its scratch folder opens the typical and the big player's save
(the two in checks/player-saves.json, kept in artifacts/trainworld/perfbench/saves/) in the tree's own track WASM and writes a reading;
`extract` in tools/old-save-survey.mjs shows how a save is opened. Step 0 reads the untouched tree, the end reads the finished one, and the
two files must be the same bytes. Numbers are written as their 64 bits, so no rounding hides a difference.
- Per line: running costs an hour (`line_run_rates`), costs to construct, line rows and summary (trips, trains, delay), stop times of
  both runs, stretch speeds with their reasons, dwell split.
- Whole game: `money_params`, vehicles owned and needed, upkeep, `lines_info`, and the bytes `save()` writes (hashed).
- First read the typical save twice in step 0: if two readings of one build differ, stop and say which value does.
- Take the last reading before any rebase, so both are the same master.

**Money**: the readings above are everything the clock charges from (`line_run_rates` times the country's factor, upkeep, car prices), and the app's
arithmetic on them isn't edited.
**Trips**: demand's source isn't edited, and what it is given (stop times, trains an hour, cars, tram flags) is in the readings. The
landing's figure diff, the orchestrator's, confirms it: `agent_cargo.py figures --player typical --rounds 3 --lines <csv>` before
and after, then `--player big`, the "loads hash" line equal and the two csv files identical.
**Saves**: editing save/decode.rs makes the landing run held-saves.mjs by itself; nothing needs approving there. The builder doesn't run it.

## Done command

From the maps root, in the tree. `tools/worker_allowlist.py` allows the listed commands for a Claude and a Gemini worker (the typecheck and
the scratch script were not asked):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test write_track_specs --ignored` (step 5, writes the file)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `check`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (step 0 and the end) and the scratch script after each
- `venv/Scripts/python.exe trainworld/tools/wiki_build.py`, then `git diff` on wiki/read: only "In the code:" lines differ
- the typecheck and `node trainworld/checks/gates.mjs`
- one game run with play.mjs on the tree's own Vite: a new tram line gets 2 cars and its car stepper stops at 4; a new train line gets the
  length last set

Budget row: "Trip figures, sim", plus the one comparison above and the one game run the app edits need. No benchmark. No fixture is needed:
no new test lays track.

## Beside the open work

- **T-7661** (building): it holds wasm/lines.rs, wasm/route_search.rs, wasm/saves.rs, wasm/mend.rs, runs.rs, world/load.rs, turn_tests.rs and
  tram_tests.rs. This plan edits none of them. Shared: docs/track-and-service.md only, in other sections.
- **T-7200** (landing soon): it holds service.rs, wasm/schedule.rs, timing/tests.rs, line_tests.rs, types.ts, clockSnapshot.ts, infoRows.ts and
  protocolState.ts. This plan edits none of them. Shared: docs/track-and-service.md in other sections, and wiki/stop-times.md, where T-7200 rewrites the
  "Waiting" line right under the two lines changed here. That would conflict on rebase, so T-7200 lands first.
- All three can build at the same time; this one can start now.
- **T-7692** (acceleration), **T-7694** (the switch) and **T-7595** (tram room) edit params.rs or read the table, so they start after this lands.

## Estimate

60 minutes, one run: the last two monorail landings took their builders 19 and 22 minutes (T-4484, T-4485); this one touches about twice the
files, builds the WASM twice and adds the reading. Builder: Opus or Astra, as T-7581's plan says for sim work.

VERDICT: simplest
