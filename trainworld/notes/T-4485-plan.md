# T-4485 plan: monorail cars, fleet and lines (stage M3 of T-4335)

**Call made mid-build, 12-20 19:29 (orchestrator, to t4485):** Review PASS (Opus, artifacts/trainworld/review/t4485-review.md): nothing to fix. Run your full tests (agent_cargo.py test --full), node trainworld/checks/held-saves.mjs (the save keeps the monorail fleet), gates.mjs --change feature, write your notes and changelog item, and report. Ask before changing any test's expected result, loosening a check or changing a rule.

Written against master 577698307 plus the t4335 tree (T-4483 built: monorail kind 5, R109 joins) and the t4484 diff
(on_sight, ramp fields). Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `checks/` or
`docs/`. Readers' line numbers are master's; params.rs rows move in those trees. Nothing here was run.

**Differs from the task text, plainly:**
- **Split in two landings** (about 220 changed lines is past one 90-minute run). T-4485 is the sim: the car, its
  fleet, monorail lines, quote rows. A new task, "Every fleet as one list in the clock worker and saves"
  {after:T-4485}, before T-4486, does the crash recovery's one list and the save's `fleetMonorail`. No player can lay
  monorail until T-4486, so nothing is lost between them.
- **Fleet 8, not 7**: Articulated buses took 7 (T-5565) after the design, so `FLEETS` goes 8 to 9.
- **No save level**: a line's kind comes from its stops (as a tram line's does), so the network bytes don't change; a
  new header field is caught by `headerUnread` on older builds without one.
- **Monorail cars sit in the quote's "new cars" row**, as their noun is "train" (design 2.2), so no new string.

## Her calls, built in
- "no snapping always fine", "yeah", "not now" (12-20): nothing here touches snapping, curves or slopes.
- "track type joining ... explicitly allowed between trams, high speed, and trains": R109 (T-4483) keeps a monorail
  line's stops all on monorail track, which is why a line's kind can be read from its stops.
- "monorail below ground is a refusal": T-4483's; nothing here.

## Goals and track rules
- No goal moves. The one new refusal is high-speed trains on a monorail line (`LineSchedule`, as a tram line has
  today): a line edit no tool offers, in no goal's list (Track 4 and 9 are track and stations).
- Track rules: adds 0, removes 0. R26 (train line off tram track) and R109 cover where monorail lines run.

## Simplest model and invariant
- **Invariant: each fleet is one row, and a line's trains are one track kind's car.**
  - `FLEET_ROWS` (money.rs) holds per fleet number its price, running cost a train-km and a car-km, and its vehicle
    noun (1 trains, 2 trams, 3 buses, 4 boats). It replaces `CAR_PRICES`, `BUS_FLEETS`, `BOAT_FLEETS`, edits.rs
    `VEHICLE` and the hand-written sum in `running_cost_with`. `FLEETS` is its length.
  - `CarSpec` keeps `riders_scale` and `fleet` (which row); its `price`, `run_train_km`, `run_car_km` go, so a price
    lives once.
  - **A line's family is the highest family among its stops** (`Network::stops_family`; trams also run on rail track,
    so a tram stop makes a tram line). `stops_tram` becomes `stops_family == 1`, so the tram rule and the monorail rule
    are one rule.
  - `params.rs FAMILY_CAR: [TrackKind; 4] = [Regular, Tram, Busway, Monorail]`: the kind whose car each family's lines
    run. `Network::line_car(l)` is HighSpeed when `line_fast`, else `FAMILY_CAR[line family]`. `fleet_kind` reads its
    `car.fleet`, `line_top` its `v_cap()`. For every existing line this gives today's fleet and top speed exactly
    (Regular 160 = `V_TOP`, HighSpeed 320 = `V_HSR`, Tram 75).
  - Track quote rows: `TrackSpec.quote_rows: (double, single)` in place of costs.rs's chain (rail (2,1), high speed
    (3,6), tram (4,7), street tram (5,8), busway (9,9), monorail (10,13), new `MONORAIL_ROW` 10).
- **Why nothing simpler works:** a `line_monorail` flag beside `line_tram` and `line_fast` adds a branch to
  `fleet_kind`, `line_top`, `running_cost_with`, the quote, `VEHICLE` and `CAR_PRICES` each, six hand lists to keep in
  step; storing a kind per line would need a save block and repair when stops change, which the stops already say.

## Changes (T-4485)
- **params.rs:** `MONORAIL_CAR_PRICE` 3.0; `CarSpec` trimmed; the monorail row's `car` is fleet 8, riders 1;
  `FAMILY_CAR`; `quote_rows` on `TrackSpec` and every row; `MONORAIL_ROW`. `family`'s doc says a line runs its stops'
  highest family's car.
- **wasm/money.rs:** `FLEET_ROWS` (9 rows, ordinary to Articulated as today, then monorail at 3.0 and rail's running
  costs, vehicle 1); `fleet_kind` from `line_car`; `running_cost_with` one sum over the rows; `blueprint_cost_items`
  keeps its four car rows in today's order and kinds (5 trains, 11 buses, 15 trams, 13 boats), each summing the
  fleets of that vehicle; `kind_defaults` reads the row's price; `fleet_price`, `fleet_needed`'s and `cars_needed`'s
  docs say "by fleet number (`FLEET_ROWS`)".
- **wasm/edits.rs:** `pay_owed_step` and `line_car_value` read row prices; `take_bought_vehicle` reads row vehicles.
- **wasm.rs:** the `use` list.
- **net/edit.rs:** `stop_family` (a station with platform and no berth: its `node_kind`'s family), `stops_family`,
  `tram_stop` and `stops_tram` from them, `line_car`, `line_top`; `fit_kind` compares families (fast off unless
  family 0; dwell and turnaround by `FAMILY_CAR`; the cars cap stays tram's); `write_line_with_service` refuses
  `fast` unless the stops' family is 0.
- **net/costs.rs `Rows::track`:** the row from `quote_rows`.

## Deletes
- `CAR_PRICES`, `BUS_FLEETS`, `BOAT_FLEETS`, `VEHICLE`, `CarSpec.price/run_train_km/run_car_km`, the per-fleet
  terms in `running_cost_with`, costs.rs's kind chain for quote rows. `SINGLE_ROW_OFFSET` and the row consts stay as
  the rows' values (the app copies them).
- The split task deletes the eight `set_fleet*` setters (below).

## Readers, from a search (owner: wasm/money.rs `FLEET_ROWS` unless named)
- **`CAR_PRICES`:** wasm.rs:527; edits.rs:215, :1329; money.rs:572, :579, :583, :588, :657, :669.
- **`BUS_FLEETS`, `BOAT_FLEETS`:** money.rs:577-588, :646, :648 (bus.rs:143 and ferry.rs:80 `fleet()` stay).
- **`VEHICLE`:** edits.rs:304-306.
- **`FLEETS`:** wasm.rs:70, :396, :527; kept.rs:152, :1428; money.rs:336, :602, :611, :619-620, :644, :660-669;
  edits.rs:215, :219, :304. All follow the length.
- **`fleet_kind`** (owner: `Network::line_car`): kept.rs:297 (cache key, fits 8); money.rs:341, :636, :652;
  edits.rs:1329.
- **`CarSpec` fields:** money.rs:110 `kind_defaults` (price), :350-351 (tram running costs); params.rs:445, :466,
  :489, :510, :533 and the t4335 monorail row (`..REGULAR`).
- **`stops_tram` / `tram_stop` / `line_tram`** (owner: net/edit.rs `stops_family`): net/edit.rs:109, :113, :147,
  :437, :506; net/cycle.rs:128, :1237, :1263; net/validate.rs:635; wasm/gap.rs:532, :540; wasm/lines.rs:123, :1247,
  :1257, :1297, :1518; wasm/order_table.rs:69; service/build.rs:72; wasm/route_search.rs:128; wasm/rebuild.rs:1068
  (retype; monorail never retyped, R109); wasm/service.rs:1171 `line_mode`, wasm/touched.rs:115 (app, T-4487);
  save/decode.rs:701; bin/realsave.rs:746 (T-4490); bin/frontier.rs:280, bin/edit_fuzz.rs:524; tests
  rebuild_tests.rs:623-739, tram_tests.rs:64-123, station_join_tests.rs:363-385, order_table_tests.rs:79.
- **`line_top`:** net/edit.rs:212, :217; wasm/lines.rs:840 (`set_line_limit` clamps a monorail line to 80).
- **`fit_kind`:** crossovers.rs:1171, :1652, :1746; detour.rs:109; edits.rs:133.
- **Quote row codes:** net/costs.rs:127-128; params.rs:178-186; wasm/bus_tests.rs:1154, :1159;
  app/src/ui/Blueprint.tsx:33-42, :67-69, :90-110 (its own copy: rows 10 and 13 read as rail until T-4486 words them).

## What the player will see
Nothing after this landing: no tool lays monorail track until T-4486, and every train, tram, bus and ferry line keeps
its fleet, prices, running costs and top speed. Once monorail can be built, a monorail line runs US$3M cars from a
fleet of its own at up to 80 km/h, with a train's running costs; it has no high-speed option, and its line speed
limit goes up to 80. Construct's quote counts its cars in the "new cars" row.

## Not asked for
- Idea: research found monorail tyres use 25-30% more energy than steel wheels. Should monorail running costs be a bit
  above a train's (say US$5 a train-km), or stay equal as the design has them?

## Edit time and derived state
- **Edit time ok.** `stops_family` walks a line's stops as `stops_tram` does (no early stop at the first tram stop,
  same order of work); the running cost is one loop of 9 in place of 9 terms; no new scan or cache skipped.
- **Derived state: none.** The line's kind is read from its stops on each call, as tram lines' is today.

## Production files (T-4485)
- trainworld/sim/src/track/params.rs#CarSpec#TrackSpec#REGULAR#TRACK_SPECS#MONORAIL_CAR_PRICE#MONORAIL_ROW#FAMILY_CAR
- trainworld/sim/src/track/wasm/money.rs#FLEET_ROWS#FLEETS#CAR_PRICES#BUS_FLEETS#BOAT_FLEETS#fleet_kind#running_cost_with#blueprint_cost_items#kind_defaults#fleet_price#fleet_needed#cars_needed
- trainworld/sim/src/track/wasm/edits.rs#pay_owed_step#take_bought_vehicle#line_car_value
- trainworld/sim/src/track/wasm.rs (use list)
- trainworld/sim/src/track/net/edit.rs#stop_family#stops_family#tram_stop#stops_tram#line_tram#line_car#line_top#fit_kind#write_line_with_service
- trainworld/sim/src/track/net/costs.rs#track
- trainworld/sim/src/track/wasm/tests/fleet_tests.rs#t4485_monorail_cars_are_a_fleet_of_their_own

## Done command and tests (T-4485)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/gates.mjs --change feature`.
- New test `t4485_monorail_cars_are_a_fleet_of_their_own`, a copy of `high_speed_trains_are_a_fleet_of_their_own`
  (fleet_tests.rs:273) with `set_route_kind(5)` and 120 m platforms. It must show: the planned line's train quote is
  its cars at 3.0; constructing buys `fleet_needed()[8]` cars at 3.0 each and none of fleets 0 and 1; stretch speeds
  80 with reason 0; running cost is 4 a train-km plus 2 a car-km; `set_line_fast(id, true)` is refused and the line
  stays ordinary; `set_line_limit(id, 120)` gives 80; before construction the quote has a kind-5 row of the monorail
  cars and track rows with code 10 and none with 1 or 2; `kept_check` is empty; a saved and loaded copy needs the same
  fleet 8 and no fleet 0.
- **Stop rule:** if `high_speed_trains_are_a_fleet_of_their_own`, any test in tram_tests.rs or rebuild_tests.rs,
  `a_busway_costs_runs_buses_at_its_speed_and_saves`, the bus and boat size tests (bus_tests.rs:1667-1681,
  ferry_tests.rs:269-277) or any running cost test changes result, stop and report: every existing line must keep its
  fleet, price and running cost.
- **Budget:** "Trip figures, sim" without `--full` (no save holds monorail; existing lines' figures don't move). No
  WASM build or game run.

## The split task: "Every fleet as one list in the clock worker and saves" {after:T-4485}, before T-4486
- **Invariant: the app reads and writes owned fleets only as one list by fleet number** (WASM `fleets()` and
  `set_fleets(list)`, 0 past the list's end), and the save header's names for them are one table,
  `FLEET_FIELDS` in app/src/workers/saveFile.ts, in `FLEET_ROWS` order, ending `fleetMonorail`.
- Changes: money.rs `fleets`, `set_fleets`, the eight setters deleted; clockPanic.ts `Counts` holds `fleets`,
  `countsNow`, `reopened`, and `newModel` logs an error when `fleets().length` differs from `FLEET_FIELDS` (as for
  SLOTS); clockSaveOpen.ts `header` writes each fleet from the table when not 0 (`fleet` becomes optional, as the other
  seven are), `loadGame` sets them from it, `newGame` calls `set_fleets` with none; clockEdits.ts `withAutoFast` and
  clock.worker.ts `debugCash` use the list; saveFile.ts `SaveHeader.fleetMonorail`, `HEADER_FIELDS`; sharedSave.ts
  `FIELDS`; checks/incremental-state-rows.mjs:266, checks/t4153-net.mjs:350; t1071_tests.rs:605, reach_tests.rs:189.
- Readers of the setters: money.rs:29-117; clockPanic.ts:40, :46, :285-292; clockSaveOpen.ts:34-35, :368-375,
  :453-457; clockEdits.ts:79-80; clock.worker.ts:1086. Header readers left as they are: demandCache.ts:90-95
  (`?? 0`), pipeline/realnet.py:1396-1415 and bin/realsave.rs:701-763 (monorail's fleet there is T-4490's).
- **A bug it fixes, read in code, not run:** `newGame` zeroes five fleets by name and misses Articulated buses and
  Small and Large boats, and `load` doesn't reset fleets, so a new empty game keeps those spares from the game before.
  One changelog item (`--fix`) if the game run shows it.
- The per-fleet getters stay for the Money tab (clockMoney.ts:245-259); T-4487 moves it to `fleets()` with
  `FLEET_FIELDS` and deletes them.
- Done: Rust test that `set_fleets` of 1 to 9 reads back, a shorter list zero-fills and a longer one is cut; typecheck;
  `agent_cargo.py wasm`; `node trainworld/checks/held-saves.mjs` (load path); `node trainworld/checks/boot-smoke.mjs
  --city nyc`; 1 play.mjs run: a save with Articulated buses or Small or Large boats, then a new empty game, Money tab
  shows none. Budget "App logic". About 80 lines, 50-60 min, Gemini Neon.

## Later stages, what changed for them
- T-4486/T-4487: the app needs a line's car (line info's `tram` flag today, touched.rs:115): send `line_car`'s kind
  number in its place, so the Money tab picks the fleet by `FLEET_FIELDS` with no per-mode test; Blueprint.tsx words
  quote rows 10 and 13. T-4490: realsave.rs counts fleets by `fleet_kind`.

## Estimate
- T-4485: about 170 lines (fleet table and its readers 60, lines 25, quote rows 15, deletes, test 50). Similar: T-6484
  (+93/-55) 89 min launch to landing; T-5565 (Articulated buses, a fleet of its own, +340/-86, with app) about 3 h;
  12-20's T-4483 planned at 65-80 min. **75-90 min, Gemini Neon**, launched once T-4484 has landed (both edit
  params.rs rows). The split task: 50-60 min.

VERDICT: simplest
