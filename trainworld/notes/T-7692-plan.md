# T-7692 plan: each train type can have its own acceleration

**Call made mid-build, 12-26 08:39 (orchestrator, to t7692):** Review of T-7692 (Neon and two Helium reads): one finding, everything else clean (figures equal to the bit by reading, nothing left on the old constant). Finding: build_run (service/build.rs) now takes motion from on.cycle.motion, which comes from run_type over the runs' platform nodes. Master read net.line_tram(l), so the line's saved stops, and the same function still uses net.line_type(l) for top speed. In a joined rail and tram station, where a stop names the tram anchor but the run serves it from the rail one, the two can give different types. That changes nothing at today's values, but would once they differ. Neon suggests net.line_type(l).spec().motion() in build_run. Mind the other side: the router prices the line with cycle.motion, and the price it finds must be the price that is stored (t6348_router_price_is_the_stored_price). If build_run alone changes, those two could part. So check whether the two types can really differ for a saved line; if they can, use one source for both the search and the built run of a saved line, and keep run_type for stops not saved yet. Add a test on such a joined station with two clearly different motions if one can be built small; if it can't differ, say why and leave the code. cycle.rs is one line under the 2,000-line limit: don't squeeze anything more for it; if you need room, move something out. Module tests, agent_cargo.py check, gates, then report. Don't commit. The task is for 0.6 and isn't merged yet; other Rust jobs go first, so expect to wait for cores.

**Call made mid-build, 12-26 08:42 (orchestrator, answering t7692's question 1):** Yes to all three. (1) d.stops and d.fast for CycleInput and the full proposed order for order_floor: fine, as long as every place that asks for a line's motion gets it from the line's own type by one rule. (2) Set TRAM.accel to 0.8 temporarily for the joined-station test, once; write old and new times in notes/T-7692.md, restore 1.0 and show with git diff that params.rs is back before the closing checks. Keep in the suite only what holds at 1.0, no test hook. (3) Leave edit-work to the landing: the landing agent rebases and counts. Don't rebase yourself. Question: "A stored Auto stand-in can have a different family from serves. I will use d.stops and d.fast for CycleInput and the full proposed order for order_floor. To test distinct motions without a permanent test hook, may I temporarily set TRAM.accel to 0.8 for just the joined-station test then restore 1.0 before all closing checks? Alternative is testing only the selected type and equal current rates. Also HEAD...master differs in sim and app so edit-work requires a rebase. Leave that count to landing?"

**Call made mid-build, 12-26 15:29 (orchestrator, to t7692):** You were stopped this morning only so 0.5.2 could have the computer; nothing was wrong with your work. 0.5.2 is out, so go on where you were: compare your diff with the plan's list, finish what's missing, then the tests of your brief. The computer is busy for the next half hour: claim at most 3 cores and wait your turn. Don't rebase; the landing agent does that. T-7777 landing 2 (tree t7777c) adds a CycleRuns literal in cut_off.rs: name in your report that it needs the motion field.

Landing 3 of notes/T-7581-plan.md. Written 12-24 against master c9a60f42d (T-7691 is in). Nothing here was run.
Paths are under `trainworld/sim/src/track/` unless they say otherwise.

**One step past the design's line**: braking moves into the type's row together with acceleration. Today two places choose the braking by asking
"is it a tram"; passing acceleration beside it would add a second such choice in both. The tram's braking stays 0.9.

## Simplest model and the invariant

**Invariant**: how a train speeds up and brakes is one small value, `Motion { accel, brake }`, read from its type's row. The run code and the
route search take it whole and never ask what kind of train it is.

- `TrainSpec` gets two fields. `accel` is a factor on the three bands (1.0 up to 60 km/h, 0.5 to 200, 0.3 above), 1.0 in all four rows. `brake` is m/s², `BRAKE` in
  all four. `TrainSpec::motion()` gives the pair.
- The speeds where a band ends don't move: a factor of 0.8 is 0.8, 0.4 and 0.24 m/s² over the same bands.
- In profile.rs every function that takes `br` takes the `Motion`, and `acc_dist`, `acc_v2` and `accel` take it too. `Stretch` keeps it in place of its `br`.
- `Run.tram` is read only to choose the braking and in one comparison, so it becomes `Run.motion`, set where `tram` is set (`build_run`).
- `CycleRuns` and `CycleInput` gain `motion`. They keep `tram`, which also says which track a line may use.
- `Motion::default()` is the Train row's: `Run`'s default is used for buses and boats, which never read it.

**Why nothing simpler works**: a factor on the top speed or a time added at each stop would be wrong on short hops, where a train never reaches its top speed.
A global set before each run would be hidden state inside the search.

**Same figures at 1.0**: each band's rate is multiplied by 1.0, which returns the same bits, and each formula keeps its order of operations.
The builder must not rearrange them.

## Places that change

| File | Function | Change |
|---|---|---|
| params.rs | `TrainSpec`, `TRAIN`, `HIGH_SPEED`, `TRAM`, `MONORAIL` | the two fields; `Motion` and `motion()` are new; `TRAM_BRAKE` goes |
| profile.rs | `acc_dist`, `acc_v2`, `accel`, `brake`, `segment`, `cross`, `hop`, `stand_loss`, `Stretch`, `hops`, `run`, `run_with`, `plan_holds`, `run_planned` | take the `Motion` |
| service.rs | `Run` | `motion` for `tram`; `Run::brake` goes |
| service/build.rs | `build_run`, `hops` and hold calls, `same_build`, `same_track` | set and pass `motion`; compare it |
| net/edit.rs | `line_type` | its body shared with a new `run_type(runs, fast)`, for stops not saved on a line yet |
| net/cycle.rs | `CycleInput`, `CycleRuns`, `Leg::stand`, `plain_cycle`, and the test-only `fixture_path` | carry `motion`; `stand` reads it |
| net/aims.rs | `order_floor` | the same `motion` |

- `CycleInput` takes `fast` from the line data it is given (`LineData::fast`). The other two take it from the saved line, or false where there is none.
- **One case where type and `tram` differ**: `CycleInput` also counts a line as a tram's when its old path lies on tram track (`path_tram`). Its type then comes from its
  stops alone. Both brake at 0.9 today, so no price moves.

## Readers (searched 12-24)

| Thing | Readers |
|---|---|
| `BANDS` | profile.rs:49-54, :67-73, :81-88, :140-153, :224-234 |
| `ACCEL_LOW`, `ACCEL_HIGH`, `ACCEL_TOP` | profile.rs:49; tests.rs:2000; the wiki and its "In the code:" line |
| `BRAKE` | net/cycle.rs:668; profile.rs:628 and tests :1026-1033, :1065; service.rs:278; tests.rs:1995, :1996; wiki/train-speed.md:11 |
| `TRAM_BRAKE` | net/cycle.rs:668; service.rs:278; profile.rs:1065; wasm/tram_tests.rs:86; wiki/train-speed.md:9, :24; docs/track-and-service.md:509 |
| `Run.tram` | service.rs:102, :278; service/build.rs:74, :761, :780 |
| `Run::brake()` | service/build.rs:278, :279, :320, :321, :328, :330 |
| `stand_loss` | net/cycle.rs:668; tests in profile.rs |
| `CycleRuns { .. }` written out | net/aims.rs:331; net/cycle.rs:233, :1516, :1542; tests in cycle_tests.rs, balloon_tests.rs, cycle_price_tests.rs, order_table_tests.rs, stubturn_tests.rs, tram_tests.rs:670, :1641, :1689, turns_tests.rs:260, :1417 |
| `profile::run` outside profile.rs | tests only: tests.rs:1985, :1999; wasm/cycle_price_tests.rs:78; wasm/limits_tests.rs:61 |

- The app has no copy of the bands: it draws trains from the sim's phases. So neither field is written to trackSpecs.ts, and nothing in `app/` changes.
- Buses (`BUS_ACCEL`, bus.rs) and boats (ferry.rs) have rates of their own and stay as they are.
- `SIGNAL_BRAKE` (how close trains may follow) isn't a train's braking; it stays.
- **Kept timetables**: timing.rs `Built::prof` keys a kept profile by the free run's time, length and number of phases. A changed `Motion` changes that time, so no stale
  one is taken. The other rates are read again on each build of a line.

## Stops and waypoints

No difference between them: only stands enter the run code, and both reach it as today.

## What the player will see

Nothing. Every type's factor is 1.0. No strings and no changelog item.

## Not asked for

Nothing.

## Edit time and derived state

The type is read once per line, before the search, never inside its loops. The bands' loop gains one multiplication. No scan and no cache. Derived state: none
(`Run.motion` is rebuilt with its run, as `tram` is). No track rule row is added or removed; no refusal changes.

## Deletes

symbols: TRAM_BRAKE

`Run::brake` and `Run.tram` go too; their names live on elsewhere, so the check can't list them.

## Production files
- `trainworld/sim/src/track/params.rs#Motion#TrainSpec#TRAIN#HIGH_SPEED#TRAM#MONORAIL#BRAKE#TRAM_BRAKE` (new: Motion)
- `trainworld/sim/src/track/profile.rs#*`
- `trainworld/sim/src/track/service.rs#Run`
- `trainworld/sim/src/track/service/build.rs#build_run#hold_plan#run_profile_planned#same_build#same_track`
- `trainworld/sim/src/track/net/edit.rs#line_type#run_type` (new: run_type)
- `trainworld/sim/src/track/net/cycle.rs#CycleInput#CycleRuns#Leg#plain_cycle#fixture_path`
- `trainworld/sim/src/track/net/aims.rs#order_floor`
- `trainworld/sim/src/track/net/cycle_tests.rs#CycleRuns`
- `trainworld/sim/src/track/tests.rs#high_speed_acceleration_takes_the_third_band`
- `trainworld/sim/src/track/wasm/balloon_tests.rs#CycleRuns`
- `trainworld/sim/src/track/wasm/cycle_price_tests.rs#CycleRuns#t6348_reversal_at_own_stop_out_of_order`
- `trainworld/sim/src/track/wasm/limits_tests.rs#a_piece_limit_slows_trains_there_only_is_free_and_clears_exactly`
- `trainworld/sim/src/track/wasm/order_table_tests.rs#CycleRuns`
- `trainworld/sim/src/track/wasm/stubturn_tests.rs#CycleRuns`
- `trainworld/sim/src/track/wasm/tram_tests.rs#CycleRuns#a_tram_line_runs_onto_rail_track_and_a_train_line_keeps_off_tram_track`
- `trainworld/sim/src/track/wasm/turns_tests.rs#turn_quote#planned`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#t7691_type_rows_hold_todays_values`
- `trainworld/docs/track-and-service.md`
- `trainworld/wiki/train-speed.md`
- `trainworld/wiki/read/train-speed.md`

The wiki's tram braking marker becomes the `TRAM` row's `brake`; the page reads the same. The docs say the factor is the type's, at 1.0 for all.

## Tests

- New in profile.rs, no fixture (the file needs no rule row, `UNKEYED` in checks/track-rules.mjs):
  - `a_factor_scales_every_band`: a 60 km run at 320 km/h with a factor of 0.8 against the time worked out by hand, as `high_speed_acceleration_takes_the_third_band` does for 1.0.
  - `stretch_retimes_match_whole_hops` gets a third case with a factor other than 1.0, so holds and slow zones use it too.
- `t6348_reversal_at_own_stop_out_of_order` (cycle_price_tests.rs) checks its price for a second, slower `motion` too: the braking and starting it adds is still what
  `profile::run` gives for that `motion`. No new test there: the gates want a rule row for one, and R21's is full.
- `t7691_type_rows_hold_todays_values` gains the two fields: 1.0 and 0.9 in all four rows.
- Existing tests change only in how they pass the value. No expected result changes: if one does, stop and report it.

**Every line runs as before, shown once**: `artifacts/trainworld/scratch/t7691/reading.mjs` (T-7691's one-off) writes stop times, stretch speeds, trips and costs of
the two player saves as 64-bit values. Copy it to this task's scratch folder, point `wasm` in its `read` at this task's tree (it names `.tw-trees/t7691`), and run it by its full path (a relative one is refused for Neon) before the first edit and at the end, before any rebase. The files must be the
same bytes. It reads lines as loaded, so the route search is covered by the Rust tests and by the edits in `edit-work.mjs`.

## Done command

From the maps root, in the tree (allowlist asked for the test and edit-work forms: allowed for both workers):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` and the reading, first and last
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`: the count against master in the same run
- `venv/Scripts/python.exe trainworld/tools/wiki_build.py`: only the "In the code:" line of wiki/read/train-speed.md differs
- `node trainworld/checks/gates.mjs`

Budget row: "Trip figures, sim", plus the edit count, since the search's inner code is touched. No game run (no app code changes) and no benchmark. The landing's
figure diff should be empty.

## Order, beside T-7694

- They share **params.rs** and **docs/track-and-service.md**. This one edits `TrainSpec`, its four rows and the brake constants; T-7694 edits the
  track rows, the `NEXT_` tables and the two `spec()` functions. Neither needs the other.
- **T-7694 goes first** if they run one after the other: T-7595 and every later landing with a changed number wait for it, and nothing waits on this one but landing 4.
- **They can also build at once.** The second to land rebases params.rs. The `NEXT_` rows are written over today's, so these two fields need no line there.
- Of the trees open now, only t7784 touches a file here (params.rs).

## Estimate

50 minutes, one run. T-4484 and T-4485, sim work of a similar kind, took their builders 19 and 22; T-7691 took 94 with app, wiki and more files. This is about 15
functions with the same change, the test literals, two WASM builds and two readings. Builder: Neon from 12-25 (sim only), Opus before.

VERDICT: simplest
