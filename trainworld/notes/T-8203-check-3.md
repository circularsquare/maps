VERDICT: simplest

1. Simplest model: one `Mode` enum (`Bus { brt: bool }`, `Ferry(Boat)`, `Track(TrainType)`) behind `Network::mode(l)` and stored once on `LineSvc::mode` in place of `ferry`, `brt`, `train`, with `LineSvc::bus` -> `plan` and `LineSvc::is_bus()` -> `off_track()`. No old model or fallback stays beside it, and leaving `LineData::pick` and the three separate save fields alone avoids ~180–190 churned sites with no simplification.
   rule: Each line keeps its own mode (bus, ferry, or train type), and a new rail line started with a tram stop begins with 2 cars while other new rail lines begin with the player's last-picked car count; exceptions: a new line from a train station to an unreachable tram stop starts as a train line with 2 cars (existing behaviour kept, `keep` — changing it is out of scope for this no-behaviour-change refactor).

2. edit time ok
   `Network::mode` and `on_track` do a single `line_ok` + indexed lookup ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L689-L720)); `LineSvc::mode` is set once in `build_bus`, `build_ferry`, and `rail_line` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L555-L841)); no scan, cache bypass, or extra work is added.

3. derived state: none
   `LineSvc::mode` replaces three existing build-time fields (`ferry`, `brt`, `train` at [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L240-L243)) built in the same three builders and compared in `same_build` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L851-L868)). `TrackApi::add_line` calls the existing `Network::run_type` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L186-L191)) rather than re-deriving tram stops in TypeScript.

4. visible: as asked
   controls: none new
   No strings, UI, docs, or changelog changes (`docs/track-and-service.md` does not name any removed/renamed `LineSvc` field or `stops_tram`).

5. limits: ok
   No fixed speed/memory thresholds (`edit-work.mjs` compares against master in the same run), no rules/penalties/refusals removed or loosened, and no track rule rows added or edited.

6. gaps: none
   - **Readers & silent-meaning check**: Every reader of `LineSvc::is_bus()`, `.bus`, `.ferry`, `.brt`, and `.train` across `sim/src/` matches the plan's table (including all test sites: `boarding/tests.rs:1316`, `wasm/ferry_tests.rs:72`, `wasm/mend_tests.rs:1189`, `wasm/scope_tests.rs:475,523,750`). For `< 2`-stop bus/ferry lines (plan point 6), every `off_track()` reader (`build_line`, `stale`, `run_stop_count`, `end_places`, `untimed`, `line_units`, `upkeep_shares_of`, `note_moved`, plus `ok`/`svc_line`/`svc_geom`-gated callers) produces identical results. `count_slot` ([wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L1239-L1245)) is only called from `for_station_departures` on `svc_line` + `running` lines ([wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L1086-L1151)), so `ls.mode` agrees with `net`. All four `°` `on_track` sites (`saved_constructed`, `LineNote::of`, `line_run_rows`, `line_ends`) guard or return early for dead lines.
   - **Renames & compile safety**: Neither rename reuses an old name on `LineSvc` (`is_bus` -> `off_track`, `bus` -> `plan`, and `ferry`/`brt`/`train` deleted), so any missed `LineSvc` caller fails to compile (`Network::is_bus(l)` and `TrackApi::is_bus(l)` are on different types and take `l: u32`).
   - **`add_line` cars**: `run_type([stops, &[]], TrainType::Train).spec().new_cars.unwrap_or(cars)` is identical to `clockEdits.ts:450-452` (`stops_tram` + `TRAIN_TYPES.tram.newCars ?? cs.newLineCars`), because only `Tram` has `new_cars: Some(2)` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L897-L1101)). `clockEdits.ts:450-452` is the sole non-test reader of `stops_tram` and `TRAIN_TYPES.*.newCars` in `app/` (`sharedSave.ts`/`clockSaveOpen.ts`/`saveFile.ts` use the save header's `newCars`, which is untouched). `add_line` chooses `cars` before calling `set_line_with_trains`, so pricing (`EditKind::Priced`) is unchanged.
   - **Both `[I]` claims verified**: `join_alike` ([wasm/cut.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/cut.rs#L171-L215)) only receives lines from `self.rail_lines()`, never bus or ferry. `share_key` ([boarding/hour.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/hour.rs#L96-L155)), `line_money` ([wasm/kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L257-L276)), and `units_key` ([wasm/kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L429-L450)) are all in-memory session-only cache keys.
   - **Master claims, commands, tests, budget**: `T-8204` is done ([ARCHIVE.md](file:///C:/Users/anita/projects/maps/trainworld/ARCHIVE.md#L145)); `edit-work.mjs` exists; every command in "Done when" (`agent_cargo.py check|test --full|wasm`, typecheck, `gates.mjs --change refactor`, `edit-work.mjs`, `play.mjs`) is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L278-L305); no new track test is added (extends `t8203_a_tram_stop_turns_a_line_only_with_a_route`, listed in R26 at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L124) with 4 tests); the 2-run stop instruction is present ([T-8203-2-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8203-2-plan.md#L101)).

## Goals

T-8203 has no goal tag in its head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L168)).
goals: none further away

CHECK: PASS
