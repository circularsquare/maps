# T-7795: the new rules become the only ones, and the switch goes

Written 12-27 by reading master a1506ab2f; the app's tests were run with the new rules on, nothing else. Checked 12-27 (notes/T-7795-check.md): the simplest model; its fixes are folded in. Replaces "How it is deleted at 0.6" in notes/T-7694-plan.md.

Hers, 12-27 19:26: "also i think we maybe dont need to hold 0.6 stuff behind a flag. since we dont plan on publishing another minor update before 0.6 i think."

**The rule:** a build has one set of rules. Every number is read from its row, and no code or test asks which rules are on.

One landing. **After T-7883** (same tables in params.rs), **before T-7999 and T-8002**, so those two are written once.

By the overlap tool on 12-27 it also waits for four trees that hold the same files: T-8017 (boarding, overtake, tram and tests.rs), T-8028 (overtake, timing), T-8034 (demand_mem.rs) and T-7751 (declares params.rs; its tree hadn't changed that file yet). T-8006 (clock.worker.ts) shares the file but not the part. T-8000 is free of it.

**Read again 12-28 on master e3a608b04.** It can start now:
- T-7883, T-8017, T-8028 and T-8034 are in. **T-7751 landing 2 is no reason to wait**: its tree adds one function to params.rs (`TrackKind::slower`), away from the rows. T-8016 (small, nearly done) holds clockMoney.ts, clockSaveOpen.ts, protocolState.ts and fleet_tests.rs: whichever is second rebases. T-8070 holds the message files, so the unused texts still go last, after a rebase. T-7302 shares only docs.
- **New trap, cable cars**: `CABLE_TRACK` takes what it doesn't name from `REGULAR`, and `REGULAR` gets `upkeep_cut` 200 here. Write `upkeep_cut: 0.0` in `CABLE_TRACK`, as in `BUSWAY_TRACK`: today a cable has no cut under either set. No player's save has a cable, so the figures wouldn't show it; `t7997_track_upkeep_by_kind_and_level` does. `CABIN` has one row in both tables: nothing to move.
- T-8068's type list doesn't ask which rules are on. No other new place reads the switch, and no new test has a guard.

## 1. When

Now, once T-7883 is in. Who else reads the old rules:

| Reader | Needs them? |
|---|---|
| T-8004 (runs B to E) | No. All its runs come from its own tree, whose commit has the switch. That tree stays until T-8004 is closed. Turning the numbers afterwards is done from run C's file, no new games |
| `agent_cargo.py figures`, `demand_mem` | No. They compare a tree with master, both on the one set. `--next` goes |
| T-7985, T-8016, T-7999, T-8002 | No. See section 6 for the lines of their plans that change |
| A repair for live players | Yes, and it can't come from master any more. See section 5 |

## 2. An old save on 8800

It opens, keeps its lines, and takes the new numbers. That is what a save opened under `?channel=next` does today, so nothing new is untested. Nothing has to land first:

- **T-8016** (missing cars are bought at opening): without it a game short of cars opens and runs, and its next edit pays for them or is refused, as today. 11 of 31 players' games are short with the new numbers, 10 with the old. Right after this, not before.
- **T-7985** (offer to turn old lines into Metro): held for Anita's answer. A save opened before it lands gets no mark, so it is still asked once later. A game begun on 8800 in between is asked too; only hers.
- **Going back**: a save written by master is already refused by the published game (0.5.2.1 has 60 save levels, master 64). So this takes nothing more away from her ordinary games.
- **Scores**: the server refuses a dev page's scores (T-3707), so new-rule games on 8800 reach no board.

**Games kept at the "next" address** (`anitabuilder-next`, local storage keys under `next:`): the page stops opening that store, and nothing deletes it. Anita has none to keep (asked 12-27: "no"), so nothing waits for that and there is no moving code. The header field `rules: "next"` stays known and is ignored, so those files open.

`?channel=next` then opens the ordinary page with its ordinary games.

## 3. What isn't finished

Simply there; no mark of its own.

- Cable cars (stage 1): no button makes one until stage 4, and a save with one is a kind this build reads.
- Maglev: lands whole (track, stations, trains) or not at all.
- The Modes window: opens from the gray plus and works; T-8002 adds its figures.
- Real networks at the start keep their old heights until they are rebuilt (landing 16). They open and run.

## 4. What goes

**Simulation**
- params.rs: each `NEXT_` field goes into the named row it changes (`REGULAR`, `TRAM_TRACK`, `TRAIN`, ...), written in the row itself, as tools/wiki_build.py can't read a field that comes from `..BASE`. `MONORAIL_TRACK` and `RUBBER_TRACK` take `upkeep_cut` from `REGULAR`; `BUSWAY_TRACK` keeps 0. Boats, `UPKEEP_RATES` and the tram's 15 m curve the same way. Gone: `NEXT_TRACK_SPECS`, `NEXT_TRAIN_TYPES`, `NEXT_UPKEEP_RATES`, every other `NEXT_` const, `NEXT`, `use_next_rules`, `live_rules_for_test`, `next_rules_for_test`, `rules_for_test`. `spec()` reads the one table.
- `TRAM_RAMP_FLOOR` becomes 75 and `MONORAIL_RAMP_FLOOR` 86, so rows name them again.
- app_tables.rs: `row` writes one set; `NEXT_CHANGES` goes from trackSpecs.ts.
- demand_mem.rs: `--next`.

**App**
- trackBuild.ts: the `next` channel, `nextRules`, its database. `setChannel` only sets the channel. `beta` stays as it is.
- trackStorage.ts: the `next:` prefix and title, and `prefixed()`, which only they use. account.ts: `apiChoice`'s first line.
- The arm for old rules at each reader, and what only it used: income.ts `upkeepScale`, modes.ts `modeShown` (and the `next` field of a mode), trainPicks.ts `picksFor`, trackPrice.ts `trackUpkeepLines`, the arms for no rider part in format.ts `upkeepLines`, StationInspector.tsx `upkeepRule` and trackPrice.ts `stationUpkeepLine` (each asks `upkeepRider > 0`, always true from now on), LineInspector.tsx (the two-way Train / High speed choice), ToolBar.tsx `modesGear`, clockMoney.ts, clockWorked.ts `follows` and `upkeepAtLoad`.
- `follows()` is always true, so it goes and its two callers just call `soon()`; `upkeepAtLoad` loses its early return.
- Track model starts: clock.worker.ts, ghostLocal.ts, realRoute.worker.ts drop `use_next_rules()`. The route worker needs no `channel` message then: it starts its model at import again, and realSnap.ts and streetSnap.ts stop sending one.
- Saves: `header()` stops writing `rules`; `isNewerSave` and `readChecked` lose their test of it; `SaveHeader`, `HEADER_FIELDS` and `FIELDS` keep it, with one comment saying why.
- Texts nothing shows any more, in every language: `lineInspector.highSpeed`, `lineInspector.normal`, `lineInspector.fastTip`, `lineInspector.normalTip`, `format.upkeepLines`, `trackInspector.upkeepMult`, `trackInspector.upkeepStation`, `trackInspector.upkeepStationUnder`, `stationInspector.stationUpkeep`, `stationInspector.brtUpkeep`, `stationInspector.portUpkeep`. Grep each first; the ones still used stay. The message files only lose keys: do them last, after a rebase.

**Tools and docs**
- agent_cargo.py: `--next` for `test` and `figures`, `TW_NEXT_RULES`, the conditions `not next_rules`; its case in test_agent_cargo.py.
- Comments that name "published play", "the published rules" or "the next rules" lose that: params.rs, network.rs (`TRAM_CARS`), boats.ts, income.ts, modes.ts, trackPrice.ts, protocolState.ts, clockMoney.ts, clockWorked.ts, and the tests blueprint_tests.rs, ground_tests.rs, ferry_tests.rs, fleet_tests.rs, moneyRules, stationKinds, trackKinds, trainPicks and clockMoney.
- docs: code-map.md "URL switches" and the `trackSpecs.ts` line; architecture.md "The 0.6 preview"; "under the next rules", "next rules" and "published play" in track-and-service.md (2815 and 2832 too), ui-map.md (999, 1005, 1006) and ui-building.md, ui-inspectors.md, ui-panels.md become plain present, and the old figure beside it goes. track-rules.md R108 names the renamed test.

**Not here:** the tram's share counted in two places (`TRAM_CARS`, service.rs), which the task's context also asks for. T-8034 holds that file. Its own small task after T-8034, no figure changes.

## 5. Releases

**A repair for live players can't be built from the tip of `release-0.5.2.1`.** The tip (e9fe8040a) is a merge of the release with master as it stood at 17:44, so it holds all of 0.6 so far. The published code is its first parent, **56ff0943c**. A repair starts from a new branch at that commit. One line in docs/orchestrator/publish.md: until 0.6 is out, a repair is built from 56ff0943c, never from master or the branch's tip. The branch must stay, as nothing else holds that commit.

**The changelog**: what landed hidden (monorail, rubber-tired metro, Metro and Intercity, the Modes window, new prices, upkeep and train numbers) has no items yet. They are written with 0.6 as planned; from this landing on, a new-modes task adds its own item.

## 6. Plans that change with it

- T-7999, T-8002: rows go in the one table; "the same in both tables", `NEXT_CHANGES`, `next: true` and the runs on a page without `?channel=next` go. Their "published play is as on master" becomes: every kind that exists today is as on master.
- T-7985: `header()` writes `metroAsked` always; its game run is on the ordinary page.
- T-8016: nothing.
- T-7883-track-design.md stages 4 and 5: no `nextRules()`.

## 7. Tests

**Which Rust tests can change**: every landing runs the whole suite under both sets, so a test without a guard already passes under the new rules. Only the guarded ones are open. New figures marked * are worked out by hand and not run.

| Test | Expects today | Expects then |
|---|---|---|
| boarding `an_overloaded_line_...` | 2,400 a train; 2,600 left waiting; 24,000 too many in the peak | 2,250; 2,750*; 30,000* |
| boarding `t7595_a_tram_section_boards_180` | both sets | the new half: a tram takes 360 of 400 |
| ferry `a_straight_run_...` | 46.3 s and 160.7 m to 25 km/h | 34.7 s and 120.6 m* |
| ferry_tests `boat_sizes_...` | Large runs at Medium's speed | Large takes about 21 s longer*, for its slower start and stop |
| geom `ramps_take_the_room_...` | tram floor 80 m, 64 km/h | 75 m, 60 km/h (the test reads the const) |
| params `t4484_on_sight_...`, `tram_rows_hold_...`, `tram_track_prices_...` | both sets | the new half |
| ramp_speed `t4484_monorail_ramps_...` | shortest 100 m, refused at 95 | shortest 86 m at 68.8 km/h*, refused at 81 |
| ramp_speed `a_short_ramp_...` | tram 80 m at 64, 75 m refused | 75 m at 60, 70 m refused |
| tests `high_speed_trains_reach_320_...` | ordinary trains 160; High speed on ordinary track takes the same time as they do | 140; it reaches 160 and is quicker |
| limits_tests, both | free stretch at 160; the limit adds 1,500 s | 140; about 1,371 s* |
| fleet_tests `high_speed_trains_are_a_fleet_...` | ordinary trains 160 | 140 |
| fleet_tests `t7691_type_rows_...` | the old table, then the new values | one table of the new values |
| ground_tests, both upkeep tests with a guard | both sets | the new half |
| ground_tests `upkeep_of_a_ten_km_line_...` | asks `upkeep_rates().rider > 0` which rules are on: $100k and $60k a km | the new half, $80k and $48k; the question goes |
| overtake `passing_tracks_free_the_platform` | a local holds its platform 30 s and the margin | 60 s and the margin |
| tram_tests `a_tram_line_runs_onto_...` | a save's hash | a new hash |
| tram_tests `t7694_next_rules_take_a_15_m_...` | 18 m refused, then 15 m laid | renamed: the 15 m corner is laid, one tighter than 15 m is refused |

**Ten scenes with no known new figure.** They were built around the old High speed or Train times (T-8014, 12-27), and nobody has worked out what they give now:
boarding `a_weekend_hour_reads_the_weekend_account`; move_train `a_local_moves_the_express_...` and `a_moved_local_keeps_its_own_waits`; overtake `passing_tracks_let_the_express_by` and `passing_tracks_on_headway_lines`; spacing `t7106_spare_stands_...`; timing `a_run_moved_whole_...`; move_tests `a_train_timed_with_a_moved_one_...`; t1071_tests `t7517_a_line_rerouted_...`; world_tests `a_stale_saved_weekend_rate_...`.

For these:
1. Take the guards off and run them once, keeping each message.
2. What a test says the game does stays (an express gets by, a moved train takes its partner along, nobody loses a departure). Only the scene's headways and distances and the times that follow from them may change, so that the case happens again. Seven of the ten share `shinkansen()`: its High speed trains now stand 60 s and start slower, so a stop costs about 165 s instead of 124. Try the scene's headways first.
3. No range is made wider and no assert is dropped. A test that fails for another reason than the new times is a fault in the game: stop and report it.
4. Before changing any, one message to the orchestrator with the ten as a table: test, old figure, new figure, what changes in the scene.

**App tests**: run 12-27 on master with the new rules switched on: 74 of the 81 files pass as they are. The other seven (buses, demandCars, modes, moneyRules, trackBuild, trainPicks, clockMoney) each stop in the half that checks the old rules, so no other app test changes. A file stops at its first failure, so the rest of those seven is unread until that half is gone.
The files that loop over both sets (buses, demandCars, moneyRules, clockMoney) keep the new half; modes and trainPicks drop their "published play" lines. Those that call `setChannel("next")` drop the call. trackBuild.test.ts: `?channel=next` gives `live`, and a header with `rules: "next"` isn't newer.

**Standing checks**: eight in checks/ that looked as if they might hold a changed figure were searched for one, and none does. Any other that fails in the landing with a new speed or price is reported the same way as the ten scenes.

## 8. Proof

The new rules on master and the only rules in the tree must be the same game.

**Before the first edit**, in the tree as it was cut (a builder can't run on master), build its WASM and keep:
- `agent_cargo.py figures --next` on the typical and the big save.
- The probe's reading of the typical save at `?channel=next`. Use a scratch copy of notes/T-7995-tools/probe.mjs with `tb.nextRules()` written as `tb.nextRules?.() ?? true`: the original stops once the function is gone.
- The result of `node trainworld/checks/t1826-saves.mjs`.
- A game saved at `?channel=next`, downloaded as a file.

**After**, in this order:
- `agent_cargo.py test write_track_specs --ignored` writes trackSpecs.ts from the one table, then `agent_cargo.py wasm`.
- `agent_cargo.py test --full` once. No `--next` run any more.
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_agent_cargo.py`.
- `agent_cargo.py figures` on both saves: every digit equals the kept ones. Against master it differs, by the new rules; the landing's figure check needs that said beforehand. Count checks against master (`edit-work.mjs`) are not useful here for the same reason: other speeds, other work.
- One game run on the ordinary page with the same probe: riders, fares, running costs and upkeep of every line equal the kept reading. In that run the saves list shows the page's own games, the kept `next` file opens, and the network draws with track from the route worker (one real line snapped). One screenshot of the track bar.
- `npm run check`, `npm run test:ts`, gates, and `t1826-saves.mjs` again (saveFile.ts changes).
- `git grep` finds no `nextRules`, `next_rules`, `NEXT_CHANGES`, `NEXT_T`, `channel=next`, "next rules", "published play" or "published rules" in app/src, sim/src, tools and docs.

Budget row: App logic, plus Rust tests. No benchmark.

## 9. What Anita sees

On 8800's ordinary page: everything that was at `?channel=next`. The published game doesn't change until 0.6. No new strings.

## Deletes

symbols: nextRules, use_next_rules, live_rules_for_test, next_rules_for_test, rules_for_test, NEXT_CHANGES, NEXT_TRACK_SPECS, NEXT_TRAIN_TYPES, NEXT_UPKEEP_RATES, NEXT_WEAR, NEXT_TRAM_MIN_RADIUS, NEXT_UPKEEP_CUT, NEXT_TRAM_UPKEEP_CUT, NEXT_TRAM_STOP

## Production files

- `trainworld/sim/src/track/params.rs#*`
- `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/bin/demand_mem.rs#main`
- `trainworld/sim/src/demand/network.rs#TRAM_CARS`
- `trainworld/sim/src/track/boarding/tests.rs#*`
- `trainworld/sim/src/track/ferry/tests.rs#*`
- `trainworld/sim/src/track/geom.rs#tests`
- `trainworld/sim/src/track/move_train/tests.rs#*`
- `trainworld/sim/src/track/overtake/tests.rs#*`
- `trainworld/sim/src/track/spacing.rs#tests`
- `trainworld/sim/src/track/tests.rs#*`
- `trainworld/sim/src/track/timing/tests.rs#*`
- `trainworld/sim/src/track/wasm/ferry_tests.rs#*`
- `trainworld/sim/src/track/wasm/limits_tests.rs#*`
- `trainworld/sim/src/track/wasm/move_tests.rs#*`
- `trainworld/sim/src/track/wasm/ramp_speed_tests.rs#*`
- `trainworld/sim/src/track/wasm/t1071_tests.rs#*`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#blueprint_construct_run`
- `trainworld/sim/src/track/wasm/tests/ground_tests.rs#*`
- `trainworld/sim/src/track/wasm/tram_tests.rs#*`
- `trainworld/sim/src/track/world_tests.rs#*`
- `trainworld/app/src/game/trackSpecs.ts#*`
- `trainworld/app/src/game/trackBuild.ts#*`
- `trainworld/app/src/game/trackBuild.test.ts#*`
- `trainworld/app/src/game/trackStorage.ts#*`
- `trainworld/app/src/game/account.ts#apiChoice#use`
- `trainworld/app/src/game/sharedSave.ts#FIELDS#readChecked`
- `trainworld/app/src/game/income.ts#upkeepScale#use`
- `trainworld/app/src/game/modes.ts#ModeSpec#MODE_BY_ID#modeShown#use`
- `trainworld/app/src/game/trainPicks.ts#picksFor#use`
- `trainworld/app/src/game/format.ts#upkeepLines`
- `trainworld/app/src/game/boats.ts#BOATS`
- `trainworld/app/src/game/buses.test.ts#*`
- `trainworld/app/src/game/demandCars.test.ts#*`
- `trainworld/app/src/game/modes.test.ts#*`
- `trainworld/app/src/game/moneyRules.test.ts#*`
- `trainworld/app/src/game/stationKinds.test.ts#*`
- `trainworld/app/src/game/trackKinds.test.ts#*`
- `trainworld/app/src/game/trainPicks.test.ts#*`
- `trainworld/app/src/map/ghostLocal.ts#warmGhostLocal#use`
- `trainworld/app/src/map/realSnap.ts#use`
- `trainworld/app/src/map/streetSnap.ts#router#use`
- `trainworld/app/src/ui/trackPrice.ts#trackUpkeepLines#stationUpkeepLine#use`
- `trainworld/app/src/ui/ToolBar.tsx#use`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#use`
- `trainworld/app/src/ui/inspector/StationInspector.tsx#upkeepRule`
- `trainworld/app/src/workers/clock.worker.ts#dispatch#use`
- `trainworld/app/src/workers/clockMoney.ts#use`
- `trainworld/app/src/workers/clockMoney.test.ts#*`
- `trainworld/app/src/workers/clockSaveOpen.ts#header#use`
- `trainworld/app/src/workers/clockWorked.ts#follows#workedState#upkeepAtLoad#use`
- `trainworld/app/src/workers/protocolState.ts#MoneyState`
- `trainworld/app/src/workers/realRoute.worker.ts#ToRouter#apiReady#startApi#handle#use`
- `trainworld/app/src/workers/saveFile.ts#SaveHeader#isNewerSave#use`
- `trainworld/tools/agent_cargo.py#*`
- `trainworld/tools/test_agent_cargo.py#*`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`
- `trainworld/docs/orchestrator/publish.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/ui-panels.md`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/messages/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`
- `trainworld/app/src/i18n/messages/de.json`
- `trainworld/app/src/i18n/messages/es.json`
- `trainworld/app/src/i18n/messages/fr.json`
- `trainworld/app/src/i18n/messages/id.json`
- `trainworld/app/src/i18n/messages/it.json`
- `trainworld/app/src/i18n/messages/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/sources/zh-TW.json`

## A second, small landing: the wiki

Docs only, any time after this one and before 0.6. Its pages still give the old figures: upkeep.md (a km of track, stations, "the same in every country"), full-trains.md (160 and 240 a car), train-speed.md, tracks.md, ferries.md. Nothing of the wiki reaches players before 0.6. One task for the orchestrator to file.

## Estimate

2 to 2.5 hours for one Opus run: about 40 min for the rows and the app, an hour for the guarded tests, the rest proof. If the ten scenes run over, stop after step 1 with their table; the switch can't land without them.
