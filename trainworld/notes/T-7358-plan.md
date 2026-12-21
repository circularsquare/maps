# T-7358 plan: plain buses stop at BRT stations

**Call made mid-build, 12-21 13:01 (orchestrator, to t7358):** Review passed: artifacts/trainworld/review/t7358-neon-review-1253.md. One small finding, the stale comment in build.rs above brt_at: fix it. Then finish: rebase if master moved under your files, full Rust suite, WASM, typecheck, app tests, held saves, localization check, the plan's one game run with a screenshot, notes, gates. The cores are busy, so expect waits. Then report.

**From the check (12-21, passed with these fixes; they win over the steps below):** step 5 (`keep_hand_stops`) gates on `!r.brt`, not `!r.brt_any()`: a constructed Manual line with only blueprint BRT lanes did not stop at BRT stations either. Step 4: `same_build` also compares `a.brt == b.brt`. A stop the player named or connected within 50 m of a BRT station gives way as it already does today beside a train station or on a BRT line: no special case.

Written 12-21 against master 0565ea9c7, from code only, nothing run. Anita chose option B ("ok lets do option B."). Rust paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`. One landing, after T-7357: re-read `map/busStopPick.ts` and its test once that is on master.

## Model
**Invariant: which stations a bus line can stop at depends on the station and on whether the line is constructed, never on BRT.** A constructed line stops only at constructed stations. BRT changes what a stop is worth to that line: its time and its waiting room.

- `bus::reach` is the only gate. Its BRT branch becomes: an unbuilt station on a constructed line is left out, except that a BRT station comes back marked unbuilt, for the notes. It no longer reads the line, so its `l` parameter goes.
- Only one skip reason is left, so the bit mask goes: `Reach::why: u8` becomes `unbuilt: bool`, through to the app. A constructed line whose lanes are still in the blueprint now stops at built BRT stations as a plain bus, and gets the 18 s stop when its lanes are built.
- Nothing simpler works: with the skip kept, the line is never in the station's demand, panel or transfers.
- Track rules: 0 rows added, 0 removed. Goals: none made less true. Track 6 (a pick stays as picked) is why step 5 exists.

## Changes
1. **Gate** (`bus.rs`): `reach`, `Reach`, `plan_by` (two calls); delete `SKIP_STATION` and `SKIP_LANES`. `wasm/bus.rs`: `bus_reach` column 5 is 0 or 1 (still 6 a row), and `bus_stop_edit`'s `why == 0` test reads the new field.
2. **Which lines an edit replans** (`bus.rs` `lines_touched`): today constructed plain lines ignore blueprint stations. Each `Touch::station_places` entry gains whether it is a BRT station (before or after the edit). A constructed line looks at entries that are constructed or BRT; the per-line `brt_any` test goes. Set in `net/stations.rs` `set_station` and `net/edit.rs` `set_node`. `trains_read` keeps reading only "constructed", so a blueprint BRT station still doesn't touch running trains.
3. **Stop time** (`service/build.rs` `build_bus`): the line's dwell is stood at train stations only. The 10 s cut stays tied to `r.brt`. A plain bus at a BRT station then takes 28 s, as at a street stop.
4. **Waiting room** (`service.rs` `waiting_cap`): the queue is already kept per line, direction and stop, so a shared station needs no shared limit. Rule: **a BRT line holds 667 each way at a BRT station, every other bus stop holds 200**. Store `brt` on `LineSvc` in `build_bus`, beside `bus_size`, and name it in `same_build`.
5. **Old Manual lines, once on load** (`bus.rs`, new `keep_hand_stops`; called in `wasm/saves.rs` `load` right before `rebuild_service`, for saves below the new level). For each Manual line with no BRT, built or planned: a placed point that is not exact and would now take a BRT station stays where it stood.
   - If a train station is also within 200 m along the road, it was that station's stop: move the point onto that station's route point.
   - Otherwise add the point to `exact`.
   - Take the "which station does this point take" lookup out of `hand_stops` as a helper both use.
   - Constructed lines are checked against constructed stations only, so building a BRT station later still takes a nearby stop (her 12-14: "the existing stop can just use the brt station").
6. **Save level: one bump**, no new bytes. Add `sim/save-levels/T-7358.level` and a const in `save.rs` (109 today; recount after the rebase). Without it the load can't tell an old stop from one clicked on the station since.
7. **App**: `why: number` becomes `unbuilt: boolean` in `ClockBus.reach`, `busRow`, `BusStopMarkers` and `pickOnRoute`.
   - `pickOnRoute` offers nothing when the point it snapped to is within 50 m of a plain stop. The sim ignores that click, and step 5 makes the case common. Taking the old stop out and clicking again gives the station's stop.
   - `SkippedStations` keeps only the unbuilt list.
   - The Round trip row's standing time (`BusInspector`, `lap`) counts the line's dwell at every station. Count a BRT station as a street stop (20 s). It is already wrong for BRT lines today.

## Readers of "only BRT lines stop here"
| Where | What happens |
|---|---|
| bus.rs:523, 545, 567-590, 815-817, 895 | steps 1 and 2 |
| wasm/bus.rs:209, 261-269; clockDemand.ts:645; protocolState.ts:464 | `unbuilt` |
| busStops.ts:86, 139, 246; busStopPick.ts:33-72; BusInspector.tsx:299-320, 534 | step 7 |
| service/build.rs:617-619; service.rs:476-481 | steps 3 and 4 |
| net.rs:293, game/types.ts:81, protocolState.ts:304 | comments: any bus stops there |
| stopMarkers.ts:1214, issues.ts:100 | the string `issues.brtStop` |
| bus/tests.rs:395; wasm/bus_tests.rs:970, 999, 1831 | tests below |
| SPEC.md:307; track-and-service.md:3048, 3195, 3278, 3323-3331; ui-building.md:611-624; wiki/brt.md:11; wiki/full-trains.md:29 | docs below |

**A BRT station with only plain lines works with no other code.** Demand reads the station's own bit (`clockDemand.ts:440`, `subzones.rs:119`, `network.rs:156`, `service.rs` `demand_catches` and `tram_stops`), the station panel lists lines by their stops, and price and upkeep never read lines (`store.rs` `station_base_price`, `money.rs` `station_upkeep`).

## Deletes
- `SKIP_STATION`, `SKIP_LANES`, `reach`'s line parameter, the `brt_any` branch in `lines_touched`.
- Strings `busInspector.skipsLanes` and `stopMarkers.busSkip`, with `node trainworld/checks/l10n.mjs drop`.

## Strings
| Key | Old | New |
|---|---|---|
| `issues.brtStop` | BRT stations are for BRT lines. | BRT stations are for bus lines. |
| `stopMarkers.busUnbuilt` (replaces `busSkip`) | Buses stop here once the station is built / once this line's BRT lanes are built / once both are | Buses stop here once the station is built (reused) |
| `busInspector.skipsLanes` | Skips {name} until this line's BRT lanes are built | removed |
| `busInspector.skipsUnbuilt` | Skips {name} until it is built | same text, now on plain lines too |

- `context.json` notes to reword: `issues.brtStop`, `busInspector.skipsUnbuilt`, `stationInspector.brtStation`, `blueprint.brtStations`.
- Changelog (area `other`): "Any bus line can stop at a BRT station it passes. Lines with automatic stops do this by themselves; stops placed manually stay where they are."
- `wiki/brt.md`, for "Only BRT lines stop there; a plain bus drives past. A stop there takes 18 seconds instead of 28, with no dwell, and waiting there feels like a waiting room.": "Any bus line can stop there, and waiting there feels like a waiting room. A BRT bus takes 18 seconds at the stop with no dwell, and a plain bus takes 28, like at any stop." Keep the figure markers.
- `wiki/full-trains.md`: "and a BRT station's at 667" becomes "and a BRT line's at a BRT station stops at 667".
- Docs: rewrite the lines in the table. `DECISIONS.md`: one line, 2026-12-21 (Anita, T-7358), replacing the BRT-only rule from T-3378.

## What the player will see
Plain bus lines on automatic stops or a set spacing start stopping at built BRT stations within 200 m, in existing saves too, and riders treat it as a station for them. On a Manual line the marker snaps to a BRT station at T-7357's distance. An unbuilt BRT station changes no constructed line until Construct; plain lines now show the "Skips X until it is built" note.

## Not in the description she answered
All follow from existing rules, and none adds a control. The orchestrator tells her; the build doesn't wait.
- **Ends of Manual lines move.** An end within 200 m of a built BRT station becomes that station's stop, as at a train station. Holding ends would need a new kind of pin the player couldn't take off, so I left it out.
- **A named stop can go.** On an automatic line, a street stop the player named or connected, within 50 m of a BRT station, gives way to the station. Its name and connections are dropped at that load unless another line's stop uses it.
- **Two stops close together.** A plain bus stops at both a train station and a BRT station beside it, as BRT lines do (T-4382).
- **A Manual line put on BRT later** keeps the stops step 5 held; the player clicks them out and back in.

## Edit time and derived state
Edit time ok: placing a blueprint BRT station also replans constructed plain lines within 200 m and the lines crossing them, as BRT lines are today. No new scan; step 5 runs once per old save. Derived state: `LineSvc.brt`, set at each build with the rest of the service.

## Tests (fixtures: `wasm/bus_tests.rs` `api()` and its line helpers)
These expected results change because of her choice; the builder needn't ask:
- `a_brt_station_serves_brt_lines_only`: rename. The plain line stops there, at the route point, standing no dwell, its stop costing 28 s against the BRT line's 18, and holding 200 against 667. Taking a line off BRT keeps the stop.
- `a_built_bus_line_says_which_brt_stations_it_skips`: all three lines stop at the built station and mark the unbuilt one, and all stop at both after Construct.
- `bus/tests.rs` `a_brt_station_between_two_close_train_stations_does_not_stop_them_merging`: call signature only.
- `busStops.test.ts`: `unbuilt`, plus one case for the 50 m rule.

New, one test: a Manual plain line saved with stops near a BRT station, loaded one level below, keeps every placed stop's place, including one that was a train station's. A stop clicked at the BRT station afterwards is the station's and survives a save and load.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `agent_cargo.py wasm`
- `npm run check --prefix trainworld/app`; `busStops.test.ts` through vite-node; `node trainworld/checks/i18n.mjs`; `python trainworld/tools/wiki_build.py`
- `node trainworld/checks/held-saves.mjs` (the load path changes)
- One game run: a plain line beside a built BRT station lists it, and the station's panel lists the line
- `node trainworld/checks/gates.mjs --change feature`
- At landing, the orchestrator's trip figure diff on the real NYC save. It shows nothing if that save has no BRT station near a plain line; say so if that is the case.

## Production files
- trainworld/sim/src/track/bus.rs#reach#Reach#plan_by#hand_stops#lines_touched#keep_hand_stops
- trainworld/sim/src/track/bus/tests.rs#a_brt_station_between_two_close_train_stations_does_not_stop_them_merging
- trainworld/sim/src/track/net.rs#Touch#StationData
- trainworld/sim/src/track/net/stations.rs#set_station
- trainworld/sim/src/track/net/edit.rs#set_node
- trainworld/sim/src/track/service.rs#LineSvc#waiting_cap
- trainworld/sim/src/track/service/build.rs#build_bus#same_build
- trainworld/sim/src/track/save.rs#LEVEL
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/wasm/bus.rs#bus_reach#bus_stop_edit
- trainworld/sim/src/track/wasm/bus_tests.rs#a_brt_station_serves_brt_lines_only#a_built_bus_line_says_which_brt_stations_it_skips
- trainworld/sim/save-levels/T-7358.level
- trainworld/app/src/workers/clockDemand.ts#busRow
- trainworld/app/src/workers/protocolState.ts#ClockBus#ClockNode
- trainworld/app/src/game/types.ts#StationInput
- trainworld/app/src/map/busStopPick.ts#pickOnRoute
- trainworld/app/src/map/busStops.ts#BusStopMarkers
- trainworld/app/src/map/busStops.test.ts#*
- trainworld/app/src/ui/inspector/BusInspector.tsx#SkippedStations#BusInspector
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json. The other languages' files change only through the drop command
- trainworld/SPEC.md, trainworld/DECISIONS.md, trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md, trainworld/wiki/brt.md, trainworld/wiki/full-trains.md, trainworld/wiki/read/ (generated), trainworld/changelog/next.json

## Estimate
About 70 minutes for one Neon agent. T-7208, the same files, took 47 minutes from launch to landing (launches.jsonl, landings.jsonl); this adds the load step, the save level and its check.

VERDICT: simpler exists. Drop steps 5 and 6: no save level, no load code, about 20 minutes less. Placed stops on old Manual plain lines within 200 m along the road of a built BRT station would then join it on load. Her 12-14 words lean that way, but they were about building a station beside a stop, and she hasn't been told about this one.
