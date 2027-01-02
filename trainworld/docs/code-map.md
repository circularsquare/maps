# Code map

Where code lives and how it is built. Keep the entry points current when adding, moving or splitting a file. Leave out task ids.
For the big picture, read [the code tour](code-tour.md). Paths start at `trainworld/` unless a heading narrows them.
`artifacts/`, `venv/`, `.tw-trees/`, `.tw-snap-target/` and `.github/` are at the maps root.
Run commands from the maps root. For Python steps shown by script name, use `venv/Scripts/python.exe` and the path from that root.

[Simulation](#sim-the-rust-crate) · [Browser](#app-the-browser-game) · [URL switches](#url-switches) · [Build](#build) · [Downloadable game](#desktop-the-downloadable-game) · [Checks](#checks-standing-checks) · [Tools](#tools-orchestrator-benches-deploy-and-ops) · [Pack build order](#pack-build-order)

## sim/: the Rust crate

- In an agent tree use `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` for a game check or typecheck.
  The [full build](#build) uses a different profile.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` picks tests by changed module. Add `--full` for the full suite.
  Tests sit beside their module (`*_tests.rs`, `tests.rs`, `wasm/tests/*_tests.rs`). See [ready-made track scenes](test-scenes.md).
- `src/lib.rs` and `Cargo.toml` split the crate. The clock gets the default features (`track-api`, `diagram`). Demand gets `demand` alone.
- `src/heap.rs`: wasm32 dlmalloc allocator
- `src/clock.rs`: monotonic ms (native or wasm)
- `src/progress.rs`: a load's inner steps, posted to the page's `twLoadStep` while `TrackApi::load` runs (a log natively); a counted step carries its unit and shows the converting card
- `src/diagram.rs`: WASM multigrid carry solver for the diagram

### src/shared/

- `mod.rs` holds what demand needs from track without pulling in the track model (periods, crush, arrival shapes, span marks, station upgrades and car speeds).
- `frame.rs`: local tangent frames, Mercator transforms and `EARTH_R`

### src/track/

- `mod.rs` lists the modules. `bench.rs` builds synthetic networks for tests.
- `addtrack.rs` lays added tracks along a segment or station stretch and checks the inside curve radius.
- `boarding.rs` and `boarding/` cover train loads, crowds, the rolling day and hourly cache.
- `bundle_ways.rs`: one-time load step (`store_old_votes`) storing old body-level 11-13 voted ways on 3+ tracks
- `bus.rs` and `bus/` cover routes, stops, pace, busways and BRT lanes. For kept stops also see `net/keeps.rs`.
- `capacity.rs` and `capacity/` cover track resources, Kingman delay, per-line limits, places and sections.
- `circuit.rs` owns the ordered stops and waypoints of each run. In `runs.rs`, `LineData::sync_stops` alone writes the derived `stops` view. See `ring.rs` for the ring of an open line's stops.
- `compile.rs` builds the graph. `derived.rs` cuts run edges at station anchors. `drawn.rs` locates each rail and single-lead links.
- `complexes.rs` partitions stations for both track and demand. `cost.rs` holds prices, water masks and terrain grids. `cross.rs` finds track crossings on a 1 km grid.
- `gap_pass.rs`, `gap_pass/auto.rs`: 90 s shared-stop gaps and auto-space
- `geom.rs`: alignment geometry, arcs, straights, a drawing's ramps
- `heights.rs`: a laid piece's stored ramps: placed, cut, joined, kept on the ground
- `legacy.rs` holds load-only conversions.
- `lv.rs`: track height in fifths of a level
- `moves.rs` holds per-train offsets beside the lattice. `move_train.rs` handles moving one train and refusals.
- `net.rs`: network types (nodes, edges, stations, lines)
- `net/aims.rs`: the least time left to the end of a round trip, which aims and bounds the cycle search
- `net/cut_off.rs`: whether a train that stops at a station, or one platform of it, can come round to it again by way of a line's stops, asked before pricing its places
- `net/opposed.rs`: the joint where tracks of opposite directions meet and stop a line
- `net/conns.rs`: explicit per-node track-end connections
- `net/split_pairs.rs`: one-time pairing of a 0.4 save's double that splits into two singles
- `net/costs.rs` works out construction and upkeep. `net/derive.rs` updates crossings. `net/move_plan.rs` holds pending moves of built track and stations.
- `net/paths.rs` covers path searches and splits. `net/detour.rs` defines detours between stops.
- `net/spread.rs`, `net/spread/`: station platform spread and S-curve caps
- `net/corridor.rs`: which tracks carry on unchanged across a plain joint
- `net/cycle.rs`, `net/labels.rs`, `net/propose.rs`: the full round-trip route search, what it keeps of each state it reaches, and the crossovers it proposes
- `net/turn_end.rs`, `net/xo_room.rs`: a turning end's platforms and crossovers, and the room a crossover needs
- `throat.rs` decides which legs count against a terminus instead of a track section.
- `net/rail_end.rs` locates the drawn end beside its node. `ends.rs` matches rails across it and `lateral.rs` stores sideways profiles.
- `stubturn.rs`, `shunt.rs`: trains reversing on one-way track, and partway past a switch
- `daily.rs` gives exact daily train times. `invariants.rs` checks the track model at runtime.
- `net/steps.rs`: shared built-track train step composition and cache (`Network::train_steps`, `StepCache`)
- `net/append.rs` adds a network read from a file to another (`wasm/join.rs` calls it, `src/real_join.rs` checks it).
- `net/store.rs` handles stable ids and reads. `net/validate.rs` checks geometry and turns. `overtake.rs` covers overtakes and following losses.
- `params.rs`: track model tuning constants, the kinds of track (`TRACK_SPECS`) and the types of train and boat (`TRAIN_TYPES`)
- `passing.rs`: passing tracks as real track (sides, cuts, platforms, old-save conversion) See `loops.rs` for passing loops on single track.
- `perdir.rs`: per-direction stops (one-track/one-way)
- `places/mod.rs` takes packed rows to the place table (`place_lines`). `places/near.rs` and `places/bundle.rs` find neighbours and bundles at each zoom.
- `places/order.rs` decides each pair's side per shared stretch at zoom 15 and carries the order to 14 and 13. `places/slots.rs` lays lines side by side at each zoom.
- `places/table.rs` eases between places and adds points at bends. See [drawing and picking](#map-rendering-and-strokes) for the rows for Line and Traffic.
- `platgoal.rs`: platform places, picks and the cycle router's platform lean
- `save.rs` owns the `BLOCKS` table. Follow `save/frame.rs`, `save/decode.rs` and `save/encode.rs` to the readers and writers in `save/blocks/`. For older lines see `save/migrate_runs.rs` and the conversion order in `world/load.rs`.
- `service.rs` and `service/` build runs, trips and the lattice. `spacing.rs` spaces departures across lines.
  See `span/gaps.rs` for waits on shared stretches and `timing.rs` for train-by-train waits.
- `streets.rs` reads car speeds from pack grids. `roads.rs` finds roads crossed by ground track. `trace.rs` fits corners for real-network snapping.
- `vias.rs`: rail line waypoints: where each is on the track, whether a route passes it, the order it passes them in, the list row it shows after
- `ways.rs`: inferred single-track ways and side flips
- `world.rs`: `TrackWorld`, edit ops, undo/redo, dirty tracking
- `world/ops.rs`, `world/history.rs`: applying edit ops, committing them with their charge and undo history
- `world/moved_cost.rs`: what Construct owes for built track and stations it moves, and for platforms it holds back
- `net/planned_xo.rs`, `world/planned_xo.rs`: which of the game's planned crossovers a line still needs, and taking off the others with the edit
- `world/again.rs`: what an undo or redo makes again after its step, and the crossovers built and paid back with an edit
- `world/settle.rs`, `world/reroute.rs`, `world/impact.rs`: settling lines after an edit, rerouting them, and which lines it affects
- `world/join.rs`, `world/put_back.rs`: joining pieces across plain joints, and taking back a click by its inverse
- `world/remap.rs`: `TrackRemap` and `JoinPart` carrying paths, platforms, waypoints and run stops across splits, joins and anchor cuts

### src/track/wasm/

- Start at `sim/src/track/wasm.rs` for `TrackApi`. The modules here expose edits, previews and reads. The [track model](#srctrack) owns the route search.
- `places.rs` exports the place table's row size and scale for checking against the app.
- `across.rs` places one station across parallel pieces. `beside.rs` routes track alongside existing track.
- `bundles.rs`: `line_places`, packed rows with their place table
- `click_path.rs`: what a click on the map would do to a rail line, as a dry run for the hover
- `crossovers.rs` offers crossovers (`sim/src/track/net/xo_room.rs` checks space). `detour.rs` compares whole cycles for a detour offer. `manual_crossover.rs` handles cuts and joins even for automatic crossovers.
- `demand.rs` exports constructed stations. For previews and edits start with `draw.rs` and `edits.rs`.
- `gap.rs`: route fault places (missing track, one-way track, can't turn back, bypassed gaps or no route) for broken lines, refused stop additions, and running lines using automatic crossovers or reversals
- `keeps.rs` edits kept bus stops. `kept.rs` caches money, upkeep and fleet reads.
- `lines.rs` covers line creation and stop edits. `joins.rs` joins and splits stations.
- `move_plan.rs`: pending built-track move exports
- `move_draw.rs`: blueprint edits beside a pending move (drawing, elevation, type), kept in both the track's places
- `onetrack.rs` handles the one-track toggle and turnaround, `oneway.rs` the single-track direction flag.
- `platforms.rs` toggles stops per platform. `platpic.rs` supplies the platform picture. `rebuild.rs` plans changes to level, type or track count. `carve.rs` takes some tracks of a piece out as a piece of their own.
- `related.rs`: related-lines diagram routes
- `route.rs` lays out drawn track. `end_join.rs` keeps the target rails fixed through fitting.
- `route_search.rs` covers loop turns and reachability. `order_table.rs` only estimates the order to try. `slot_price.rs` prices the whole round trip.
- `runrows.rs`: per-run track rows and continuations
- `saves.rs` exposes save and load. `schedule.rs` covers headways, periods, nudges and moves. `service.rs` exports timetables.
- `stations.rs` handles placement. See `station_hover.rs` for the hover boxes and island.
- `hop_way.rs`: whether trains can get from one station to another the ways the tracks run, and the one-way track that stops them
- `stop_places.rs`: where a clicked stop goes on a rail line, and the next places when that can't be built
- `passed_end.rs`: a stop trains turned at as the last one, once an edit puts another stop or a waypoint past it
- `stopchip.rs` supplies track choices in the stop list. `vias.rs` places and removes waypoints.
- `snapshot.rs` exports packed records. `touched.rs` reports dirty ids since the last read.
- `reach.rs`: distances along directed track from a picked point
- `wedge.rs`: tapering wedge and drawn platforms
- `polylines.rs`: the map's finished track geometry
- `turns.rs`: where a rail line's crossovers come from
- `mend.rs`: one free mend of the lines an old save left broken
- `invariants.rs`: the runtime checks for the clock worker
- `world_data.rs`: frames, side, time zones, water, terrain, streets, roads

### src/demand/

Built into the demand WASM module. The native tools also use this code.

- `mod.rs`: demand root and pipeline overview
- `alloc.rs` counts native allocations. `wasm.rs` has the WASM heap stats and panic hook.
- `api.rs` and `api/` expose `DemandApi` for commutes. Start at `api/setup.rs`, `api/solve.rs` and `api/pass.rs` for a solve.
- `border_slice.rs` handles border commuters for job hubs. `cross.rs` covers offline outings across zones, border factors and commute reaches.
- `everyday.rs`, `everyday/opening.rs`, `everyday/assign.rs`, `everyday/selection.rs`, `everyday/zone_draw.rs`: `EverydayApi`, home-based outings, their opening from a pack, assignment, selections and the zone destination draw
- `half.rs`: scaled 16-bit half-float tables
- `intercity/api.rs` defines `IntercityApi`, `intercity/build.rs` defines `MarketPacks`. For the solve see `intercity/market.rs` and `intercity/pass.rs`.
  For corridor files see `intercity/corridor_file.rs`, for the trip explorer `intercity/market_trip.rs`.
- `joint_balance.rs`: Furness + Anderson balancing with per-pack pull cap (`joint_solve`, native only)
- `joint_solve.rs`: joint commute gravity solve run by `sim/src/bin/joint_gravity.rs` (native only)
- Start at `kernel.rs` for parameters and `kernel/` for gravity, access, subzones and search. `kernel/places.rs` sizes the station tables.
  `kernel/layout.rs` lists the route nodes and the walks between stations.
  `kernel/mode.rs` handles commute mode choice, `kernel/choice.rs` one pair for outings and the trip explorer. `kernel/assign.rs` assigns riders.
- `islands.rs`: attractions on islands with no homes or jobs
- `lanes.rs`: f32 SIMD lanes (wasm SIMD / SSE2)
- `lod.rs`: zone LOD (sampling and commute chunks)
- `mem.rs`: demand heap memory report
- `network.rs`: player network and `RealNet`
- `pack.rs`: city pack binary format and reader
- `purpose.rs`: the trip purposes' table, one row a purpose (timing, rates, reach, draw, fans, car weight, kinds of day, crossing a zone line)
- `routes.rs`: routed walks over water and OSM drives
- `trip.rs`: local trip explorer query
- `warm.rs` warms up everyday trips in one worker before the real packs open.
- `way_back.rs`: which stations riders can ride between both ways at some time of the day

### src/bin/

See `sim/Cargo.toml` for each binary's required features. `pipeline/simbin.py` builds with defaults off, normally under
`data/work/target/` (or `TW_CARGO_TARGET_DIR`). Builds with `track-api` go under `track/` there to keep the two libraries apart.
`realsave`, `realcut`, `frontier` and `demand_mem` need both `demand` and `track-api`.

- `calib.rs`: native weekday solve for `pipeline/calib.py`
- `cross_everyday.rs`: offline cross-border outings
- `demand_mem.rs`: the trip figure comparison and the demand worker heap breakdown, on a save's network as the game packs it (`checks/figure-net.mjs`)
- `edit_fuzz.rs`: random edit/undo/preview fuzzer
- `frontier.rs`: synthetic single-line mode frontier
- `joint_gravity.rs`: multi-pack joint gravity solver
- `market_pack.rs` computes rows from market packs. `pipeline/market_zones.py` runs it and merges the rows into `app/src/game/market-rows.json`.
- `pack_gravity.rs`: single-pack gravity solver
- `pack_walk.rs`: routed walk/drive pack builder
- `realcut.rs`: checks a country's real network cut to its regions
- `realsave.rs`: real networks -> game `.save` files
- `start_difficulty.rs` counts weekday trips with both ends inside each start circle, without rail. `pipeline/start_difficulty.py` adds the packs up.
- `trip_bands.rs`: one-way trips per resident by straight-line band, kind and scope (domestic, international, both); the average day by default
- `zone_summary.rs` reports pack totals and the empty-network split (`sim/src/demand/bare_split.rs`), used by `pipeline/zones.py` and the Cities tab (`app/src/game/bareSplits.ts`).

## app/: the browser game

Vite, TypeScript, MapLibre GL, Preact and signals. See `package.json` for versions and scripts.
Generated WASM glue: `src/wasm/track/`, `src/wasm/demand/`.

- `src/main.ts`: wires map, workers, UI, URL switches
- `page-start.js` handles startup before the game's failure screen exists. A failed file gets one reload, then a message. After 90 s without an answer the message shows while the download continues.
- `src/perfFlags.ts`: `?perfOff=...` A/B switches
- `src/same.ts`: `sameNumbers` (`Object.is` each) and `sameBytes` (bit for bit), the one copy of each
- `src/video.tsx`: video recording overlay entry

### src/game/

#### State, edits and time

- Follow an edit from `world.ts` (snapshot signal and dispatch) through `pending.ts` and `editGuess.ts` (instant preview) to the [clock worker](#clock-worker).
  `pieceAhead.ts` and `groupAhead.ts` cover geometry and line groups. `worldDiff.ts` reuses unchanged records in the answer.
  For what may show when, see [Order of answers](architecture.md#order-of-answers).
- `types.ts` defines `WorldView` and `Selection`. `ui.ts` holds tabs, selection and display settings, `buildMode.ts` the active tool.
- `clock.ts` holds time, speed and pause. `clockFeeds.ts` pushes changes to the worker. `gameTime.ts` formats the date and `localTime.ts` finds the local time.
- `periods.ts` copies the five periods from `sim/src/shared/mod.rs` (`PERIOD_HOURS`, `PERIOD_ROW`) for the page, which has no WASM. Use `holidayCalendar.ts` for worker-safe holiday and day-kind lookups.
- `editCap.ts` decides which edits hold the clock to 4× (`DEMAND_CAP` in `clock.ts`). In `lineFigures.ts` a local result releases the hold even if intercity riders are still due.
- `loading.ts`: startup gate, clock hold, start-menu state
- `loadBar.ts`, `loadBarCore.ts`, `loadText.ts` cover stages, timings and text. For time left see `loadLeft.ts` for a whole run and `editLeft.ts` for an edit.
- `invariants.ts` checks state, pack and edit boundaries on dev servers, localhost and 127.0.0.1. Search logs for `[invariant]`.
  A snapshot break logs once while it stays broken, an event once per rule and id per session.
- Runtime track checks go through `runtimeInvariants.ts`, `app/src/workers/clockInvariants.ts` and `app/src/ui/InvariantPill.tsx`.
  They default on in dev and on port 8800 (`localExtras.ts`). `?published=1` suppresses both defaults. `?invariants=1` explicitly requests runtime track checks.
- `saveState.ts`, `saveSafety.ts`, `openFailures.ts`: save slot, persistent storage, open errors
- `memoryCheck.ts`, `memoryEstimate.ts`: memory estimate, refusal
- `lighter.ts`, `oomRetry.ts`: the step a save opens on after stopping unexpectedly, and opening it again
- `freezeTrace.ts` records main-thread freezes. `frameTrace.ts` samples frame intervals and long animation frames when recording. `diagnostics.ts` and `diagnosticsExport.ts` cover downloads. `buildInfo.ts` identifies the build in reports and pings.
- `playerAway.ts` detects idle or hidden tabs. `playtime.ts` sends pings and `hoursPlayed.ts` keeps browser hours. `modded.ts` excludes modded games from leaderboards.
- Import `trackStorage.ts` first in `app/src/main.ts`, before any storage read. It uses the channel from `trackBuild.ts` to separate beta slot, keep, update and score keys. UI settings and account credentials stay shared.
- `bridge.ts`: semantic JSON bridge (`window.trainsworld.bridge`)
- `modPage.ts` reads a mod's web page and puts the check in its loops. `modBox.ts` runs it in a locked frame (`app/public/mod-box.html`) and answers its calls from `bridge.ts`.
  `mods.ts` owns the browser list, startup recovery and permissions. `ui/ModsSection.tsx` manages the files in Settings and `ui/ModPanels.tsx` hosts the frames over the map.
  See [Mods that are a web page](modding.md#mods-that-are-a-web-page).

#### Demand, riders and money

- `demand.ts`: demand results (mode split, riders, corridors)
- `boarding.ts`: main-thread boarding hour, crowds, crowded stretches
- `complexLive.ts`: live crowds and trains at a complex
- `purposes.ts`, `transitModes.ts`, `splitTip.ts`: purpose/mode labels and split hover
- `purposeTable.ts`: generated from `sim/src/demand/purpose.rs` (`write_purpose_table`): purpose keys, crossing kinds, day rates and period shares
- `demandSheet.ts`: the Demand window's rows: a city's trips by type and length, and each type's hours
- `countryArcs.ts`: the trips between countries and the hotels by region on that window's map (`country-arcs.json`, `pipeline/country_arcs.py`)
- `effectiveTime.ts`: the Navigation window's example trips and every mode's cost and share by distance
- `effectiveTable.ts`: generated from `sim/src/demand/kernel/effective_table.rs` (`write_effective_table`): the demand rules and ride times behind them
- `trip.ts`: trip explorer state, averaging, period merge
- `farChunks.ts` groups small far ends for display (`FAR_CHUNK` is 10 trips a day). This leaves the demand figures alone.
- `stationUse.ts` supplies circles and panels. `riderSample.ts` samples one rider on a train. `today.ts` covers the past 24 hours.
- `corridorFigures.ts` and `corridorShares.ts` read corridor rows and 16-bit non-rail shares; `placeCorridors` gives one city's, solved or not. `marketRule.ts` covers off-station car and plane trips.
- `money.ts` estimates fares and shares for the page. `demandFeed.ts` sends demand facts through `app/src/workers/protocolWorked.ts` to `app/src/workers/clockWorked.ts`.
  The worker works out and pays fares, splits upkeep and computes points, stars and goals. `demandFeed.ts` compares the answer's stamps with the latest inputs to compute `moneyCaughtUp`.
- Keep rules a worker needs free of page signals. See `moneyRules.ts`, `pointsRules.ts`, `regionRules.ts`, `zonePlace.ts` (`placeAt`, `stationZone`) and `stops.ts` (`stopsById`).
- `moneyTiming.ts`: per-hour fares, rides, points
- `runningCost.ts`: a line's running cost a weekday, and per hour by its country's calendar (test: `runningCost.test.ts`)
- `regionMoney.ts`, `stretchMoney.ts`: per-region ledgers and per-stretch profit
- `currency.ts`, `loan.ts`: currency formatting and loans
- `fareCurve.ts`, `fareDefault.ts`, `fareInEffect.ts`: distance fare curve, defaults, solved fares
- `fareEstimate.ts`, `fareUndo.ts`: live fare estimate and fare/border undo
- `drawings.ts`: freehand lines, storage coordinates and session undo
- `fareZones.ts`, `fareZonePaint.ts`: fare areas, zone pricing, paint tool state
- `inactiveCities.ts`, `pickCities.ts`: the inactive cities in force, and the pick being made with what it will do
- `income.ts`, `countryIncome.json`, `fareBits.json`: national income fare scales and car costs
- `borderMults.ts`, `borderTable.ts`: sandbox country-pair border multipliers
- `points.ts`, `goalRules.ts`, `big-regions.json`: region points, stars, score, goals and the achievement points they give
- `profitEstimate.ts`, `editNote.ts`: instant profit estimate and post-edit note
- `quotes.ts`, `blueprintStretches.ts`: cost quotes and breakdown stretches

#### Places, zones and accounts

- `coords.ts`, `frame.ts`, `rings.ts`: metres/lng-lat, frames, ring tests
- `registryData.ts` exports the registry and zone aliases. For city lookups and market rows see `cities.ts` and `market-rows.json`.
- `zones.ts`, `zoneNames.ts`, `zone-names.json`, `zone-shown.json`, `zone-aliases.json`, `zone-successors.json`: zone zoom, names (hand-set, everyday), aliases, redirects
- `boundaries.ts`, `openedZones.ts`, `trackZones.ts`: exact boundaries, opened and crossed zones
- `realms.ts`, `realms.json`, `continents.ts`, `continents.json`, `countryNear.ts`: realms, continents, nearby countries
- `placeList.ts`, `placeSearch.ts` and `nameMatch.ts` cover place lists and matching. See `app/src/workers/placeSearch.worker.ts` for the sharded index.
- `terrain.ts`, `terrainBlocks.ts`, `groundHeights.ts`: terrain grids, block index, ground heights
- `dataBase.ts`: pack/terrain URL prefixes (`dataUrl`); the address of every file of another host (`fileUrl`)
- `home.ts`: player's home city signal
- `account.ts`, `accountGames.ts`: anita.garden account, leaderboards, cloud saves
- `withFriends.ts`: sharing a game with friends, and the games they share with the player (`ui/WithFriends.tsx`). `turnCheck.ts`: the checks a page sends about the turn on a shared map
- `community.ts`, `dailyShare.ts`, `friends.ts`, `sharedSave.ts`, `feedbackImages.ts`: sharing, the daily update of a share, friends, bookmarks, shared saves, feedback shots
- `flags.ts`, `flags.json`, `tzCountry.json`: player country flags and timezone map
- `achievements.ts`, `achievementCounts.ts`, `placeFeats.ts`: achievement tiers, progress and station counts

#### Stations, lines and helpers

- `complexes.ts`, `complexView.ts`, `complexLead.ts`: incremental station complexes, selection, lead name
- `buildings.ts`, `buildingView.ts`, `buildingLayout.ts`: station buildings, offers, interior halls
- `links.ts`, `busLinks.ts`, `busConnections.ts`: station passages and bus stop links/places
- `stationBinding.ts`, `stationLayout.ts`, `upgrades.ts`, `upgradeEligibility.ts`: station naming, layouts, upgrades
- `lineActions.ts`, `newLine.ts`, `newHeadway.ts`, `cloneNames.ts`: new/copy line, defaults, naming
- `routeFaults.ts`: route fault queries shared by the map, line panel and Issues list, and dismissed gaps
- `lineGroups.ts`, `handOrder.ts`, `groupsClosed.ts`, `groupLayout.ts`: line groups, manual order, group diagram layout
- `placeLineOrder.ts`: the lines stopping at a place either way, and the order of the lines at a station, stop, track or junction (Settings' Sort lines by)
- `lineRuns.ts` groups stretches between shared stops on both runs. For a line that passes over the same edge again see `repeatTrack.ts`.
- `carryLoads.ts`, `openingDay.ts`: load carryover, opening day
- `nudge.ts`, `trainMove.ts`: departure nudge and single-train move helpers
- `modes.ts` lists the modes and line types. `trainTypes.ts` maps trains to line types. See `boats.ts` for ferries and `vehicleKinds.ts` for wording shared with the translation checks.
- `trackKinds.ts` describes track. `capacityKinds.ts` names what limits each capacity resource.
- `fleets.ts`: the kinds of vehicle owned, which one a line draws on, and each one's stock
- `trainPicks.ts`: the train types the line panel offers, with their names, icons and colours (test: `trainPicks.test.ts`)
- `trackSpecs.ts` comes from the simulation's `TRACK_SPECS` and `TRAIN_TYPES`. The tests in `sim/src/app_tables.rs` write it (`write_track_specs`, ignored) and check it (`track_specs_file_is_current`).
- `oneTrack.ts`, `oneWay.ts`, `pieceLimit.ts`: single/one-way track, speed limits
- `blueprintPick.ts`, `rebuild.ts`, `clips.ts`: Select pick, rebuild checks, copy clipboard
- `remove.ts`, `deleteHint.ts`, `issues.ts`: item removal, hints, refusal text
- `realGraph.ts`, `realFollow.ts`, `realStarts.ts`, `realNetworks.json`, `runningSide.ts`: real-network graphs, starts, running side
- `palette.ts`, `shades.ts`, `shadeTable.ts` cover light and dark maps. `lazyText.ts` handles reactive translation arrays.

### src/i18n/

See [localization](localization.md) for the translation workflow. `index.ts` holds the language signal and ICU formatters.
Use `intl.ts` for worker-safe locale data and cached formatters. `places.ts` handles localized place names.
`context.json` and `glossary.json` are for translators. `messages/` holds English and translations, `sources/` the English snapshots.

### src/map/

#### Map, rendering and strokes

- `mapView.ts`, `basemap.ts`, `satTiles.ts`, `openMapTiles.ts`, `styleReady.ts`, `moving.ts`: MapLibre map, Positron repaint, regional satellite tiles, mirrors, context-loss guard, move throttle
- `overlay.ts`, `gl.ts`: WebGL2 overlay canvas, frame loop, flat/globe projection
- `webgl2.ts`, `graphicsInfo.ts`, `wasmSimd.ts`, `canvasRead.ts`: capability checks and PNG fallback
- `renderer.ts` coordinates the WebGL2 renderer. Follow a pass through `rendererDraw.ts`, `rendererStrokes.ts`, `strokeShaders.ts` and `rendererShaders.ts`.
  `strokeWidth.test.ts` runs built stroke widths from `STROKE_VS` itself.
  In a shader, call a function with a search or many texture reads from one place, in a loop when several points need it:
  Windows' shader compiler copies it in at each call, which a player waits through at first start.
  A shader's `main` has few early returns, for the same reason.
  A program a layer's `init` compiles also goes in that file's `PROGRAMS` list, and the renderer's has them all: they are prepared together before the map is set up (`checks/shader-varyings.mjs` compares the lists with the `compile` calls).
- `linePlace.ts` reads the lines' stored places. Each rail stroke end references its point's Line row and then Traffic's if it has one.
  CPU and shader must interpolate the same map-axis move and width share between zoom keys, independent of travel direction.
  Further out than the first key they move towards the line's slot alone. A one-way arrow belongs on the drawn stroke (`oneWayMarks.test.ts`).
- If the table needs more texture rows than the graphics card takes, draw **and pick** every line on its own track.
  See `drawsPlaces` in `rendererStrokes.ts`, `placeTexture.test.ts` and `linePlace.test.ts`.
- `strokeSlots.ts`, `strokeCache.ts`, `strokeLod.ts`, `strokeGather.ts`, `strokeCheck.ts`, `strokePost.ts`: GPU stroke slots, cache, LOD, gather, the check that they paint, incremental posting
- `stationCull.ts` and `trainCull.ts` gather visible geometry. Follow `renderer.ts` to `rendererSelect.ts` for `stationAt` picking.
- In the worker `network.ts` builds buffers and sends changes as a `NetPatch`. On the page `networkEval.ts` merges them with the previous build (`mergeNet`). Keep the worker-only imports out of the page.
- `networkEdges.ts`, `networkLines.ts`, `networkStations.ts`, `networkMarks.ts`: the builder's track, line, station and mark parts
- `networkTypes.ts` defines the shared buffer and patch types.
- `trackStrokes.ts`, `bandConstants.ts`, `strokeWidth.ts`: stroke building, the band record's layout and stroke widths
- `corridors.ts`, `corridors.test.ts`: which track runs beside which, sampled every 25 m, for the network diagram
- `runRows.ts`, `lineRows.ts`: per-run track rows (`backPathOf`, `runsOnTrack`, `runWindowsOf`)
- `trainSlots.ts`, `profiles.ts`: GPU train-table slots and timetable profile indices
- `geo.ts` and `anchorVersion.ts` cover the draw anchor. `levelCode.ts` packs elevation and `visibility.ts` handles visibility.

#### Stations, buses, ferries and buildings

- `stationGeometry.ts`, `stationSide.ts`: platform shapes, annexes, single-track side
- `stationWalks.ts`, `transferBubbles.ts`: where people walk between a complex's stations, and the bubbles that walk there
- `facilityPlace.ts`, `shapeGrid.ts`, `parkingLots.ts`: waiting-room/car-park placement and hit test
- `stationNames.ts`, `stationLabels.ts`, `labelNames.ts`, `labelLayout.ts`: name suggestions, marker names and incremental collision labels
- `stopCircleLayout.ts`, `stopHeading.ts`, `halfDot.ts`: stop-circle spacing, one-way arrows, half dots
- For capacity, grade and direction marks start at `capacityMarkers.ts`, `gradeMarks.ts` and `oneWayMarks.ts`.
- `busLayer.ts`, `busDraw.ts`, `busAhead.ts`, `busStops.ts`: bus/ferry map layer, draw tool, ahead strokes, stop editing
- `busRoads.ts`, `roadGraph.ts`, `roadTiles.ts`: zoom-14 road tiles, graph, A* (tests: `roadOneWay.test.ts`, `roadSnap.test.ts`)
- `busSpeeds.ts`, `buswayLines.ts`, `townArea.ts`: busway overlay and BRT in-town tint
- `ferryDraw.ts`: ferry draw tool, ports, waypoints
- `buildingDraw.ts`, `buildingNet.ts`, `buildingFloors.ts`: station building tool, outlines, floors, stencil masks
- `stationLife.ts`, `faces.ts`, `faceTones.ts`: zoom-14 arrival faces
- `audioOut.ts` owns the WebAudio context. See `buildSound.ts`, `stationSound.ts` and `trainSound.ts` for its callers.

#### Tools, trains and overlays

- `tools.ts`: `Tools` class for track, station, line interaction
- `trackSnap.ts` and `trackDraw.ts` handle track, `lineTool.ts` edits stops and waypoints. See `toolWait.ts` for pending clicks.
- `directionClicks.ts` shares track actions with `app/src/game/blueprintPick.ts`. `xoDrop.ts` drops a proposed automatic crossover for one line.
- `trackReach.ts`, `reachColour.ts`: track toolbar eyedropper, pin, worker read and the pointer's distance; its color scale
- `clickMap.ts`, `pick.ts`, `trackPick.ts`, `cellIndex.ts`, `snapIndex.ts`: patched pick map and spatial pick/snap grids
- `ghostLocal.ts`, `lineAhead.ts`, `aheadShow.ts`, `lineToolAhead.ts`, `stationAhead.ts`: local tangent ghost and ahead-of-worker strokes
- `stationTool.ts`, `stationAuto.ts`, `stationSnap.ts`, `stationFree.ts`, `stationPort.ts`: station tool modes (auto, snap, open ground, port)
- `edgeEdit.ts`, `nodeDrag.ts` and `movePlan.ts` handle drags and built-track moves. `blueprintBox.ts` covers Select.
- `pencilTool.ts` and `fareZoneTool.ts` share drag input in `dragDraw.ts`. See `routeMarks.ts` for gaps and `screenPlace.ts` for projection.
- `realSnap.ts`, `streetSnap.ts`, `realNetwork.ts`, `realStations.ts`, `regionsJson.ts`: real-rail/tram snapping and reference layer
- `trainGuard.ts`, `terminalBays.ts`, `trainFollow.ts`, `cameraFollow.ts`: train spacing, crossing holds, terminal bays, camera follow
- `tripView.ts`: trip explorer route overlay
- `trafficHold.ts`, `trafficHold.test.ts`: which of Traffic's widths are drawn: those the network on screen was laid out for; a line's last widths on the stops it has after an edit (`widthsOn`)
- `demandViews.ts` wires the overlays. See `demandLayers.ts` for widths, `commuterView.ts` and `intercityView.ts` for bubbles and selections.
- `trackHover.ts`, `networkTips.ts` and `trackTagRows.ts` build tags. `hoverRest.ts` covers the resting list.
- `regionMap.ts` draws and navigates the world map in `ui/RegionGoals.tsx` and `ui/RealNetworks.tsx`.
- `cityBoundaries.ts` and `coarseOutlines.ts` cover exact and coarse outlines. `zoneFocus.ts` tracks the viewed zone.
- `demFlat.ts`: flattened hillshade
- `travelTime.ts` shows the travel times from `travelState.ts`. `travelPicture.ts` makes the pixels, with `h3Outline.ts` for H3 boundaries and `travelColours.ts` for colors, in a worker through `travelDraw.ts`.
- `travelWorld.ts` fills the world behind its pin with trips by car and plane from `game/world-cells.bin`. `travelContours.ts` draws both pictures' light lines and the darker one.
- `terrainTint.ts`, `terrainPaint.ts`: shared raster placement, build-time terrain wash and its reuse

### src/ferry/

- `waterTiles.ts`: zoom-12 water polygons and bridges
- `route.ts`: water raster, port snap, leg search, boat times
- `ferryWater.ts`: client over `app/src/workers/ferryWater.worker.ts`

### src/diagram/

[Network diagram](ui-diagram.md)

- `view.ts`: canvas, pan/zoom, picking, worker lifecycle, `M` toggle
- `graph.ts`, `regions.ts`: worker graph and per-region sheets
- `sheet.ts`, `sheetLines.ts`, `sheetThin.ts`, `carryWasm.ts`, `cut.ts`: rubber sheet, octilinear layout, carried map, WASM carry
- `layout.ts`, `blocks.ts`, `borders.ts`: layout terms, city blocks, 0/45/90 zone borders
- `waterReal.ts`, `water.ts`, `riverRoute.ts`, `coastRound.ts`: sea/rivers, bank routing, coast rounding
- `thin.ts`, `busGraph.ts`, `ferryWater.ts`: bus/ferry fitting into regions or standalone graphs
- `draw.ts`, `names.ts`, `cityNames.ts`: bundled ribbons, pills, station/city names
- `lsqr.ts`, `fmath.ts`, `shared.ts`: sparse least squares, deterministic math, Community format

### src/ui/

#### Panels, tabs and chrome

See [panels](ui-panels.md) and [windows](ui-windows.md) for the rules.

- `ToolNotes.tsx` uses `MapScale.tsx` for track distances and travel times. `deactivatedCity.ts` gives the city status and hover text.
- Start with `Dock.tsx` for the side panel, `TopBar.tsx` for the top bar and `SkyBanner.tsx` for the sky and demand banner.
- Build controls live in `BuildTab.tsx`, `Blueprint.tsx`, `ToolBar.tsx` and `TouchBar.tsx`. See `toolKeys.ts` for shortcuts and `trackPrice.ts` for quotes.
- `LinesTab.tsx`, `StationsTab.tsx` and `Cities.tsx` are the list tabs. `CitiesBar.tsx` handles inactive cities.
- `MoneyTab.tsx` leads to `FareGraph.tsx`, `AdvancedFares.tsx` and `FareZoneParts.tsx`. Settings search lives in `SettingsSearch.tsx`.
- `StartMenu.tsx` reads the [URL switches](#url-switches). `SavesPanel.tsx` owns the modal, `thumbShade.ts` the change from a thumbnail's saved theme to the current one.
  In `saveRun.tsx` storage writes wait for each other so a slow read can leave other choices open.
- Account, community and feedback start at `AccountPanel.tsx`, `Community.tsx` and `FeedbackPanel.tsx`.
- For a loading problem check `app/page-start.js` before `LoadingScreen.tsx`. See `map/pageLogo.ts` for the inline logo, `loading-card.css` for the map card and `style.css`, `style-inspector.css`, `style-main.css` and `style-screens.css` for UI styles.
- `HelpPanel.tsx` opens the explainers: `ModesSheet.tsx`, `DemandSheet.tsx` (drawings in `demandScenes.tsx`, its map in `CountryArcs.tsx`, one country's regions in `CountryRegions.tsx`, what the two share in `countryMap.tsx`), `EffectiveTimeSheet.tsx` (titled Navigation) and `TrackSheet.tsx`.
- `Modal.tsx`, `widgets.tsx`, `tip.ts` and `scroller.ts` are shared. Keys, SVG bullets and focus holds live under `game/` (`app/src/game/keys.ts`, `app/src/game/bullet.ts`, `app/src/game/blurHold.ts`).

#### inspector/

- `Inspector.tsx` dispatches the selection. See [inspectors](ui-inspectors.md) and [trip explorer](ui-trip-explorer.md).
- `StationInspector.tsx` leads to `PlatformPicture.tsx`, `ComplexMap.tsx` and `StationTimetable.tsx`.
- `LineInspector.tsx` and `BusInspector.tsx` cover rail, bus and ferry lines. See `LineProfile.tsx` for profiles.
- `stopEdits.ts`, `StopChip.tsx` and `ExactStops.tsx` cover the stop list. Its DOM-free `line_visits` readers are in `app/src/game/exactRows.ts`. For previews see `app/src/game/stopRowGuess.ts`.
- `BusStopInspector.tsx`, `BusConnections.tsx`, `GroupInspector.tsx`: bus stop place and line group panels
- `SchedulePanel.tsx` covers the timetable. Follow `MareyChart.tsx`, `TrainTable.tsx` and `TrainMove.tsx` for a single train.
- For train loads see `CrowdingPanel.tsx` and `TrainInspector.tsx`, for a sampled rider `OneRider.tsx`.
- `TrackInspector.tsx` and `JunctionInspector.tsx` cover track. See `MovePlanActions.tsx` for pending moves.
- `CityInspector.tsx`, `AllCitiesView.tsx` and `CountryView.tsx` cover city to world. `CommutersInspector.tsx` covers a selection.
- `TripInspector.tsx`, `MarketTrip.tsx`, `RouteParts.tsx`, `app/src/game/tripText.ts`: local/regional trip explorer

### src/workers/

#### Clock worker

- `clock.worker.ts`, `clockClient.ts`: worker entry (`TrackApi`) and main-thread client (`WorldView`)
- `protocol.ts`, `protocolEdits.ts`, `protocolState.ts`, `protocolDemand.ts` and `protocolWorked.ts` define messages. See [how the clock pays fares](#demand-riders-and-money).
- `clockState.ts`, `clockPanic.ts`: shared worker state and Rust panic capture
- `clockEdits.ts`, `editTraits.ts`: applying edits and per-op traits
- `clockMain.ts`, `clockPost.ts`, `clockSnapshot.ts`: state build, diagram posting, snapshots
- `clockFollowUp.ts`, `clockFollowUpOrder.ts`: deferring follow-up behind previews
- `clockWord.ts`, `clockWordLines.ts`, `clockWordPieces.ts`, `clockWordStations.ts`: post-edit word for ahead display
- `clockPatch.ts`, `clockRunEnds.ts`: touched-record patches and chained run ends
- `clockQueries.ts` answers reads. See `clockDemand.ts` for boarding, `clockBays.ts` for bays, `clockFares.ts` and `clockMoney.ts` for money.
  `clockShares.ts` tracks the before and after worlds when paid edits are answered ahead of state.
- `stopSign.ts`: how the page calls off a question the worker is busy with, or the settle of an edit's train work
- `clockGround.ts`, `roadFeed.ts`: on-demand water, terrain, streets, zoom-14 roads
- `clockInactive.ts`: the inactive cities a game opens with (`app/src/game/inactiveCities.ts` holds the list, `sim/src/track/inactive.rs` asks it)
- For saves start at `clockSaves.ts` on the page and `clockSaveOpen.ts` in the worker. `realJoin.ts` makes several real networks one. Follow slots and leases through `slots.ts` and `saveFile.ts`, sync through `cloud.ts` and versions through `versions.ts`. `turn.ts` decides what a page does about the turn on a shared map (test: `turn.test.ts`), `turnInHand.ts` does it for the map being played (test: `turnInHand.test.ts`), and `sharedSlot.ts` stores that map's slot and record.
- `stateRows.ts`, `stateRowsParts.ts`, `stateRowsPhases.ts`, `rowLog.ts`, `infoRows.ts`, `valuePatch.ts`: incremental row caching and patches
- `linePlaces.ts`, `linePlaces.worker.ts`: the whole network's line layout in a worker of its own, and which result may show
- `regions.ts`, `platformLines.ts`, `ledgerStore.ts`, `ledgerFold.ts`, `lineProfile.ts`: dirty regions, platform lines, money ledger store and folding, line cross-sections

#### Demand workers

- `demand.worker.ts`: demand worker entry and dispatch
- Follow the worker through `demandWorkerPacks.ts`, `demandWorkerNet.ts`, `demandWorkerPlan.ts` and `demandWorkerSolve.ts`. Market and query handlers live in `demandWorkerMarket.ts` and `demandWorkerQuery.ts`.
- `popFares.ts` calculates each population's fare inputs for the demand worker and the landing's figure comparison.
- `demandClient.ts`: pool coordinator and `submitNetwork`
- On the page, `demandClientCores.ts` and `demandClientMemory.ts` size the pool. See `demandClientPacks.ts` for opening packs, `demandClientSolve.ts` for scheduling and `demandClientPublish.ts` for which answers may show.
- `demandProtocol.ts`, `demandPack.ts`, `demandPlan.ts`, `demandSteps.ts`: messages, packed services, solve plans
- `demandClusters.ts`, `cityReach.ts`: rider clusters and reachable city packs
- `demandLod.ts`, `demandLodState.ts`, `deviceMemory.ts`, `liveMemory.ts`: fine/coarse LOD and memory sizing
- `demandAside.ts`, `demandFocus.ts`: focus pool, the zone in view solved or refined aside
- `demandProgress.ts`, `demandLoadModel.ts`, `demandQueries.ts`, `demandView.ts`: loading bar model, query routing, caches
- `demandCache.ts`, `cacheWrite.worker.ts`: IndexedDB cache and off-thread writer
- `demandSums.ts`, `demandSums.worker.ts`, `selectionMerge.ts`, `exactSum.ts`: off-thread sums and order-independent summation
- `demandAttractions.ts`, `marketWindow.ts`, `netDigest.ts`, `demandTrace.ts`: attractions, an edit's market window on the figures, digests, tracing

#### Other workers and helpers

- `railPolylines.ts`, `clockPatchLines.ts`, `clockInvariants.ts`: the sim's drawn geometry, line patches and runtime checks in the clock worker
- `crowdRefusal.ts`, `oneRead.ts`: refused crowding calls, and one read at a time from the clock worker
- `commuters.worker.ts`, `commutersProtocol.ts`: commuter bubble sums
- `realRoute.worker.ts`: real-network A* router and fitter
- `diagram.worker.ts`, `ferryWater.worker.ts`, `placeSearch.worker.ts`: diagram layout, ferry water, sharded place search
- `outlineTopo.worker.ts`, `shadeMesh.worker.ts`, `travelDraw.worker.ts`, `countryNear.worker.ts`: outline topology, shade triangulation, the isochrone map's pixels, nearby countries
- `demFlat.worker.ts`, `freezeTrace.worker.ts`: flat-ground hillshade mask and blur, and freeze trace (event limits in `traceRetention.ts`)
- `gzip.ts`, `gzip.worker.ts`, `gzipCore.ts`, `packZip.ts`, `rangeFetch.ts`, `patientFetch.ts`, `fetchLine.ts`: gzip inflate, multi-member Range fetches, retries, the pack downloads' one line
- `wasmInit.ts`, `workerWarm.ts`, `startFiles.ts`, `wholeFiles.ts`: shared WASM loader, worker warm-up, what the worker clients ask of it, and the rule for trying a download again

### URL switches

- On localhost, 127.0.0.1 or a dev server, `?channel=beta` (also `?beta`) previews the beta. Published pages ignore the switch.
- The page sends its channel to the clock and the cache writer.

- `?debug=1`: debug panel and `window.tw` / `window.twDemand` / `window.twViews`
- `app/src/ui/StartMenu.tsx` reads the opening choice in `choiceFromUrl`. `?new=1&city=<id>&mode=sandbox` starts a test game without a slot.
  `city` and `mode` alone leave the menu up. `?continue=1` resumes, `?paused=1` resumes paused and `?slot=<k>` selects a slot.
- The saves panel passes `?load=file|restore|new&p=<pending id>`. Add `&trips=off` for file or restore. The new-game branch returns before that switch.
- `?opened=all` for realm checks.
- `?demandWorkers=N` overrides Settings for integers from 1 through the number of periods. Other values including `auto` leave the normal choice in force.
  See `app/src/workers/demandClientCores.ts`. Also `?lod=fine|coarse`.
- `?patch=check` compares patched and whole results. See also `?perfOff=...`.
- `?acct=local|live|off` sets or clears the saved local account server choice. On anita.garden the server is always live.
  `?share=<id>` opens a share. `?lang=<code>|pseudo` overrides language. `?notrack` saves the opt-out from play pings. `?track` clears it.
- Timing overrides for checks are `?backupMs=N`, `?quietMs=N` and `?keepMs=N`.

### Build

- **Agent tree.** Run `npm run check --prefix trainworld/app` to typecheck. If both sim and app changed, build the [tree's WASM](#sim-the-rust-crate) first.
  `checks/agent-tree.mjs` handles the light bindings at landing through `agent_cargo.py landing-wasm` for modules it needs to build.
  When it takes demand bindings from the tree it regenerates corridors against master's market rows.
- **Full local build.** `npm run build --prefix trainworld/app` runs `npm run wasm` in the app, then `tsc --noEmit`, then Vite.
  The WASM step runs wasm-pack for track, then demand (both with `+simd128`), then `tools/corridor_file.mjs`.
  `app/vite.config.ts` puts the bundle and packs in `app/dist/`.
- **Release.** `pipeline/freeze.py build [stamp]` takes packs from an existing freeze (`TW_PACKS`). It ensures full WASM with `tools/snap_wasm.py --if-light`,
  converts the frozen starts with `realnet.py resave` (`TW_PACKS_REAL`), overlays frozen game files and rebuilds corridors against the frozen drives before Vite.
  Smoke-test that dist before publishing. `tools/deploy.py` takes `--dist <dir>` and requires `--smoked` for publication.
  The dist holds no source map, and `deploy.py` refuses one that does. The build's scripts and maps are kept under
  `artifacts/trainworld/release-maps/<build id>/`, the newest 15 builds.
  Packs go to R2, the site files to the website. Terrain blocks have their own upload (`--terrain-world`), once per data version.
- `tools/release/riders_check.py` compares [riders on real networks](world-run.md#riders-on-real-networks) across freezes using `tools/perf_bench.mjs`.
- `app/public/`: `preview.png` (1200x630), `manifest.webmanifest` + icons (installable web app, no service worker), `fonts/`

## desktop/: the downloadable game

An Electron window on the built page, plain JavaScript with no build step. `package.json` names the Electron version; nothing is installed by npm.

- `main.cjs`: the window, its locks (what the page may ask for, where links open) and closing, which waits for the page's save through `twClosing` (`app/src/main.ts`). A crashed page is loaded again. Saves live in `trainsworld` under the user's app data.
- `files.cjs`: answers every `app://` request: the built game's files, and the web's files under `net/<host>/` from `files/<host>/` in the app's data folder, else from the web. It holds the one list of web hosts.
- After the menu or game opens, `main.cjs` checks the first release in `desktop.json` once without cookies. `files.cjs` admits that exact address outside the file proxy and compares numeric versions. The last version offered is kept in `last-update` with the saves. A `store` file beside the program disables the check.
- `trial.mjs` runs the app on a hidden desktop against Chrome on the same build. With `--packed` and `--packs` it checks save survival across two extractions of the Windows zip and the update question, using a scratch profile and local data. `files.test.mjs` checks file answers, allowed addresses and release comparisons in Node.

## checks/: standing checks

[Checks index](../checks/INDEX.md) lists the checks. Regenerate with `venv/Scripts/python.exe trainworld/tools/checks_index.py`.
Run a check with `node trainworld/checks/<file>.mjs`. Look in Git history for deleted one-off checks.

- `lint.cmd`: `tsc`, `cargo clippy` (default and `demand`), `ruff`, `pipeline/test_*.py`
- `doc_lint.py`: doc-state lint (tasks, archive, long sections, dead names, keys, notes links)
- `smoke.mjs`, `smoke8800.cmd`: browser smoke checks
- `standing.mjs` runs the nightly checks at one master commit in the `standing` tree. Its `NIGHTLY` table holds the arguments.
  Add a check only for a fault that really happened, could quietly come back and would cost a player something. The run has a 90-minute budget.
- Outside the nightly list, use `held-saves.mjs` for save loading and `chain.test.mjs` and `landing-commit.test.mjs` for landing changes.
  - Smoke covers New York in `t3225-real-load.mjs` (run all cities before release) and includes `t5495-clock-msg-table.mjs` in its Node checks.
  - For world data see `t2213_packs_load.py`.
  - Account checks `t988-cloud.mjs`, `t2614-cloud-fail.mjs` and `t3395-saves.mjs` need shonei-server.
    They share its port, so a second one waits up to 30 minutes for the first (`lib/account-server.mjs`).
    A landing that changes where games are claimed or uploaded runs `t988-cloud.mjs --short`.
- `walk.mjs` compares camera shots and counts I5 drawing breaks by save and cause, including held saves without cameras. After an 8800 build, `tools/ops/snap8800.py` asks whether a walk is due.
  The baseline lives in `artifacts/trainworld/walk/state.json`. Detached Windows launches share `lib/hidden.mjs`.
- `lib/play.mjs` drives the pointer and panels. Add reads in `lib/reads.mjs` and actions in `lib/actions.mjs`.
- `demand-rules.mjs` counts the rows of [the demand rules](demand-rules.md) that a test, only code or nothing names. It shares `track-rules.mjs`'s reading of the page.
- `memory-breakdown.mjs`: memory by process, context and worker role on a save, a focus city alone against a big save (`compare`); what it measures and what it found: `docs/memory-breakdown.md`
- `play.mjs`, `wait.mjs`, `cores.mjs`: persistent probe, log waiter, core claiming
- `lib/progress.mjs`: progress lines (elapsed, item counts) for long runs, and `runChild`, which forwards a child's progress to the parent's log; `tools/progress.py` is the Python twin (`Progress`, `run_child`)
- `edit-work.mjs` compares WASM instructions and `memory.copy`/`memory.fill` bytes per function between a tree and its merge base with master on the two players' saves.
  The base uses its own app and master's WASM. Rebase and rebuild if master's `sim/` differs from the base. App changes on master alone need no rebase.
  `lib/edit-steps.mjs` owns the edits and terrain arrival. `lib/wasm-count.mjs` instruments light WASM in memory. Results go under `artifacts/trainworld/edit-work/`.
- `agent-tree.mjs` manages worktrees. See `dev-nowatch.mjs` and `static-serve.mjs` for servers. `serveRelease` serves a build with noritetsu's files beside it for smoke.
- `landing-checks.mjs` selects the checks for a tree and supplies the commands for landing, briefs and resumes.
- `lib/landing.mjs` tests a finished commit, decides when its checks still apply and verifies the simulation hash before publication.
- `lib/master-tests.mjs` checks the landed simulation from its originating tree. While master is red only a fix may land in sim.
  `tools/master_tests.py` records Rust runs by simulation content. Landings and 8800 builds require a full local pass or a GitHub (`.github/workflows/sim-tests.yml`) or cloud pass plus local `kept_save` tests on the same simulation. Releases require a full local pass (`agent_cargo.py test --full --here`).
- `lib/chain.mjs` reserves the detached simulation worktree, stacks commits and locates a failing change by testing prefixes.
- `overlap.mjs` finds which trees hold a changed file or named item (`path#fn`). It feeds launch refusals, landing blockers and the watch's clash and land-together lists. Use `#use` for imports, `#top` above the first item and `#*` for a whole file. Flat messages use `path#key`.
- `snapbuild.cmd`, `snapbuild-frozen.cmd`: rebuilds 8800 keeping recent asset hashes (`tools/keep_assets.py`)
- `keep_hunks.py`: stage hunks; `token_usage.py`: session token counts

## tools/: orchestrator, benches, deploy and ops

### Bookkeeping and agents

- `tasks.py`, `handoff.py`, `asks.py`, `reports.py`, `brief.py`: task ledger, board, asks, reports, task briefs and worker starts
- `builder.py`, `worker_allowlist.py`: Claude builders run as subagents, and the commands a code worker may run
- `goals.py`, `tell.py`: Anita's goals, and orchestrator messages for the board
- Anita's board lives in `board/`. `board/build.py` writes the data and `board/watch.py` watches the inbox.
- `startlist.py`: what can start now (agents still working, Up next tasks to launch, tasks to plan), for the board watch's lines.
- `recurring.py` files the watchdog's rule-file prune and code health review when due and deduplicates nightly failure tasks by key.
- `close_check.py` reviews the goal against reports, notes and the diff before `agent-tree.mjs finish` archives a task.
  `reviewers_for` picks Neon, or Astra for Gemini builds with a “Code written” review. Opus steps in if the closing reviewer fails to return a verdict. Model ids live in `worker_models.py`.
- `changelog.py`, `checks_index.py`, `agent_tokens.py`, `code_health.py`, `verdict.py`: changelog, checks index, tokens, health metrics, verdicts
- `agent_cargo.py` keeps a build folder under `.tw-trees/_build/` until the tree closes. `snap_wasm.py` shares full builds in `.tw-snap-target/wasm-store` and marks `app/src/wasm/full.json`.
  See `win_pin.py` for Windows core and I/O pinning at spawn and ending a build with its process.
- `hidden_desktop.py` runs a Windows program on a desktop of its own, where nothing it opens can show on the screen. `desktop/trial.mjs` uses it.
- `gemini_agent.py`, `claude_agent.py` and `codex_agent.py` run unattended workers. Use `worker_messages.py` and `question.py` for communication with the orchestrator. Each runner has a matching audit script.
- `rebuildq.py`, `inbox.py`, `filelock.py`, `scratch_sweep.py`, `test_quiet.py`: rebuild queue, orchestrator pipe inbox, locks, scratch sweep, quiet tests
- `stalled.py`: queue jobs Anita asked for that failed or waited over a day, in her words (the world-data orchestrator runs it)
- `twpaths.py` (`checks/twpaths.mjs` its twin), `testroot.py`: the maps root, main tree, shared data and own tree, asked at each use (refused to a test without its own root, and the main tree to a worker run); a test's own root

### Benches, deploy and tables

- `perf_bench.mjs`, `edit_bench.mjs` and `fps_bench.mjs` share `bench_gate.mjs` for core claims, whether times count, dist and page verification and hidden source maps. `perf_compare.mjs` owns comparison rules.
- `diag_report.mjs`: reads player diagnostics downloads and ranks slow frames (`--dist` for source locations)
- `error_line.mjs <version or build id> '<line>'`: an error line from a release (a report's positions or a failure count's function names) to file, line and code
- `frontier.py`, `frontier_chart.py`, `frontier_fares.ts`, `frontier_shim.js`: mode frontier runner and chart
- `deploy.py`, `packzip.py`, `keep_assets.py`: R2/website publish, pack gzip, asset retention
- `desktop_pack.py` builds one unsigned Windows folder and its zip from the live page, the pinned Electron runtime and the approved files and licences. It strips the website front matter. A clean build writes `desktop.json` beside the zip for publication with the website before offering the download. `--allow-dirty` marks the version and omits the manifest. `test_desktop_pack.py` checks the contents and refusals.
- `r2_purge.py` protects the data folders named in either the local or live `desktop.json`, in addition to live, beta and recent data. A missing local file or HTTP 404 means no list yet. A failed read or malformed list stops the purge. `test_r2_purge.py` uses local fixtures and simulated replies.
- `release/builds.py` maps build ids to releases. `release/new_zones_map.py` is the only release script workers may run. It writes to the worker's scratch folder by default. Gemini workers must omit `--out`.
- `corridor_file.mjs`, `inter_trips.mjs`, `fare_bits.mjs`, `country_table.mjs`, `flags.mjs`, `place_names.mjs`, `place_names_rules.mjs`, `place_names_check.py`: generated tables, flags, localized place names
- `wiki_build.py`, `wiki_site.py`: wiki figure fill and website build
- `satellite_look.py`, `satellite.py`, `test_satellite.py`: Earth Genome satellite compositing rule, offline tile builder/checker/world estimator and tests (T-8741)
- `offline_layers.py`, `test_offline_layers.py`: offline real-railway and hill layer planner, packer, checker and tests (T-8740)
- `offline_list.py`, `test_offline_list.py`: release offline download list builder (`offline/<version>.json`) and tests (T-8772)
- `analytics/index.html`, `analytics/make_countries.py`, `feedback-inbox/index.html`, `sharepreview/worker.js`, `opensource/export.py`: analytics, inbox, share preview worker, OSS export

### ops/, aws/ and country/

- `ops/bench_hold.ps1`: physical-core hold for timing runs, the only thing that gives a job cores of its own
- `ops/graphics_losses.py` counts running graphics losses and startup refusals by build and device. Its `big` column uses the flag from `app/src/main.ts` (over a million map strokes).
- `ops/laptop_bench.mjs`: the openings of `perf_bench.mjs compare --on laptop` on Anita's laptop over ssh (fit check, files, result, clean-up); `ops/own_job.mjs`: a process and all it starts end together, also when its ssh connection drops
- `ops/snap8800.py`, `ops/restart_serve.py`, `ops/serve-8800.cmd`: 8800 rebuilds and WMI server restart
- `ops/next_orchestrator.py`, `ops/next_gemini_orch.py`, `ops/orch_watchdog.py`: orchestrator rollover and watchdog
- `ops/check_resources.py`, `ops/disk.py`, `ops/worktrees.py`, `ops/first_load_requests.mjs`: resource, disk, stale-worktree, first-load checks
- `ops/feedback.py`, `ops/discord_reader.py`, `ops/latched.py`: feedback, Discord, leaderboard latches
- `ops/nightly_backup.py`, `ops/pack_integrity.py`: nightly world data backup, and whether a registry and market rows fit a packs folder
- `ops/save_health.py`, `ops/restore_game.py`, `ops/tree_guard.py`: save health/restore, worktree guard
- `aws/bench.py`, `aws/guard.py`: AWS timing runs (Anita's account), hook guard
- `country/` holds backup and restore tools, run helpers and per-country census and airport builders.

## pipeline/: city packs

Start with [the world run](world-run.md) before a data run. See [adding a country](adding-a-country.md) or [adding a city by hand](adding-a-city-by-hand.md).
`checks/lint.cmd` runs the pipeline unit tests (`test_*.py`).

### Core build and enrichment

- `build_city.py`: builds city packs into `data/packs/` and US boundaries
- `simbin.py`, `packio.py`, `shared_lock.py`, `netget.py`: sim runner, atomic pack I/O, locks, retried fetches
- `read_pack.py`, `look_pack.py`, `look_water.py`, `readsave.py`: pack/save inspection and debug images
- `coarse_zones.py`, `merge_cells.py`: 4 km coarsening and final res-9 -> res-8 merge (`--undo`, `--through`)
- `job_density.py`: the proxy jobs source rule, nearby job density and signal placement for `tier0.py --jobs`
- `work_from_home.py`, `work_from_home.json`: the one reader of the work-from-home share (tier 0's build) and the step that puts a pack at it, first in every join
- `routes.py`, `parts_run.py`: routed walks/drives and land-part splits
- `regions.py`, `gap_fill.py`, `boundary_spikes.py`: state regions, gap filling, boundary spikes
- `geom.py`: every set operation on shapes (cut, union, box clip); `checks/gates.mjs` refuses a raw shapely set operation elsewhere in pipeline/
- `guests.py`, `guests.csv`: small countries inside a neighbour's zone (Monaco in Nice), their outlines' units and published people and jobs
- Start at `enrich_all.py` for enrichment. Airport inputs come from `airport_jobs.py` and `airport_passengers.csv`, everyday rates from `everyday_rates.py`, beds from `hospital_beds.py`.
- For schools and universities see `education_sources.py` and `campus_pools.py`. The light pass uses `light_pass.py` and `wikidata_prefill.py`.
- `arcgis.py`, `geofabrik.py`, `osm_features.py`, `osm_units.py` read cached ArcGIS and Geofabrik data.
- `osm_elements.py` caches terminals, medical sites, hospital buildings and parks from extracts.
- `overpass.py` handles OSM element caches and polygons. Only `realnet.py` queries Overpass, one request at a time after a free slot.
- `osm_water.py`, `water.py`, `world_water.py`, `zone_water.py`: pack and global water masks
- `kept.py` supplies input stamps and atomic cache files for zone water and realm land.
- `terrain_fine.py`, `world_terrain.py`, `zone_terrain.py`: fine terrain intermediate and degree-block terrain classes
- `places.py`, `place_index.py`: per-zone OSM place lists and sharded world name index

### World plan, runner and market

- `world_plan.py` brings sources and zones together in `world_plan.json`. See `zone_size.py` for floor and cap by land, `zone_travel.py` for commuting and `plan_config.py` for city configs.
- `country_rules.py`, `ground_detour.py`: per-country zoning/`admin_totals.py` tables and mountain-gate detour
- `world_run.py`, `rebuild.py`, `solve_stage.py`, `run_redirect.py`, `built_dirs.py`: region-by-region pipeline runner (`build`, `solve`, `rebuild`, `stop`, `status`), staged joint solves, scratch-tree path redirection, and `data/built/res9` / `data/built/pairs` paths
- `register.py`, `zones.py`, `zone_boxes.py`, `zone_outlines.py`, `zone_aliases.py`, `zone_successors.py`, `realms.py`, `big_regions.py`: registry, boxes, outlines, aliases, successors, realms, big regions
- `attraction_shares.py`: each zone's part of an attraction's visitors, written by the freeze
- `intercity.py`, `cross_everyday.py`, `borders.json`, `border_pairs.json`: joint gravity, cross-border outings and border factors
- `borders.py`, `run_report.py`: national border factors, and `world_run.py`'s text for people
- `world_field_build.py`, `world_field.py`, `longhaul.json`: global H3 r5 market field and trip parameters
- `world_cells.py`: that field's cells by city, `app/src/game/world-cells.bin`
- `census_targets/` stores raw home-to-work counts between registered packs. `census_targets/write.py <cc>` remaps a download after the pack set changes. `between(cc, packs)` counts both ends in the requested area and applies the work pack’s solved share only for sources that include home workers.
- `fit_board.py` measures the survey and census comparisons for live packs and candidate solves. `tools/fitboard/index.html` reads its `tools/fitboard/fit.json` at `/twfit/`. See [Commute fit board](world-run.md#commute-fit-board).
- `survey_targets.py` reads `survey_targets.json` in the game's trips, all purposes together. Match scope, average day and whole bands.
  Only a floor may count fewer modes than the caller, and a destination row needs a split by destination.
  `compare` checks `trip_bands --json` and reports the share of the country's world field population covered by market rows.
- `market_zones.py`, `market_rows.py`, `pair_files.py`, `market_drives.py`: market packs, domestic far rates from each country's r5 field, `app/src/game/market-rows.json`, routed drives (`market-drives.bin`, and by place `market-zones.bin`)
- `hotel_rooms.py`, `holiday_places.py`, `holiday_places.csv`: hotel rooms by small cell, and each place's extra people for holidays from them and the hand list, which `market_zones.py` puts in the zone files and counts in domestic trip rates
- `place_income.csv`: regional income and fixed trip factors by place ([sources](data-register.md#regional-income)). `market_zones.py` reads `makes` when it updates domestic far rates.
- `outlines.py`: pack boundary shapes for `tier0.py` and campus pools
- `longtrip_fit.py --check` compares the registry rule to the configuration and checks every survey pair has trips.
  It shares average-day comparisons with the border fit and both demand viewers. With both places open,
  touristiness is weighted by each zone's trips, separately by direction and kind for distant pairs and
  by surviving zone pair for nearby ones. National resident rates omit this tilt.
- `border_fit.py` fits directed numbers in `border_factors.json`. `market_zones.py` puts them in the registry and writes each place's rates.
- `tools/demandview/index.html` maps longer trips and real counts at `/twdemand/`. The maps root’s `serve.py` forwards `_ask` requests to `tools/demandview/helper.py`, which shares `Market.legs` with national rates and matches FR24 airports at startup.
- `tools/gtmdview/build.py` builds visitor data. Run `tools/gtmdview_plan.py` after a rows run that changes long trips.
  The earlier figures for `/twtrips/` live only in `tools/gtmdview/plan-countries.json` and `tools/gtmdview/plan-places.json`. The script reads them back before writing the comparison.
- `start_difficulty.py`, `freeze.py`, `run_commit.py`: start tiers, pack freezes (`freeze.py moved` compares zones with the latest publish), committing tracked game JSONs

### Real networks, calibration and adapters

- `realnet.py`, `realnet_n02.py`, `n02_trim.json`: GTFS/OSM/N02 -> demand networks and game saves; `realnet_ends.json`: lines that end at another station than in the sources, since their trains can't turn back there
- `realroute.py`, `realcorridors.py`, `realshared.py`, `reallevels.py`, `realcolour.py`, `realtracks.py`: corridor routing, shared tracks, levels and colours
- `realconfig.py`, `reallabels.py`, `realstops.py`, `realside.py`, `realextract.py`: settings, names, stop order, running side and OSM extraction
- `realauto.py`, `realauto.json`, `realauto_keep/`: automatic city and country networks, rates and ship list
- `realcompare.py`: a rebuilt real network against the shipped one, before it ships
- `realgraph.py`, `real_extra.py`: real-network snap graphs and freight/abandoned archives
- `calib.py` runs calibration against the city targets in `calib_*.py`.
- `district_jobs.py` and `district_jobs.csv` distribute jobs by district in Hong Kong and Singapore.
- `tier0.py`, `admin_totals.py`: global tier-0 adapter and generic census-unit scaler
- `usa.py`, `tiger_counties.py`, `spread.py`, `wfh.py`, `group_quarters.py`, `lumps.py`: US census/LODES/ACS adapter and helpers
- Check the dispatch in `build_city.py` before choosing a country file. `tier0.py` uses country inputs too, including hooks in `england.py`, `france.py`, `germany.py` and `japan.py`. Canada also has its own `canada.py` build path.

### Pack build order

For planned rows follow `world_run.py` and [the runner instructions](world-run.md#running-the-pipeline).
`build` stops at the gate. `solve` and `rebuild` include the join. A single `build_city.py` run covers only the first step of a row.

1. **Build each row.** `build_row` follows `BUILD_STEPS` in order. `build_city.py` → `checks/pack_gate.py stations` → `places.py` → `routes.py` → `merge_cells.py` → `everyday_rates.py`.
2. **Gate a chunk.** `register.py <id> ... --market` adds the selected packs with boxes and market data before `checks/pack_gate.py` checks them.
   At the join, `register_gated` puts back any gated packs missing from the registry.
3. **Stage each solve unit.** `intercity.py --groups` lists units and counts. Use the member and fixed ids from `solve_units`.
   Set the work-from-home share, measure pre-solve rates and update proxy jobs where needed before the snapshot. Undo the merge (`merge_cells.py --undo`) for members with saved resolution-9 inputs.
   Run `intercity.py --solve <ids> [--fixed <neighbours>] --name <unit>` with comma-separated lists (joint gravity then `cross_everyday.py`).
   Pass all still-registered fixed neighbours. They contribute at their own factors and their packs stay untouched. Merge the same members again and check the result before `solve_stage.py` swaps it in.
4. **Refresh the market.** With changed ids, `register.py <id> ... --market --trips` updates packs and rows, then local trips. With no ids use `market_zones.py --rows`.
   Both paths lead to `market_drives.py build`. A failed market step blocks the freeze. A failed drive rebuild leaves the new zones using the drive rule.
5. **Finish the join.** After drives, `world_run.py step @corridors` builds the market corridor file. The runner checks each pack's production files, then runs
   `realms.py` → `zone_outlines.py` → `zone_aliases.py` → `place_index.py`. If one of these four fails, the freeze can keep old files. Rerun the failed step and freeze again.
   Always rerun outlines after realms because the files are split by realm.
6. **Freeze.** The runner settles the fit comparison and checks for other live runs before refreshing the fit board, freezing and syncing game files through `run_commit.py`.
   For a release build from that freeze see [Build](#build).
