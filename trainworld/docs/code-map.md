# Code map

Where code lives and how it is built. Keep a line current when adding, moving or splitting a file; no task ids.
For the big picture, read `docs/code-tour.md`.

## sim/: the Rust crate

WASM: `npm run wasm --prefix app` (in a tree: `python trainworld/tools/agent_cargo.py wasm`).
Tests: `cargo test --manifest-path sim/Cargo.toml` (or `agent_cargo.py test`: in a tree, the tests of the modules it changed; `--full` and the landing run them all). Tests sit beside their module (`*_tests.rs`, `tests.rs`, `wasm/tests/*_tests.rs`); ready-made track scenes for them: `docs/test-scenes.md`.

- `src/lib.rs`: crate root and features (`track-api`, `demand`, `diagram`)
- `src/heap.rs`: wasm32 dlmalloc allocator
- `src/clock.rs`: monotonic ms (native or wasm)
- `src/progress.rs`: a load's inner steps, posted to the page's `twLoadStep` while `TrackApi::load` runs (a log natively); a counted step carries its unit and shows the converting card
- `src/diagram.rs`: WASM multigrid carry solver for the diagram

### src/shared/

- `mod.rs`: constants and small functions read by demand and shared with track (periods, car/bus crush, arrival shapes, span marks, station upgrade bits and demand figures, car street speeds)
- `frame.rs`: local tangent frames, Mercator transforms and `EARTH_R`

### src/track/

- `mod.rs`: track module root
- `bench.rs`: synthetic network builder for tests (`#[cfg(test)]`)
- `addtrack.rs` lays added tracks along a segment or station stretch and checks the inside curve radius.
- `boarding.rs`, `boarding/day.rs`, `boarding/hour.rs`: train loads, crowds, rolling 24h and hourly cache
- `bridge.rs`: ground segments over water -> bridges
- `building.rs`: station building outlines, members, refusals
- `bundle_ways.rs`: one-time load step (`store_old_votes`) storing old body-level 11-13 voted ways on 3+ tracks
- `bus.rs`, `bus/busway.rs`, `bus/keep.rs`, `bus/lanes.rs`: bus routes, stops, pace, busways, kept stops, BRT lanes
- `capacity.rs`, `capacity/limits.rs`, `capacity/places.rs`, `capacity/sections.rs`: track resources, Kingman delay, per-line limits, place index, track sections
- `circuit.rs`: a rail line's stops and waypoints in one type, and the doors that write them
- `compile.rs`: derived track graph, track ends, node moves, turns
- `complexes.rs`: station complex partition shared with demand
- `cost.rs`: prices, water masks, terrain class grids
- `cross.rs`: track-on-track crossings on a 1 km grid
- `derived.rs`: derived run edges cut at station anchors
- `drawn.rs`: `Rail`, where each track is drawn, and single-lead links
- `ferry.rs`: ferry ports, routes and their speed limits
- `gap_pass.rs`, `gap_pass/auto.rs`: 90 s shared-stop gaps and auto-space
- `geom.rs`: alignment geometry, arcs, straights, a drawing's ramps
- `heights.rs`: a laid piece's stored ramps: placed, cut, joined, kept on the ground
- `legacy.rs`: load-only conversions for older saves
- `localtime.rs`: local time by region
- `loops.rs`: passing loops on single track
- `lv.rs`: track height in fifths of a level
- `move_train.rs`: single-train move step, range, refusals
- `moves.rs`: per-train timetable offsets beside lattice
- `names.rs`: station/line name tidying for real networks
- `net.rs`: network types (nodes, edges, stations, lines)
- `net/aims.rs`: the least time left to the end of a round trip, which aims and bounds the cycle search
- `net/cut_off.rs`: whether a train that stops at a station, or one platform of it, can come round to it again by way of a line's stops, asked before pricing its places
- `net/opposed.rs`: the joint where tracks of opposite directions meet and stop a line
- `net/conns.rs`: explicit per-node track-end connections
- `net/split_pairs.rs`: one-time pairing of a 0.4 save's double that splits into two singles
- `net/costs.rs`: blueprint and built construction/upkeep costs
- `net/detour.rs`: what a detour is, and a line's hops between stops
- `net/derive.rs`: derived rebuild and crossing updates
- `net/edit.rs`: network setters and ground installs
- `net/keeps.rs`: kept bus stop storage and edits
- `net/move_plan.rs`: pending built-track/station moves
- `net/paths.rs`: line construction checks, loop-back search, projections and splits
- `net/service.rs`: service rows, train slots, hours
- `net/spread.rs`, `net/spread/`: station platform spread and S-curve caps
- `net/corridor.rs`: which tracks carry on unchanged across a plain joint
- `net/cycle.rs`, `net/propose.rs`: the full round-trip route search, and the crossovers it proposes
- `net/turn_end.rs`, `net/xo_room.rs`: a turning end's platforms and crossovers, and the room a crossover needs
- `runs.rs`, `ring.rs`: each run's stop list, and the ring of an open line's stops
- `ends.rs`, `lateral.rs`: where laid track's ends meet the rails across a node, and the stored sideways profiles
- `stubturn.rs`, `shunt.rs`: trains reversing on one-way track, and partway past a switch
- `daily.rs`: exact daily train times
- `invariants.rs`: runtime checks of the track model
- `net/stations.rs`: station/platform records and checks
- `net/steps.rs`: shared built-track train step composition and cache (`Network::train_steps`, `StepCache`)
- `net/store.rs`: storage, stable ids, edge/line/bus/ferry reads
- `net/validate.rs`: geometry validation and turn checks
- `nudge.rs`: departure phase nudges (weekday/weekend)
- `overtake.rs`: passing-track overtakes and following losses
- `params.rs`: track model tuning constants, the kinds of track (`TRACK_SPECS`) and the types of train and boat (`TRAIN_TYPES`)
- `passing.rs`: passing tracks as real track (sides, cuts, platforms, old-save conversion)
- `perdir.rs`: per-direction stops (one-track/one-way)
- `places/mod.rs`, `places/near.rs`, `places/bundle.rs`: `place_lines` (from packed rows to the place table); redraw 1a line tracks, segment-level grid search, `wander`, and each zoom's bundles (`find_bundles`)
- `places/order.rs`: redraw 1b, the one order of the lines in each bundle: each pair's side per shared stretch and the places it changes, decided at zoom 15 (`order_bundles`) and copied to 14 and 13 (`carry_order`)
- `places/slots.rs`: redraw 1b, where a bundle's lines are drawn at a zoom, side by side
- `places/table.rs`: redraw 1c, the place table: each point's row for Line view and, given riders' widths, one for Traffic, the easing between places, joints, and the points added where a line bends
- `platgoal.rs`: platform places, picks and the cycle router's platform lean
- `profile.rs`: run-time speed profiles along paths
- `related.rs`: lines beside or crossing a line
- `roads.rs`: road lines crossed by ground track
- `save.rs`, `save/blocks.rs`, `save/blocks/{early,mid,late}.rs`, `save/decode.rs`, `save/encode.rs`, `save/frame.rs`: track save framing, `BLOCKS` table, per-block readers/writers, encoder, decoder, old-body reader
- `service.rs`, `service/build.rs`, `service/lattice.rs`, `service/bends.rs`, `service/eras.rs`, `service/tripkey.rs`: line service, runs, trips, lattice, bends, eras
- `spacing.rs`: departure phase spacing across lines
- `span.rs`, `span/gaps.rs`: stop service span and shared-stretch real-gap waits
- `stops.rs`: stop points from platforms and stop matching
- `streets.rs`: car street speed and pack street grids
- `timing.rs`: train-by-train local waits and express timing
- `trace.rs`: corner fitting for real-network snapping
- `tracks.rs`: per-piece track records and joins
- `upgrades.rs`: station upgrades and passages
- `vias.rs`: rail line waypoints: where each is on the track, whether a route passes it, the order it passes them in, the list row it shows after
- `ways.rs`: inferred single-track ways and side flips
- `world.rs`: `TrackWorld`, edit ops, undo/redo, dirty tracking
- `world/ops.rs`, `world/history.rs`: applying edit ops, committing them with their charge and undo history
- `world/settle.rs`, `world/reroute.rs`, `world/impact.rs`: settling lines after an edit, rerouting them, and which lines it affects
- `world/load.rs`: steps a load runs on an older save
- `world/join.rs`, `world/put_back.rs`: joining pieces across plain joints, and taking back a click by its inverse
- `world/remap.rs`: `TrackRemap` and `JoinPart` carrying paths, platforms, waypoints and run stops across splits, joins and anchor cuts

### src/track/wasm/

- `src/track/wasm.rs`: `TrackApi` struct, helpers, core exports
- `places.rs`: the place table's row size and scale, checked against the app's
- `across.rs`: one station across parallel pieces
- `beside.rs`: routing track beside existing track
- `boarding.rs`: boarding, arrivals, transfers, holidays
- `bridges.rs`: bridge and ramp shaping
- `buildings.rs`: station building edits
- `bundles.rs`: `line_places`, packed rows with their place table
- `bus.rs`: bus line exports
- `click_path.rs`: what a click on the map would do to a rail line, as a dry run for the hover
- `copy.rs`: copy/paste network clips
- `crossings.rs`: grade crossing and junction queries
- `crossovers.rs`: crossover geometry, turnbacks, crossover offer (where one fits: `net/xo_room.rs`)
- `detour.rs`: long-way-around detour crossover detection and offer (T-5055)
- `crowding.rs`: hourly crowding and slow-segment queries
- `demand.rs`: constructed station rows for demand
- `draw.rs`: draw-tool previews, settings, tracing
- `edits.rs`: track and station edit exports
- `ferry.rs`: ferry line exports
- `flip.rs`: switching running side
- `flyover.rs`: flyover placement at junctions
- `gap.rs`: route fault places (missing track, one-way track, can't turn back, bypassed gaps) for broken lines, refused stop additions, and running lines using automatic crossovers or reversals
- `groups.rs`: line groups and manual order
- `joins.rs`: joining and splitting stations
- `keeps.rs`: kept bus stop exports
- `kept.rs`: cached money, upkeep and fleet reads
- `layout.rs`: station template/track-count readback
- `limits.rs`: player-set track speed limits
- `lines.rs`: line creation, stop edits, queries
- `links.rs`: station links and passages
- `money.rs`: construction, upkeep, running costs
- `move_plan.rs`: pending built-track move exports
- `move_draw.rs`: blueprint edits beside a pending move (drawing, elevation, type), kept in both the track's places
- `onetrack.rs`: one-track toggle and turnaround
- `oneway.rs`: one-way single-track flag
- `platforms.rs`: per-platform stop toggles
- `platpic.rs`: station platform picture data
- `rebuild.rs`: level/type/count rebuild planner
- `related.rs`: related-lines diagram routes
- `route.rs`: draw-tool route layout, joins, bundles
- `route_search.rs`: loop turns, stop slot ordering and reachability
- `runrows.rs`: per-run track rows and continuations
- `saves.rs`: save/load exports, build dates, migrations
- `schedule.rs`: trains, headways, weekends, periods, nudges, moves
- `service.rs`: service status and timetable exports
- `snapshot.rs`: packed edge/node/station/line exports
- `stations.rs`: station placement, templates, naming, removal
- `station_hover.rs`: the station hover's boxes and island
- `slot_price.rs`: what a stop costs in each place it can go, and which wins
- `hop_way.rs`: whether trains can get from one station to another the ways the tracks run, and the one-way track that stops them
- `stop_places.rs`: where a clicked stop goes on a rail line, and the next places when that can't be built
- `stopchip.rs`: stop-list track chip data
- `stroke.rs`: stroke cutting, tram splits, quad offsets
- `touched.rs`: dirty ids since last state read
- `trip_memo.rs`: per-line cached hourly trips
- `upgrades.rs`: station upgrade purchase exports
- `vias.rs`: rail waypoint placement and removal
- `reach.rs`: distances along directed track from a picked point
- `wedge.rs`: tapering wedge and drawn platforms
- `polylines.rs`: the map's finished track geometry
- `turns.rs`: where a rail line's crossovers come from
- `mend.rs`: one free mend of the lines an old save left broken
- `invariants.rs`: the runtime checks for the clock worker
- `world_data.rs`: frames, side, time zones, water, terrain, streets, roads

### src/demand/

Behind feature `demand` (on in the app build).

- `mod.rs`: demand root and pipeline overview
- `alloc.rs`: native counting allocator
- `api.rs`, `api/`: `DemandApi`, commute worker API
- `border_slice.rs`: the fixed border-commuter slice for job hubs across a border
- `busmerge.rs`: merging consecutive close bus stops
- `cross.rs`: offline everyday outings across zone lines, border factors and commute reaches
- `days.rs`: weekend and superholiday factors, from the purpose rows
- `everyday.rs`, `everyday/assign.rs`, `everyday/selection.rs`, `everyday/zone_draw.rs`: `EverydayApi`, home-based outings, their assignment, selections and the zone destination draw
- `half.rs`: scaled 16-bit half-float tables
- `intercity.rs`, `intercity/api.rs`, `intercity/exports.rs`, `intercity/build.rs`, `intercity/setup.rs`: `IntercityApi`, `MarketPacks`, WASM exports, setup
- `intercity/market.rs`, `intercity/pass.rs`, `intercity/logsum.rs`, `intercity/costs.rs`, `intercity/drives.rs`, `intercity/borders.rs`: solve, windowed pass, logsums, costs, drives, borders
- `intercity/selection.rs`, `intercity/zone_legs.rs`, `intercity/market_trip.rs`, `intercity/corridor_file.rs`, `intercity/mem.rs`: corridor outputs, zone/airport/everyday legs, trip query, corridor file I/O, heap report
- `joint_balance.rs`: Furness + Anderson balancing with per-pack pull cap (`joint_solve`, native only)
- `joint_solve.rs`: joint commute gravity solve run by `bin/joint_gravity.rs` (native only)
- `kernel.rs`, `kernel/gravity.rs`, `kernel/access.rs`, `kernel/subzones.rs`, `kernel/places.rs`, `kernel/search.rs`, `kernel/shared.rs`: kernel `Params`, gravity, access, subzones, the stations a population's tables are sized by, search, shared arrays
- `kernel/mode.rs`, `kernel/choice.rs`, `kernel/assign.rs`, `kernel/stalls.rs`, `kernel/fans.rs`, `kernel/fare_zones.rs`: the commutes' mode choice, one pair's mode choice (outings, trip explorer), assignment, crowding, ferry fans, fare zones
- `lanes.rs`: f32 SIMD lanes (wasm SIMD / SSE2)
- `lengths.rs`: trips by straight-line length and mode
- `lod.rs`: zone LOD (sampling and commute chunks)
- `mem.rs`: demand heap memory report
- `network.rs`: player network and `RealNet`
- `pack.rs`: city pack binary format and reader
- `purpose.rs`: the trip purposes' table, one row a purpose (timing, rates, reach, draw, fans, car weight, kinds of day, crossing a zone line)
- `routes.rs`: routed walks over water and OSM drives
- `synth.rs`: synthetic NYC-sized city and network
- `t720.rs`: two-cell walk-band check
- `trip.rs`: local trip explorer query
- `warm.rs`: worker-0 everyday startup warm-up
- `wasm.rs`: wasm heap stats, panic hook, counting allocator

### src/bin/

Native tools in `data/work/target` (demand bins take `--features demand`).

- `calib.rs`: native weekday solve for `pipeline/calib.py`
- `cross_everyday.rs`: offline cross-border outings
- `demand_mem.rs`: the trip figure comparison and the demand worker heap breakdown, on a save's network as the game packs it (`checks/figure-net.mjs`)
- `edit_fuzz.rs`: random edit/undo/preview fuzzer
- `frontier.rs`: synthetic single-line mode frontier
- `joint_gravity.rs`: multi-pack joint gravity solver
- `market_pack.rs`: builds market packs and `market-rows.json`
- `pack_gravity.rs`: single-pack gravity solver
- `pack_walk.rs`: routed walk/drive pack builder
- `realsave.rs`: real networks -> game `.save` files
- `start_difficulty.rs`: trip density around start centres
- `trip_bands.rs`: one-way trips per resident by straight-line band, kind and scope (domestic, international, both); the average day by default
- `zone_summary.rs`: pack sanity summary

## app/: the browser game

Vite 8 + TypeScript 7 + MapLibre GL 6.13 + Preact 11 signals (no Vite TSX plugin).
Generated WASM glue: `src/wasm/track/`, `src/wasm/demand/`.

- `src/main.ts`: wires map, workers, UI, URL switches
- `page-start.js`: sets up the loading card inline in the page. One reload, then a message, when its own files fail or hang
- `src/perfFlags.ts`: `?perfOff=...` A/B switches
- `src/same.ts`: `sameNumbers` (`Object.is` each) and `sameBytes` (bit for bit), the one copy of each
- `src/video.tsx`: video recording overlay entry

### src/game/

#### State, edits and time

- `types.ts`: save inputs, worker results, `WorldView`, `Selection`
- `world.ts`: snapshot signal and edit dispatchers
- `worldDiff.ts`: per-record/per-line diffing and memoization
- `clock.ts`: game clock signal, speed, pause
- `clockFeeds.ts`: reactive feeds pushed to clock worker (clock, boarding riders, transfers, demand costs)
- `demandFeed.ts`: demand facts to the clock worker (`demandFeed`), which works out and pays fare income, region shares, upkeep split, points, stars and goals itself (`workers/clockWorked.ts`); its answers stamp `moneyCaughtUp` and carry the points the score is made from
- `gameTime.ts`: formatted game date/time
- `localTime.ts`: per-region and in-view local time
- `periods.ts`: the five demand periods
- `days.ts`: weekday, weekend, superholiday day kinds
- `holidays.ts`, `holidays.json`: public holidays and superholidays
- `holidayCalendar.ts`: worker-safe holiday/day-kind lookups
- `sun.ts`: sun height for top-bar sky
- `ui.ts`: tab, selection, display settings, theme
- `buildMode.ts`: active build tool and sub-mode
- `pending.ts`: edits waiting to show ahead of worker
- `editGuess.ts`: instant previews from pending ops
- `pieceAhead.ts`: ahead-of-worker piece geometry
- `groupAhead.ts`: ahead-of-worker line groups
- `editCap.ts`, `lineFigures.ts`: 4x clock cap while edits are unsettled
- `loading.ts`: startup gate, clock hold, start-menu state
- `loadBar.ts`, `loadBarCore.ts`, `loadText.ts`: loading bar stages, timings, text
- `loadLeft.ts`: time left of a load or other whole calculation run in step
- `editLeft.ts`: time left of an edit's calculation
- `busy.ts`: busy tag and frame-holding estimates
- `stepTimes.ts`: DEV per-step edit timing log
- `invariants.ts`: track, station, line, pack and edit rules checked at state, pack and edit boundaries; each break logged once as `[invariant] <rule> <id>: <cause>`, on dev servers and localhost only (`invariantsOn()`). `?published=1` skips these checks and runtime track checks, on the page and in the clock worker. Explicit `invariants=1` still requests runtime track checks.
- `patchMode.ts`: `?patch=` verification mode
- `saveState.ts`, `saveSafety.ts`, `openFailures.ts`: save slot, persistent storage, open errors
- `memoryCheck.ts`, `memoryEstimate.ts`: memory estimate, refusal
- `lighter.ts`, `oomRetry.ts`: the step a save opens on after stopping unexpectedly, and opening it again
- `crashCount.ts`, `figuresStopped.ts`, `modelStopped.ts`: crash counter and worker-stopped alerts
- `freezeTrace.ts`: main-thread freeze trace collector
- `buildInfo.ts`: this page's build stamp, commit count and channel, for every report and ping
- `staleBuild.ts`: newer deployed build detector
- `playerAway.ts`: idle/hidden-tab detection
- `playtime.ts`, `hoursPlayed.ts`: playtime pings and browser play hours
- `modded.ts`: modded-game latch excluding leaderboards
- `trackBuild.ts`, `trackStorage.ts`: page and worker channel, storage per channel
- `diagnostics.ts`: diagnostics bundle download
- `bridge.ts`: semantic JSON bridge (`window.trainsworld.bridge`)

#### Demand, riders and money

- `demand.ts`: demand results (mode split, riders, corridors)
- `boarding.ts`: main-thread boarding hour, crowds, crowded stretches
- `complexLive.ts`: live crowds and trains at a complex
- `purposes.ts`, `transitModes.ts`, `splitTip.ts`: purpose/mode labels and split hover
- `purposeTable.ts`: generated from sim `purpose.rs` (`write_purpose_table`): purpose keys, crossing kinds, day rates
- `trip.ts`: trip explorer state, averaging, period merge
- `farChunks.ts`: grouping far commuter bubbles (10+ trips)
- `stationUse.ts`: station ridership for circles and panels
- `riderSample.ts`: sampling one rider on a train
- `corridorFigures.ts`, `corridorShares.ts`: corridor rows and 16-bit non-rail shares
- `marketRule.ts`: off-station car/plane trips from market rows
- `tripLengths.ts`, `zoneLengths.ts`: trip-length bins and zone distances
- `today.ts`: past 24h riders, boardings, fares, crowd grades
- `realShare.ts`: reference real-network rail shares
- `money.ts`: cash, ledger, fare income, base-trip shares, for the page's estimates (the clock worker pays its own, `demandFeed.ts`); the rules, with no signal so a worker loads them: `moneyRules.ts`, `pointsRules.ts`, `regionRules.ts`, `zonePlace.ts` (`placeAt`, `stationZone`), `stops.ts` (`stopsById`)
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
- `points.ts`, `goalRules.ts`: region points, stars, score, goals
- `profitEstimate.ts`, `editNote.ts`: instant profit estimate and post-edit note
- `quotes.ts`, `blueprintStretches.ts`: cost quotes and breakdown stretches

#### Places, zones and accounts

- `coords.ts`, `frame.ts`, `rings.ts`: metres/lng-lat, frames, ring tests
- `cities.ts`, `registry.json`, `market-rows.json`: city registry and market rows
- `zones.ts`, `zoneNames.ts`, `zone-names.json`, `zone-shown.json`, `zone-aliases.json`, `zone-successors.json`: zone zoom, names (hand-set, everyday), aliases, redirects
- `boundaries.ts`, `openedZones.ts`, `trackZones.ts`: exact boundaries, opened and crossed zones
- `realms.ts`, `realms.json`, `continents.ts`, `continents.json`, `countryNear.ts`: realms, continents, nearby countries
- `startDifficulty.ts`, `start-difficulty.json`: start city difficulty tiers
- `places.ts`, `placeList.ts`, `placeSearch.ts`, `nameMatch.ts`, `search.ts`: place lists and search matching
- `attractions.ts`, `attractions.json`: world attractions and visits
- `walks.ts`: walking minutes to nearest stations
- `terrain.ts`, `terrainBlocks.ts`, `groundHeights.ts`: terrain grids, block index, ground heights
- `dataBase.ts`: pack/terrain URL prefixes (`dataUrl`)
- `home.ts`: player's home city signal
- `account.ts`, `accountGames.ts`: anita.garden account, leaderboards, cloud saves
- `community.ts`, `friends.ts`, `sharedSave.ts`, `feedbackImages.ts`: sharing, friends, bookmarks, shared saves, feedback shots
- `flags.ts`, `flags.json`, `tzCountry.json`: player country flags and timezone map
- `achievements.ts`, `achievementCounts.ts`: achievement tiers and progress

#### Stations, lines and helpers

- `complexes.ts`, `complexView.ts`, `complexLead.ts`: incremental station complexes, selection, lead name
- `buildings.ts`, `buildingView.ts`, `buildingLayout.ts`: station buildings, offers, interior halls
- `links.ts`, `busLinks.ts`, `busConnections.ts`: station passages and bus stop links/places
- `stationBinding.ts`, `stationLayout.ts`, `upgrades.ts`, `upgradeEligibility.ts`: station naming, layouts, upgrades
- `lineActions.ts`, `newLine.ts`, `newHeadway.ts`, `cloneNames.ts`: new/copy line, defaults, naming
- `routeFaults.ts`: route fault queries shared by the map, line panel and Issues list, and dismissed gaps
- `colourPick.ts`, `lineColour.ts`, `lineShape.ts`, `lineShapeState.ts`, `lineLetter.ts`: line colours, shapes, fallback chips
- `lineGroups.ts`, `handOrder.ts`, `groupsClosed.ts`, `groupLayout.ts`: line groups, manual order, group diagram layout
- `placeLineOrder.ts`: the lines stopping at a place either way, and the order of the lines at a station, stop, track or junction (Settings' Sort lines by)
- `lineVisibility.ts`, `linesView.ts`, `listScope.ts`, `lineRunning.ts`: visibility, tab filters/scope, running lines
- `northUp.ts`, `relatedLines.ts`, `relatedLayout.ts`, `turnedLine.ts`, `repeatTrack.ts`: diagram orientation, related/looped/repeated lines
- `carryLoads.ts`, `openingDay.ts`: load carryover, opening day
- `nudge.ts`, `trainMove.ts`: departure nudge and single-train move helpers
- `vehicle.ts`, `boats.ts`, `trackKinds.ts`: vehicle and track metadata
- `modes.ts`, `capacityKinds.ts`: the list of transit modes, and what limits each capacity resource, in words
- `guide.ts`, `crossings.ts`, `worldTotals.ts`: the tutorial cards, named crossings, and the world as one place
- `fleets.ts`: the kinds of vehicle owned, which one a line draws on, and each one's stock
- `trainPicks.ts`: the train types the line panel offers, with their names, icons and colours (test: `trainPicks.test.ts`)
- `trackSpecs.ts` comes from the simulation's `TRACK_SPECS` and `TRAIN_TYPES`. The tests in `sim/src/app_tables.rs` write it (`write_track_specs`, ignored) and check it (`track_specs_file_is_current`).
- `oneTrack.ts`, `oneWay.ts`, `pieceLimit.ts`: single/one-way track, speed limits
- `blueprintPick.ts`, `rebuild.ts`, `clips.ts`: Select pick, rebuild checks, copy clipboard
- `remove.ts`, `deleteHint.ts`, `issues.ts`: item removal, hints, refusal text
- `realGraph.ts`, `realFollow.ts`, `realNetworks.json`, `runningSide.ts`: real-network graphs, starts, running side
- `diagramCities.ts`: cities included in schematic
- `palette.ts`, `shades.ts`, `shadeTable.ts`: light/dark map palettes
- `fonts.ts`, `format.ts`, `lazyText.ts`: fonts, number formatting, reactive i18n arrays

### src/i18n/

- `index.ts`: `t`/`tRich` ICU formatter, `language` signal, locale helpers
- `intl.ts`: worker-safe `LANGS` and cached `Intl` formatters
- `calendar.ts`, `nativeNames.ts`: localized calendar and language names
- `places.ts`, `place-names.json`, `place-names-zones.json`: localized city/zone names
- `context.json`, `glossary.json`: translator notes and glossary
- `hanziround.css`, `huninn.css`, `parastoo.css`: CJK webfont slices, the Arabic webfont
- `messages/*.json`, `sources/*.json`: bundled `en.json`, fetched translations, English snapshots

### src/map/

#### Map, rendering and strokes

- `mapView.ts`, `basemap.ts`, `satTiles.ts`, `openMapTiles.ts`, `styleReady.ts`, `moving.ts`: MapLibre map, Positron repaint, regional satellite tiles, mirrors, context-loss guard, move throttle
- `overlay.ts`, `gl.ts`: WebGL2 overlay canvas, frame loop, flat/globe projection
- `webgl2.ts`, `graphicsInfo.ts`, `wasmSimd.ts`, `canvasRead.ts`: capability checks and PNG fallback
- `renderer.ts`, `rendererParts.ts`, `rendererDraw.ts`, `rendererShaders.ts`, `rendererStrokes.ts`, `rendererSelect.ts`, `rendererHidden.ts`, `rendererTrains.ts`: WebGL2 track/station/train renderer, passes, shaders, strokes, selection/picking, visibility, train tables/trips (test: `strokeWidth.test.ts`, built stroke widths run from `STROKE_VS` itself)
- `linePlace.ts`, `linePlace.test.ts`: the lines' stored places. Each rail stroke end references its point's stored places, Line view's row and then Traffic's if it has one. CPU and shader interpolate the same map-axis move and width share between zoom keys (further out than the first, towards the line's slot alone), independent of travel direction. A table with more texture rows than the graphics card takes isn't used: every line is drawn and picked on its own track (`drawsPlaces`, `placeTexture.test.ts`).
- `strokeSlots.ts`, `strokeCache.ts`, `strokeLod.ts`, `strokeGather.ts`, `strokeCheck.ts`, `strokePost.ts`: GPU stroke slots, cache, LOD, gather, the check that they paint, incremental posting
- `stationCull.ts`, `trainCull.ts`: viewport culling and gather VAOs for stations, platforms, bridges, connectors and trains; spatial `stationAt()` picking
- `network.ts`: worker buffer builder and `NetPatch` merge
- `networkEdges.ts`, `networkLines.ts`, `networkStations.ts`, `networkMarks.ts`: the builder's track, line, station and mark parts
- `networkTypes.ts`, `networkEval.ts`: the buffer types, and the page's readers of the buffers
- `trackStrokes.ts`, `bandConstants.ts`, `strokeWidth.ts`: stroke building, the band record's layout and stroke widths
- `corridors.ts`, `corridors.test.ts`: which track runs beside which, sampled every 25 m, for the network diagram
- `runRows.ts`, `lineRows.ts`: per-run track rows (`backPathOf`, `runsOnTrack`, `runWindowsOf`)
- `trainSlots.ts`, `profiles.ts`: GPU train-table slots and timetable profile indices
- `platformCrowds.ts`: platform and hall crowd totals
- `geo.ts`, `anchorVersion.ts`, `levelCode.ts`, `visibility.ts`: draw anchor, zoom scale, packed elevation, visibility
- `live.ts`, `overChrome.ts`, `safeColour.ts`, `glyphs.ts`: map singletons, chrome leave, colour sanitizer, icon paths
- `logoNetwork.ts`, `selfTest.ts`: logo buffers, incremental fault switch

#### Stations, buses, ferries and buildings

- `stationGeometry.ts`, `stationSide.ts`: platform shapes, annexes, single-track side
- `facilityPlace.ts`, `shapeGrid.ts`, `parkingLots.ts`: waiting-room/car-park placement and hit test
- `stationNames.ts`, `stationLabels.ts`, `labelNames.ts`, `labelLayout.ts`: name suggestions and incremental collision labels
- `stopCircleLayout.ts`, `stopHeading.ts`, `halfDot.ts`: stop-circle spacing, one-way arrows, half dots
- `capacityMarkers.ts`, `markData.ts`, `gradeMarks.ts`, `oneWayMarks.ts`, `reversalMarks.ts`, `transferBubbles.ts`: capacity, grade, one-way, reversal and transfer marks
- `busLayer.ts`, `busDraw.ts`, `busAhead.ts`, `busStops.ts`: bus/ferry map layer, draw tool, ahead strokes, stop editing
- `busRoads.ts`, `roadGraph.ts`, `roadTiles.ts`: zoom-14 road tiles, graph, A* (tests: `roadOneWay.test.ts`, `roadSnap.test.ts`)
- `busSpeeds.ts`, `buswayLines.ts`, `townArea.ts`: busway overlay and BRT in-town tint
- `ferryDraw.ts`: ferry draw tool, ports, waypoints
- `buildingDraw.ts`, `buildingNet.ts`, `buildingFloors.ts`: station building tool, outlines, floors, stencil masks
- `stationLife.ts`, `faces.ts`, `faceTones.ts`: zoom-14 arrival faces
- `audioOut.ts`, `samples.ts`, `buildSound.ts`, `buildVoices.ts`, `stationSound.ts`, `trainSound.ts`: WebAudio context, samples, build/arrival/train sounds

#### Tools, trains and overlays

- `tools.ts`: `Tools` class for track, station, line interaction
- `toolParts.ts`, `toolDelete.ts`, `toolPoint.ts`, `toolMarks.ts`, `toolTouch.ts`, `toolWait.ts`, `touch.ts`, `trackSnap.ts`, `trackDraw.ts`, `lineTool.ts`: split `Tools` helpers, snapping, track drawing, line stop/waypoint editing, touch and pending clicks
- `trackReach.ts`, `reachColour.ts`: track toolbar eyedropper, pin, worker read and the pointer's distance; its color scale
- `clickMap.ts`, `pick.ts`, `trackPick.ts`, `cellIndex.ts`, `snapIndex.ts`: patched pick map and spatial pick/snap grids
- `ghostLocal.ts`, `lineAhead.ts`, `aheadShow.ts`, `lineToolAhead.ts`, `stationAhead.ts`: local tangent ghost and ahead-of-worker strokes
- `stationTool.ts`, `stationAuto.ts`, `stationSnap.ts`, `stationFree.ts`, `stationPort.ts`: station tool modes (auto, snap, open ground, port)
- `edgeEdit.ts`, `nodeDrag.ts`, `dragHandles.ts`, `endMarkers.ts`, `movePlan.ts`: PI/node/platform drags and built-track move plans
- `blueprintBox.ts`: Select drag box, move, rebuild highlights
- `pencilTool.ts`, `dragDraw.ts`: map sketches and drag input shared with fare zones
- `fareZoneTool.ts`, `fareZoneCells.ts`: fare-zone paint tool and cell overlay
- `cityPicks.ts`: the city bubbles that pick inactive cities
- `joinButtons.ts`, `stopMarkers.ts`, `routeMarks.ts`, `curveCircle.ts`, `screenPlace.ts`: tool marks, route gaps and screen projection
- `realSnap.ts`, `streetSnap.ts`, `realNetwork.ts`, `realStations.ts`, `regionsJson.ts`: real-rail/tram snapping and reference layer
- `trainGuard.ts`, `terminalBays.ts`, `trainFollow.ts`, `cameraFollow.ts`: train spacing, crossing holds, terminal bays, camera follow
- `tripView.ts`: trip explorer route overlay
- `trafficHold.ts`, `trafficHold.test.ts`: which of Traffic's widths are drawn: those the network on screen was laid out for; a line's last widths on the stops it has after an edit (`widthsOn`)
- `demandViews.ts`, `demandLayers.ts`, `demandLayers.test.ts`, `demandOverlay.ts`, `demandHover.ts`, `modeBar.ts`: demand overlay wiring, widths, canvas, hover bars
- `commuterView.ts`, `bubbles.ts`, `intercityView.ts`, `purposeRows.ts`, `selectionTotal.ts`: commuter/regional bubbles and selections
- `stationCircles.ts`, `airportMarks.ts`, `attractionMarks.ts`: ridership circles, airports, attractions
- `trackHover.ts`, `networkTips.ts`, `trackTagRows.ts`, `stretchLoad.ts`, `hoverRest.ts`, `hovered.ts`, `hoverHtml.ts`: hover tags, resting list, highlight state
- `cityBoundaries.ts`, `boundaryGeometry.ts`, `coarseOutlines.ts`, `coarseEdges.ts`: exact and coarse metro outlines
- `shadeLayer.ts`, `shadeMesh.ts`: the shades outside the focused zone and the realms shown
- `realmOverlay.ts`, `zoneLoading.ts`, `zoneFocus.ts`: realm circles, loading grey, viewed-zone tracking
- `demFlat.ts`, `terrainTint.ts`: flattened hillshade and build-time terrain wash

### src/ferry/

- `waterTiles.ts`: zoom-12 water polygons and bridges
- `route.ts`: water raster, port snap, leg search, boat times
- `ferryWater.ts`: client over `workers/ferryWater.worker.ts`

### src/diagram/

Network diagram (docs/ui-diagram.md).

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

- `Dock.tsx`, `TopBar.tsx`, `SkyBanner.tsx`, `GoalTicks.tsx`: side dock, top bar, sky/demand banner, goals
- `StatusTag.tsx`, `BusyTag.tsx`, `EditNote.tsx`, `PassingNote.tsx`, `RetryNote.tsx`, `TroubleList.tsx`: status tags, transient notes, trouble list
- `BuildTab.tsx`, `Blueprint.tsx`, `ToolBar.tsx`, `ToolNotes.tsx`, `TouchBar.tsx`, `TrackPicture.tsx`, `trackPrice.ts`, `toolKeys.ts`: build tools, quotes, bars, hints, hotkeys
- `LinesTab.tsx`, `LinesGear.tsx`, `GroupPill.tsx`, `StationsTab.tsx`, `stationLines.ts`, `listParts.tsx`, `Cities.tsx`, `CitiesBar.tsx`: Lines, Stations and Cities tabs, the inactive cities bar
- `MoneyTab.tsx`, `MoneyHistory.tsx`, `MoneyText.tsx`, `FareGraph.tsx`, `AdvancedFares.tsx`, `FareZoneParts.tsx`, `TripSplitGraph.tsx`: finances, history, fares, fare zones
- `SettingsTab.tsx`, `SettingsSearch.tsx`, `LanguageSelect.tsx`, `SideSwitch.tsx`: settings, search, language, running side
- `SavesPanel.tsx`, `thumbShade.ts`, `KeepDot.tsx`: saves modal, thumbnails, browser-only dot
- `StartMenu.tsx`, `StartLogo.tsx`, `NewGame.tsx`, `Changelog.tsx`, `Credits.tsx`: start menu, logo, new game, changelog, credits
- `AccountPanel.tsx`, `Leaderboard.tsx`, `Community.tsx`, `Friends.tsx`, `Flag.tsx`, `FeedbackPanel.tsx`: account, boards, community, flags, feedback (`account.css`, `community.css`, `flag.css`)
- `Achievements.tsx`, `Guide.tsx`, `ripple.ts`: achievement toasts (`achievements.css`), tutorial card and ripple (`guide.css`)
- `DemandSelector.tsx`, `DiagramButton.tsx`, `Search.tsx`, `FindInput.tsx`, `HelpPanel.tsx`, `ZoomButtons.tsx`: map controls, search, help, zoom
- `LoadingScreen.tsx`, `DemandStopped.tsx`, `FiguresStopped.tsx`, `ModelStopped.tsx`, `MemoryWarn.tsx`, `BasemapNote.tsx`, `NewVersion.tsx`, `InstallBanner.tsx`: loading, error, memory and install prompts
- `Debug.tsx`, `Spinner.tsx`, `Modal.tsx`, `ColourPicker.tsx`, `widgets.tsx`, `src/game/bullet.ts`: debug readout, modal, colour picker, controls, SVG bullets
- `locate.ts`, `src/game/keys.ts`, `hideUi.ts`, `tip.ts`, `src/game/blurHold.ts`, `scroller.ts`: camera locate, keys, F2 hide, `data-tip`, scroll
- `useClockQuery.ts`, `updates.ts`, `loading-card.css`, `style.css`, `zenmaru.css`: clock query hook, release notes, inline loading card and theme tokens, UI styles, font slices

#### inspector/

- `Inspector.tsx`: selection dispatcher
- `StationInspector.tsx`, `StationUpgrades.tsx`, `PlatformPicture.tsx`, `ComplexMap.tsx`, `StationTimetable.tsx`: station panel, upgrades, platforms, complex map, departures
- `LineInspector.tsx`, `BusInspector.tsx`, `LineTitle.tsx`, `LineGroup.tsx`, `LineMoney.tsx`, `LineTopSpeed.tsx`, `LineProfile.tsx`, `schedule.tsx`: rail/bus/ferry panels, schedule, profile
- `StopChip.tsx`, `ExactStops.tsx` (+ `src/game/exactRows.ts`, its DOM-free `line_visits` readers), `stopOnly.tsx`, `src/game/stopRowGuess.ts`, `RenameStops.tsx`, `RelatedStops.tsx`: stop chips, exact stops, rename, related diagram
- `BusStopInspector.tsx`, `BusConnections.tsx`, `GroupInspector.tsx`: bus stop place and line group panels
- `SchedulePanel.tsx`, `MareyChart.tsx`, `mareyShare.ts`, `TrainTable.tsx`, `ttRows.ts`, `TrainMove.tsx`, `trainPick.ts`, `lineTrips.ts`, `lineMarks.ts`: timetable, Marey chart, train table, moves
- `CrowdingPanel.tsx`, `CrowdingUpgrades.tsx`: crowding breakdown and upgrades
- `TrainInspector.tsx`, `TrainStops.tsx`, `OneRider.tsx`, `Speedometer.tsx`: train panel, next stops, sampled rider, speedometer
- `TrackInspector.tsx`, `JunctionInspector.tsx`, `PieceLimit.tsx`, `MovePlanActions.tsx`, `ConstructButton.tsx`: track/junction panels, speed limit, move plan, construct
- `CityInspector.tsx`, `CityDetails.tsx`, `AllCitiesView.tsx`, `CountryView.tsx`, `HomeButton.tsx`, `TripGraph.tsx`: city, world, country views, trip-length chart
- `CommutersInspector.tsx`, `ClosestStations.tsx`, `PurposeBreakdown.tsx`, `PurposeSplit.tsx`: commuter selection, nearest stations, purpose charts
- `TripInspector.tsx`, `MarketTrip.tsx`, `RouteParts.tsx`, `src/game/tripText.ts`: local/regional trip explorer
- `AchievementsView.tsx`, `NameEdit.tsx`, `titleEditor.ts`: full achievements view, inline rename, and when a line's or group's title editor closes

### src/workers/

#### Clock worker

- `clock.worker.ts`, `clockClient.ts`: worker entry (`TrackApi`) and main-thread client (`WorldView`)
- `protocol.ts`, `protocolEdits.ts`, `protocolState.ts`, `protocolDemand.ts`: clock/demand message types
- `clockState.ts`, `clockPanic.ts`: shared worker state and Rust panic capture
- `clockEdits.ts`, `editTraits.ts`: applying edits and per-op traits
- `clockMain.ts`, `clockPost.ts`, `clockSnapshot.ts`: state build, diagram posting, snapshots
- `clockFollowUp.ts`, `clockFollowUpOrder.ts`: deferring follow-up behind previews
- `clockWord.ts`, `clockWordLines.ts`, `clockWordPieces.ts`, `clockWordStations.ts`: post-edit word for ahead display
- `clockPatch.ts`, `clockRunEnds.ts`: touched-record patches and chained run ends
- `clockDemand.ts`, `clockBays.ts`, `clockFares.ts`, `clockMoney.ts`, `clockNames.ts`, `clockQueries.ts`: boarding, bays, fares, money, names, queries
- `stopSign.ts`: how the page calls off a question the worker is busy with, or the settle of an edit's train work
- `clockGround.ts`, `roadFeed.ts`: on-demand water, terrain, streets, zoom-14 roads
- `clockInactive.ts`: the inactive cities a game opens with (`game/inactiveCities.ts` holds the list, `sim/src/track/inactive.rs` asks it)
- `clockSaves.ts`, `clockSaveOpen.ts`, `slots.ts`, `saveFile.ts`, `cloud.ts`, `versions.ts`: save format, IndexedDB slots, leases, cloud sync, versions
- `stateRows.ts`, `stateRowsParts.ts`, `stateRowsPhases.ts`, `rowLog.ts`, `infoRows.ts`, `valuePatch.ts`: incremental row caching and patches
- `linePlaces.ts`, `linePlaces.worker.ts`: the whole network's line layout in a worker of its own, and which result may show
- `regions.ts`, `platformLines.ts`, `ledgerStore.ts`, `ledgerFold.ts`, `lineProfile.ts`: dirty regions, platform lines, money ledger store and folding, line cross-sections

#### Demand workers

- `demand.worker.ts`: demand worker entry and dispatch
- `demandWorkerState.ts`, `demandWorkerNet.ts`, `demandWorkerPacks.ts`, `demandWorkerMarket.ts`, `demandWorkerQuery.ts`, `demandWorkerTools.ts`, `demandWorkerPlan.ts`, `demandWorkerSolve.ts`: split worker handlers
- `popFares.ts` calculates each population's fare inputs for the demand worker and the landing's figure comparison.
- `demandClient.ts`: pool coordinator and `submitNetwork`
- `demandClientCores.ts`, `demandClientCache.ts`, `demandClientMemory.ts`, `demandClientPacks.ts`, `demandClientPublish.ts`, `demandClientSolve.ts`, `solveGot.ts`: split pool helpers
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
- `outlineTopo.worker.ts`, `shadeMesh.worker.ts`, `countryNear.worker.ts`: outline topology, shade triangulation, nearby countries
- `demFlat.worker.ts`, `freezeTrace.worker.ts`: flat-ground hillshade mask and blur, and freeze trace
- `gzip.ts`, `gzip.worker.ts`, `gzipCore.ts`, `packZip.ts`, `rangeFetch.ts`, `patientFetch.ts`, `fetchLine.ts`: gzip inflate, multi-member Range fetches, retries, the pack downloads' one line
- `wasmInit.ts`, `workerWarm.ts`, `startFiles.ts`, `wholeFiles.ts`: shared WASM loader, worker warm-up, what the worker clients ask of it, and the rule for trying a download again

### URL switches

- On localhost, 127.0.0.1 or a dev server, `?channel=beta` (also `?beta`) previews the beta. Published pages ignore the switch.
- The page sends its channel to the clock and the cache writer.

- `?debug=1`: debug panel and `window.tw` / `window.twDemand` / `window.twViews`
- `?new=1`, `?continue=1`, `?slot=<k>`, `?city=<id>`, `?mode=sandbox`, `?load=file|restore|new&p=<pending id>&trips=off`: skip start menu (`?new=1` never writes a slot)
- `?paused=1`, `?opened=all`, `?logo=0`, `?rawdem=1`: test modes and visuals
- `?demandWorkers=N|auto`, `?focusWorkers=N`, `?memFree=MB`, `?lod=<n>`: worker pool and LOD overrides
- `?patch=check|shiftcheck|0`, `?perfOff=...`, `?exactSum=1`: verification and CPU A/B switches
- `?acct=local|live|off`, `?share=<id>`, `?lang=<code>|pseudo`, `?track`, `?notrack`: account, sharing, language, play pings
- `?backupMs=N`, `?quietMs=N`, `?keepMs=N`, `?awayMs=N`: check timing overrides

### Build

- `npm run check --prefix app`: TypeScript check
- `npm run wasm --prefix app`: rebuild shipped WASM (agents use `agent_cargo.py wasm`; a landing `npm run wasm:agent`)
- `npm run build --prefix app`: wasm-pack twice (`+simd128`), typecheck, bundle to `app/dist/` with packs (`vite.config.ts`)
- Production: `pipeline/freeze.py build` (`TW_PACKS`; real network starts converted by `realnet.py resave`, `TW_PACKS_REAL`), then `tools/deploy.py --dist` (R2 `packs/` via `tools/packzip.py` + website dist; `--terrain-world` uploads degree blocks)
- `tools/release/riders_check.py` compares [riders on real networks](world-run.md#riders-on-real-networks) across freezes using `tools/perf_bench.mjs`.
- `app/public/`: `preview.png` (1200x630), `manifest.webmanifest` + icons (installable web app, no service worker), `fonts/`

## checks/: standing checks

`checks/INDEX.md` lists every check on one line; regenerate with `python trainworld/tools/checks_index.py`.
Run from maps root (`node trainworld/checks/<file>`). Retired one-offs are deleted; git history keeps them.

- `lint.cmd`: `tsc`, `cargo clippy` (default and `demand`), `ruff`, `pipeline/test_*.py`
- `doc_lint.py`: doc-state lint (tasks, archive, long sections, dead names, keys, notes links)
- `smoke.mjs`, `smoke8800.cmd`: browser smoke checks
- `standing.mjs` runs the nightly master checks, in an agent tree of its own named `standing`, at one commit. It shares `lib/hidden.mjs` with `walk.mjs` and `load-invariants.mjs` for detached Windows launches.
- After an 8800 build, `walk.mjs` compares camera shots and counts I5 drawing breaks by save and cause, including three held saves without cameras. Its baseline lives in `artifacts/trainworld/walk/state.json`.
  - A check joins the nightly run by a line in its `NIGHTLY` table, with its arguments. Add one only for a fault that really happened, could quietly come back and would cost a player something; the whole run stops at 90 minutes.
  - Kept but run by whoever needs them: `held-saves.mjs` (a landing that changes save loading), `chain.test.mjs` and `landing-commit.test.mjs` (a change to the landing tool), `t3225-real-load.mjs` (smoke runs New York; all cities before a release), `t5495-clock-msg-table.mjs` (smoke), `t2213_packs_load.py` (a world data run), `t066-worker-check.mjs` and `t149-worker-check.mjs` (adding a city), `t988-cloud.mjs`, `t2614-cloud-fail.mjs` and `t3395-saves.mjs` (account changes; they need shonei-server).
- `lib.mjs`, `lib/play.mjs`, `lib/reads.mjs`, `lib/actions.mjs`, `lib/memory.mjs`, `lib/heapsnap.mjs`, `lib/profiles.mjs`: Playwright plumbing, pointer play, panel reads, memory readings and heap snapshot summaries
- `memory-breakdown.mjs`: memory by process, context and worker role on a save, a focus city alone against a big save (`compare`); what it measures and what it found: `docs/memory-breakdown.md`
- `play.mjs`, `wait.mjs`, `cores.mjs`: persistent probe, log waiter, core claiming
- `lib/progress.mjs`: progress lines (elapsed, item counts) for long runs, and `runChild`, which forwards a child's progress to the parent's log; `tools/progress.py` is the Python twin (`Progress`, `run_child`)
- `edit-work.mjs` (`lib/wasm-count.mjs`, `lib/edit-steps.mjs`): compares WASM instructions and `memory.copy`/`memory.fill` bytes per simulation function across 93 steps (edits, and a terrain block landing) on each of two players' saves between master and a tree (or `master` vs itself); instruments the built light `.wasm` in memory and writes full results under `artifacts/trainworld/edit-work/`.
- `agent-tree.mjs`, `dev-nowatch.mjs`, `static-serve.mjs`: worktrees and per-agent Vite/static servers (`static-serve.mjs` also exports `serveStatic`, `safePath`, and `assertPortFree`, with optional `mounts` and `127.0.0.1` URL output, and `serveRelease`, a build with noritetsu's files beside it, for `smoke.mjs`)
- `landing-checks.mjs` selects the checks for a tree and supplies the commands for landing, briefs and resumes.
- `lib/landing.mjs` tests a finished commit, decides when its checks still apply and verifies the simulation hash before publication.
- `lib/master-tests.mjs` runs the full Rust tests on master after a sim/ landing and refuses other sim/ landings while they fail; `tools/master_tests.py` keeps the record, takes passes from GitHub's runs (`.github/workflows/sim-tests.yml`), and says whether a commit may be built or released.
- `lib/chain.mjs` reserves the detached simulation worktree, stacks commits and locates a failing change by testing prefixes.
- `overlap.mjs`: which open tree or the main tree holds each changed file (or named function/item/`use` of `.rs`/`.ts`/`.tsx`/`.mjs`/`.js` via `path#fn`, T-6061); the launch refusal, the watch's `clash:` lines and a landing's main-tree blockers (T-5761); `work` names the trees a landing would take something from, for the watch's `land together:` line (T-5841)
- `snapbuild.cmd`, `snapbuild-frozen.cmd`: rebuilds 8800 keeping recent asset hashes (`tools/keep_assets.py`)
- `keep_hunks.py`: stage hunks; `token_usage.py`: session token counts

## tools/: orchestrator, benches, deploy and ops

Run Python tools with `venv\Scripts\python.exe` from the maps root.

### Bookkeeping and agents

- `tasks.py`, `handoff.py`, `asks.py`, `reports.py`, `brief.py`: task ledger, board, asks, reports, task briefs and worker starts
- `builder.py`, `worker_allowlist.py`: Claude builders run as subagents, and the commands a code worker may run
- `goals.py`, `tell.py`: Anita's goals, and orchestrator messages for the board
- `../board/`: Anita's board page (`build.py` writes its data) and the watch over its inbox (`watch.py`)
- `startlist.py`: what can start now (agents still working, Up next tasks to launch, tasks to plan), for the board watch's lines.
- `recurring.py` files the watchdog's rule-file prune and code health review when due and deduplicates nightly failure tasks by key.
- `close_check.py`: the done / not done check of a task's goal, report, notes and diff (Neon, or Astra on Neon's reviewed builds; Opus when that one fails) that `agent-tree.mjs finish` runs before archiving. Worker runners also ask the other model once per task on the run's first `Fate: done` draft.
- `changelog.py`, `checks_index.py`, `agent_tokens.py`, `code_health.py`, `verdict.py`: changelog, checks index, tokens, health metrics, verdicts
- `agent_cargo.py`, `snap_wasm.py`, `win_pin.py`: per-tree Cargo/WASM runner (a tree keeps one build folder under `.tw-trees/_build/` until it closes), full WASM builder sharing shipped builds in `.tw-snap-target/wasm-store` and marking `app/src/wasm/full.json`, Windows spawn-time core/IO pinning (sessions, detached runs, and tools) and the tie that ends a build with its process
- `gemini_agent.py`, `worker_messages.py`, `question.py`, `gemini_audit.py`, `claude_agent.py`, `claude_audit.py`, `codex_agent.py`, `codex_audit.py`, `agy_session.py`: unattended Gemini/Claude/Astra agents, messages and questions between workers and the orchestrator, and cross-model audits
- `rebuildq.py`, `inbox.py`, `filelock.py`, `scratch_sweep.py`, `test_quiet.py`: rebuild queue, orchestrator pipe inbox, locks, scratch sweep, quiet tests
- `stalled.py`: queue jobs Anita asked for that failed or waited over a day, in her words (the world-data orchestrator runs it)
- `twpaths.py` (`checks/twpaths.mjs` its twin), `testroot.py`: the maps root, main tree, shared data and own tree, asked at each use (refused to a test without its own root, and the main tree to a worker run); a test's own root

### Benches, deploy and tables

- `perf_bench.mjs`, `edit_bench.mjs`, `fps_bench.mjs`, `bench_gate.mjs`, `perf_threads.ps1`: load/memory/edit/fps benchmarks and their shared core claim, whether a run's times count (`held`), dist identity/serving/page verification (`readDistIdentity`, `serveBenchDist`, `verifyBenchPage`), and hidden source-map decoder (`createSourceMapper`)
- `diag_report.mjs`: reads player diagnostics downloads
- `frontier.py`, `frontier_chart.py`, `frontier_fares.ts`, `frontier_shim.js`: mode frontier runner and chart
- `deploy.py`, `packzip.py`, `keep_assets.py`, `r2_purge.py`: R2/website publish, pack gzip, asset retention, R2 cleanup
- `release/builds.py`, `release/new_zones_map.py`: release builds and new-zones map (the one release script a worker may run, with `--out` in its scratch folder)
- `corridor_file.mjs`, `fare_bits.mjs`, `country_table.mjs`, `flags.mjs`, `place_names.mjs`, `place_names_rules.mjs`, `place_names_check.py`: generated tables, flags, localized place names
- `wiki_build.py`, `wiki_site.py`: wiki figure fill and website build
- `analytics/index.html`, `analytics/make_countries.py`, `feedback-inbox/index.html`, `sharepreview/worker.js`, `opensource/export.py`: analytics, inbox, share preview worker, OSS export

### ops/, aws/ and country/

- `ops/bench_hold.ps1`: physical-core hold for timing runs, the only thing that gives a job cores of its own
- `ops/graphics_losses.py FOLDER` counts running graphics losses and startup refusals by build and device from `crashes.json` and `playtime.json`. The `big` column counts how many followed a map redraw of over a million track and line pieces across all passes.
- `perf_compare.mjs`: what `perf_bench.mjs compare` must find alike in two builds, the normal ranges and the verdict
- `ops/laptop_bench.mjs`: the openings of `perf_bench.mjs compare --on laptop` on Anita's laptop over ssh (fit check, files, result, clean-up); `ops/own_job.mjs`: a process and all it starts end together, also when its ssh connection drops
- `ops/snap8800.py`, `ops/restart_serve.py`, `ops/serve-8800.cmd`: 8800 rebuilds and WMI server restart
- `ops/next_orchestrator.py`, `ops/next_gemini_orch.py`, `ops/orch_watchdog.py`: orchestrator rollover and watchdog
- `ops/check_resources.py`, `ops/disk.py`, `ops/worktrees.py`, `ops/first_load_requests.mjs`: resource, disk, stale-worktree, first-load checks
- `ops/feedback.py`, `ops/discord_reader.py`, `ops/latched.py`: feedback, Discord, leaderboard latches
- `ops/nightly_backup.py`, `ops/pack_integrity.py`: nightly world data backup, and whether a registry and market rows fit a packs folder
- `ops/save_health.py`, `ops/restore_game.py`, `ops/archive_bad_saves.py`, `ops/tree_guard.py`: save health/restore, worktree guard
- `aws/bench.py`, `aws/guard.py`: AWS timing runs (Anita's account), hook guard
- `aws/awslib.py`, `aws/launch.py`, `aws/bucket.py`, `aws/bundle.py`, `aws/seed.py`, `aws/wavepack.py`, `aws/land.py`, `aws/status.py`, `aws/teardown.py`, `aws/userdata/`: retired spot-build flow (refuses calls)
- `country/backup.py`, `country/restore.py`, `country/setbuilt.py`, `country/stale.py`, `country/setup_sim.py`, `country/start_hidden.ps1`, `country/waitany.ps1`: country-run helpers
- `country/*_census.py`, `country/nz_employees.py`, `country/turkey_airports.py`, `country/citypop_units.py`, `country/himalaya_units.py`: per-country census/airport builders

## pipeline/: city packs

Run with `..\venv\Scripts\python.exe`. Unit tests: `test_*.py` (run by `checks/lint.cmd`).
Playbooks: `docs/adding-a-country.md`, `docs/world-run.md`, `docs/adding-a-city-by-hand.md`.

### Core build and enrichment

- `build_city.py`: builds city packs into `data/packs/` and US boundaries
- `simbin.py`, `packio.py`, `shared_lock.py`, `netget.py`: sim runner, atomic pack I/O, locks, retried fetches
- `read_pack.py`, `look_pack.py`, `look_water.py`, `readsave.py`: pack/save inspection and debug images
- `coarse_zones.py`, `merge_cells.py`: 4 km coarsening and final res-9 -> res-8 merge (`--undo`, `--through`)
- `work_from_home.py`, `work_from_home.json`: the one reader of the work-from-home share (tier 0's build) and the step that puts a pack at it, first in every join
- `routes.py`, `parts_run.py`: routed walks/drives and land-part splits
- `regions.py`, `gap_fill.py`, `boundary_spikes.py`: state regions, gap filling, boundary spikes
- `geom.py`: every set operation on shapes (cut, union, box clip); `checks/gates.mjs` refuses a raw shapely call elsewhere in pipeline/
- `guests.py`, `guests.csv`: small countries inside a neighbour's zone (Monaco in Nice), their outlines' units and published people and jobs
- `enrich_all.py`, `enrich_airports.py`, `airport_jobs.py`, `airport_passengers.csv`: pack enrichments and airports
- `enrich_everyday.py`, `everyday_rates.py`: everyday sectors and country survey outing rates
- `enrich_medical.py`, `hospital_beds.py`, `hospital_beds.json`: medical POIs and pooled hospital beds
- `enrich_parks.py`, `enrich_schools.py`, `enrich_universities.py`, `education_sources.py`: parks, schools, universities
- `campus_pools.py`, `ca_campuses.csv`, `split_campuses.csv`, `wikidata_prefill.py`, `light_pass.py`: light-pass university/Wikidata enrichment
- `arcgis.py`, `geofabrik.py`, `osm_features.py`, `osm_units.py` read cached ArcGIS and Geofabrik data.
- `osm_elements.py` caches terminals, medical sites, hospital buildings and parks from extracts.
- `overpass.py` handles OSM element caches and polygons. Only `realnet.py` queries Overpass, one request at a time after a free slot.
- `osm_water.py`, `water.py`, `world_water.py`, `zone_water.py`: pack and global water masks
- `kept.py` supplies input stamps and atomic cache files for zone water and realm land.
- `terrain_fine.py`, `world_terrain.py`, `zone_terrain.py`: fine terrain intermediate and degree-block terrain classes
- `places.py`, `place_index.py`: per-zone OSM place lists and sharded world name index
- `attractions_json.py`, `attractions_osm.py`: world attractions JSON (Wikidata + OSM)
- `holidays_json.py`, `china_holidays_pattern.py`, `china_holidays.json`: public holidays JSON
- `glyphs.py`: PBF glyphs

### World plan, runner and market

- `world_plan.py`, `world_plan.json`, `plan_sources.py`, `plan_zones.py` (with `zone_size.py`: floor and cap by land; `zone_travel.py`: commuting and gravity travel), `plan_config.py`: global metro/zone plan and `build_city.py` configs
- `country_rules.py`, `ground_detour.py`: per-country zoning/`admin_totals.py` tables and mountain-gate detour
- `world_run.py`, `solve_stage.py`, `run_redirect.py`, `built_dirs.py`: region-by-region pipeline runner (`build`, `solve`, `rebuild`, `stop`, `status`), staged joint solves, scratch-tree path redirection, and `data/built/res9` / `data/built/pairs` paths
- `register.py`, `zones.py`, `zone_boxes.py`, `zone_outlines.py`, `zone_aliases.py`, `zone_successors.py`, `realms.py`: registry, boxes, outlines, aliases, successors, realms
- `intercity.py`, `cross_everyday.py`, `borders.json`, `border_pairs.json`: joint gravity, cross-border outings and border factors
- `borders.py`, `run_report.py`: national border factors, and `world_run.py`'s text for people
- `world_field_build.py`, `world_field.py`, `longhaul.json`: global H3 r5 market field and trip parameters
- `census_targets/` stores raw home-to-work counts between registered packs. `write.py <cc>` remaps a download after the pack set changes. `between(cc, packs)` counts both ends in the requested area and applies the work pack’s solved share only for sources that include home workers.
- `fit_board.py` measures the survey and census comparisons for live packs and candidate solves. `tools/fitboard/index.html` reads its `fit.json` at `/twfit/`. See [Commute fit board](world-run.md#commute-fit-board).
- `survey_targets.json`, `survey_targets.py`: every survey figure a fit or check uses, stored once as the game's trip, all purposes together; the reader refuses a mismatched scope, mode, day or band, and `compare` checks `trip_bands --json` against it and reports the share of the country's world field population covered by market rows
- `market_zones.py`, `market_rows.py`, `pair_files.py`, `market_drives.py`: market packs, domestic far rates from each country's r5 field, `market-rows.json`, routed drives (`market-drives.bin`, and by place `market-zones.bin`)
- `hotel_rooms.py`, `holiday_places.py`, `holiday_places.csv`: hotel rooms by small cell, and each place's extra people for holidays from them and the hand list (T-6846), which `market_zones.py` puts in the zone files and counts in domestic trip rates
- `place_income.csv`: regional income and fixed trip factors by place ([sources](data-register.md#regional-income)). `market_zones.py` reads `makes` when it updates domestic far rates.
- `outlines.py`: pack boundary shapes for `tier0.py` and campus pools
- `longtrip_fit.py --check` compares the registry rule to the configuration and checks every survey pair has trips.
- `border_fit.py` fits directed numbers in `border_factors.json`. `market_zones.py` puts them in the registry and writes each place's rates.
- `tools/demandview/index.html` maps longer trips and real counts at `/twdemand/`. Root `serve.py` forwards `_ask` requests to `tools/demandview/helper.py`, which shares `Market.legs` with national rates and matches FR24 airports at startup.
- `tools/gtmdview/build.py` builds `data.json` with 2019 trips abroad per million residents per day and ISO2 codes for the visitor map and demand explorer. `tools/gtmdview_plan.py` writes `plan-countries.json` and `plan-places.json` from the game's own trips (`Market.legs`) for `/twtrips/`; run it after a rows run that changes long trips. Their figures from before the T-7790 switch are kept only in those two files.
- `start_difficulty.py`, `freeze.py`, `run_commit.py`: start tiers, pack freezes (`freeze.py moved` compares zones with the latest publish), committing tracked game JSONs

### Real networks, calibration and adapters

- `realnet.py`, `realnet_n02.py`, `n02_trim.json`: GTFS/OSM/N02 -> demand networks and game saves; `realnet_ends.json`: lines that end at another station than in the sources, since their trains can't turn back there
- `realroute.py`, `realcorridors.py`, `realshared.py`, `reallevels.py`, `realcolour.py`, `realtracks.py`, `realside.py`: corridor routing, shared tracks, levels, colours, side conversion
- `realauto.py`, `realauto.json`, `realauto_keep/`: automated real-network builds and ship list
- `realgraph.py`, `real_extra.py`: real-network snap graphs and freight/abandoned archives
- `calib.py`, `calib_lon.py`, `calib_par.py`, `calib_sdj.py`, `calib_seo.py`, `calib_tor.py`, `calib_tyo.py`: calibration runner and city targets
- `district_jobs.py` and `district_jobs.csv` distribute jobs by district in Hong Kong and Singapore.
- `tier0.py`, `admin_totals.py`: global tier-0 adapter and generic census-unit scaler
- `usa.py`, `tiger_counties.py`, `spread.py`, `wfh.py`, `group_quarters.py`, `lumps.py`: US census/LODES/ACS adapter and helpers
- `canada.py`, `england.py`, `france.py`, `germany.py`, `japan.py`, `japan_zones.py`, `japan_zones.json`: tier-1 country adapters
- `australia.py`, `brazil.py`, `china.py`, `india.py`, `korea.py`, `hangul.py`, `mexico.py`, `nigeria.py`, `turkey.py`: tier-0 country adapters

### Pack build order

1. Build packs (`build_city.py` or `world_run.py build`).
2. `zones.py` (register zones + `zone_boxes.py`).
3. `intercity.py --group auto` (joint gravity + `cross_everyday.py`).
4. `market_zones.py` (market packs + `market-rows.json`), then `market_drives.py build`.
5. `zones.py --trips`, `routes.py`, `merge_cells.py --all`, then `freeze.py`.
