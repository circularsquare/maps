# T-7310 plan: station complexes are worked out in one place

**Call made mid-build, 12-21 03:49 (orchestrator, to t7310):** The Opus review passed with fixes: artifacts/trainworld/review/t7310-opus-review.md. Check each against the code, then fix findings 1, 2 and 3. (1) The two building tests in wasm/kept_tests.rs: fix the setups, never the building rule: construct the stations in the first; in the second give the hall another constructed station inside it from the start, so the junction station joins it when the line is added and the upkeep split is checked with two members. (2) Say in notes/T-7310.md what the upkeep fix does to money, as the review words it: the city's total stays, shares between stations and lines move. (3) The leftovers, the review's longer list and artifacts/trainworld/review/t7310-helium-leftovers.md. Then run the closing steps in full. T-7294 changes line_related in wasm/related.rs too and lands before you: when it is on master, run node trainworld/checks/agent-tree.mjs rebase t7310 and check that function by hand. If it isn't there when you finish, report anyway and say so. The one New York edit_bench is mine to start, so it is not left over from your side: with the closing steps passing, end with Fate: done. Put the wording for amending DECISIONS T-5814 in your notes, at most 50 words.

Planner, 12-21, against master 8f7a4b003 (T-7290 in). Paths are under `trainworld/`. Read from the code; nothing was run. Times marked T-4300 were measured on 11-25.

## Fixes from the plan check (orchestrator 2, 12-21; these win over the text below)
From notes/T-7310-check.md (Neon) and notes/T-7310-read-saves.md (Helium). Check each against the code before building it.
1. `stateRows.ts` `nodes()`: fold names over the changed rows and every node id the edit flagged. When station 2 leaves the group {1, 2}, station 1's numbers don't move, so its row alone would keep the old name. No early return while flagged ids remain.
2. `stateRows.ts` `patchNames`: read `peek_flag_nodes()` together with `flagsOwed.nodes` (and its "all nodes" case), since `begin()` has already drained the first into the second.
3. The `complex_epoch` cache never outlives its network: `Kept::refresh` replaces the whole struct on a load, and a panic makes a new `TrackApi`, so a new game's count can equal the cached one. Clear the cached answer where `forgetKeeps()` clears its own.
4. The done command also runs `node --experimental-strip-types trainworld/app/src/workers/stateRowsParts.test.ts`; its fake `TrackApi` needs `station_groups`.
5. (T-7310-read-undo.md) `patchNames` sends the group members no edit touched from their previous rows, rewriting only `name` and `hub`. Fill their `complex` and `dots` from the simulation's current answer too, or a separate, undo or redo sends old numbers and the development build's `checkPatched` reports a difference.
6. (T-7310-read-readers.md) `Kept::refresh` hands `extras` only the named nodes, so a line change that swings an old junction station's platform into or out of a building leaves `Kept.members` stale. Give `extras` the ends of the track whose lines changed as well, the same list `groups_named` gets. The building's upkeep share reads `members` on master today, so say in the report whether master already has that fault, with a test that adds a line past such a station.

## Read first
- **Split in two landings.** Together they are over 90 minutes.
  - **T-7310 (this plan):** the sim hands over each station's complex, and the app's builder goes.
  - **Follow-up, to file after it:** "Removing a join and building members come from the simulation". `cutPairs` (game/links.ts) still uses the app's distance test, and game/buildings.ts still works out building members. Both move to the sim, then `nearEnough`, `withBuildingLinks`, `buildingLinks`, `buildingMembers`, `buildingShape` and `touchesShape` go. About 40 min.
  - So one copy of the distance test stays in the app for one landing, read only by the join's remove button.
- **It revises DECISIONS T-5814** ("complexes are not stored"). That refused a table on `Network` that every edit path had to repair. This keeps numbers in `Kept` (sim/src/track/wasm/kept.rs), the state reads' own cache, which already takes the touched records and has a whole-rebuild check. Edit code keeps `ComplexesOnce`. Amend that line.
- notes/task-sweep-2026-12-21-1.md says DROP for this task (internal only). The orchestrator's call before launch.

## Simplest model and invariant
**A station's complex is a number the simulation gives with its row. The app groups stations by equal numbers and never measures a distance to do it.**
- **Rust keeps only the near pairs:** which stations the distance rule joins. A pair depends on two platforms, so an edit re-tests only the pairs of stations it touched.
- **The groups are made fresh from the pairs** (plus shared stations, links, buildings), never repaired. This is integer work with no geometry.
- **Three numbers per station**, each the group's lowest station id, from the same grouping function:
  - `complex`: everything joins, ports included. The page, the drawn network, the schematic and related lines read it.
  - `dots`: near pairs alone. The zoomed-out dots read it.
  - `names`: as `complex` with ports left out. Name folding reads it, as today (see "Not asked for").
- **Nothing simpler works:**
  - Calling `Network::complexes` whole on each state redoes every platform line when any station is touched. That grows with the save (Performance 1).
  - Sending groups as a separate message needs its own change tracking. The rows already have it.
- **Track rules:** 0 rows added, 0 removed. R44 names complexes, and its code doesn't change.
- **Goals:** none made less true, no new refusal. Performance 1 is covered under "Edit time".

## The three questions in the brief
1. **Who needs complexes before the sim has answered? Nobody.**
   - The page's `complexes` and `dotGroups` read `world`, which is built only from the worker's states. They already wait for the sim today.
   - The station ghost, route previews and the tools' patched map (`clickWorld`) read no complexes. A building being drawn gets its member count from `building_quote` and its shape from `platformTouches`, not from complexes.
   - A page just loaded has no world, so the groups are empty and no station is drawn. The first state brings stations and numbers together.
   - Until an edit's state arrives, the page shows the last state's complexes, as now. A placed station's shown name still comes with the edit's patch.
2. **Does the answer go out with the rows? Yes.** `complex` and `dots` become fields of the node row. A station whose number moved is a changed row, so the existing row delta and `worldDiff` carry it. No new message.
3. **Edits away from stations:** if no named record is or was a station, and links, separated pairs and buildings are the same, the step returns before any work.

## Changes, sim (`sim/src/track/`)
- **complexes.rs:** split `Network::complexes` in two and keep it as their caller, so there is one rule.
  - `near_pairs(stations, only)`: today's grid and `near_shapes` test. With `only`, it tests just pairs with an end in that list.
  - `grouped(stations, pairs, joins)`: today's union of pairs, stop nodes, links and buildings, minus separated pairs.
- **wasm/kept.rs `Kept`:** new fields for the pairs, the three numbers per node, a change counter, and the links and separated pairs as last read.
  - New `Kept::groups_named`, called at the end of `refresh` after `extras` (which has the building members ready), and from `whole`.
  - It takes `refresh`'s expanded node list, plus stations at the ends of track whose lines changed: an old junction station's platform follows its busiest track (`platform_line`).
  - Links and separated pairs are compared by value **before** `refresh`'s early return, since undoing one may name no node.
  - Every member of a group that gained, lost or renumbered a station goes in `flag_nodes`, the old group's members too. The rows then read them again by the path they already use.
- **wasm/touched.rs:**
  - `node_flags_of` gains `complex` and `dots` (9 numbers to 11).
  - New `peek_flag_nodes`: the flagged nodes without taking them, for the edit's patch.
- **wasm/stations.rs, new exports:**
  - `station_groups`: id, complex, dots for every station, for a whole read.
  - `name_groups(ids)`: the members of those stations' name groups.
  - `node_complexes`: complex by node id, `u32::MAX` for none, with `complex_epoch` (the counter).
  - `building_first(id)`: a building's lowest member that is no port, from `Kept.members`.
- **wasm/related.rs `line_related`:** loses its `complex_of` argument and reads `Kept`.
- **wasm/money.rs `kept_check`:** compares the three numbers with a whole build. This replaces the app's `?patch=check` comparisons.

## Changes, app (`app/src/`)
- **workers/stateRowsParts.ts:** `nodeSets`, `patchNodeSets`, `nodeSetsOf`, `NodeFields`, `nodeRow` and `nodeSame` carry `complex` and `dots`. Both are left off a row when they equal its own id, so a lone station's row is no bigger.
- **workers/protocolState.ts `ClockNode`, game/types.ts `StationInput`, workers/clockSnapshot.ts `stationOf`:** the two optional fields.
- **workers/stateRows.ts:** `cxb`, `readCx` and `cxLive` go. `nodes`, `foldAll`, `foldSome` and `patchNames` take groups from `name_groups`. `patchNames` finds the stations no edit touched from `peek_flag_nodes`. `nameSent` stays.
- **workers/clockDemand.ts:** `complexOfNodes` returns `node_complexes()`, the same array until `complex_epoch` moves. `shownBuildings` uses `building_first`. `buildSnapshot` reads `station_links` directly for its passages.
- **workers/clockMain.ts `rowEnv`, clockPost.ts `checkRows`, clockQueries.ts `lineRelated`:** follow.
- **game/complexes.ts:** new `GroupIndex`, about 50 lines: `of` and `members` by number, patched from the stations that changed, the same handle when no number moved. `complexChanges` moves here and still names every member of an affected group, which the labels and achievements rely on.
- **game/complexView.ts:** `complexes` and `dotGroups` are each a `GroupIndex` fed by `worldDiff`'s stations.

## Readers, from a search
| Thing | Readers | Owner after |
|---|---|---|
| `ComplexBuilder` | complexView.ts:41; clockDemand.ts:330, :468; stateRows.ts:121, :236; checks incremental-complexes:59, incremental-labels:47, t2217-buildings:75, :80, :83 | deleted |
| `buildComplexes` | complexBuilder.ts:360, :504; checks diagram-saves:72, incremental-complexes:90-91, incremental-labels:82, station-complexes:22-70, t1168-layout:26, t1791-layout:24, t2217-buildings:38, :71 | deleted |
| `complexInputs` | clockDemand.ts:445, :469, :507, :902; clockMain.ts:21, :334; stateRows.ts:598, :695, :776, :835; stateRowsParts.ts:106; checks/incremental-state-rows.mjs:67 | deleted |
| `complexesDiffer` | complexView.ts:51; clockDemand.ts:472, :937; clockPost.ts:371; stateRows.ts:775, :782 | sim `kept_check` |
| `complexChanges` | achievements.ts:31, :458; stationLabels.ts:16, :246; labelNames.ts:106 (comment); clockDemand.ts:943; stateRows.ts:601, :845 | complexes.ts (the last two go) |
| `complexOfNodes` | clockMain.ts:971, :985; clockPost.ts:67; clockQueries.ts:78 (goes) | `Kept`, through clockDemand.ts |
| `buildingFirst` | clockDemand.ts:350; stateRows.ts:780-781, :912 | sim `building_first` |
| `rowGeo`, `stationGeo` (worker) | clockDemand.ts:18, :334, :909-936; stateRows.ts:60, :92, :625, :697, :778, :841; stateRowsParts.ts:353 | deleted |
| `line_related` | clockQueries.ts:78; checks/t1168-layout.mjs:45, :88; related_tests.rs:26, :34, :36; invariants_tests.rs:493 | related.rs |
| `node_flags_of` | stateRows.ts:557; stateRowsParts.ts:654; stateRowsParts.test.ts:84, :209; kept_tests.rs:143 (indexes by row width) | touched.rs |
| `Network::complexes` | complexes.rs:198, :207; net/stations.rs:1852; wasm/demand.rs:19, :308, :330, :340 | complexes.rs, unchanged |
| `complexes` (page) | diagram/view.ts:221, :312, :364, :428, :1282; achievements.ts:348, :432; bridge.ts:391; search.ts:75; fareZoneTool.ts:98, :319, :338; networkTips.ts:62, :197; stationCircles.ts:71, :77, :146; stationLabels.ts:243, :357, :508; StationsTab.tsx:156, :356; CityDetails.tsx:116; TrainStops.tsx:105 | complexView.ts, same shape, no edit |
| `dotGroups` | main.ts:362; busLayer.ts:608, :629, :676; joinButtons.ts:69 | complexView.ts, same shape, no edit |
| `nearEnough`, `withBuildingLinks` | links.ts:211, :217 (`cutPairs`) once the builder is gone | the follow-up deletes them |

## Deletes
symbols: ComplexBuilder, buildComplexes, complexesDiffer, complexInputs, ComplexInputs, stationGeo, rowGeo, buildingFirst, apartKeys, apartNow, cxLive, readCx, nodeComplexes
files: trainworld/app/src/game/complexBuilder.ts, trainworld/checks/incremental-complexes.mjs
net lines: <= -300

(About 740 lines go and 330 come, Rust included, tests not; the gate figure leaves room. `complexesOf` in clockDemand.ts goes too, but fareZonePaint.ts has its own function of that name, so it is not in the list. `platformOffsets`, `polylineGap`, `segmentGap`, `BOX_TOUCH_M` and `LINK_MAX_M` stay: drawing and panels use them. No save holds complexes, so nothing converts on load and no fallback is kept.)

## What the player will see
Nothing. The same stations are one complex, with the same names, dots and labels, at the same moment after an edit. No text and no changelog item.

## Not asked for
- **Question:** where a ferry port joins two stations that are otherwise too far apart, the map treats all three as one complex but the two stations keep separate names. Should they share one name like any other complex? I'd say yes. It would also remove the third number (`names`). Out of this build until she answers.

## Edit time
- **Away from stations:** no work, and the worker's own complex steps go. T-4300 measured those at about 0.6 ms an edit on the Asia save, after its fix.
- **At a station:** platform lines and distance tests only for the stations touched. Placing stations in the grid and grouping the pairs is one light pass over the station list, inside a refresh that already passes over the lines. It is not inside any loop.
- **Previews:** no call added. **Saving:** nothing added.
- **Stop rule:** one `edit_bench` NYC run, tree and master in the same run, by the orchestrator's bench builder. Report `sFold`, `cxOf`, `sBld` and the patch time for a station placed and for track laid away from stations. If the track edit is slower than master's beyond the run's own spread, stop and report.

## Derived state
The near pairs and three numbers in `Kept`, kept in sync only in `groups_named` and compared with a whole build by `kept_check`. On the page, two `GroupIndex`es made from row fields.

## Tests and done command
- **Fixtures:** `rail` and `same` in wasm/kept_tests.rs; the parallel routes and building of `t3962_partition_by_distance_link_and_building` (wasm/demand.rs). For the port, a scene from wasm/ferry_tests.rs.
- **New Rust tests must show:**
  - After each of these the kept numbers equal a whole build: a station placed, moved and removed; track reshaped so two platforms come within 50 m; link and unlink; separate, undo, redo; a building added, reshaped and removed; construct.
  - A port joining two stations gives one `complex` and two `names`. Stations joined only by a link keep separate `dots`.
  - When a group splits, the members no edit touched are flagged.
  - Track laid away from stations tests no pair, and placing one station tests the same number of pairs when far more distant stations exist (use the `scans` counters).
  - The distance cases leaving station-complexes.mjs that Rust lacks: centres 90 m apart, end gaps of 30 and 60 m, a chain.
- **Checks:**
  - incremental-labels.mjs feeds `GroupIndex` random numbers and compares it with a fresh one.
  - station-complexes.mjs keeps segment distances and building members.
  - diagram-saves, t1168-layout, t1791-layout and t2217-buildings read `node_complexes()`.
  - incremental-state-rows.mjs drops its complex env. smoke.mjs and standing.test.mjs drop incremental-complexes.
- **Done:** `agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/incremental-state-rows.mjs`, the five other checks above, `node trainworld/checks/boot-smoke.mjs --city nyc`, `node trainworld/checks/gates.mjs --change delete`.

## Production files
- sim/src/track/complexes.rs#complexes#near_pairs#grouped, sim/src/track/wasm/kept.rs#Kept#refresh#whole#groups_named#take_flags
- sim/src/track/wasm/touched.rs#node_flags_of#peek_flag_nodes, sim/src/track/wasm/stations.rs#station_groups#name_groups#node_complexes#complex_epoch#building_first
- sim/src/track/wasm/related.rs#line_related, sim/src/track/wasm/money.rs#kept_check
- app/src/game/complexBuilder.ts#*, app/src/game/complexes.ts#GroupIndex#complexChanges#buildComplexes#apartKeys, app/src/game/complexView.ts#complexes#dotGroups, app/src/game/types.ts#StationInput
- app/src/workers/stateRows.ts#nodes#foldAll#foldSome#patchNames#buildingFirst#complexesDiffer#reset, app/src/workers/stateRowsParts.ts#nodeSets#patchNodeSets#nodeSetsOf#nodeRow#nodeSame#rowGeo#RowEnv
- app/src/workers/clockDemand.ts#complexOfNodes#shownBuildings#buildSnapshot#complexInputs#nodeArray, app/src/workers/clockMain.ts#rowEnv, app/src/workers/clockPost.ts#checkRows, app/src/workers/clockQueries.ts#lineRelated, app/src/workers/clockSnapshot.ts#stationOf, app/src/workers/protocolState.ts#ClockNode
- app/src/game/achievements.ts and app/src/map/stationLabels.ts (one import each); comments in app/src/map/labelNames.ts, app/src/game/buildings.ts
- Tests: wasm/kept_tests.rs, wasm/related_tests.rs, invariants_tests.rs, stateRowsParts.test.ts, and the checks named above
- Docs: docs/ui-map.md "Station complexes", docs/architecture.md (the [T-4300] passage), docs/code-map.md, DECISIONS.md (T-5814 line)

## Estimate and builder
- **85-95 min** for T-7310, about 40 for the follow-up. T-4300 took 68 min to build plus 13 for review fixes; T-7290 41 min for 121 lines added; T-7289 42 min for 209.
- **Builder: Astra.** docs/orchestrator.md sends a task that changes both `sim/` and the app there. Neon if the orchestrator counts this as track work. Neon checks the plan.

VERDICT: simplest
