# T-7353 plan: a station complex never takes its port's name

**From the check (12-21, T-7353-check.md, passed with these fixes; they win over the steps below):** the standing check incremental-state-rows.mjs passes on master as of 12-21, so a failure in the tree is yours. The changelog item's area is `schematic`, with `--fix`.

Written 12-21 by a read-only planner against master (T-7348 in, 367dca383). Nothing was run. App paths are under `trainworld/app/src/`. Follows her 12-21 "do whatevers consistent". No goal less true, nothing refused, nothing saved. Track rules: 0 rows added, removed or reworded.

## What is wrong
The worker picks a complex's name in `foldComplex` and puts it on each station's row: `name` is what the station itself shows, `hub` the complex's name where that differs. `complexTitle` (`hub ?? name`) then gives the complex's name from any member. **Ports are skipped there, so a port's row has no `hub`** and `complexTitle` falls back to the port's own name. Which member a reader happens to ask decides what the player sees. Three more places never ask `complexTitle` at all.

## Invariant
**Every member's row, ports included, carries its complex's name, picked once in `foldComplex` from the members that are not ports. Any text that stands for the whole complex reads it through `complexTitle`.**
- A port still shows its own name where it stands for itself.
- **A complex of ports alone** has no station to name it, so the same rule runs over the ports: the oldest typed name, else the oldest port. Today it changes with the port you open.

Simpler things that don't work: skipping ports in each reader repeats the rule in seven places. Storing ports as unbound stations in the simulation needs a save conversion, and ports would still have to be left out of the pick.

## Changes
1. **workers/stateRowsParts.ts**
   - `isStation` lets ports through: any row with a platform. Its only readers are the folding functions below.
   - New `complexSource(rows)`: `nameSource` over the rows that are not ports, or over all of them when every one is a port. It returns the source and the name; a lone station gives the name it shows (its own when unbound), as `foldComplex` does today.
   - `shows`: a port's `name` is its stored one; its `hub` follows the same rule as everyone's.
2. **workers/stateRows.ts**
   - `foldComplex` and `patchNames` both take the name from `complexSource`. The branch for a station alone goes. `heads` gets the source for ports too. `sizes` keeps counting only the members that are not ports. `apart` never takes a port.
   - `foldAll` and `foldSome` need no edit beyond what `isStation` now means.
3. **workers/clockDemand.ts**, or a port's rename would go wrong once `headOf` answers for it:
   - `renameStation` and `renameStations`: a port (`is_port`) takes the name itself, never its complex's source.
   - `renameComplex`: find the source first (`headOf`), then test whether that one is unbound and alone. Today it tests the station clicked, so renaming the complex from its port would not change an unbound station, and new players' stations start unbound.
4. **The three readers that skip `complexTitle`** start using it: map/stationCircles.ts `circleList`, game/achievements.ts `stationRowsOf` (both places it fills `name`), ui/inspector/CityDetails.tsx (the row and its hover).
5. **Comments and docs:** game/complexLead.ts header and `complexTitle`; docs/ui-map.md "Station complexes" (the port sentence becomes: a port shows its own name and never names a complex that has a station; `complexTitle` gives the complex's name from any member); docs/ui-inspectors.md "Renaming" (one clause: renaming a port names the port alone).

## Readers of a complex's name (owner: `complexSource` in the worker's rows)
| Reader | Today | After |
|---|---|---|
| Station panel title, complex view: ui/inspector/StationInspector.tsx:265 | port's name if opened from the port | right through `hub`, no edit |
| Timetable title: ui/inspector/SchedulePanel.tsx:470 | the same | right, no edit |
| Stations tab row: ui/StationsTab.tsx:178 | port's name if `leadOf` picks the port | right, no edit; `leadOf` only chooses what a click opens |
| Far-out map label: map/stationLabels.ts:519 | port's name if its label comes first | right, no edit |
| Diagram label, and its hover: diagram/view.ts:232, :1284 | port's name if it was typed or has the most lines | right, no edit: every member now gives one name |
| Mods' `complexName`: game/bridge.ts:426 | port's name for the port | right, no edit |
| Name of a building nobody named: workers/clockDemand.ts:343 `shownBuildings` | right (`building_first` skips ports) | unchanged |
| **Ridership circle's hover:** map/stationCircles.ts:75, :108, shown by map/networkTips.ts:209 | busiest member's own name | `complexTitle` |
| **Busiest station, achievements:** game/achievements.ts:473, :489, read at :543-549 | busiest member's own name | `complexTitle` |
| **City panel, top stations:** ui/inspector/CityDetails.tsx:159, :160 | own name of the member with most lines | `complexTitle` |

Renames: ui/StationsTab.tsx:185, ui/inspector/StationInspector.tsx:266, game/bridge.ts:745, all through workers/clockEdits.ts:326-334 to clockDemand.ts:350-368. `headOf` is read only at clockDemand.ts:358 and :368, `complexSize` at :351, :357 and :367; `oldApart` at clockMain.ts:635 stays without ports.
**Not the complex's name, so left alone:** search (game/search.ts:78 groups by each station's own name), close-in map labels, a line's stops, passage notices (game/links.ts:91), upgrade hovers (networkTips.ts:194), and Rename stations, which only train and tram lines have.

## Deletes
- `foldComplex`'s separate branch for a station alone.
- The second copy of the pick in `patchNames`, replaced by `complexSource`.

## What the player will see
A station complex with a ferry port has one name wherever the whole complex is named: its panel and timetable from any part of it, its Stations tab row, the zoomed-out map, the schematic, the ridership circle's hover, the city panel and the busiest station achievement. The port keeps its own name on its own panel, on the zoomed-in map and in a ferry line's stops. Renaming the complex while it is open from its port now renames the complex, where today it renames the port.

**Beyond ports:** the last three places also change for a complex whose stations keep names of their own: they show the complex's name where they showed one member's. That is the task's goal ("the same name everywhere"), and the Stations tab already does it.

Strings: none. Changelog, one fix, area other: "a station complex with a ferry port shows the same name everywhere".

## Not asked for
Nothing in this plan. Seen on the way: a new bus station starts bound to its complex's name even with "Name new stations after their complex" unticked (`road_station` in sim/src/track/wasm/bus.rs never calls `new_own`, as the other stations do). Should it follow the setting? A separate small fix.

## Edit time and derived state
Edit time: the same groups are read; ports are added to the ids asked for, linear in ports, with no new scan. The kept read still folds only complexes that changed, and the simulation already flags every member of a changed group, ports included (T-7348). Derived state: none new. `hub` is filled for ports by the fold that fills it for stations, and `?patch=check` compares the immediate patch with a whole read.

## Tests and done
- **workers/stateRowsParts.test.ts** must show, for `complexSource` and `shows`: a typed, older port never names a complex with a station; the port keeps its name and carries the complex's; a lone unbound station with a port gives the station's own name; two ports alone give one name.
- **One game run** with `?patch=check`, copied from T-7348's script (artifacts/trainworld/scratch/t7348/t7348_port_names.mjs: New York sandbox, two stations with a port between). Type a name on the port, open the complex from the port: the title, Stations tab row and far-out label show the station's name. Rename there: the stations change and the port doesn't. Open the port alone and rename it: only the port changes. Repeat the complex rename with one unbound station and a port. No patch-check errors. One screenshot. On master the first step shows the port's name; if it doesn't in 2 runs, stop and report the shape needed.
- `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/workers/stateRowsParts.test.ts`, `node trainworld/checks/incremental-state-rows.mjs` (it covers the changed fold; it should pass on master), `node trainworld/checks/gates.mjs --change fix`. The app checks need the tree's WASM built once (`agent_cargo.py wasm`); no Rust changes. No benchmark: rows and names only.

## Production files
trainworld/app/src/workers/stateRowsParts.ts#isStation#shows#complexSource (new), trainworld/app/src/workers/stateRows.ts#foldComplex#patchNames, trainworld/app/src/workers/clockDemand.ts#renameStation#renameComplex#renameStations, trainworld/app/src/map/stationCircles.ts#circleList, trainworld/app/src/game/achievements.ts#stationRowsOf, trainworld/app/src/ui/inspector/CityDetails.tsx, trainworld/app/src/game/complexLead.ts#complexTitle, trainworld/app/src/workers/stateRowsParts.test.ts, trainworld/docs/ui-map.md, trainworld/docs/ui-inspectors.md, trainworld/changelog/next.json
**Overlap:** t7347 edits docs/ui-map.md; several trees next.json. No open tree edits the code files. T-7361 also edits docs/ui-inspectors.md, in other lines.

## Estimate
**About 40 minutes, Astra** (the task said 30; the rename path and three more readers add about 10). T-7358, a larger change on neighbouring code, took Astra 25 minutes to build.

VERDICT: simplest
