# T-8333: scans over the whole network, checked

Nine Neon agents read the code and listed 216 rows (artifacts/trainworld/review/scans/*.md). This note checks them against the callers and
weighs them by Anita's recording (play2-2026-12-29.json, 268 lines, 3,304 stations, about 685,000 drawn line segments).
By reading, plus counting in the recording. Nothing was built or run for this note; replays by others are named.

| Verdict | Rows | Meaning |
|---|---|---|
| True, worth a fix | 24 | table below |
| True, belongs to a running plan | 22 | "Rows of other plans" |
| True but small | 123 | right about the scan, but cheap, already limited, or in a state she wasn't in |
| Wrong | 6 | the frequency or the size is wrong |
| Rare trigger | 41 | panel open, rare tool, one click: not checked further, no row looked large |

The verdict "small" is a judgement from the code and her recording's totals, not a measurement of each row.
The agents missed the largest one: the blueprint's price (now T-8334).

"Each clock state" means one posted state per edit or trip result: 348 in 16 minutes of her play, not one a second. Most rows with that
trigger are small for this reason.

## What she waits for, measured

- Long frames (over 50 ms), 234-237 s in all by two countings: moving the map with the track or station tool 32% (T-8335), pointer moves
  19-20%, the first map frame after a new network 10% (T-8312), trip results 4%.
- An edit waiting its turn in the clock worker: 33.4 s over 164 edits. Behind the blueprint's price 16.8 s, the dev-only sweep 2.0,
  a track question 1.6, one selection's price 1.5, its own ground and masks 1.4, a preview 1.0. Rows, network and money together 1.2 s.

## True rows worth a fix

| # | Place | What it goes through | Trigger | Existing index | Fix | Pkg |
|---|---|---|---|---|---|---|
| 1 | map/nodeDrag.ts:91 `hit` | all track points, tens of thousands | pointer move: select tool twice, track tool once | `nodesNear`, selected ids | ask only points that can have a handle | B |
| 2 | map/trackSnap.ts:181 `offEdges` | all pieces into a Set | pointer move with a level, mode or blueprint hidden | the near pieces | test the near ones | B |
| 3 | map/trackSnap.ts:770 `incomingSingleFlow` | all pieces | pointer move, single track from a point | `edgesAt` | read the point's pieces | B |
| 4 | map/trackSnap.ts:542, 117 `doubleEnds` | all pieces, a `find` per loose end; then all loose ends | first move after an edit; moves zoomed in, single track | `nodesNear` | keep the piece in the first pass | B |
| 5 | map/trackSnap.ts:397, 497 `edgeById`, `edgesAt` | all pieces into a Map | first move after an edit | `edgeOf` | delete `edgeById` | B |
| 6 | map/gradeMarks.ts:430 `markAt` | about 9,000 marks, projected | up to 5 times a pointer move | `CellLevels` | a grid of marks | C |
| 7 | map/gradeMarks.ts:368 `setPreview` | all marks per crossing of the preview | each track preview | the same grid | the same | C |
| 8 | map/pick.ts:574 junction loop | all junctions, projected | pointer move over nothing else | `CellLevels` | a grid of junctions | C |
| 9 | map/trackHover.ts:422 `edgeRiders` | up to 685,000 line segments | hover in Height, Speed, Direction, Profit | - | one pass per piece hovered | C |
| 10 | map/demandHover.ts:54 `discIn` | all bubbles of up to 4 zones | pointer move | `CellLevels` | a grid per bubble set | C |
| 11 | map/hoverRest.ts:177 `networkKey` | all pieces, stations and lines joined as text | the hover list comes up; each state while it shows | `worldDiff` | ask what changed | C |
| 12 | game/trackZones.ts:42 `followTrack` | all pieces twice, a new Map | each new network | `worldDiff(..).edges` | patch, with counts per zone | D |
| 13 | ui/Blueprint.tsx:172 `BlueprintControls` | all pieces, stations and lines, for upkeep | each state and money tick, Build panel open | `worldDiff`, `PerRecord` | a sum kept per piece | D |
| 14 | map/stationTool.ts:1013 `layout`, stationSnap.ts:122 | all points and pieces | first move after an edit, station tool | `worldDiff` | patch what changed | D |
| 15 | map/toolDelete.ts:132, tools.ts:472 | all points | first move after an edit | `worldDiff` | the same | D |
| 16 | map/trackPick.ts:24 `bundled` | all pieces | first move after each state | `edgeOf` | key on the pieces list | D |
| 17 | map/realStations.ts:341 `draw` | every real station of the loaded regions, all rings in view stroked twice | every map frame: station tool, zoom 10 up, setting on | `Stations.grid`, `PlaceThrottle` | place at most each 100 ms, shift between | E |
| 18 | map/cellLegs.ts:94 `near` | all trip cells of each zone in reach | each new spot, station tool | none; dropped with `held` | a grid per zone | E |
| 19 | map/toolMarks.ts:65 `drawBand` | all pieces in view, stroked again | every map frame, track tool with Snap beside on | `PlaceThrottle` | as 17 | E |
| 20, 21 | sim world/history.rs:343 `trial_light`, net/costs.rs:355 `tally` | the whole network's price, twice | station preview, some delete and move previews | `CostReader`, as `trial_cost` | price what the edit touches | F |
| 22 | sim net/edit.rs:817, 890 `drop_terrain`, `rework_ground` | all pieces | each block of ground or water that arrives | `self.grid.in_box`, as `add_roads` at 855 | the same call, keep the box test | F |
| 23 | sim net/costs.rs:271 `blueprint_piece_costs` | all pieces and points | each edit with the blueprint breakdown open | `blueprint_edges()` | only blueprint pieces | F |
| 24 | ui/StationsTab.tsx:155 | 3,304 rows built and sorted | 4 times a second with the tab open | `stationsById` | sort when the figures shown change | G |

## Wrong rows

- `TopBar` and `builtCities` (2 rows), "always mounted, each state": they only count when zoomed out to the world view.
- `Boarding::window`, "about once a second": once per state, one each 2.8 s.
- `EditProbe::before`: only on 8800 and dev builds, so players don't pay. Anita on 8800 does: the sweep held her edits for 2 s.
- `nearestNode` going through all points (never with a camera), and `snap`/`deletePick` "when zoomed out": it is not the zoom. It is
  the globe while the map is dragged (T-8335).

## Rows of other plans

- **T-8335** the full pass in `snap` while the map moves on the globe. Her recording agrees: with the map moving, the station tool's long map
  frames have a median of 348 ms (46 frames), the track tool's 92 ms (343).
- **T-8310** pick grid after a view switch, then **T-8313** the two hover readers.
- **T-8311** a period's turn: `demandLayers` (2 rows), `CapacityMarkers.set`, `TroubleList`, `nearestStation`, renderer `writeFull`,
  `setLayers`/`writeWmul`.
- **T-8312** taking a new network in: `mergeNet`, `toWorld`, `lineAhead` (2 rows), `buildBlocks`, `StationIndex.syncNetwork`, `syncGroups`,
  `applyHidden`, `pickStrokes`, `setNetwork` of marks, buildings and train guard, `putSlots`.
- **T-8326** `Frozen::capture`. **T-8330** `stationLife.read`.
- Not among the rows, but in those plans: terrain shading when the camera stops, profit of all track at each trip result.

## The rules behind the rows

1. **A pointer move asks an index near the pointer, or the few selected ids.** `nodesNear`, `edgesNear`, `CellLevels`. Rows 1-4, 6-10, 18.
2. **What the page keeps from the world is patched from `worldDiff`; a piece by its id is `edgeOf`.** No new Map of all track after an
   edit. Rows 5, 11-16.
3. **A question gives way to an edit.** A question that takes over about 100 ms carries a stop sign. T-8334.
4. **What is placed over the map is placed at most every `MOVING_PLACE_MS` while the camera moves, and shifted between.** Rows 17, 19.
5. **The sim asks its grid for a box and `CostReader` for a price.** No `0..edge_count()` or whole tally in a preview. Rows 20-23.

The new grids (6, 8, 10, 18) are `CellLevels` or a plain cell map, dropped with the array they were built from.

## The guard

1. `map/pointerWork.test.ts`, in package B: a fake network that counts each point and piece handed out. The same pointer move over
   20 pieces, and with 2,000 more far away, must look at the same number. A few seconds in `test:ts`.
2. `checks/edit-work.mjs` counts per WASM function in its hover steps already. One line fails the run when a hover step calls a function on a
   short list (`tally`, `spread_all`). No extra time. It goes in with package F, since the station preview would fail it today. Check
   first that the names survive in the counted build (a function put inline has none).

I expect well under a minute a task for both; not timed. Neither covers map frames, or the page's work after an edit. A guard for page
signals would need each signal in a test by itself: not worth it now.

## Packages, by gain

| | Package | Gain | Time | Order |
|---|---|---|---|---|
| A | The blueprint's price gives way to a click: **T-8334** | 16.8 of 33.4 s edit waiting becomes about 7-9 s, 20-30% off that wait | 3 h, Opus | now |
| B | Handles and snapping look near the pointer, and the guard: T-8336-plan.md | part of the pointer's 20%; the split isn't recorded | 2-3 h, Sonnet | after T-8328; beside A, E, F |
| C | The hover's other lists: T-8337-plan.md | what T-8310 leaves of the pointer's 20%; measure first | 2-3 h, Sonnet | after T-8310, T-8181 |
| D | After an edit, the page patches what it keeps | by reading, up to tens of ms an edit in one frame | 2-3 h, Sonnet | after B (tools.ts) and the t8183 stack (trackPick.ts); beside A, C, E, F |
| E | What the station and track tools place while the map moves | none known in her play: 17 and 19 need settings the recording doesn't hold | 2 h, Sonnet | after T-8335 is judged; beside all |
| F | The sim's grid for ground, a station preview's price by what it touches, the guard's line | at most 1.0 s of 33.4 s for previews; the ground's share of its 1.4 s isn't known | 2 h, Sonnet | after A (history.rs, money.rs) and the t8183 stack (stations.rs) |
| G | The Stations tab sorts only when its figures change | only with the tab open | 1 h, Sonnet | any time |

A, B and C are worth starting. D to G can wait until a new recording shows them.

- **D** files: game/trackZones.ts, ui/Blueprint.tsx, map/{stationTool,stationSnap,toolDelete,tools,trackPick}.ts. Count: pieces looked at after one
  edit, against `diffStats`. Risk: a patched list drifts; compare it with a full one under `?patch=check`, as endMarkers.ts does.
- **E** files: map/{realStations,cellLegs,toolMarks}.ts. Count: placements per second of moving (at most 10), cells looked at per spot. Risk:
  rings keep their size for up to 100 ms while zooming, as station names do.
- **F** files: sim net/{edit,costs}.rs, world/history.rs, wasm/{stations,money}.rs, checks/edit-work.mjs. Count: `tally` gone from the station hover. Tests:
  extend `ground_tests.rs` (133-136 already covers a block with and without track). Risk: a station's price depends on its neighbours, so
  compare `CostReader`'s answer with the whole tally in the test build, as `commit_with` does.
- **G** file: ui/StationsTab.tsx. Count: sorts per minute with the clock running.

## Not worth doing now

- **What the clock worker works out per state** (`crossover_diamonds_on`, `cable_towers`, `station_islands_list`, `station_stop_joins`,
  `turn_limits`, `other_cost_parts`, `Kept::*`, `phases`, `netForPost` and more): true, but rows, network and money together held her edits
  1.2 s in 16 minutes.
- **Demand worker and client rows**: trip results are 4% of her long frames, and T-8327 holds those files.
- **Small page signals per state** (`stopsOf`, `followStations`, `groupsClosed`, `moneyWorld`, `linesAtBuilt`, `lineFigures`): one pass over 3,304
  stations or 268 lines each, once per 2.8 s.
- **Trains** (`TrainGuard`, `TrainIndex.query`, `trainSound`): her recording drew no trains. Look again with a recording at street zoom.
- **32,000 attractions per placement**: a box test each, already at most ten times a second.
- **Rare tools and open panels** (fare zones, ferry, buildings, cities, diagram, search): nothing in her recording points there.

## Also seen

- T-8310's tree had debug probes in `map/pick.ts` when I read it (`probe8310`, `scan8310`). Look at the final diff.
- A binary file `sim/src/track/wasm/fns.pkl` lies in the source folder (ignored by git).
- `anchors_by_record` (net/stations.rs:629) goes through every station at each step of the turnback walk (net/propose.rs:415, 428): 33% of `busy-stop-hover`, 14% of `busy-waypoint-hover` on `big` (12-29).
  Look at it once T-8370 has landed, as it changes that walk. The cut index (`stops_cut_on`) may serve, but nobody has checked that it gives the same answer there.
