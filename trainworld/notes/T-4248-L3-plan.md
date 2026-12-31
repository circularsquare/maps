# T-4248 landing 3: the schematic over 180

Read 12-31 against master 4ee4ba6b1 (landings 1 and 2 are in: 6a1cddf4c, 46d2a941f). **A** = `trainworld/app/src/`.
Figures marked * come from a script that calls master's own functions, `artifacts/trainworld/scratch/t4248l3/today.test.ts`.
No game was run. Replaces point 4 of `T-4248-plan-4.md` and the schematic hunks of the old commit `e12e1d1bd`
(`runOn`, `ranOn`, `besideRegion`, `goesOver`, `busFrame`, `nearBox`): none of those come in. One rule does their work.

## What a player sees today
1. **A ferry over 180 with no train line near it: broken.** Its region is measured from longitude 0, so its two ports lie at
   the far ends of a sheet as wide as the world.
   - A 20 km ferry off Taveuni (Fiji) is laid out 38,349 km wide*. Napier to the Chathams 29,364 km, Anadyr to Nome 16,373 km,
     Yokohama to Seattle 21,746 km*.
   - Before it draws anything it asks for the water of every zone in that band of latitude: 1,251 zones for the Taveuni
     ferry, 474 for Anadyr to Nome, 3,869 for Yokohama to Seattle*. This happens with the water button off too.
   - Its box overlaps every other bus or ferry network at that latitude that has no trains near, and they become one region:
     with a bus in Brazil and one in Cairns, all three share one sheet*.
2. **A ferry over 180 from a place with trains: wrong.** It is drawn thin into that place's drawing, and past 180 its points lie
   a world away: the far port 38,343 km west where it is 20 km east*. The line leaves the drawing on the wrong side.
3. **Trains on both sides of 180, close together (Taveuni): mild and rare.** Two regions where the same tracks at longitude 0
   are one, and the eastern one is placed to the left of the western one*. Nothing is lost or slow.
4. **Small ones, same cause:** opening the schematic with the map just across 180 centers on the wrong station; a chosen city
   across 180 is never offered as a neighbor; a line cut at 180 by chosen cities gets its stub the wrong way.

Provideniya to Nome is right today: Provideniya is at 173 W, so that ferry never crosses 180.

Rare by place, but the first case isn't mild. Landing 2 made these ferries buildable, so it is worth one landing.

## The rule
**Every place in a region's drawing is held on the side of the world nearest that region's middle, and the middle is that of
the narrowest stretch of longitude that holds the region.**

- **One place decides:** the clock worker, when it writes a region's `origin`. Everything after reads `origin`.
- **The helper is landing 1's:** a round anchor (`makeAnchor(..., round = true)`) already holds a place the short way round from
  itself, for `toLocal`, `toLngLat` and `worldToLocal`. `worldsEast` does the same for a mercator x, `lonNear` for degrees.
  No second one is written.
- **New: only the middle.** `lonMiddle` in `frame.ts`, beside `lonNear`: where the longitudes span 180 degrees or less, the plain
  middle, as now; else the middle of what is left after the widest gap between them.
- **One exception, thin lines.** A ferry can be longer than half the world (New York to Yokohama by Suez, right today), so a thin
  line's points each lie the short way from the one before, and the whole line sits where its stop in the region is.
- **Why nothing simpler works:** a round anchor alone still needs a right middle (the plain one for Fiji is 0). Taking the plain
  middle and flipping "if it goes over 180" needs a flag beside the origin, which is what the old branch had.

**Track rules:** no row added, removed or changed. **Goals:** none less true; no refusal added.

## Steps
1. `frame.ts`: `lonMiddle` (new).
2. `regions.ts`
   - `graphAnchor(g)` (new): the round anchor at a graph's origin. It replaces the six `makeAnchor(g.origin...)`.
   - `regionGroups` returns each region's nodes and its box in degrees, held about its middle; the box may run past 180.
     `overlap` becomes `boxesMeet`; `joined` first moves the second box to the first one's side. `km` already goes the short way.
   - `placeParts`: a region's middle is the mean of its nodes held near its origin, then brought back into the world map.
3. `busGraph.ts`
   - `stopNear(stop, box)` (new): the padded box test through `boxHolds`. It replaces the three copies.
   - `routeVertex` (new): a stop's nearest route point, by `lonGap`. It replaces three copies (two here, one in `cut.ts`).
   - `lineBeside` (new): a thin line's route and stops in mercator, by the exception above. The run uses `worldsEast` from the
     point before; a stop takes the copy nearest the middle of the run; then the whole line moves by whole worlds, so that the stop
     that put it in the region (a station of the region before a stop in its box) is nearest the region's middle.
   - `mergeBuses`: only `graphAnchor`. Buses can't cross 180, so its points need nothing more.
4. `cut.ts` `busRuns`: `routeVertex`, and `lonGap` for the way a cut line goes on.
5. `clockPost.ts`
   - `diagramFrame` takes the region's middle, or none for the first graph of the whole network, which stays as it is. Each piece
     is measured on that middle's side by its first point (a piece never crosses 180). The anchor is always round. The cache key
     needs no `round`, since no plain anchor is left.
   - `diagramGraphs`: both sets of region boxes come from `regionGroups`. The test for other track near the region uses
     `worldsEast` about the box's middle. Exported for the test (the file loads in one, tried).
   - `frameOf` for bus and ferry regions: the box of the stops as now, held about their `lonMiddle`; where the stops span more
     than 180 degrees the middle is taken from the routes' points, so the Suez ferry keeps its side. The first graph of all lone
     lines keeps its plain frame. With one region it is used as built, unless the stops span more than 180 degrees: then built again.
6. `view.ts`: `nearestNode`, `zoneFrame`, `ghostsOf` and `back` use `graphAnchor`. `zoneFrame` holds each station near the
   origin, so the frame and box run past 180 with the region. `ghostsOf` measures by `lonGap`. `thinInputs` uses `stopNear` and
   `lineBeside`; `mergeBusesIntoGraphs` uses `stopNear`.
7. `diagram.worker.ts`: what comes from outside the graph is put on the frame's side once, on the way in. Masks in `onSheet`, by
   their `lon`; each outline ring in `shapesOf`, whole, by its first point; towns in `cities`. So `waterReal.ts` and `sheet.ts`,
   five places that subtract longitudes, don't change.
8. `docs/ui-diagram.md`, "Regions": the rule in one sentence under "Which stations are one region". "Placing" stays: regions are
   still placed as on the world map, cut at 180.

## Readers
| What | Readers on master | Owner after |
|---|---|---|
| `origin` through `makeAnchor` | regions.ts:26, busGraph.ts:130, view.ts:164, 256, 571, 1135 | `graphAnchor` |
| `regionGroups` | clockPost.ts:82, 133 | `regions.ts` |
| `nodeLngLat` (stays -180 to 180) | regions.ts:48, 126, 177, clockPost.ts:87, 120 (both go), view.ts:445 | `regions.ts` |
| the padded box test | busGraph.ts:30 (called at clockPost.ts:125), view.ts:391, 464 | `stopNear` |
| nearest route point | busGraph.ts:60, 178, cut.ts:181 | `routeVertex` |
| `frame` and `box` from `zoneFrame` | view.ts:397-398, 699, 802, 805-806, 896, 1048; diagram.worker.ts:79, 90, 99, 144, 262 | `zoneFrame` |
| `frame` against mask longitudes | waterReal.ts:105, 148, 163-164, sheet.ts:517 | `onSheet`, before they read |

`zonesTouching` takes a box past 180 already (landing 1), and `cameraOrder` goes the short way. `sheetLines.ts`, `thin.ts`, `draw.ts`,
`names.ts` and `borders.ts` only see the graph's own metres.

## Away from 180
- **Same drawing.** `worldsEast` is 0, `lonNear` and `lonGap` change nothing and `lonMiddle` is the plain middle. A round anchor gave the
  same bits as a plain one for 300,000 places*, but for longitude exactly -180, which one names 180.
- **As fast.** Added: a rounding per piece and region, per thin line point and per outline ring. The sort in `lonMiddle` runs only for
  a region wider than half the world. No scan inside a loop, no cache skipped. The graph is made only while the schematic is
  open, so edits with the map up cost the same. Over 180 it gets faster: the zones asked for are the ones near.
- **Derived state:** none new. **Saves:** nothing.

## What the player will see
A ferry over 180 is drawn as it would be anywhere else, its ports as near each other as they are, and the schematic of Fiji
opens without loading a band round the world. From a place with trains the ferry leaves on the right side. Trains on both sides of
180 within 500 km (and 1,200 km in all) share one drawing, west on the left. Everyone else sees no change. No new strings.

Changelog, area `schematic`, a fix: "fixed ferries across 180° longitude stretching round the world in the schematic".

**Not asked for:** nothing built. Two regions with trains of their own, on either side of 180 and too far apart to share a
drawing (New Zealand and the Chathams, 700 km), stay placed as on the world map: the Chathams to the left. That is the rule
for all regions today ("Tokyo east of New York"). Moving the cut would swap places in other players' drawings.

**Left:** a zone whose own outline crosses 180 comes with T-8241; none exists today. A route longer than once round the world.

## Deletes
The six anchors made from `origin`, two of the three box tests, two of the three nearest-point loops, and the two box loops in
`diagramGraphs`. Nothing old is kept beside the new. The tree `.tw-trees/t4248` isn't needed after this landing.

## Tests
No expected result on master changes. All in `ferry/over180.test.ts`, which already lays the same ferries at 0 and at 180 (its
first line also cites `docs/ui-diagram.md "Regions"`):
- Bus and ferry regions: at 180 the same regions, node places and hop tracks as at 0, within 1 m. On master the width is
  38,349 km against 20 km.
- `diagramGraphs` with track on both sides of 180: one region, its nodes in the same order west to east as at 0 (master: two).
- `lineBeside`: a ferry from a region at 179.9 goes east by its true length; a line wholly across 180 from its region is moved
  whole; New York to Yokohama by Suez comes out as given, from either end's region.
- `maskPixel` over a mask handed on by the worker's step reads the same water with the frame at 179.9 and at -179.9. Put that step
  in a function the test can import, in `waterReal.ts` beside `maskPixel` (`masksBeside`, new); the worker file starts a worker.
- `lonMiddle`: Fiji gives 180, New York with Yokohama's Suez route gives 33, a narrow set gives the plain middle to the bit.

`thin.test.ts` and `graph.test.ts` pass unchanged.

## Proof and commands
`npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/ferry/over180.test.ts` (then `thin.test.ts`,
`graph.test.ts` in `src/diagram/`); `node trainworld/checks/gates.mjs`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
before the game run.

**One game run**, `play.mjs`, `--cores 1`. Taveuni to an island across 180 by ferry, no trains: press M, picture. Add a short train line
at the west port: picture, the ferry leaves to the right. Then the typical save: `twDiagram`'s `regions`, `complexes`, `pieces` and
`box()` equal master's to the last digit. If they differ, stop and report. Benchmarks: none.

## T-8529
Marks for rubber-tired and monorail lines touch `graph.ts` (`DiagramMiddle`, `diagramGraph`), `draw.ts` and `regionSig` in
`regions.ts`. This landing touches other functions of `regions.ts` and leaves the first two alone. **T-4248 goes first:** T-8529 waits
for Anita. If she answers sooner, either order works. No agent tree has work in progress in these files.

## Estimate
About 60 minutes for one builder: code 30, tests 15, game run 15. A guess from the size (landing 2 added 167 lines; this is
about 120 with tests); `landings.jsonl` holds no minutes. Builder: Claude on Opus as a `tw-builder`, medium effort; Neon
reviews. Astra could build it too. Riskiest: `frameOf` and `lineBeside`, for routes over half the world long; the Suez case guards both.

## Production files
- `trainworld/app/src/game/frame.ts#lonMiddle` (new function)
- `trainworld/app/src/diagram/regions.ts#graphAnchor#nodeLngLat#joined#overlap#regionGroups#placeParts` (`graphAnchor` new)
- `trainworld/app/src/diagram/busGraph.ts#stopNear#routeVertex#lineBeside#stopsIn#busGraph#mergeBuses` (first three new)
- `trainworld/app/src/diagram/cut.ts#busRuns`
- `trainworld/app/src/diagram/waterReal.ts#masksBeside` (new function)
- `trainworld/app/src/diagram/view.ts#nearestNode#zoneFrame#thinInputs#mergeBusesIntoGraphs#ghostsOf#startDiagramView`
- `trainworld/app/src/workers/clockPost.ts#diagramFrame#diagramGraphs`
- `trainworld/app/src/workers/diagram.worker.ts#shapesOf#cities#onSheet`
- `trainworld/app/src/ferry/over180.test.ts#*`
- `trainworld/docs/ui-diagram.md`

## After the check (this wins over the steps)
1. `mergeBusesIntoGraphs` (`view.ts`) builds `boxes[gi]` from longitudes held near the region: `lonNear(lng[i], g.origin[0])`, as `zoneFrame` does. With plain ones a region of trains on both sides of 180 gets a box as wide as the world, and "Redraw with buses" takes in every bus stop at that latitude.
2. `all`, the first graph of lone bus and ferry lines in `clockPost.ts`, uses a round anchor too.
3. The typical save's drawing against master (`regions`, `complexes`, `pieces`, `box()`) is compared by the orchestrator at the landing. The worker gives its tree's figures in the report.

VERDICT: simplest
