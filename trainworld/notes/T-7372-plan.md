# T-7372 plan: trains, clicks, hover, arrows and culling follow the stored line places

## Fixes from its check (notes/T-7372-check.md), these win over the text below

- **T-7425 after its review, 12-22:** with a place table `topSeg` runs neither `bandBounds` nor `bandAt`; its reach is `placeReach` times `bandPx` plus the most a stored rail offset can be (16 m). A pick still takes 2.5-3 ms at zoom 15, so before T-7302 turns the switch on, store a largest reach per grid cell (review answer 4).

- **Landing A is T-7372, landing B is T-7425.** T-7372 starts after T-7421; T-7374 waits on T-7425.
- **Texture reads per train sample:** until T-7373 the game's `line_places_of` returns one made-up place for every row, so all rows "move". Read the share of moving rows from the real table instead (`wasm/bundles.rs` `line_places`, T-7398 and T-7421). If that can't be done simply, leave this check to T-7373 and say so.
- **Landing B's `oneWayMarks.test.ts`** starts with a comment naming `docs/code-map.md "Map, rendering and strokes"`, or the gates refuse it.
- **Landing B keeps** `oneWayMarks.ts`'s old `lineShiftPx` and `loneW = lineWidthEased(...)` expressions word for word (bandConstants.test.ts reads them).
- `tripAt` with band arguments has 13 callers, 9 of them in checks.

Written 12-22 from master and tree t7398. Nothing was run, and I can't write files, so the plan is only in this message. App paths are under `trainworld/app/src/` unless given whole.

## Know first
- **The old way of placing trains and clicks can't be deleted here.** Players use it until T-7302 turns the switch on. This task deletes what it can and lists what T-7302 then removes.
- **Split in two.** All of it is about 140 min, over your limit.
  - **T-7372 (A):** trains, train culling, the follow camera.
  - **New task (B), after A:** clicks, hover, one-way arrows, line culling, edits shown ahead.
  - T-7374 then waits on B.
- **Start A after T-7421, not T-7398.** T-7421 also edits `linePlace.ts`. TASKS.md says `{after:T-7398}`.
  - From T-7398 I need its rule that every point of a drawn line has a stored row, and that meeting ends store the same place.
  - From T-7421 I need only its final `placeAt`.
- **Goal Lines 4, "Trains are always drawn on the track they run on", gets less true close in** once the switch goes on. T-7302's plan already says so. She said yes to building it on 12-21; turning it on still asks her.
  - The version that keeps the goal leaves trains on their rails, off their own line.
- **Plan files T-7373 to T-7376 named in TASKS.md don't exist in notes/.**

## Simplest model
**Invariant: a line's drawn place is its stroke point plus `placeAt(row, zoom on screen)` times the line width. Trains, clicks, hovers, arrows and culling read that and nothing else.**
- **One source on the renderer:** `place` gives the network's table, the zoom last drawn and one line width in map units. It is null with the switch off, in overlays, and in Traffic until T-7374.
- **Moves are stored as east and south**, so return runs and loops need no sign.
- **A train sample stores which two rows it lies between, how far along, and how far its stroke is from its track.**
  - Drawn point = its rail + the move. Its sideways offset goes from its own rail to the stroke by the stored share: `mix(side, off, share)`.
  - The share matters. A double drawn as one stroke closes to one ribbon in a bundle. Adding only the move would leave trains about 2 m either side of it.
- **Why nothing simpler works:** storing a finished place per train sample is a second copy to keep in step with every edit.
- **Track rules:** 0 rows added, 0 removed, 0 reworded. R39 is reworded in T-7302.

## Changes, landing A
1. **`map/linePlace.ts`**
   - `placeOffset` takes the local direction and the width as arguments, so strokes, trains and arrows share it.
   - `PLACE_GLSL` reads the swap zoom only between 15 and 17.2.
   - New `placeReach(table, zoom)`: the largest stored move at the keys in play. It scans a table once, then only rows an edit appended.
2. **`map/bandConstants.ts#sampleOnStroke`**: on a stroke with places it writes slot 0 and only the distance to the stroke. `sampleCurve` stays as it is.
3. **`map/networkLines.ts`**: `makeSamples` and `alikeSamples` treat a line with places as they treat one with slots. Today trains get no move at all with the switch on.
4. **`map/rendererTrains.ts#curveTable#trainNames`**: with places, one texel per sample (row, row, share along) and no bend tail. A row with no move and no share gets no reference.
5. **`map/rendererShaders.ts#TRAIN_VS`**: `laneSample`, `laneAt` and `shiftAt` get the place branch. Centre, back and front each use it, so a train turns with its line. The old `lineShiftPx` call stays word for word (bandConstants.test.ts:296).
6. **`map/rendererDraw.ts#trainsPass#strokeUniforms`**: binds the place texture on unit 15 and stores the zoom.
   - By my count TRAIN_VS goes from 15 vertex textures to 16, exactly WebGL2's guaranteed limit. If it is over, stop and report.
   - Bind it with the switch off too: a whole-number texture sampler sharing a unit with a float one is a draw error.
7. **`map/renderer.ts`**: new `place` and `trainLook`. `bandReach` returns `placeReach` times the line width when `place` is set, so train culling and train clicks follow without edits.
8. **`map/networkEval.ts#tripAt#pointAt#bandAt`**: one `look` argument replaces the four band arguments.
9. **`map/cameraFollow.ts#whereIs`** passes `trainLook` only when `place` is set. Today it follows the rail, which would leave a followed train up to about 50 px off centre.

## Changes, landing B
1. **`map/pick.ts#topSeg`**: moves each segment end by its place before the box test. Parted halves close by 1 minus the share, and the width comes from the share. Hover and `linesAt` go through it, so `trackHover.ts` needs no edit.
2. **`map/oneWayMarks.ts#OneWayChevrons#VS`**: an arrow carries its segment's two rows. Position is `placeAt` between them, width from the share. Set its place texture unit at `init`, because track arrows use the same program.
3. **`map/rendererStrokes.ts#pickStrokes`**: for lines, the 48 px culling margin grows by the reach. Moves go up to 51 px, so a line could vanish at the screen's edge.
4. **`map/lineAhead.ts#aheadStrokes#pick#joinStrokes`** and **`map/renderer.ts#buildAhead`**: strokes shown ahead keep their places. `joinStrokes` shifts one shared table, places or bends.
5. **`map/rendererDraw.ts#strokeDraws`**: `u_places` is on for any line set that has places, each binding its own table.

## Each reader, before and after
| Reader | Now | After | Goes in T-7302 |
|---|---|---|---|
| Trains, drawn | slot, metres, bends | rows of its stroke | `trainBandGLSL`, bend tail, `curveRefs` |
| Trains, clicked or followed | `bandAt`, `lineShiftPx` | same rows, in `tripAt` | `bandAt` in networkEval, band fields of `look` |
| Line clicks, hover | `bandAt`, rail offset, axis | `placeAt` at both ends | that branch of `topSeg`, `bandBounds` |
| One-way arrows | slot, metres, ramps | `placeAt` | 12 curve numbers per arrow |
| Culling | `bandBounds`; fixed 48 px | `placeReach` | `trafficReach` |
| Edits ahead | bends only | own places | bends half of `joinStrokes` |

## Readers, from a search
| Thing | Readers | Owner |
|---|---|---|
| `tripAt` | pick.ts:511; cameraFollow.ts:36; main.ts:1113; networkTips.ts:78 and TrainInspector.tsx:34 (distance only, unchanged); curvedTerminus.test.ts:203 | networkEval.ts |
| `tripAt` in checks, passing band arguments | t1799-bands.mjs:133; t1965-follow.mjs:163, 192; t2980-terminus.mjs:109, 193, 262; t3264-overlaps.mjs:110; t4075-on-track.mjs:104; t4153-net.mjs:276 | same |
| `tripAt` in checks, no band arguments | t1071:151; t1965:76, 105, 109; t2018:88; t2233:118, 121, 239 | unchanged |
| `bandReach` | rendererDraw.ts:1015; pick.ts:501 | renderer.ts:255 |
| `sampleBand` | networkEval.ts:230; rendererTrains.ts:67, 208; renderer.ts:251; network.ts:308, 380; clockPost.ts:149, 209; t3264:129 | networkLines.ts |
| `sampleCurve` | networkEval.ts:292; rendererTrains.ts:66, 150; network.ts:308; clockPost.ts:149, 209 | networkLines.ts |
| `topSeg` with lines | pick.ts:283, 397, 551, 556, 558; trackHover.ts:239, 240 | pick.ts:150 |
| `topSeg` without line places | blueprintBox.ts:221; busLayer.ts:1157, 1167; pick.ts:341, 479, 563; trackHover.ts:339; station-geometry.mjs:210-213 | unchanged |
| `placeOffset` | rendererShaders.ts:549-550 | linePlace.ts |
| `placeAt` | rendererShaders.ts:478-479; drawnJoins.ts:87; linePlace.test.ts:54-74; bandConstants.test.ts:52-53 | linePlace.ts |
| `placeTex` | rendererDraw.ts:202; rendererStrokes.ts:136-141 | rendererStrokes.ts |
| `joinStrokes` | lineAhead.ts:294; strokePost.test.ts:76, 79 | lineAhead.ts |

## Deletes
- **A:** `tripAt`'s four band arguments, at 12 calls (pick, cameraFollow, main, one test, 8 in checks: every row above that passes them), and the direction fixed inside `placeOffset`.
- **B:** the `s0 === rnd.lines` test, and the ahead code that assumed bends.
- **T-7302:** the last column above, plus `lineShiftPx` in trains, clicks and arrows. T-7373 removes the constant test table.

## What the player will see
**Nothing with the switch off**, on 8800 or anywhere. No text, no changelog item.

Once T-7302 turns it on:
- Trains ride inside their line's ribbon, so close in a train can be beside its track or its station's box.
- Trains slide with their line at the zoom where a bundle opens.
- A click or hover picks the line under the pointer, even well off its track.
- Arrows stay on their line and narrow with it.
- The follow camera centres the train as drawn.
- After you delete a line, its neighbours keep their places, leaving a gap until the redraw arrives.

## Not asked for
Nothing.

## Between an edit and its redraw
- The old network stays drawn with its old table. Restyled strokes sit at the same place in their new look. An undo draws the old strokes at their old places.
- Changed line paths aren't drawn ahead (`LINE_PATH_AHEAD` is false).
- Trains and clicks read that same old table. `setNetwork` swaps strokes, table, train samples and arrows in one call, so they always agree. T-7399 changes only how soon that call comes.

## Work counted, edit time, derived state
- **Trains, texture reads per sample** (6 samples per vertex, as now):
  - Alone: 3 now, 2 after.
  - In a bundle: 3 plus one per bend entry now. After, at most 12 from 15 to 17.2 and 10 elsewhere, however many lines.
  - **I can't promise the bundled figure doesn't grow.** The builder counts New York's mean per sample: master's from its samples, the new one from the share of `line_places` rows that move. If the new mean is higher, stop and report both.
- **Hover:** two fixed `placeAt` reads per nearby segment, replacing two band reads with bends. The search radius is the reach at this zoom. T-7373 compares segments looked at with master, since the constant table can't show it.
- **Edits:** only remade lines are sampled again, as now. The reach scan reads appended rows only; `bandBounds` rescans the whole array today. No whole-save work per preview.
- **Derived state:** the train references, as today. `trainNames` already rewrites every line whose strokes changed.

## Tests and done
**What can be tested before T-7373:** the game's constant table shows wiring. It can't show a wrong sign or wrong blending, so the unit tests use hand-made rows that vary along the line.
- **A, `networkEval.test.ts`** (fixture: its network at :116-147, strokes built as in linePlace.test.ts:64-76):
  - A train is on its stroke's drawn point on run 0, a return run and a loop.
  - On a double, it is on its own rail at share 0 and on the stroke at share 1.
  - The shader and `tripAt` agree.
- **A, `linePlace.test.ts`:** `placeReach` is never below any row's move at any zoom, including after rows are appended.
- **B, `crossoverPick.test.ts` and `strokePost.test.ts`:** a click at a stroke's drawn point picks that line and not its neighbour, both ways along. Joined strokes from two tables keep their places.
- **B, new `oneWayMarks.test.ts`:** an arrow sits on its stroke's drawn point.
- If a fixture doesn't reproduce in 2 runs, stop and report the shape needed.
- **Changed expectations approved:** only the `tripAt` call shape in curvedTerminus.test.ts and the checks.

**Commands, each landing, from the tree root:**
- `npm run test:ts --prefix trainworld/app -- src/map/<name>.test.ts` for the files above, plus `bandConstants`, `strokeWidth`, `curvedTerminus`, `drawnJoins`
- `npm run check --prefix trainworld/app`
- **One game run**, New York at Woodside, paused:
  - Switch off: pictures against master as in notes/T-7371.md, with trains and arrows shown. No pixel different.
  - Switch on, `places=1&patch=check&invariants=1`: trains sit on their lines (A); a click on each line at 15 and 17 picks it, and lines hold at the screen's edge (B). The 70 "T-6673 check: crowding" errors are known.
- **Done:** `node trainworld/checks/gates.mjs --change feature`
- **Budget:** "App logic", no benchmarks. I didn't check these commands against `worker_allowlist.py`.

**Later:** real places at Woodside in T-7373, Traffic in T-7374, the full suite with the switch on in T-7376.

## Production files
**A**
- `trainworld/app/src/map/linePlace.ts#placeOffset#PLACE_GLSL#placeReach` (`placeReach` new)
- `trainworld/app/src/map/bandConstants.ts#sampleOnStroke`
- `trainworld/app/src/map/networkLines.ts#makeSamples#alikeSamples`
- `trainworld/app/src/map/rendererTrains.ts#curveTable#trainNames`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS#TRAIN_VS`
- `trainworld/app/src/map/rendererDraw.ts#strokeUniforms#trainsPass`
- `trainworld/app/src/map/renderer.ts#place#trainLook#bandReach` (first two new)
- `trainworld/app/src/map/networkEval.ts#tripAt#pointAt#bandAt`
- `trainworld/app/src/map/pick.ts#pickHere`
- `trainworld/app/src/map/cameraFollow.ts#whereIs`
- `trainworld/app/src/main.ts#checkPrecision`

**B**
- `trainworld/app/src/map/pick.ts#topSeg`
- `trainworld/app/src/map/oneWayMarks.ts#OneWayChevrons#VS`
- `trainworld/app/src/map/rendererStrokes.ts#pickStrokes#strokeBends`
- `trainworld/app/src/map/lineAhead.ts#aheadStrokes#pick#joinStrokes`
- `trainworld/app/src/map/renderer.ts#buildAhead`
- `trainworld/app/src/map/rendererDraw.ts#strokeDraws#strokesPass`

## Estimate
- **A about 75 min, B about 65 min, Opus.**
- T-7369 (+264 lines) took 26 min in its last run and 99 min from launch to landing. T-7371 (+119) took 39 and 47. Both were Astra.

VERDICT: simplest
