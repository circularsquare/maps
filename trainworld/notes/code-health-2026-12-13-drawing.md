# Code health 2026-12-13: drawing

First review of this area (the 11-28 run skipped it for the track rework). Metrics: the "## drawing" section of
`artifacts/trainworld/scratch/orchestrator/code-health-metrics-2026-12-13.txt` (since 11-28: 229 files, 90,198 lines,
355 commits, 35 fix commits, 114 functions of 100+ lines). Read-only: counting, git log, rg. Nothing built or run.
Paths under `trainworld/`.

Left out on purpose:
- **Line slots and bands** (`map/networkLines.ts`, `lineBands.ts`, `ribbonSlots.ts`, `trafficBands.ts`): rebuilt this
  week by the draw redesign (L1-L4 landed, T-6238 today) and still open as T-6269. Look again next run.
- **The schematic** (`app/src/diagram/`, `sim/src/diagram.rs`) is under her schematic freeze of 12-06 (an open-source
  contributor is on schematic water; TASKS.md T-2511, T-2498, T-3453). Findings 1, 2 and 8 are written now and wait for
  the freeze to end.

Checked and not findings: the station box CPU/GPU twins (`stationGeometry.ts` StationShape and `boxHalfPx`, the CPU side
of STATION_VS for picking: needed while picking is on the CPU); the culled draws' whole-buffer fallback
(`stationCull.ts`/`trainCull.ts` return -1 when most is visible, by design); `ferry/route.ts` (ferry sea routing has no
sim twin); the train position rule (T-6350 already put guard, cull, pick and sound on one `tripDrawn`).

## 1. The schematic's solvers exist twice, in JavaScript and in Rust (P2, after the schematic freeze)

**What.** T-2589 (12-01, commits a8957e282, 11131e9ce, 83469a042) moved the schematic's heavy loops to WASM
(`sim/src/diagram.rs`, +4,188 lines) and kept every JavaScript original beside it, picked at run time by a module-level
setter: `sheetLines.ts` (`jsCarrySolver` and its multigrid CG, `mulEdge` to `pcg9`, about 260 lines; six grid steps in
`sheetMap`, each `if (gridWasm) ... else <JS>`, about 200), `sheetThin.ts` (`thinPass`, `smoothEdges`, `skeleton`, about
270), `sheet.ts` `rubberSheet` (`galerkin`, `pcg`, `tighten`, `assemble`, each `if (P.wasm) ... else <JS>`, about 230),
`lsqr.ts` (about 80), `layout.ts` separation sweeps (`settle`, about 60), `waterReal.ts` `chamfer` (about 40). The JS
copies still run in play for grids under 4,096 cells (`N >= 4096` thresholds), under `?perfOff=carryWasm`, and if the
WASM fails to load (but the game needs the same track WASM to run at all).

**Cost.** Every rule change is made twice and kept bit-identical by hand: T-3872 (6a9e007a8, 12-06) changed the
corner-water and majority-clean rules in both `sheetLines.ts` and `diagram.rs`. No check compares the two any more
(none of `checks/` installs both), so a fix that reaches only one copy goes unseen, and which copy runs depends on the
grid's size. `rubberSheet` (1,290 lines) is the area's longest function partly because of its JS solver.

**Fix, one landing.** Delete the JS twins and the size thresholds; WASM always. Drop the setters, `carryWasm.ts`'s
`typeof ... === "function"` probes and `perfOff("carryWasm")`. A WASM load failure shows the schematic's existing error.
The three checks that already install `wasmCarrySolver` (t2580, t3358, t3364) install the whole bundle; t2405 loads it
too. Optional in the same landing: one generic export per grid step instead of the U8/U16 pairs (12 pairs in
`carryWasm.ts`, 7 `D instanceof Uint8Array ?` forks in `sheetLines.ts`).

**Lines removed:** about 1,100. **Size:** about 120 minutes. **P2.**

## 2. The schematic's pre-sheet "blocks stage" is unreachable (P2, after the schematic freeze)

**What.** `layout.ts` `layoutDiagram` runs the blocks stage only when `blocks.active && !o.sheet`. Its one caller,
`sheetLines.ts:189`, always passes `sheet` (T-2567's rubber sheet places the cities instead), so `skip` is always
undefined. Dead with it: the `skip` branches in `layoutDiagram` (lines 1951-1958, 1973-1985, 1992-2011, 2017-2026) and
`lsq`'s `skip` parameter; in `blocks.ts` `placeBlocks` (126 lines), `crowded`, `tiedBlocks`, `heldPairs`, `samePairs`,
`blockHops`; `LastPlaces.blocks`; `LAYOUT_R2` (unused) and the distortion dial's non-zero settings (`dialled` is only
called with 0; `LAYOUT`/`DISTORT` only reach the t2405 check). `findBlocks` and `finishBlocks` stay (city names read the
blocks' boxes and fits).

**Cost.** About 240 lines an agent reads as live layout logic in a 2,114-line file; any change to A, B or the crossings'
terms has to reason about a block mode that never runs.

**Fix, one landing.** Delete the above; `layoutDiagram` takes the sheet options as required. t2405-diagram-hidden.mjs
calls `layoutDiagram` without a sheet: switch it to `sheetLayout` or retire that part.

**Lines removed:** about 240. **Size:** about 50 minutes. **P2.**

## 3. Bus, ferry and building drawing tools: one interface written three times, dispatched by if-chains (P3)

**What.** `map/busDraw.ts` (1,437) and `map/ferryDraw.ts` (1,356) carry the same route-as-loop logic with `pts`/`legs`
renamed `ports`/`ways`: `endIndex`, `closed`, `joinAt`, `looped`, `isSeam`, `rightAction` (word for word; ferry's says
"as the bus tool's"), `rightClick`, `openAt`, `loopBack`, `closeLoop`, `back`, `key`, `tap`, `confirm`, `touchBack`,
`touchState`, `touchPoint`, `cancelDrag`, `endDrag`. With `buildingDraw.ts` they share an unwritten interface (`clear`,
`move`, `click`, `tap`, `key`, `confirm`, `touchBack`, `touchState`, `touchPoint`, `place`), which `tools.ts`
(lines 190-194, 507-509, 564-566, 581-583, 627-629) and `toolTouch.ts` (61-63, 121-123, 147) reach through
`if (t === "bus") ... if (t === "ferry") ... if (t === "building")` chains.

**Cost.** 01e0b7161 (12-07, the double click fix) had to edit busDraw, ferryDraw, buildingDraw and trackDraw
separately; T-2899 and T-3118 added loops to bus and ferry as two copies. The copies have drifted: ferry's Esc does not
cancel a drag first and ferry has no undo/redo (bus has both). Keep that behaviour in the fold; whether ferry should
get them is a separate question.

**Fix, one landing.** A `DrawTool` interface and a `drawTools` map by tool name replace the chains; a small
`LoopRoute<P, L>` (points, legs, head, the loop queries and `openAt`/`loopBack`/`closeLoop` rotations) is used by both
bus and ferry, each passing its own leg maker. Coordinate with T-6453 (ferry port row x), which calls into ferryDraw.

**Lines removed:** about 170. **Size:** about 80 minutes. **P3.**

## 4. Four GPU "gather" classes repeat the same buffer code (P3)

**What.** `map/stationCull.ts` `StationGather` (146 lines), `PlatGather` (134), `BridgeGather` (117) and
`map/trainCull.ts` `TrainGather` (about 80) each declare their own buffers, the same local `bind` helper for instanced
attributes, the same power-of-two `grow` with staging arrays, and the same last-key/last-version skip. Only the
attribute list and the copy loop differ. `rendererStrokes.ts` has a third `attrib` helper.

**Cost.** A change to how gathered buffers grow or rebind (context loss, a new attribute) is made four times; adding the
next culled kind means a fifth copy.

**Fix, one landing.** One `InstanceGather` taking a list of buffer specs (attributes, floats per instance) and a fill
callback; the four become specs plus their copy loops. Same output: the gather order is unchanged.

**Lines removed:** about 150. **Size:** about 60 minutes. **P3.**

## 5. The train guard's two time holds each write their own reservation loop (P3)

**What.** `map/trainGuard.ts` `holdAtConflicts` (207 lines) and `holdOnSingles` (113) both register each candidate's
time over a shared place, split them into `grants` and `asks`, push an ask's start past every conflicting grant,
drop a train held past `LAG_MAX` (one inline, the other through `capLag`), then apply the extra lag
(`lag[i] += extra`, `gapped`, `tauOf`, `cs`) in the same four lines. They differ only in what conflicts (crossing
routes with tram priority, against opposite ways with no passing on single track). `update` (252 lines) holds the
gap hold and the clamp as a third copy of the lag apply.

**Cost.** 36b2a84b3 (12-12, trains showing and hiding between frames) had to add "a floor at every hold" in each hold
separately (+115 lines in this file); the next hold rule meets the same three places.

**Fix, one landing.** A `reserve(regs, conflicts, after)` helper owning grants, asks, the push, the `LAG_MAX` drop and
the lag apply; each hold passes its conflict test. No behaviour change: the holds stay as they are.

**Lines removed:** about 90. **Size:** about 70 minutes. **P3.**

## 6. Drawing switches that no check uses keep a second path alive (P3)

**What.** 23 of the drawing area's 25 `perfOff` names are named by no live check or tool (metrics file, "perfOff
switches"). Most are one-line "skip a part to time the rest" switches and cost nothing. The ones that keep a second
code path are speedups long landed: `strokeCache`, `strokeCull`, `strokeLod`, `strokeGather`, `trainCull`,
`stationCull`, `keepGl` (about 20 branches in `renderer.ts`, `rendererStrokes.ts`, `rendererTrains.ts`,
`trainSlots.ts`), `overviewCache`, `msaa`, `muteThin` (and `carryWasm`, finding 1). With `stationCull` off, selection
and crowd changes rewrite the whole buffers eagerly (`rendererDraw.ts` 557-563, 1323-1335), a second buffer-sync path.

**Cost.** Each is a renderer field and a branch an agent must keep working in both states with nothing testing the
off state; `keepGl` sits in every patch path of the renderer.

**Fix, one landing.** Delete those switches and their off branches; keep the "skip a part" timing switches (`labels`,
`overlay`, `markers`, `marks`, `moving`, `shadow`, `hover`, `stillThrottle`, `roads`, `zoneZoom`) and the display
rules with checks (`bays`, `bandGap`). Ask the orchestrator first whether any is wanted for timing; the procedure says
the brief lists switches meant to stay and this one listed none. The cull fallbacks stay (they are not the switch).

**Lines removed:** about 80. **Size:** about 45 minutes. **P3.**

## 7. Track colour by display mode is written twice in GLSL, its uniforms uploaded twice (P3)

**What.** The colour a track takes in the Level, Speed, Profit and Direction displays, blueprint lightening included,
is worked out in `rendererShaders.ts` STROKE_VS (about lines 481-525) and again in `oneWayMarks.ts` VS (485-505, four
copies of the blueprint mix line), with the level ramp a third time in `gradeMarks.ts` (155). The uniforms behind it
(`u_level_colours`, `u_profit*`, `u_bp_off_rail`, `u_bp_off_fade`, ...) are set in `rendererDraw.ts` (150-203) and
again in `oneWayMarks.ts` (593-690).

**Cost.** A new display or a colour rule change (T-6169's per-fragment profit, T-6137's direction looks) has to be
matched in the chevrons by hand, or a track's chevrons show a different colour from the track.

**Fix, one landing.** One GLSL `trackModeRgb(...)` in rendererShaders used by both shaders, and one `setTrackPaint(gl,
u, paint)` setter. Bus arrows (`busLayer.ts` ARROW_VS) have a different chevron shape on purpose; leave them.

**Lines removed:** about 60. **Size:** about 45 minutes. **P3.**

## 8. Two schematic folds planned on 12-09 and never filed (P3, after the schematic freeze)

**What.** `notes/T-5647-plan.md` ("Gaps, each with an owner") named two folds "after the freeze (new task)"; neither is
in TASKS.md, 4 days on. (a) `diagram/riverRoute.ts` builds its own `hopPoly` and `cumOf`, copies of `thin.ts`
`drawnHops` and `cumOf`. (b) `diagram/view.ts` `zoneFrame` (line 250) refits a ground frame from the stations'
longitude and latitude, with a copy in `checks/diagram-saves.mjs`, though the graph stores the exact frame that
`nearestNode` already uses.

**Fix, one landing.** riverRoute takes `drawnHops` and one `cumOf`; the frame is read from the graph, the refit and its
check copy deleted.

**Lines removed:** about 60. **Size:** about 45 minutes. **P3.**

## 9. `startCommuterView` is one 1,126-line closure (P3)

**What.** `map/commuterView.ts` `startCommuterView` holds the commuters worker's lifecycle (lines 199-350), the nearby
bubbles effect (350-492, 140 lines on its own), the purpose split (604-670), box and click selection (737-1055) and
the pick panel's data (1074-1300) in one scope sharing about 20 `let`s. The area's other giant bodies are
`rubberSheet` (1,290; finding 1 takes about 230 out), `startDiagramView` (796, under the freeze), `stationsPass`
(`rendererDraw.ts`, 495) and `buildStations` (`networkStations.ts`, 459).

**Cost.** No read holds it; any change to selection means paging through worker plumbing.

**Fix, one landing.** Move the worker lifecycle and the selection into their own modules with an explicit shared
state object; the effects stay in `startCommuterView`. Few lines go; the gain is reading size.

**Lines removed:** about 30. **Size:** about 90 minutes. **P3.**

## Total

About 1,980 production lines, about 605 agent minutes across 9 landings (findings 1, 2 and 8, about 1,400 lines and
215 minutes, wait for the schematic freeze to end).

## For the procedure next time

- The brief should say which areas are frozen (the schematic since 12-06), not only which a branch will rewrite.
- `code_health.py` could flag "JS and WASM twins" directly: a module-level `set...Wasm`/`set...Solver` setter with a JS
  body behind it. Finding 1 was the largest and needed reading to see.

## Neon's check

Checked against master `13489b6d8` (2026-12-13).

1. **Keep** (after freeze): `jsCarrySolver`, `setGridWasm` and the 6 `if (gridWasm)` U8/U16 forks in `sheetLines.ts`, `layout.ts:1056`, `lsqr.ts:35` and `perfOff("carryWasm")` (`view.ts:773`) are all still live.
2. **Keep** (after freeze): `layoutDiagram`'s only app caller (`sheetLines.ts:189`) always passes `sheet`, leaving `placeBlocks` (`blocks.ts:315`), `LAYOUT_R2` (`layout.ts:53`) and non-zero `dialled` unreachable outside `checks/t2405-diagram-hidden.mjs:82-84`.
3. **Keep** (after T-6446): `busDraw.ts`, `ferryDraw.ts` and `buildingDraw.ts` still duplicate the tool interface behind `if (t === ...)` chains in `tools.ts` and `toolTouch.ts`, and `rightAction`/`closeLoop` etc. are still copied between `busDraw.ts` and `ferryDraw.ts`.
4. **Change**: `StationGather`, `PlatGather` and `BridgeGather` (`stationCull.ts:425-824`) repeat the same multi-buffer VAO/grow/version-skip code, while `TrainGather` (`trainCull.ts:396-474`) has no version skips and adds a fixed 1-instance `selVao`; fold the 3 in `stationCull.ts` and share only the dynamic buffer/attrib helper with `TrainGather`, keeping `selVao` separate.
5. **Change**: `holdAtConflicts` (`trainGuard.ts:1250-1370`) and `holdOnSingles` (`:1380-1488`) diverge too much for one `reserve()` (3-pass `mustWait`, tram priority, `CONFLICT_WAIT_MAX` let-through, `capLag` vs single-pass `SINGLE_AFTER_S`, same-way non-passing, `gapped[i]`, direct `LAG_MAX` drop); over-abstracting would hurt readability — only fold the 4-line lag-apply helper when touching the file.
6. **Keep** (pending orchestrator sign-off on timing switches): verified in `perfFlags.ts`, `renderer.ts` and `checks/` that `strokeCache`, `keepGl`, `strokeCull`, `strokeLod`, `strokeGather`, `trainCull`, `stationCull`, `overviewCache`, `msaa`, and `muteThin` are used by no live check (`checks/` only uses `bandGap` and `bays` in drawing).
7. **Keep — picked as first landing**: verified `levelRgb` is written 3 times (`rendererShaders.ts:481-483`, `oneWayMarks.ts:489-491`, `gradeMarks.ts:153-155`), `SPEED_BLEND` twice, blueprint lightening 5 times (`rendererShaders.ts:99` + 4 copies in `oneWayMarks.ts:487-500`), and the 10 track-paint uniforms uploaded twice (`rendererDraw.ts:149-203` and `oneWayMarks.ts:668-684`, also recomputing `headingTable`/`rgbf` per redraw). Best cost-to-benefit with zero overlap on running tasks.
8. **Change** (minor, after freeze): `riverRoute.ts` still copies `cumOf` (`:132`) and `hopPoly` (`:413`) and `view.ts:250` still has `zoneFrame`, but `checks/diagram-saves.mjs` has no `zoneFrame` copy (only `riverRoute.ts` and `view.ts` change).
9. **Keep**: verified `commuterView.ts:191-1316` is one closure with ~20 shared `let`s; higher churn for fewer lines removed (~30), so lower priority than findings 7, 4 and 6.
10. **Added (P3, fold with finding 4)**: `StationIndex.query` (`stationCull.ts:284-301`) and `TrainIndex.updateCamera` (`trainCull.ts:226-242`) duplicate the same 40-float `LocalCamera` (`m`, `globe`, `plane`, `at`) equality check and copy loop into `camKey` (~25 lines, ~15 min alongside finding 4).
