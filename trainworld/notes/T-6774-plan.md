# T-6774 plan: positions stay in world units until the post, so a far pan rebuilds nothing

**Call made mid-build, 12-17 02:25 (orchestrator, answering t6774's question 1):** Yes to both. Step 0 and the repeat on the hosted 3 cores are fine: the stop rule compares with master in the same run on the same cores; note the core count in the table. kAtY: keep its current default and pass WORLD_ANCHOR explicitly at every layout call site; list those sites in your report so the next landings can see which callers still use the default. Question: "Hosted play status shows 3 cores, reload cannot change cores and start is prohibited. I recommend running step 0 and repeat on hosted 3 cores for comparable results. Also kAtY has many unlisted local callers including concurrent agent files so I recommend keeping current default and passing WORLD_ANCHOR explicitly for layout. OK on both?"

**Call made mid-build, 12-17 02:34 (orchestrator, answering t6774's question 2):** Yes: the I5 drawn-gap banner after a pan on her NA save is known on master (landing 3, T-6785, removes its cause). Log it separately in the step 0 table, carry on, and stop only on a new error or banner that master's run doesn't show. Question: "Step 0 on master wait.final timed out at 168 s and reported red invariant I5 drawn gap, found later, the existing issue named in landing 3. play persists that banner on all subsequent calls. I recommend continuing step 0 logging this known master banner separately and stopping on any new errors. Is that the right interpretation of the stop rule?"

**Call made mid-build, 12-17 02:47 (orchestrator, answering t6774's question 3):** Use performance --fix (it's a wait players notice, like T-6764's item). Yes, request the NYC edit_bench in your report; don't run it in the tree. Question: "Changelog has no map area. I would use performance --fix for the exact planned sentence, or schematic for map. Which should I use? Also CLAUDE.md assigns the one NYC edit_bench to the orchestrator builder, so I plan to request that in report unless directed otherwise."

Rewritten 12-17 as the anchor-free model, the coordinator's call after the Neon check (notes/T-6774-check.md). Written
against master aa9115ecf from notes/T-6766-diagnosis-2026-12-16.md, her diagnostics (30) and the code. Read-only; nothing
was run. Paths are under `trainworld/app/src/` unless they start with `trainworld/`. Builder for every landing: Astra
(gpt-6.3-astra). No earlier plan or landing under another id (ARCHIVE.md, git log since 12-10: only T-6773 and T-1170).

## Why the move costs 11 s today
- T-1170's `shiftNetCache` (map/network.ts) moves stroke pieces, then drops `side`, `loop`, `bandIn`, `plans`, `stArr`,
  `oneWay`, `turnStrokes` and `last`. With no `side`, the build has no `diff`, so splits, band rows, bands, plans, slots,
  every line's strokes and the station arrays all run whole.
- The slots compare points by bytes (ribbonSlots.ts `sameStrokes`), and points at a new anchor never match.
- Every layout cache keys on local-unit arrays, which an anchor move replaces. That one fact is why the shift has to
  repair them.
- Her file: rows took 0.62 s of the 10.7 s task (51.51-52.13). Every 8th move (`SHIFTS_EXACT`) and any move over 2^22
  local units also lay everything exactly.

## Model and invariant
- **Invariant: no position the network build keeps depends on the draw anchor.**
  - Positions are world units, in float64: the local units of one fixed `WORLD_ANCHOR = makeAnchor(0, 0, 0)` in geo.ts,
    which is `(toMerc01 - 0.5) * EARTH_C`. So y = 0 is the equator, where k = 1.
  - Check gap 1, kept: with mercator (0, 0) as the origin, y = 0 would be at 85°N with k about 11.6, and `kAtY(y)`
    measures from the current draw anchor. Every `kAtY` on build points passes the anchor of those points:
    `WORLD_ANCHOR` for world units, and `at` where clockPost.ts reads local units. Its default becomes `WORLD_ANCHOR`.
    - The calls: corridors.ts:234, :1008; lineBands.ts:533, :1151; ribbonSlots.ts:306, :411, :509, :548;
      networkEdges.ts:193, :212, :226; clockPost.ts:91.
    - The equator-centred tests (corridors.test.ts, ribbonSlots.test.ts) keep working unchanged.
  - The anchor is subtracted, and positions rounded to float32, only where they are posted.
  - So an anchor move changes nothing the build keeps. It is a post of the kept network at the new anchor, exact, with
    no shift, no lie and no exact rebuild every 8th move.
- **Store once:** the worker already keeps the float64 sources: `edgeMerc`, `lineMerc`, `railMerc`, and the sim's
  `lineRails` buffers. They become the only positions it keeps. The float32 copies at the anchor (`edgeDrawn`, `railDrawn`,
  `lineRailsDrawn`) go, and with them `shiftNetCache`, `shiftKept`, `shiftBeside`, `SHIFTS_EXACT`, `SHIFT_REACH`,
  `anchorMoves`, `shiftFrom`/`shiftWas` and `forgetDrawn`.
- **The type does the audit.** Point inputs change from `Float32Array` to `Float64Array`. The typecheck then names every
  function that took float32 points, and each is fixed by reading float64 or by subtracting at a writer. A float32 array
  that holds world units is the one slip to look for (1-2 m steps), so each landing greps its files for
  `new Float32Array` fed from points.
- **Why not stay with the shift:** it repairs derived state in one place for every cache, and its float32 lie and exact
  rebuilds stay forever (the check's section 6). This model deletes all of that.
- **Track rules:** 0 rows added, 0 removed.

## Landings (one task each, in order)
1. **T-6774: A far pan keeps line layout and redraws only positions.** Layout reads world units, outputs are laid again.
2. **(new) Track drawing stays in world units until it is posted.** Track strokes, edge points and ramps are kept.
3. **(new) Line drawing and train samples stay in world units.** Line strokes, samples and the far-join skip go.
4. **(new) A far pan posts the network without rebuilding anything.** Stations, marks and buildings go anchor-free.

Each is about 75-90 min. Landing 1 removes the layout work, which is the part step 0 must show is most of the 11 s.

---

## Landing 1 (T-6774): A far pan keeps line layout and redraws only positions
Context: on her North America save a far pan works out the whole network's layout again, about 11 s, because layout
caches key on anchor-bound points.

**Step 0 (gate), before any change, in the worker's tree:**
- **Setup:** her save `artifacts/trainworld/scratch/t6766/fetched/trainsworld-north-america-day-792.save`, with
  `play.mjs start ... --cores 4` and then `wait.final()`. The worker's own Vite is a DEV build, so states carry `timing`.
- **Temporary laps:** the anchor handler empties `cs.timing` first (a fix that stays); time `shiftNetCache` (`shift`);
  log the trips' `timing`.
- **Probe in scratch.** It wraps `tw.client.arrive` as edit_bench.mjs does: `state` gives `msg.timing` and `msg.state.ms`,
  `trips` gives `msg.timing`.
  - At zoom 16, make 8 jumps between New York and [-98.124, 38.432]. Moves 1-7 are shifted; the 8th is exact.
  - Log each move's state: `s*`, `shift`, `n.*`, `b.*`, `strokes`, `post`, and its trips.
  - Then, with no pan, draw one segment and log its state and its `edited` `queued`.
  - Then jump once more and draw at once. Log `queued` and `behind:anchor`.
- **Table in notes/T-6774.md:** split each lap into *layout* or *output*.
  - Layout: `n.pre.counts+splits`, `n.lines.bandRows`/`bands`/`plans`/`slots` and the `b.*` under them.
  - Output: the stroke, station, speed and mark laps, `strokes`, `post`, `sSamples`, the trips.
- **Stop rule (master's figures, same run):** after landing 1 a move costs about the output laps of master's exact
  (8th) move, plus the rows. If that is not below master's shifted move, stop. Re-laying outputs would cost more than the
  layout saves. Report the table and propose landing 2 first. Nothing is built.

**Changes:**
- **workers/clockMain.ts:**
  - `edgeMerc`, `railMerc` and the line rail rows are held in world units (float64).
  - A new `worldToLocal(w, stride, width)` subtracts `anchorShift(WORLD_ANCHOR, anchor())`, and makes the float32
    copies from world arrays.
  - Check gap 3, kept: `localOf` stays as it is for the run samples (`lineMerc`, `backDrawn.merc`, `readRun`, `bendsOf`),
    which stay in mercator 0..1 until landing 3. `drawnLine` and `drawnBack` are unchanged.
  - The build's layout inputs are the world arrays. Their identity survives an anchor move.
  - The float32 copies stay this landing, for the output writers only: `edgeDrawn`, `railDrawn`, `lineRailsDrawn`, still
    re-read at a move.
- **workers/clockPost.ts** (check gap 2, kept): `diagramFrame` and `diagramGraphs` read `edgeMerc` as world units, through
  the same conversion back to mercator. `besideSamples`'s call (:91) passes its anchor to `kAtY` (gap 1).
- **workers/railPolylines.ts `lineRailsOf`:** gives world-unit rows and strokes (check gap 2: `rows[i].pts` and
  `strokes[i].pts` both), and the float32 copy beside them for outputs.
- **map/network.ts:**
  - `shiftNetCache` is deleted.
  - `NetCache` records the anchor version its outputs were laid at. When it differs, `networkStepsFrom` drops only the
    output caches: edge and line stroke pieces, samples, speeds, `stArr`, `turnStrokes`, `oneWay`, `bldBoxes`, `last`, and
    the loop's `edgePts`/`edgeDraw`/`ramps`.
  - Layout caches stay: `side`, splits, `bandIn`, `plans`, `slots`, bands, counts, ways, `edgeLines`/`edgeRows`.
  - Dropping is fail-safe: any cache found holding local units is dropped too.
  - Check gap 5, kept: an edge piece made again only for the new anchor must not count as changed.
    - Today `buildEdges` puts every remade edge in `fresh` (networkEdges.ts:603), and `buildLines` marks each line on a
      `fresh` edge `touched` (networkLines.ts:925-931). That would defeat `lineKept`, `bandIn` and `plans` on every move.
    - So `buildEdges` returns two sets: edges whose row or world points changed (layout-dirty, which feeds `touched` and
      the bands' `changed`) and edges remade only because the anchor moved (output only).
- **map/networkEdges.ts:**
  - `side.input` holds the world arrays, so `edgeDiff` finds nothing after a move.
  - `LoopKept` splits its layout part (splits, split state, `splitEdge`, `trackOrder`) from its output part.
  - `NodeEnds.xy` leaves `side` (check gap 1). It becomes the stations' own output, keyed with them.
- **map/networkLines.ts `buildLines`:**
  - `rowOffsets`/`offset`, `planOf` and the band rows read world points: `SlotStroke.drawn` from world rows, strokes or
    `lpts`.
  - `lineKept` keeps its rails-key test in a layout cache, so dropping a line's strokes doesn't drop its layout.
  - Stroke laying (`addAlong`, `rowStrokes`) still reads the float32 copies.
- **map/lineBands.ts `lineBands`, map/corridors.ts, map/ribbonSlots.ts `ribbonSlots`:** take world points; `shiftKept`
  and `shiftBeside` are deleted.
  - Gap 5's second half, kept: the bands (networkLines.ts:1008, `rails: edgesSeen`) and ribbonSlots' `railOffAt`/
    `railProfile` read `pts` and `rails` through `SlotRails`. Edge entries carry world `wpts`/`wlpts`/`wrails`: the
    stable source arrays, or float64 made from them. `SlotRails` hands layout those, and stroke writers keep the
    float32 `pts`/`lpts`/`rails`.
  - Check gap 4, kept: point parameters in layout take a `Pts = Float32Array | Float64Array` alias, not
    `Float64Array` alone. The callers that pass float32 points keep working: clockPost.ts:91, checks/diagram-saves.mjs:78,
    corridors.test.ts:19, ribbonSlots.test.ts:29, and checks/station-geometry.mjs:122 (`edgeParts` into
    `networkFromState`). Each still gets a typecheck error where code stores points into a float32 array.
- **map/networkStations.ts `buildStations`:** `nodeLocal` is its own, keyed with the station arrays.
- **workers/clock.worker.ts `MESSAGE_HANDLERS.anchor`:**
  - Sets the anchor, then `posted.net = null` and `sendState()`.
  - No shift, so `SHIFTS_EXACT`, `anchorMoves`, the check-mode exclusion, `shiftFrom` and `shiftWas` go.
  - Check gap 4, kept: the move's state is built in the anchor message itself, so no shift is ever pending.
    `goesAheadRule`'s `hasShift` (clockFollowUpOrder.ts:141, :149-150) is deleted, along with its source at
    clockFollowUp.ts:195 and the `shiftFrom` test at clockFollowUp.ts:96. checks/t5495-clock-msg-table.mjs drops
    `hasShift` from `baseEnv` (:212) and its two asserts (:220, :239); `!hasPostedNet` already covers the move.
  - Round 1's gaps 3 and 4 no longer apply: nothing is shifted, and `?patch=check` compares exact builds as it does after
    edits.
- **trainworld/docs/world.md** "What follows the anchor": rewritten for the model. Layout is in world units; outputs are
  laid at the anchor until landing 4 [T-6774].

**Readers, from a search (owner in bold):**
- `shiftNetCache`, **network.ts**:155, called at clockMain.ts:1008.
- `shiftKept`, **lineBands.ts**:249, called at network.ts:202.
- `shiftBeside`, **corridors.ts**:204, called at lineBands.ts:252.
- `SHIFTS_EXACT`, **clockMain.ts**:901, read at clock.worker.ts:1153.
- `mainState.shiftFrom`/`shiftWas`/`anchorMoves`, **clockMain.ts**:571-573: clock.worker.ts:1153-1158; clockFollowUp.ts:96,
  :195 (`hasShift`); clockMain.ts:171, :928 (`rowsCanGo`), :997, :1007-1010.
- `edgeMerc`, **clockMain.ts**:77: :178, :375-398; clockPost.ts:43, :122.
- `railMerc`, **clockMain.ts**:81: :152, :480-515.
- `localOf`, **clockMain.ts**:141: :387, :416, :436, :477 (`planeToLocal`), :515.
- `planeToLocal`: clock.worker.ts:1114; clockPatch.ts:94 (the edit's word, built at the anchor, carries `MapPatch.anchor`;
  unchanged); clockMain.ts:556.
- `lineRailsOf`, **railPolylines.ts**:138, called at clockMain.ts:556.
- `cache.side`/`cache.loop`/`bandIn`/`plans`, **network.ts**:157-158, :197-198, :242-264, :305-313.
- Loop fields are also read at networkEdges.ts:560, :713-728, networkLines.ts:991 and networkStations.ts:423-425.
- `lineKept`, `bandIn` and `plans`: networkLines.ts:978, :995, :1107. `SlotStroke.drawn` is written at networkLines.ts:1089
  and :1099 and read at ribbonSlots.ts:93, :478, :502.
- `nodeLocal`, **networkStations.ts**:396, read at :440, :714 and networkMarks.ts:156-472.
- `NodeEnds.xy`, networkEdges.ts:330-339.

**Done:**
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- One changelog item, area map, `--fix`: "Edits right after a long pan on a big map no longer wait for the map's layout".
- The step 0 probe again on the new build, in the same session:
  - every move, the 8th included, below master's shifted move;
  - the edit after the pan `queued` below master's;
  - what is left against the no-pan edit is reported.
- One load with `?patch=check` and two moves: no check error.

**Leaves:** every move lays all outputs again at the new anchor (strokes, stations, marks, samples) and posts whole.
The rows still re-read the float32 copies (0.62 s in her file). There is no float32 lie, and no exact rebuild every 8th or
far move.

**Estimate:** about 90 min (25 of them step 0); about 25 if step 0 stops it. The check's fixes add about 15 min of
edits and leave it at the limit. If the run is long, the safe boundary is after the world inputs and `kAtY` anchors,
before the output anchor key.

```
trainworld/app/src/map/geo.ts#WORLD_ANCHOR#kAtY
trainworld/app/src/workers/clockMain.ts#worldToLocal#drawnLists#railLists#lineLists#forget#stateSteps#mainState#SHIFTS_EXACT
trainworld/app/src/workers/clockPost.ts#diagramFrame#diagramGraphs#besideSamples
trainworld/app/src/workers/clockFollowUp.ts#goesAhead#followSteps
trainworld/app/src/workers/clockFollowUpOrder.ts#goesAheadRule
trainworld/checks/t5495-clock-msg-table.mjs
trainworld/app/src/workers/railPolylines.ts#lineRailsOf
trainworld/app/src/workers/clock.worker.ts#MESSAGE_HANDLERS
trainworld/app/src/map/network.ts#NetCache#newNetCache#shiftNetCache#networkStepsFrom
trainworld/app/src/map/networkEdges.ts#LoopKept#NodeEnds#edgeSide#edgeDiff#buildEdges#SlotRails#railOffAt#railProfile
trainworld/app/src/map/networkLines.ts#buildLines
trainworld/app/src/map/lineBands.ts#lineBands#shiftKept
trainworld/app/src/map/corridors.ts#shiftBeside#besideSamples
trainworld/app/src/map/ribbonSlots.ts#ribbonSlots#sameStrokes
trainworld/app/src/map/networkStations.ts#buildStations
trainworld/docs/world.md
```

## Landing 2: Track drawing stays in world units until it is posted
Context: after T-6774 a far pan still lays every track stroke again, because track pieces are kept in local units.
- **map/trackStrokes.ts:** `StrokeBuilder` and `TrackStrokes` keep positions in world units (float64). `strokesOfPieces`
  and the `StrokeSender` (clockPost.ts `netForPost`) subtract the anchor while writing the posted float32.
- **map/networkEdges.ts `buildEdges`:** edge entries keep only world `pts`, `lpts`, `more` and rails; ramps are world too.
  `netForPost` makes the posted `edgePts`/`edgeDraw` at the anchor.
- **map/network.ts:** edge and speed pieces leave the dropped-at-a-move list. `postTrackAhead` converts its pieces at
  the post too.
- **workers/clockMain.ts:** `edgeDrawn` and `railDrawn` are deleted. Their `NotedMap` change tracking moves to the world
  map, so the post still names the changed edges.
- **Measure:** worker memory rises by the float64 positions. The orchestrator asks for one `perf_bench` NYC run (the
  "Loading, memory" row) and reports it against master. If her call is that the rise matters, the fallback is float32
  relative to each edge's first point, with the post adding the origin.
- **Leaves:** line strokes, samples, stations and marks are laid again at each move. **About 75-90 min.**
```
trainworld/app/src/map/trackStrokes.ts#StrokeBuilder#strokesOfPieces
trainworld/app/src/map/networkEdges.ts#buildEdges#EdgeEntry
trainworld/app/src/map/network.ts#networkStepsFrom
trainworld/app/src/workers/clockPost.ts#netForPost#StrokeSender
trainworld/app/src/workers/clockMain.ts#edgeDrawn#drawnLists#railLists#postTrackAhead
```

## Landing 3: Line drawing and train samples stay in world units
Context: after landing 2 a far pan still lays every line stroke and the train samples again.
- **map/networkLines.ts:** stroke laying (`addAlong`, `rowStrokes`, `linePoints`, `windowPoints`) reads world rows.
  Line pieces keep world strokes, and the post subtracts the anchor.
- **workers/clockMain.ts:** `lineRailsDrawn`, `lineRailsAt` and `lineDrawn` are deleted. `tablesForRuns` keeps samples
  in world units, and the post writes the `samples` field at the anchor.
- **map/drawnJoins.ts:** reads world points. Its skip of far endpoints goes, and `SHIFT_REACH` goes with it. This also
  ends the false "I5 drawn gap, found later" banner after a pan (T-6773's note).
- **Leaves:** stations, marks, buildings and facilities are laid again at each move. **About 75-90 min.**
```
trainworld/app/src/map/networkLines.ts#buildLines#rowStrokes#addAlong
trainworld/app/src/map/network.ts#SHIFT_REACH
trainworld/app/src/map/drawnJoins.ts#*
trainworld/app/src/workers/clockMain.ts#lineLists#lineDrawn#tablesForRuns#layRuns#drawnLines
trainworld/app/src/workers/clockPost.ts#netForPost
```

## Landing 4: A far pan posts the network without rebuilding anything
Context: after landing 3 a far pan still lays the stations, marks and buildings again before it posts.
- **map/networkStations.ts, map/networkMarks.ts, map/buildingNet.ts, map/facilityPlace.ts:**
  - station boxes and arrays, turn strokes, links and lots, chevrons and crossing marks, building boxes and waiting
    rooms keep world units;
  - `nodeLocal` becomes world (`toLocal` at mercator 0);
  - the post subtracts the anchor.
- **map/network.ts:** the anchor version on `NetCache` and the dropped-at-a-move list are deleted. Nothing the build
  keeps has an anchor any more.
- **workers/clock.worker.ts `MESSAGE_HANDLERS.anchor`:** sets the anchor and posts the kept network whole at it
  (`netForPost` with no build). Step 0's laps show whether the trips need sending again; they are sample indices.
- **trainworld/docs/world.md:** the final form of "What follows the anchor".
- **Leaves:** a move costs a whole post and the page's take of it (454 ms in her file). **About 75-90 min.**
```
trainworld/app/src/map/networkStations.ts#buildStations#stationBoxes
trainworld/app/src/map/networkMarks.ts#buildMarks#buildOneWayTrack
trainworld/app/src/map/buildingNet.ts#*
trainworld/app/src/map/facilityPlace.ts#*
trainworld/app/src/map/network.ts#NetCache#networkStepsFrom
trainworld/app/src/workers/clock.worker.ts#MESSAGE_HANDLERS
trainworld/app/src/workers/clockPost.ts#netForPost
trainworld/docs/world.md
```

---

## Deletes (across the four)
- `shiftNetCache`, `shiftKept`, `shiftBeside`, `SHIFTS_EXACT`, `anchorMoves`, `shiftFrom`/`shiftWas` (landing 1).
- `edgeDrawn`, `railDrawn` (landing 2).
- `lineRailsDrawn`, `lineRailsAt`, `lineDrawn`, `SHIFT_REACH` and drawnJoins' far skip (landing 3).
- `forgetDrawn` and `drawnAllMoved`'s anchor use (landing 3, when no copy is left).
- The output anchor key (landing 4).

## What the player will see
On a big save, track, stations and clicks placed right after a long pan show up about as fast as without the pan.
Today they wait about 11 s on her North America save. The few-centimetre offset T-1170 allowed on moved strokes goes too.
No new player text. Nothing else changes.

## Not asked for
Nothing.

## Edit time and derived state
- **Edit time ok.** No scan is added to any edit or preview. The post's subtraction is linear in what it posts, which it
  already copies.
- **Derived state:** none at the end. Landings 1-3 keep float32 copies for writers not yet moved; each is re-read from
  the world source and deleted by landing 3.

## Goals
- P1 ("The wait after an edit grows with what the edit touches, not with the size of the save") is made more true at
  each landing. Nothing is refused or rolled back.
- Memory is not a goal, but landings 2-4 raise the worker's memory, measured in landing 2 and her call (see landing 2).

VERDICT: simplest. In this model no position the build keeps has an anchor. Landings 1-3 keep float32 copies only until
their writers move, and landing 4 removes the last of them.
