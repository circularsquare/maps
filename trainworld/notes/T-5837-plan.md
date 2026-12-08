I couldn't save the plan to a file because Write is turned off in this session, so the plan is below. I only read code and ran nothing. Line numbers are from today's master, after T-5836 (aa247e269).

# T-5837 plan: the page reads every track position from the sim's rails (sweep items 1-7)

## Simplest model and invariant
- **Model:** the page keeps each piece's tracks only as the sim's rails (`rail_polylines`), stored once per piece in slot order.
  - The slot comes from the slot the sim already sends in each rail row (polylines.rs:197, :200).
  - Everything that needs a track position reads those rails: drawing, picking, snap reach, station faces and spans, and track order across a place.
  - Track that isn't a live piece yet (previews, the move plan) gets its rails from the sim's trial network, as the route preview already does (`preview_route_pieces`, draw.rs:680).
- **Invariant:** every track position the page draws, picks or measures is a point on a rail the sim sent.
  - At the end, app/ has no function that moves a centre line sideways: `shifted`, `parallelTracks`, `offsetLaneLine`, `slotOffsets` and `platformPush` are all deleted.
  - That means the typecheck enforces the invariant, and no new gate is needed (her 15:38).
- **Causes, confirmed by reading:**
  - **Built track** falls back to `parallelTracks` when the rail count differs (networkEdges.ts:607).
    - `rail_polylines` sends every track of every live piece (polylines.rs:192-201), so this branch only runs for a busway (centre line anyway) or on a bug, which today draws in the wrong place with no warning.
  - **`slotLines`** (trackStrokes.ts:598-608) makes up rails in two cases:
    - Plain pieces, and pieces just changed by an edit, have no `edgeDraw` (clickMap.ts:126-135 deletes it), so they fall back to `parallelTracks`.
    - A double drawn as one stroke is rebuilt with `offsetLaneLine` from a middle line that `railPoints` averaged from the sim's own two rails (networkEdges.ts:221-233). The page throws the rails away and then rebuilds them.
  - **Slot order** is worked out from base offsets (`slotOrder(offsetsOf(e))`, trackStrokes.ts:482; trackSnap.ts:503), although the sim sends the slot.
  - **Snap reach** is padded by base offsets plus `spreadMost` (`outerTracks`, trackSnap.ts:516-531; lineTool.ts:109). It misses eases and leads, which is T-5836's leftover.
  - **Station faces, wedge insets and spans** use `slotOffsets` plus a TypeScript copy of the station push (networkStations.ts:580, :671; trackStrokes.ts:425, :542-571; stationTool.ts:493-497).
    - The sim already sends each track's offset at the station centre: `off_at_s` in each platform-way row (polylines.rs:406, :446), and `PICK_COL.off` in pick rows.
  - **`placeTracks`** uses straight end-to-end midpoints plus base offsets (oneTrack.ts:55-69).
  - **The move plan** draws through `strokesFromRows` and `waysThrough` (movePlan.ts:289, :312).
  - **Previews** of 3 or more tracks, or of a double not at 4 m, use `parallelTracks` (trackStrokes.ts:274, reached from edgeEdit.ts:65, ghostLocal.ts:169, `previewStrokes` :296 and stationFree.ts:110).
  - **Pieces drawn before the network arrives** go through `addPiece` (trackStrokes.ts:684-692; pending.ts:392; aheadShow.ts:38).
  - **Guess, not confirmed:** the edge-edit, free-station and local-ghost previews don't yet have a trial network that lays rails. Step 1 of landing d checks this.

## What the player will see
Track, the track tool's ring, station boxes and their platform faces all sit on the track as drawn. That includes eased leads, tracks pushed apart at stations, and pieces just edited before the map catches up. Most of this already looks right, so the changes are small:
- A station box on eased track (where a 12 m double meets a 4 m one) has its faces on the tracks as drawn.
- Previews of 3 or more tracks follow the eases they will be built with.
- The track tool finds a lead drawn far from its piece's middle.

Plain track looks the same as now.

## Landings
The total is about 440 minutes, so this splits into five tasks.

**T-5837a: built track, one copy of each rail.** Opus, about 100 min.
- `EdgeRails` carries the sim's slot order (`railsByPiece`, railPolylines.ts:27-38).
- `DrawnEdge` becomes `{ rails (in slot order), lane }` for every piece with more than one track or with a rail off its centre line.
- networkEdges.ts `piece()` takes only `railsGiven.tracks`, with a dev `console.error` when they are missing.
- `slotLines` returns those rails, or `[pts]` for a plain single.
- railHit's one-stroke middle becomes the cached mean of the two rails.
- The worker's edit patch carries the rails of the pieces it changes (`rail_polylines_of` on those few ids). clickMap.ts `rebuild` swaps them in where it now deletes `edgeDraw`.
- toolDelete.ts:484 reads `rails[slot]`. `trackEndPts` and `looseAt` read the sim's slot.
- Deleted: the :607 fallback, `offsetLaneLine`, the `parallelTracks` branch in `slotLines`, and `slotOrder` over offsets.

**T-5837b: snap reach from the drawn rails.** Sonnet, about 50 min.
- The snapIndex.ts grid (`segsOf`, `layEdges`) also lays each piece's drawn rails, under the piece's id.
- The reach becomes `edgePx + laneOffPx`.
- The node pad is the largest distance from a node to a drawn rail end, worked out once per network beside the grid.
- Deleted: `outerTracks` and `spreadMost` (trackSnap.ts, lineTool.ts:109, tools.ts:411).

**T-5837c: stations read the sim's per-track offsets.** Opus, about 110 min. Lands after T-5827.
- Sim: platform-way rows gain a slot column (PLAT_STRIDE goes from 4 to 5).
  - Readers that change with it: `platform_ends_in`, `platformWayLine` (stationGeometry.ts:182), `platformWayLocal` (clock.worker.ts:1153), and polylines_tests.
- `platformLines.of` (platformLines.ts:155, :200) keeps the per-slot `off_at_s` it reads and throws away today. It goes into a new `ClockNode.slotOffs`.
- Node stations (no anchor) take each slot's offset from the rail ends (`trackEndPts`).
- Every caller of `stationSpans` passes `slotOffs` instead: networkStations.ts:445, :580, :671, :713; stationAhead.ts:59; stationTool.ts:724; movePlan.ts:331.
- `pickSpans` uses only the pick rows' `off`. `lateralKey` becomes the slot that `railHit` returns.
- Deleted: `slotOffsets`, `platformPush`, `anchorAt`, `isWideNarrowEdge`.

**T-5837d: track order across a place, and previews.** Opus, about 90 min.
- `placeTracks` measures each track across from its rail's point nearest the reference piece's middle.
  - Readers: trackHover.ts:367, TrackPicture.tsx:47, TrackInspector.tsx:116.
- The edge-edit, free-station and local-ghost answers get per-track rails from a trial, as `preview_route_pieces` does.
- pending.ts and aheadShow.ts read the rails that landing a puts in the patch.
- Step 1 checks the guess above. If a preview has no trial network, that preview becomes its own task.

**T-5837e: the move plan from the sim.** Opus, about 90 min.
- `move_plan_rows` gains each planned piece's rails, and each planned anchor's platform way, from a trial with the plan applied.
- movePlan.ts:245-289 and :312 draw from them.
- Then `shifted`, `parallelTracks` and `addPiece`'s offset branch are deleted.

## File overlap with T-5827 and T-5833
- a, b, d and e share no file with T-5827.
- c shares stationTool.ts, stationGeometry.ts and clock.worker.ts with T-5827, so c lands after it.
- T-5833 shares these files, but different functions in them:
  - polylines.rs (c and e)
  - railPolylines.ts, clockMain.ts and protocolState.ts (a, against T-5833 L2)
  - networkEdges.ts (a, against T-5833 L3 deleting `railOffAt` and `centreOffsetWalker`)
- Each of those needs only a rebase.
- My suggestion: run a and then b alongside T-5827, then c. Run d and e after T-5833 L3.

## Edit time and derived state
- **Per edit:** landing a adds a rail read for the few pieces in the patch. Landing b lays those same pieces into the grid it already updates. Neither adds work over the whole world.
- **On load:** every double now sends its two rails, about 2-4 MB more on NYC (a guess). Landing a's `perf_bench` run decides.
  - If it comes out more than 5 MB over the last publish, stop sending the one-stroke middle line and build it from the two rails on the main thread instead.
- **Per pointer move:** fewer pieces to check, since the outer padding is gone.
- **Derived state:** nothing new.
  - Rails are refreshed through the existing `railStale`/`railReach` (clockMain.ts:481-505).
  - Patch rails live and die with the patch's points.
  - `slotOffs` comes with the station line on every network build.
  - Removed: slot order and reach worked out from offsets, the copy of the station push, and rails rebuilt from a middle line.

## Checks
Budget row: App logic; c and e also add `agent_cargo.py test` for their Rust changes.
- **Done commands:**
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change refactor`
  - the railHit, crossoverPick and stationWidth tests
- **Fixtures:** sim scenes `eased_joint()`, `four_track()` and `node_station()`. Game runs on a new NYC game with the same shapes built the player's way.
- **a:** pick each rail of a station-pushed double right after an edit. Expect the right slot and the ring within 1.5 px.
- **b:** a lead eased 10 m off its centre line is found.
- **c:** each face sits at the sim's `off_at_s` within 1 cm.
- If a case doesn't reproduce in 2 runs, stop and report the shape needed.
- **Benchmarks:** a gets 1 `perf_bench` on NYC (memory); b gets 1 `edit_bench` on NYC.
- **Estimates:** taken from T-5836's planned 90 min and T-5833's medians (sim 45, app logic 18, edit speed 41). I didn't run `agent_tokens.py stats`; please confirm with it.

## Production files, by landing (for the launch's file-overlap check)
- **a:** networkEdges.ts, networkTypes.ts, trackStrokes.ts, railPolylines.ts, clockMain.ts, clockPost.ts, protocolState.ts, clickMap.ts, toolDelete.ts, trackSnap.ts, and the patch builder (probably clockPatch.ts; a guess).
- **b:** snapIndex.ts, trackSnap.ts, lineTool.ts, tools.ts.
- **c:** polylines.rs, polylines_tests.rs, stationGeometry.ts, clock.worker.ts, platformLines.ts, protocolState.ts, networkStations.ts, stationAhead.ts, stationTool.ts, movePlan.ts, trackStrokes.ts, and docs/track-rules.md R37.
- **d:** oneTrack.ts, trackStrokes.ts, edgeEdit.ts, ghostLocal.ts, stationFree.ts, pending.ts, aheadShow.ts, plus the sim preview files.
- **e:** the sim move-plan files and movePlan.ts.

## Not in this task
- Sweep item 8: the sim's own two copies of where a track is (`RailAt::off_at` and `track_off_at`). It should be filed as a sim task.
- Trains' `laneShiftM`: already noted in T-5836 to file.

## Player text
No new in-game strings. One changelog item, for landing b: "The track tool finds track eased away from its piece's middle." (`--fix`, track drawing).

Nothing here needs Anita's decision. Default: no look changes, built as five tasks a to e.

VERDICT: simplest - PASS (on the edge: b's node reach pad is worked out once per network, not stored by the sim)
edit time ok - PASS
derived state: none - PASS
visible: as asked, plus station faces on eased track sit on their tracks
gaps: the preview-trial guess (d step 1); the memory estimate for sending both rails of every double (a's perf_bench)

Benchmark runs: 0. Game check minutes: 0.
