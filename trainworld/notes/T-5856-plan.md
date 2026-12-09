Read only; nothing run. Line numbers were re-read on master fae8503d5. Every line this plan cites is unchanged from 7971d37d0, which has T-5837 landing a in (f95109a1f). Paths are under `trainworld/app/src/map/` unless they say otherwise.

# T-5856 plan: snap reach and node picks read the drawn rails (T-5837 landing b, plus T-5843)

## Context
- T-5836 made the track tool measure each nearby piece against its tracks as drawn (`railHit`).
- Which pieces count as "nearby" is still decided from centre lines, padded by a width worked out from offsets (`outerTracks`: base offsets plus `spreadMost`).
  - That width misses anything the offsets don't describe, such as a single eased off its centre line into a lead.
  - So that track is only found near its centre line.
- Three places at nodes still measure something other than what is drawn:
  - The node hit projects the pointer onto the line between the two track ends farthest apart. The empty middle between parted tracks then snaps to the node (Neon finding 2b).
  - The strip joining the fanned slot targets (`stripDist2`) has the same fault.
  - `pickNodeTrack` decides "one track or two" from the sim's rail ends, while the piece beside it decides from the drawn stroke. At a plain 2-to-2 joint between about z14 and z15.6, the node picks a track and the piece doesn't (Neon finding 2a).
- `outerTracks` also feeds the station tool and the line tool's waypoint pick (`viaTrack`), so both have to change with it.
- This revision answers the three gaps in notes/T-5856-check.md:
  - **Station tool reach.** The reach now includes `laneOffPx` and the pad (Step 3). Reading the code for that gap turned up a second hole: the ground between an island's parted tracks is out of reach at high zoom. That is why the pad now covers each rail's whole length.
  - **The grid's record format and what `layEdges` carries over.** This no longer applies. The grid stays centre lines only (see the model), so `Segs`, `segsOf`, `layEdges`' carry-over and `edgesIn.put` are unchanged.
  - **`pickNodeTrack` units.** Step 5 now keeps local end coordinates on `best` and works out the ring with `tk.screen`.

## Simplest model and invariant
- **Model: the snap grid stays the centre lines. Beside it the grid keeps one number, the pad.**
  - The pad is the farthest any of a piece's sim rails (`DrawnEdge.rails`) lies from that piece's centre line, measured from the rails.
  - Every snap query reaches the pad further than the distance its tool accepts.
  - Whether a tool accepts a piece or node is then measured on the candidates' tracks as drawn: `railHit` for the track tool, waypoints and node picks; `slotLines` for the station tool's width; `trackEndPts` for node ends.
- **Invariant:** every point of a sim rail lies within the pad of its piece's centre line. A one-stroke double's two drawn tracks lie within `laneOffPx` of its middle, and the middle lies between its rails.
  - So a query of `(accept px + laneOffPx) * at[2] + pad` (pieces), or `(TRACK_NODE_PX + fan) * at[2] + pad` (nodes), finds everything the tools could accept. That includes the station tool's ground between a piece's outer tracks.
  - No page code works out a track's width from offsets.
- **Nodes follow the same rule as pieces:**
  - The track tool hits a node within `TRACK_NODE_PX` of a drawn track end there. A plain piece's end is the node itself.
  - It also hits the node's centre where a station box is drawn there (`platform > 0`).
  - `pickNodeTrack` asks `railHit`, at the chosen end, whether one track can be told apart there and where the ring sits. So the node and the piece agree by construction.
- **Why not lay the drawn lines in the grid** (the earlier version of this plan, which the check passed in outline):
  - The station tool counts the ground between a piece's outer tracks as the piece (T-4682). Its query has to reach across that ground wherever it lies, so the bound has to cover the whole length of every rail, not just its ends.
  - An island double's tracks are pushed about 3 m out to about 5 m each side (branch_tests.rs:546). The middle of each half of the island is then 2.5 m from both the centre line and the track.
  - Desktop zooms to z22 (mapView.ts:70). At z21 and z22 in New York, 15 px plus `laneOffPx` (2 m on screen) comes up short of 2.5 m. Wider stations with islands come up short at lower zooms.
  - With the bound needed anyway, laid drawn lines would only narrow the track tool's query. They would cost a new record format, an on-centre test per double, a carry-over rule in `layEdges`, and the NYC memory stop. Dropped.
- **Why nothing simpler works:**
  - A constant maximum width is an assumption that fails silently once the sim draws a track further out.
  - A width from offsets misses what the offsets don't describe (today's fault).
  - A per-piece width read at query time would still need a whole-network maximum for the query radius. The pad is that maximum, kept on the grid at the cost of what changed, instead of `outerTracks`' pass over every piece on each edit.
- **On the edge: the pad is a derived maximum.**
  - It is never repaired. A laid grid takes the larger of its old pad and the pads of the pieces laid over it, so between whole builds it can only be too big (a slightly wider query). It is exact again at each whole build.
  - `?patch=check` reports a laid pad below a whole build's.
  - Storing a width per piece in the sim would be a second copy of what the rails already say.

## What the player will see
- The track tool finds track where it is drawn. A single eased away from its piece's middle, where it bends to meet one track of a double, can be picked anywhere along the drawn track, not only near the middle.
- Between two tracks drawn apart at a joint or a track end, the pointer snaps to nothing, as it already does between them along the piece. Pointing at a track end still rings it.
- At a joint between two plain doubles, zoomed out to where a double is one stroke (about z14 to z15.6), the ring sits on the stroke with no track picked, as it does along the double.
- A waypoint on a double is found within 8 px of the track as drawn. In that zoom range that means the stroke, not the sim's rails up to 3 px either side of it.
- The station tool reaches across a piece's full width only where its tracks are actually pushed apart. On a piece pushed apart at its station, the far end no longer reaches as wide as the platforms. On the island itself, the station tool finds the piece at every zoom, as it does today.
- Plain track behaves as before. No new player text.

## Steps
1. **trackStrokes.ts: one owner for how a piece is drawn.**
   - Add `oneStroke(d)` = `!!d && d.rails.length === 2 && d.lane !== 0`.
   - Add `drawnLines(d)`: `[]` when there is no `d`, `[midOf(d)]` when `oneStroke(d)`, else `d.rails`.
   - `railHit` (:647-673) uses both. Drop its redundant `e.tracks === 2` (:650): `rails` holds two lines only when the piece has two tracks (networkEdges.ts:637-644). Its behaviour is unchanged.
   - Delete `spreadMost` (:425-430).
2. **snapIndex.ts: the edge grid keeps the pad.**
   - `EdgeGrid` gets `pad` (local units). `Segs`, `segsOf`, `edgesIn` and `put` are unchanged; the grid lays centre lines only, as now.
   - Add `padOf(centre, d)`: 0 without `d`, else the largest `farOff(rail, centre)` over `d.rails`.
     - `farOff` takes each rail point at share f of the rail's length and measures it against the centre-line point at share f of the centre line's length, walking both lines once from their a ends.
     - A distance to some point of the centre line is never less than the distance to the line, so the result never undershoots. For a rail laid beside its centre line it is close to exact.
   - Whole build (`edgeGridOf` :220): the pad is the largest `padOf(pts, n.edgeDraw?.get(id))` over `n.edgePts`.
   - `layEdges` (:227-237): the pad is `max(g.pad, padOf(...) of each touched id still in n.edgePts)`.
   - `checkEdgeGrid` (:270-285): also prints "T-5856 check: the laid edge grid's pad is below a whole build's" when `g.pad` is below the whole grid's pad.
   - Export `edgePad(n)` = `edgeGridOf(n).pad`.
3. **trackSnap.ts `snap()`, track and station tools.**
   - Delete `wide`, `nodeWide` and `mPx` (:33-38).
   - `laneOff` (:41) becomes `tk.overlay.renderer.laneOffPx` for the track and station tools, 0 for others as now. Its other readers (`doubleIds` :43, `railHit` :136, the loose-double path :107) are track-tool only already.
   - Add `pad = trackTool || station ? edgePad(n) : 0`.
   - The `nearEdges` reach (:54) becomes `laneReach * at[2] + pad`.
     - For the station tool that is `(SNAP_EDGE_PX + laneOffPx) * at[2] + pad`. It covers a plain double's rails at z19 and closer (the check's first gap) and the ground between parted tracks (Step 4).
     - The delete tool and others keep `TRACK_EDGE_PX * at[2]`, as now.
   - The `nearNodes` reach (:53) becomes `(TRACK_NODE_PX + fan) * at[2] + pad`. The node loop measures to `trackEndPts` ends, which lie within the pad, so `laneOffPx` adds nothing there. The station tool has no node pass (:49).
   - Node loop (:57-94), track tool only:
     - `d` starts at the distance to the node's centre when `node.platform > 0`, else at Infinity.
     - Then `d` takes the least screen distance to each `trackEndPts` end of every piece in `edgesAt(...).get(node.id)`.
     - The farthest-pair projection (:67-89) goes. Other tools keep the centre distance as now.
   - Fanned slot targets (:63-66): use the distance to the nearest target, not to the strip joining them. `stripDist2` goes.
     - Targets fanned 20 px apart still overlap within the 12 px node reach.
     - Only targets on tracks drawn more than 24 px apart change: the gap between them becomes open ground.
   - `multiNode` (:120) reads `edgesAt`.
4. **trackSnap.ts, station tool** (:142-171, and `danglingEndSnap` :220-275).
   - Every piece the grid returns has its centre-line `ks`, as now.
   - Find the nearest centre point `eh` over `ks` first, with no `er` bound (`eb` starts at Infinity).
     - Then `outerPx` = how far the farthest of the piece's `slotLines(pts, e)` lies from `eh` (`nearestPoint`), converted to px with `kAtY(fy) / tk.pxPerMetre(fx, fy)`. This is for the station tool only. Other tools keep `outerPx` 0, as now (`wide` was null for them).
     - `bd` and `pastEnd` are worked out as now. A hit with `bd > edgePx` is dropped.
     - `outerPx` is at most the pad, and the query reaches the pad beyond `SNAP_EDGE_PX`, so every point this accepts is among the pieces the grid returns.
   - `danglingEndSnap` drops its `wide` parameter:
     - `maxReach` = `hypot(STATION_END_SNAP_M, edgePad(n) / k + STATION_END_SIDE_M) * k`.
     - `outerM` = how far the farthest `trackEndPts(n, e, node.id)` end lies from the node, in m.
5. **trackSnap.ts nodes.**
   - Rename `nodeWideEdges` (:480-494) to `edgesAt`: every piece by its end nodes, cached on `w.edges` as now, with no filter.
     - Its readers already filter by track count (:322, :404, :414, :442, :672).
     - Only `pickNodeTrack`'s shifted-single branch (:337-352) now also sees plain singles. Their end is the node, so the ring goes on the nearest drawn end, plain or shifted.
   - `pickNodeTrack` (:325-368):
     - `best` also keeps the end's local point: `x: end.x, y: end.y` beside `sx, sy` (:334).
     - After `best`, compute `r = railHit(n.edgePts.get(best.edge.id), best.edge, best.x, best.y, perPx, tk.overlay.renderer.laneOffPx)`, with `perPx = kAtY(hit.ly) / tk.pxPerMetre(hit.lx, hit.ly)`.
     - The ring `dot` = `tk.screen(r.x, r.y)` minus `tk.screen(hit.lx, hit.ly)`, in screen px as now.
     - Without an unconnected end, `r.same` gives `{ dot }` with no pick. This replaces the "next end under 1 px" loop (:359-366).
     - Otherwise the pick stays `best.pick`. `railHit` finds the same slot, since it probes at that track's own end and both count slots from the left.
     - Loose ends still pick by the pointer's side (T-3956).
     - When `railHit` returns null (points under 2, or no scale), keep today's `{ pick, dot: [best.sx - fx, best.sy - fy] }`.
   - Delete `outerTracks` (:520-537) and the `spreadMost` import (:15).
6. **lineTool.ts `viaTrack`** (:104-121).
   - The reach becomes `(TRACK_EDGE_PX + laneOffPx) * at[2] + edgePad(n)`.
   - Each candidate is measured with `railHit(pts, e, at[0], at[1], unit, laneOffPx)` and accepted within `TRACK_EDGE_PX`.
   - The slot is `r.slot`. Where `r.same` (one stroke), it stays the sim rail nearer the pointer, as today, so a waypoint never defaults to the left track.
   - `at` is `nearestOn` along that slot's `slotLines` line, as now.
   - Look the piece up with `edgeById(tk, w)`. Today it is `w.edges.find`, a whole-world scan per candidate on every pointer move.
7. **tools.ts:** drop `outerTracks_`, `outerTracks()` (:410-411), and `outerTracks` from the trackSnap import (:70). Rename `nodeWideEdges_` (:408) to `edgesAt_`.
8. **toolDelete.ts (:483-491):** the three-way branch for the removal ghost becomes `drawnLines(d)`. Each line is cut with `d.lane` when there is one line, else 0 (the same three cases). This folds the second copy of the one-stroke rule.
9. **Docs.**
   - docs/track-rules.md R37: add `app/map/snapIndex.ts` `edgePad` to the Code column.
   - docs/architecture.md :107-109: add one clause saying the edge grid holds centre lines and keeps the pad (the farthest any sim rail lies from its centre line), which a laid grid only raises.
   - notes/T-5856.md: the invariant, why drawn lines are not laid (the island numbers), the NYC pad figures, and the game-run table.

## Readers, from a search (one owner each)
- **`edgesNear`** (owner snapIndex.ts), unchanged in shape:
  - trackSnap.ts:54 and :592 (besideAt, reads `ks`)
  - lineTool.ts:111
  - rendererHidden.ts:128 (`ks`)
  - stationNames.ts:44 (`ks`)
  - toolDelete.ts:112 (`ks`)
  - trackDraw.ts:491 and :511 (whole `pts`)
  - clickMap.ts:139 (warms the grid)
  - The grid still lays centre lines only, so every reader gets what it gets today. Only the reach passed in at trackSnap.ts:54 and lineTool.ts:111 changes.
- **`carryEdgeGrid`** (snapIndex.ts): main.ts:438, clickMap.ts:140. Unchanged; the pad rides on the grid it lays.
- **`edgePad`** (new, snapIndex.ts): `snap()`'s `nearNodes` and `nearEdges`, `danglingEndSnap`, `viaTrack`.
- **`outerTracks`** (deleted): trackSnap.ts:35, :483, :522-537; lineTool.ts:109; tools.ts:70, :410-411. Its result `wide` is read at trackSnap.ts:37, :38, :53, :54, :146, :174, :226, :233, :267.
- **`spreadMost`** (deleted): trackStrokes.ts:426; trackSnap.ts:15, :531. Nothing in checks, docs or tests reads it.
- **`nodeWideEdges`, renamed `edgesAt`** (trackSnap.ts): :55, :120, :322, :404, :409, :441, :672; tools.ts:408.
- **`trackEndPts`** (unchanged): trackSnap.ts:71, :329, :342, :362, :444, :690; tools.ts:409. New reader: `danglingEndSnap`.
- **`railHit`** (trackStrokes.ts): trackSnap.ts:136; railHit.test.ts:18-47. New readers: `pickNodeTrack`, `viaTrack`.
- **The one-stroke rule** (`oneStroke`, `drawnLines`): trackStrokes.ts:650; toolDelete.ts:484 (folded into it).
- **`midOf`**: trackStrokes.ts:605, :650; toolDelete.ts:485. After the change it is read only through `drawnLines`. No new reader.
- **`stripDist2`** (deleted): trackSnap.ts:65, :746.
- **`slotLines`** (unchanged): blueprintBox.ts:305, movePlan.ts:193, stopMarkers.ts:689 and :958, trackPick.ts:107, trackStrokes.ts:662. lineTool.ts:114 goes. New reader: the station tool's width (Step 4).
- **Copies named, not folded** (per-node piece indexes): movePlan.ts:104-133, stationSnap.ts:10, `doubleEnds.byNode` (trackSnap.ts:554).

## Deletes
```
## Deletes
- trackSnap.ts: outerTracks (:520-537); snap()'s wide, nodeWide, mPx (:33-38); the farthest-pair node projection (:67-89);
  stripDist2 (:745-755); danglingEndSnap's `wide` parameter; the station loop's `wide?.byEdge` and `er` bound (:146-148);
  pickNodeTrack's "next end under 1 px" loop (:359-366); the spreadMost import (:15)
- trackStrokes.ts: spreadMost (:425-430); railHit's inline one-stroke test (:650)
- tools.ts: outerTracks_ and outerTracks() (:410-411), outerTracks in the import (:70)
- lineTool.ts: the outerTracks reach (:109) and the slotLines-per-track loop (:114-118)
- toolDelete.ts: the three-way one-stroke branch (:484-491)
```

## Edit time
- Nothing adds a whole-world scan inside a loop over stops, pairs or lines. One such scan is removed: `viaTrack`'s `w.edges.find` per candidate.
- No cache is skipped.
- **Per edit:**
  - `layEdges` lays the changed pieces' centre lines as now and walks only their rails for the pad, so the cost is the size of the change.
  - `edgesAt` is one pass over `w.edges` per world, as `nodeWideEdges` is now.
  - The `outerTracks` pass over every piece on every edit is gone.
- **Per pointer move:**
  - The track and station tools' queries widen by the pad, about as wide as today's `outerTracks().max` (offsets plus station pushes, which `wide.max * mPx` adds today at :53-54). So about as many candidates as now.
  - The node loop reads the pieces at the few nodes near the pointer.
  - The station tool adds one `nearestPoint` per rail of each candidate.
- **Whole builds** (load, or past 4096 laid): one walk over every sim rail's points for the pad. The grid's segments and memory are unchanged.

## Derived state
- **The grid:** unchanged. It is an index laid over by the edges a change names.
- **The pad:** an upper bound, never lowered between whole builds, exact at each whole build.
  - A piece whose rails change is always named:
    - The piece cache compares the sim's rails by identity (`c.railsGiven === railsGiven`, networkEdges.ts:624), so changed rails remake the piece with a new points array (:632, :709-714).
    - Those points are posted by identity (clockPost.ts:319) and become `edgeStep.set` (networkEval.ts:96).
    - A patch's `draw` is keyed by its `set` ids (clickMap.ts:110-113).
  - A piece that loses rails (`edgeDrawGone`) can only lower the true figure, which an upper bound allows.
  - `?patch=check` (`checkEdgeGrid`) compares the laid grid with a whole one, and now its pad too.
- **`edgesAt`:** cached on `w.edges`, as before. `midOf` stays a cache on the immutable `DrawnEdge`.

## Production files
- **Code and test:** snapIndex.ts, trackSnap.ts, trackStrokes.ts, lineTool.ts, tools.ts, toolDelete.ts, railHit.test.ts.
- **Docs and notes:** docs/track-rules.md, docs/architecture.md, notes/T-5856.md.
- **Read only:** networkTypes.ts, clickMap.ts, networkEval.ts, networkEdges.ts, workers/clockPost.ts, rendererParts.ts, toolParts.ts.
- **Overlap:**
  - trackStrokes.ts is shared with T-5857 (`spreadMost` sits next to `platformPush`) and T-5858. They change different functions, so a rebase is enough.
  - No sim change, no WASM build.

## Done command, tests, fixture
- **Commands:** `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change fix`.
- **railHit test:** `npx vite-node src/map/railHit.test.ts` from trainworld/app.
  - Gemini can't run vite-node (worker_allowlist.py:252 allows it only for Claude), so the orchestrator runs it at landing.
  - Add one case: a one-stroke double probed at its end vertex gives `same` with `laneOffPx` 0, and gives that end's slot with 3 px.
- **Game run** (budget row "Edit speed": typecheck, 1 game run, and 1 NYC `edit_bench` run by the orchestrator's board worker).
  - Fixture: copy artifacts/trainworld/scratch/t5836/gap.mjs into the worker's scratch. It builds an island-station double and a plain double in a new NYC sandbox, with single track picked, and reads the ring.
  - Add the shapes below and read them with `state.snapAt` (checks/lib/reads.mjs:462), with `patch=check` in the query:
    - **Eased single:** a single branched off one track of a double, at z18.5. Its drawn rail, at its farthest from the centre line, gives an edge hit on that piece.
    - **Parted joint:** the island double ending at a joint with another pushed-apart double, at z18.5. The middle between the parted tracks is `free`. Each track end is a node hit with the ring within 1.5 px of the end.
    - **Plain joint:** a plain 2-to-2 joint at z14.8 gives a node hit with no `pick`, the same as `snapAt` on the double beside it.
    - **Station tool, outer track:** at z19, on the island double's outer track beside the station, gives an edge hit.
    - **Station tool, plain double (the check's first gap):** at z19.5, on one rail of the plain double, 2 m off its centre line, gives an edge hit on it.
    - **Station tool, island:** at z21.5, on the island 2.5 m off the centre line, gives an edge hit on the island double.
    - **Waypoint:** line tool `via` on a plain double at z14.8, 7 px off the stroke, is found.
    - **No page errors.** The grid check would print "T-4284 check: the edge grid laid over differs" or "T-5856 check: the laid edge grid's pad is below a whole build's".
- **NYC figures (dev, printed once):** the pad in m, the piece that sets it, that piece's farthest rail measured exactly (`nearestPoint` against the centre line), and `grid.edges` ms.
  - If the pad is more than 1 m above the exact figure, the share-along walk is overestimating. Stop and report, since every pointer move's query widens by it.
- If a case doesn't reproduce in 2 runs, stop and report the shape needed.

## Estimate and builder
- **Similar finished work:**
  - T-5836: same functions, +132/-188, one run and a review.
  - T-5837 landing a: +314/-162, about 150 minutes over two runs and a review (launches.jsonl:490-507, landings.jsonl:332).
- **This task:** about +100/-115 lines, **about 80 minutes, Gemini Neon.** The grid itself no longer changes shape, which takes about 15 minutes off the earlier estimate. The railHit test runs at landing.
- **Split point if it runs long:**
  - Steps 1-3 and 5 (pad, track tool, nodes) land on their own. The station tool and waypoints keep `outerTracks` for their reach and width for a few hours.
  - Steps 4 and 6, plus deleting `outerTracks` and `spreadMost`, become a follow-up task, "Station tool and waypoints reach the drawn rails" (about 30 minutes).

## Player text
No new in-game strings. Changelog item (track drawing, `--fix`): "The track tool finds track eased away from its piece's middle, and pointing between tracks drawn apart at a joint no longer snaps to the joint."

## Not in this task
- The sim's single-lead links (`RAIL_LEAD`, drawn close in as turnbacks) stay out of the snap and out of the pad (they are not in `DrawnEdge.rails`).
- The loose-double path (trackSnap.ts:97-114, T-3190) still measures across from the centre line. There the double is one stroke and its centre line is the stroke.
- `pointerJoin` (2+ tracks picked) is unchanged.

Nothing here needs Anita's decision.

Benchmark runs: 0. Game check minutes: 0.

VERDICT: simplest - PASS (on the edge: the pad is a derived maximum kept beside the grid; it is never repaired, only ever too big, exact at each whole build and checked by `?patch=check`. Laying drawn lines was dropped because the station tool's ground between tracks needs a whole-length bound anyway.)
edit time ok - PASS
derived state: the grid (unchanged, laid by the same changed set) and its pad (an upper bound, raised by the pieces laid over it); nothing else - PASS
visible: eased singles found where drawn; the gap between parted tracks at a node is open ground; node and piece agree on one stroke; station width only where pushed, island still reached at every zoom
gaps: none left in the plan. The check's three are answered in Steps 3-4 (station reach), the model (record format, no longer applies) and Step 5 (pickNodeTrack units). At landing, railHit.test.ts needs a Claude run.
VERDICT: PASS
