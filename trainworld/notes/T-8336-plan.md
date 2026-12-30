# T-8333 B: the pointer looks only at the track near it

Found by reading code. Counts from Anita's recording (play2-2026-12-29.json). No build or game run was made.

## What happens now

Pointer moves are 20% of the long-frame time in her recording (237 s). In long frames the select tool's own handler takes 31 ms
at the median and 60 at the 90th percentile, the track tool's 12 and 31. The hover reader (trackHover) is counted apart and belongs
to T-8310. The recording doesn't split the handler further, so how much each row below takes is not known. In a replay on the flat
map (agent a49ec, T-8335) `snap` took 3-9 ms in all over a whole hover, but with nothing hidden and single track off, the cases rows
2-4 need. `NodeDrag.hit` was not looked at there. So step 1 is the likely gain in her play, step 2 is for hidden track and single track.

| Place | Now, on each pointer move |
|---|---|
| `NodeDrag.hit` (nodeDrag.ts:91) | walks every point of the network; with the select tool twice a move; `w.edges.find` for the selected piece |
| `snap` `offEdges` (trackSnap.ts:181) | with a level, mode or blueprint hidden: filters all pieces into a new Set |
| `snap` loose ends (trackSnap.ts:117) | single track, zoomed in, no point hit: walks every loose end of double track |
| `incomingSingleFlow` (trackSnap.ts:770) | single track from a point without a picked track: walks all pieces |
| `edgeById`, `edgesAt`, `doubleEnds` | first move after each edit: three passes over all pieces; `doubleEnds` also runs `w.edges.find` per loose end |

## Rule

**A pointer move asks an index near the pointer, or the few selected ids. A piece by its id is `edgeOf(w, id)`.**
The indexes exist: `nodesNear`, `edgesNear` (snapIndex.ts, carried from edit to edit), `edgeOf` (game/worldDiff.ts:148, finds
in the sorted list, or one index per list where it isn't sorted). T-8312 changes snapIndex.ts inside: use it, don't edit it.

## Steps

1. **nodeDrag.ts `hit`.** Which points can have a handle is known from `handleRule` (dragHandles.ts):
   - select tool: `selectedNodes()` and `pickedNodes()`, nothing else. No index needed.
   - track tool: `nodesNear(w, x, y, reach, "track")`, plus the selected ones, plus the points of `w.movePlan` (they are drawn
     away from where they lie). `reach` is the hit radius in local units (`pointerLocal`) plus `edgePad(net)`, since
     `nodeHandleLocal` moves a handle onto the drawn track.
   - `pointerLocal` null (no camera yet): all points, as now. T-8335 fixes the null it gives while the map is dragged on the globe; the
     same full pass in `snap` is that task's, not this one's.
   - Go through the ids in the network's order and keep `<`, so a tie picks the same point as today. Selected piece: `edgeOf`.
2. **trackSnap.ts.** `offEdges` goes: test `edgeOff` on the few near pieces, and pass the test to `danglingEndSnap` in place of the
   Set. The loose ends come from the near points (widen that reach by `laneReach`, since the test allows that much sideways).
   `incomingSingleFlow` reads `edgesAt(tk, w).get(startNode)`.
3. `edgeById(tk, w).get(id)` becomes `edgeOf(w, id)` in trackSnap.ts. lineTool.ts, trackDraw.ts and xoDrop.ts also call it:
   change them too, then delete the function and `edgeById_` in tools.ts. (Check that the lists `clickWorld()` and `plannedMap` make
   stay sorted by id: the answer is right either way, but an unsorted list costs one index an edit, as today.)
4. `doubleEnds`: keep the piece and which end in the first pass, so there is no `find` per loose end. `edgesAt` and `doubleEnds`
   stay one pass per edit.
5. **The guard**, `map/pointerWork.test.ts` (rule: docs/track-rules.md row on snapping, or the "Pointer" lines of
   docs/architecture.md; cite the heading that fits). A fake world whose `nodes` and `edges` count each item handed out, with the
   fake overlay of `crossoverPick.test.ts`. Twenty pieces under the pointer; then the same with 2,000 more far away. One warm-up move,
   then count one move of `NodeDrag.hit` (select, track), `snap` (track, station; with and without hidden blueprints). Fails when the
   far pieces add to the count. New pointer readers get a line in its list. `pick` and `markAt` join with package C.

## Count that it worked

The guard test: items looked at for one move are the same with 20 and with 2,020 pieces. On master it fails for `NodeDrag.hit`
and for `snap` with blueprints hidden: show that in the report.
One game run on the big save: a handle still grabs in the select and track tools (built and blueprint point, a point with a pending
move, a platform's end), and single track still joins a double's loose end.

## Risks

- A handle drawn farther from its point than the reach allows would no longer grab. `edgePad` is the upper bound for drawn track;
  points with a pending move are asked by id.
- `stationEnds` still walks 3,304 stations when nothing was hit: small, and dragHandles.ts is in the t8183 stack. Leave it.

## From the plan check (wins over the text above)

- Step 4: delete `doubleEnds` (trackSnap.ts) and `tk.doubleIndex` (tools.ts) instead of patching them. Three of its four fields have no readers, and `loose` is
  one track at the node with 2 tracks or more and two different ends, read from `edgesAt(tk, w)`, which `snap` already has.
- `pickedNodes` is private in dragHandles.ts, which stays untouched: read `bpPicked.peek()` and `dragNodes()` in nodeDrag.ts instead.
- `w.movePlan` points: both `nodes` and `anchors`. `edgePad(net)` guards a missing `net`.
- `npm run test:ts` takes one file per call: three calls.
- pointerWork.test.ts cites docs/architecture.md "Drawing and picking".

## After the check (this wins over the steps)

- **`dragNodes`** (`blueprintPick.ts`) walks all of `w.edges` when blueprint track is picked, so calling it on every `hit()` would bring back what this task removes. It looks up `p.edges` with `edgeOf(w, id)` instead, and isn't called when `p.built` is true, as in `dragHandles.ts`. The test gets a row with a picked blueprint piece.
- **The test counts walks** (iterating, find, filter, forEach, map), not single indexed reads: `edgeOf` is a binary search and may read a few entries.
- `danglingEndSnap` drops its `offEdges` parameter and calls `edgeOff(e)` itself.
- `pointerWork.test.ts` is made by T-8337, built first: add to it. Run each test file in its own `npm run test:ts` call.

## Production files

- `trainworld/app/src/map/nodeDrag.ts`
- `trainworld/app/src/map/blueprintPick.ts`
- `trainworld/app/src/map/trackSnap.ts`
- `trainworld/app/src/map/lineTool.ts`
- `trainworld/app/src/map/trackDraw.ts`
- `trainworld/app/src/map/xoDrop.ts`
- `trainworld/app/src/map/tools.ts`
- `trainworld/app/src/map/pointerWork.test.ts`

**After T-8328**: it changes a few lines in trackSnap.ts and lineTool.ts. Nobody else holds these files (checked 12-29).

## Commands

- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/pointerWork.test.ts src/map/crossoverPick.test.ts src/map/trackEndPick.test.ts`
- one `play.mjs` run on the big save. No Rust, so no edit-work.

About 2 to 3 hours. Sonnet can do it.
