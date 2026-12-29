# T-8312: a shorter wait after an edit on big saves

**Call made mid-build, 12-29 15:02 (orchestrator, answering t8312's question 1):** Leave the run to our checker: report now, with the exact steps and the two counts to read (buildBlocks, and whole builds of the search grid) on the big save, tree and master. Question: "T-8312 close check asks for big-save counts and wait reduction. The game is still waiting for cores past the explicit ten-minute cutoff for handing the run to the checker. Should I now wait for cores and run the approved call counts only, or leave the run with the checker as originally directed? I recommend counts only once cores become available, no benchmark per plan."

**Call made mid-build, 12-29 15:05 (orchestrator, to t8312):** One fix from the review: the two counts the checker has to read don't exist yet. Add the timed steps the plan names (game/stepTimes.ts): one in buildBlocks (trainCull.ts), one in CellIndex.whole (cellIndex.ts) for more than 4,096 records. Rerun the two tests, typecheck and gates; report in 4 lines, Fate: done.

Third version, 12-29, after T-8312-check.md. Every point below was read in master. Final. No game run is needed to find anything out.

## What her recording shows (measured)

Of 233.7 s of gaps over 50 ms, two causes belong here, 45.2 s in all (19%): the first map frame within 0.7 s of a new network with the map still (140 gaps, 24.4 s, middle one 167 ms), and the network and trips arriving from the clock worker (132 gaps, 20.8 s). This task shortens these waits; it does not remove them.

## What this task takes out (replay on her save, 17 placed pieces)

| Work | ms | How often | Where |
|---|---|---|---|
| Boxes round every 16 samples of every line | 64-81 | each network, though no line moved | `buildBlocks`, map/trainCull.ts |
| A search grid over all track, one cell size | 88 and 124 | 2 of the 17 pieces | `CellIndex.whole`, map/cellIndex.ts |

The arrows are not the cause: with and without their upload the longest gaps had the same middle value (142 ms and 142 ms).

## Why some pieces build the grid whole (from the code, both cases seen in the profile)

The track grid is carried over an edit, but its four cell sizes are each built when first asked for. The snap grids are made with `now = true`, so that first asking builds all of it at once. Moving the pointer zoomed out asks for the coarser sizes. The smallest is first asked for by an edit:
- `rebuild` (map/clickMap.ts) calls `edgesNear(from, 0, 0, 1)` only so that the grid exists to be carried. A reach of 1 asks for the smallest size: 88 ms. The end marks were just the first to ask for the click map. `layPlan` has the same call.
- `heightOf` (map/trackDraw.ts, for the ghost) asks with a reach of 1 m: 124 ms.

So it happens once per size after a load, after the draw anchor moves, or past 4,096 changed records, not at random.

## Rule

What is made from the network's arrays is kept while those arrays are the same objects. A grid's missing cell size is never built in one go while another size can answer.

## Changes

1. **Line boxes** (map/trainCull.ts, about 10 lines). `lineBlocks` keeps its result by the `samples` array (WeakMap) with the `lineTable`, `sampleBend` and `bends` it was made from, and gives it back while all four are the same objects. Safe: the clock worker leaves an unchanged field out by comparing bytes (`SAME_FIELDS`, workers/clockPost.ts) and `mergeNet` puts the last network's object back; I found no place on the page that writes into these four. `mark` is scratch, used within one call.
2. **Laying a grid builds no cells** (map/snapIndex.ts, map/clickMap.ts). Export a function that only makes sure the edge grid exists (`edgeGridOf`), and use it for the two `edgesNear(…, 0, 0, 1)` calls.
3. **A missing size is built in slices** (map/cellIndex.ts). In `CellLevels.for`, with `now`: use the same `queue(L)` and neighbour search as without it. If no built size can answer, build this one at once, as today. So `for` still never gives null for a reach the grids cover, and the four callers with `?? []` stay right. The boxes are the grid's own copy, so a later edit can't change them under a slice.
4. **Two readers keep exact cells** (map/snapIndex.ts, map/rendererHidden.ts): an `exact` argument on `edgesNear` that builds at once, as today. `hideMarks` asks for every mark in one go, slow on coarse cells. The `?patch=check` comparisons need equal cell sizes on both sides, or they report differences that aren't there.

Update the sentence "Snap grids build synchronously…" in docs/architecture.md.

T-8310 also changes `CellLevels.for` (first two lines, `levelFor`). Build this after it lands, or expect that one small merge.

## What could break, as a player would see it

- 1: trains missing at the screen's edge on a line that moved, or trains that can't be clicked.
- 2 and 3: new track that can't be snapped to for a moment after a click.
- 4: with a kind of track hidden, marks of that kind left on the map.

## Tests

- New `trainworld/app/src/map/trainCull.test.ts`: same four arrays in another network object, same result object; any one of the four replaced, a new result equal to a whole build.
- `trainworld/app/src/map/cellIndex.test.ts`, extended: `now` with one size built answers the next size without `CellIndex.whole` and with the same matches; with none built, or only one two steps finer, it builds at once and is never null; `exact` always builds.
- Comments cite docs/architecture.md, the part on pick levels and snap grids.
- Commands: `node trainworld/checks/ts-test.mjs <tree>/trainworld/app/src/map/trainCull.test.ts <tree>/trainworld/app/src/map/cellIndex.test.ts`, the typecheck, and one game run with `?patch=check`: place six pieces, undo one, edit one line; no console errors.
- `edit-work.mjs` is not needed: it counts the worker, and nothing there changes.

## Done when (counted, in that game run, against master)

Count with `timed` steps (game/stepTimes.ts, read by `twSteps()`), one in `buildBlocks` and one in `CellIndex.whole` for more than 4,096 records. The small grid laid over an edit is always built, and is not counted.
- Six placed pieces after the first pointer move: 0 calls of each. Master: one `buildBlocks` a piece, and one whole grid.
- The line edit: one `buildBlocks`.

## From the second check (they win over the text above)

- The exact way (`exact = true`) goes through `near`, `nodesIn` and `edgesIn`, so both checks of `?patch=check` (`checkNodeGrid`, `checkEdgeGrid`) use it.
- `CellLevels.for` queues a size only when a neighbouring size answers, never before building it at once; `slice` drops a job whose size was built meanwhile.
- Run the tests from the tree's root: `npm run test:ts --prefix trainworld/app src/map/trainCull.test.ts src/map/cellIndex.test.ts`.
- The game run with `?patch=check`: the big save in `trainworld/checks/player-saves.json`, one placed piece and one line edit.
- Land after T-8310 (it changes two lines of `CellLevels.for`).

## Production files

- `trainworld/app/src/map/trainCull.ts`
- `trainworld/app/src/map/cellIndex.ts`
- `trainworld/app/src/map/snapIndex.ts`
- `trainworld/app/src/map/clickMap.ts`
- `trainworld/app/src/map/rendererHidden.ts`
