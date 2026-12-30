# T-8333 C: the hover's other lists

**Call made mid-build, 12-29 18:26 (orchestrator, answering t8337's question 1):** Go with what you prefer: create pointerWork.test.ts yourself with tests scoped to your change; nobody else owns the file, T-8336 adds to it later. Decide the scope, bubbles included, from work counts in the one big-save game run; counting work is no benchmark. If that game gets no cores within ten minutes, take the scope as the plan has it, report without the run and put the count under Left. Question: "T-8336 prerequisite pointerWork.test.ts is absent and step 0 asks for a big-save replay while brief forbids benchmarks. Should I create pointerWork.test.ts here with scoped tests and use work counts from the one big-save game run to decide scope including bubbles, or defer until T-8336 and replay? I prefer scoped tests and work counts unless another builder owns the file."

Found by reading code. No build or game run was made. **After T-8310 and T-8181**, which hold four of the five files.
Read those files again first: line numbers here are from the t8310 tree on 12-29.

## What happens now

T-8310 makes the search through the line strokes quick. The same hover still walks these in full:

| Place | Now | When |
|---|---|---|
| `markAt` (gradeMarks.ts:430) | projects every mark (about 9,000) | each pointer move, up to 5 calls (pick, both hover readers, hoverRest) |
| `setPreview` (gradeMarks.ts:368) | every mark for each crossing of the preview | each track preview while drawing |
| junctions in `pickHere` (pick.ts:619) | projects every junction | each pointer move that hits nothing above it |
| `edgeRiders`, `lineOnEdge` (trackHover.ts:422, 440) | up to 685,000 line segments | each move over track in Height, Speed, Direction and Profit; to the end when a line has no stroke there |
| `discIn` (demandHover.ts:55) | every bubble of up to 4 zones, up to twice | each pointer move with demand shown |
| `networkKey` (hoverRest.ts:177) | joins all pieces, stations and lines into one string, to compare it | when the hover list comes up, then at each clock state while it shows |

Pointer moves are 19-20% of the long-frame time in her recording. T-8310 takes the largest part. How much is left for these isn't
known: they are thousands of cheap steps each, `edgeRiders` and `networkKey` more. So check step 0 before building.

## Rule

**A pointer move asks an index near the pointer** (as package B). `CellLevels` (map/cellIndex.ts) is the index; T-8312 changes that file:
use it, don't edit it.

## Steps

0. After T-8310 lands, ask for one replay of a hover on the big save (its builder's setup in T-8310-fix.md, step 1) and read the share
   of these six. Under 3 ms a move together: do only `edgeRiders` and `networkKey`, and close the rest.
1. **Marks.** A `CellLevels` over the marks' points, kept per `marks` array in a WeakMap, so it goes when the array goes. `markAt` asks it with
   the largest mark radius on screen, then runs today's test on those only. It must keep today's order: nearest, and on a tie the same
   mark. `setPreview` asks the same grid with `SAME_PLACE`.
2. **Junctions.** The same grid over `n.junctions`, per array. The loop goes from the last to the first and returns the first inside
   `best`: keep that order among the ones found.
3. **Riders on a piece.** The stretch of each line on the hovered piece, found in one pass and kept for that piece and that `n.lines`
   (one entry, replaced by the next piece). Moving along a piece then costs nothing. `lineOnEdge` reads the same entry.
4. **Bubbles.** Only if step 0 shows them: a grid per `discs` array. Sizes change with zoom (`scale`, `pad`), so the reach is the largest radius
   at this zoom.
5. **The rest's key.** Compare with `worldDiff(at rest, now)` in place of a string: a change to a piece, a station's place or name, or a line's
   stops or name hides the list. A state that changes none of these leaves it, as now.

A grid that isn't ready (`CellLevels` builds in slices) falls back to today's loop, so the answer is always there.

## Count that it worked

- `map/pointerWork.test.ts` (from package B): `pick` and `markAt` join it. The number of marks and junctions projected for one move is the
  same with 20 and with 2,000 more far away.
- The same test file: 200 pointer spots over a small network with marks close together give the same answers from the grid and from the
  full loop.
- `edgeRiders`: segments read on the second move over the same piece: 0.

## Risks

- Which of two overlapping things is named or clicked. The order rules above and the 200 spots are for that.
- A click must not depend on whether the grid is ready: both ways give the same answer.

## From the plan check (wins over the text above)

- After T-8336 too (it makes pointerWork.test.ts), beside T-8310 and T-8181.
- `npm run test:ts` takes one file per call: three calls. New tests cite docs/ui-map.md "Picking".
- hoverRest.ts: compare `save.lines`, not `worldDiff().lines`, which changes on every trip result; move the kept world on when nothing changed, or
  `worldDiff` falls back to a walk of everything after 32 steps.
- gradeMarks.ts must not import `pointerLocal` from pick.ts (pick.ts imports `markAt`): pass it in or move it. Keep the fallback without a camera.
- Step 0 uses the big save in checks/player-saves.json. Line numbers are of 12-29: search by name.

## Production files

- `trainworld/app/src/map/gradeMarks.ts`
- `trainworld/app/src/map/pick.ts`
- `trainworld/app/src/map/trackHover.ts`
- `trainworld/app/src/map/demandHover.ts`
- `trainworld/app/src/map/hoverRest.ts`
- `trainworld/app/src/map/pointerWork.test.ts`

T-8313 (the two hover readers pick once) changes trackHover.ts and demandHover.ts too: do it first, or give both to one builder.

## Commands

- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/map/pointerWork.test.ts src/map/gradeMarks.test.ts src/map/crossoverPick.test.ts`
- one `play.mjs` run on the big save. No Rust, so no edit-work.

About 2 to 3 hours. Sonnet, after step 0.
