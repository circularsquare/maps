# T-7450 plan: hovers and clicks find lines fast in the new drawing

**Settled (orchestrator, 12-23):** T-7433 is on master (69e03b40e), so build on it. Run the probe once before the edit (the two "before" columns) and once after: two short game runs are fine. The rest as written.

**Mid-build call (orchestrator, 12-23):** accepted at 9.4 times fewer segments (aim 10) and 239 against 64 without the wider reach (aim at most twice). The aims stood in for speed: a search takes 0.11 ms in Line and 0.18 ms in Traffic, and every answer is the same.

Plan only: I read code and ran nothing. Millisecond figures come from `notes/T-7425.md`; anything marked "estimate" is my arithmetic. It sits on top of T-7433 as it stands in `.tw-trees/t7433` and replaces the older `notes/T-7450-plan.md`.

## Context

With `?places=1`, one search for the line under the pointer takes 2.5 to 3.0 ms at zoom 15 at Woodside, against 0.16 ms without the new drawing's wider reach. This has to be fixed before T-7302 gives players the new drawing.

## Answer first

- **Worth doing, and small:** about 10 lines in one function, one landing.
- **The fix:** when the search reads the map's cells, it drops every segment whose own box is out of reach, before any other work.
- **Not the task's idea.** Storing the farthest move per cell wouldn't help at Woodside, where the 3 ms was measured.
- **Nothing gets harder to click.** Every hover and click finds the same line as now, so Anita's "not everything has to be clickable" isn't needed here.

## 1. Where the 3 ms goes

The grid has cells 256, 2,048, 16,384 and 131,072 units wide. A search uses the smallest cell at least twice its reach (`cellIndex.ts#for`), and gets back everything in each cell it touches.

| Zoom 15, estimates | Without the wider reach | Now | After |
|---|---|---|---|
| Reach | about 18 px | about 91 px (73 of it the farthest move) | about 91 px |
| Cell used | 256 units, 107 px | 2,048 units, 860 px | 2,048 units |
| Cells touched, on average | 2 | 1.6 | 1.6 |
| Map area whose segments get the full sum | 23,000 px² | 1,180,000 px² | 33,000 px² |

- **The cost is the jump to big cells, about 50 times the area.** The 73 px alone would add little.
- **Each segment is then expensive.** `topSeg` works out its eased width, growth, shifts and two stored places before asking whether it is near.
- **One mouse move searches several times.** On an unselected line with the select tool, the line search runs up to 4 times:
  - the check for demand bubbles (`main.ts:537`)
  - the cursor (`main.ts:805`)
  - the hover tag's pick (`trackHover.ts:184`)
  - the tag's own segment (`trackHover.ts:240`)
- The candidate list is shared between those searches, but the sums are not. A selected line adds more passes.

**Where the sources disagree:** the task and `notes/T-7425.md` blame the reach itself. The code shows it is the cell size that the reach forces.

## 2. The simplest model

**Would a player feel it?** Yes, on a slow laptop.
- Up to 4 searches at 3 ms is as much as 12 ms per mouse move on this PC. A frame has 16.7 ms.
- A laptop 3 to 4 times slower would spend 35 to 50 ms, so the cursor and tags would lag in busy places. That is an estimate; a search that hits a line stops early and costs less.

| Option | Verdict |
|---|---|
| **Drop out-of-reach segments as cells are read** | **Pick.** Four comparisons on numbers already in the array. Nothing stored |
| Farthest move per cell | No. Woodside's cell holds the 73 px line itself, so it is never skipped. It is also a new table to keep right through every edit, for both views |
| Index of where lines are drawn at this zoom | No. Places change continuously with zoom, so about 148,000 line pieces would be indexed again on zooming and after edits, once per view |
| Search less often | No. Chrome already sends about one mouse move a frame. Sharing one answer between the 4 callers would still leave 3 ms |

**Rule:** a search does the full sum only for segments whose track lies within its reach.

**Why the answers can't change:** the reach already covers the farthest move, the rail offset, the widest line and the click margin, with a quarter to spare. `topSeg` already rejects anything beyond that.

**Left out from the older plan:** moving the width sums later in `topSeg`. With so few segments left it shouldn't matter, and T-7433 has just changed those lines.

## 3. Traffic

The same change covers it.
- The busiest line is about 4.3 line widths, 37 px at zoom 15, so it adds about 18 px to the reach.
- Traffic's own moves may be larger, since its bundles are wider. Up to about 340 px of total reach, the search stays on the same cells.
- `placeReach` takes the larger of the two views' moves. Once Traffic has been opened, Line view searches a little wider too. That is safe, and I would leave it.

**Trains:** the train search also widens with the farthest move. By reading, it goes through every trip either way and only places a few more. I leave it alone, and nobody has measured it.

## 4. The landing

**One landing, about 40 minutes, Sonnet, after T-7433 lands.** T-7439 took 29 minutes and T-7425 took 53.

1. **`pick.ts#segsNear`:** in the callback given to `grid.near`, return early when the segment's box misses the pointer by more than `reach`:
   - both x ends above `lx + reach`, or both below `lx - reach`
   - the same for y
2. **Its comment:** drop "perhaps with others".
3. **Keep the filter out of `CellIndex.near`.** The build tools' snap uses that too.

**Test:** one new block in `crossoverPick.test.ts`, with many segments in one 2,048 cell and one line stored far from its track. Wait for the grid's timer as `cellIndex.test.ts` does.
- `accept` is called only for segments within reach. This must fail before the change.
- The far-moved line is still found where it is drawn.
- Every point gives the same answer as a full scan. Pass `topSeg` all indices, highest first, as `only`, which skips the grid.

Existing expected results don't change.

## 5. The count that proves it

One game run on `T-007-real-nyc.save`, `?places=1`, paused, at Woodside (-73.9012, 40.745), at zooms 13, 15 and 17, in Line and in Traffic once its widths are in. Start from `artifacts/trainworld/scratch/t7425/pick.js`.

- **Segments looked at:** call `topSeg` with an `accept` that adds one and returns false. That counts every candidate and needs no counter in the game. Take the middle and the highest over 100 points.
- **Three columns:** before the change, after it, and before it with `placeReach` set to 0.
- **Same answers:** at the same 100 points, compare line, distance and "under" with the full scan in the same page. This takes about 80 seconds.

**Done when:**
- Every answer matches. **Stop if one differs.**
- At zoom 15 the middle count falls at least 10 times in Line view and 5 times in Traffic.
- Line view's count at zoom 15 is no more than twice the `placeReach` 0 column.

If a count misses, report the numbers and add no second mechanism. The task's goal says "well under 1 ms", but the count is the proof. I expect 0.1 to 0.3 ms a search (estimate).

**Commands**
- `npm run test:ts --prefix trainworld/app src/map/crossoverPick.test.ts`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`

## What else it touches

- **Player:** looks the same. No text and no changelog item, since players don't have the new drawing yet.
- **Today's drawing:** gets the same filter, with the same answers.
- **Edits and memory:** no added work and nothing stored.
- **Goals and track rules:** none changed.
- **Not fixed here:** for a moment after a load, before the grid is built, each search scans everything (135 ms in T-7425). That is older than the new drawing.

## Production files

- `trainworld/app/src/map/pick.ts#segsNear`

Tests and notes:
- `trainworld/app/src/map/crossoverPick.test.ts`
- `trainworld/notes/T-7450.md` (new)

VERDICT: PASS - simplest: skip out-of-reach segments while reading the grid's cells; nothing stored, one landing
