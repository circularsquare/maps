# T-7450 plan: hovers and clicks find lines fast in the new drawing

Plan only: I read code and ran nothing. This session has no Write tool, so the plan exists only in this reply. It is written against master and goes on top of T-7437 (Rust only, no shared file) and T-7427 (which edits one line in `topSeg`).

## Context
With `?places=1`, one pick takes 2.5 to 3.0 ms at zoom 15 at Woodside, and 0.16 ms with the places' reach taken out (notes/T-7425.md). A pick runs on every mouse move. This has to be fixed before T-7302 turns the drawing on.

## Know first
- **This is not the fix the task suggests (9c).** "Store the farthest move per map cell" would not help where the 3 ms was measured:
  - The grid has cells 256, 2,048, 16,384 and 131,072 units wide, and a search uses the smallest that is at least twice its reach (`CellLevels.for`).
  - At zoom 15 a pixel is about 2.4 units. By my sum the search reaches about 90 px, or 270 units with the spare. That is just too far for the 256 cells, so it takes the 2,048 ones.
  - Without the places it reaches about 54 units and uses the 256 cells.
  - `near` hands back everything in the cells it touches, and one 2,048 cell is about 860 px wide. **So the cost is the jump to big cells, not the 73 px itself.**
  - The line that moves 73 px is at Woodside, so that cell's own farthest move is also 73 px and it would never be skipped.
  - It would also be a new table to carry through every edit (`PatchedIndex`, its extras, and place rows that change while the track stays put).
- **Each candidate is also costly.** `topSeg` works out eased widths, growth and shifts for every segment before asking whether it is near. At stored places those widths are used only where a rail offset is stored, and T-7425 found no such segment in the New York save.
- **Goals:** none gets less true. No refusal or rollback is added.

## 1. Simplest model
**Invariant: a pick works out a segment's drawn place only if its track lies within the search's reach, and its width only if something shifts it sideways.**

1. The grid search drops a segment whose own box is out of reach, before sorting and before `topSeg` sees it. That is four comparisons on numbers already in the stroke array.
2. `topSeg` works out the eased width and shift only for an end with a band or a rail offset. Any other end has no shift, which is today's answer too.

**Answers stay the same.** `topSeg` already drops a segment whose moved box is out of reach. The new test is the same one, widened by the farthest move, so it can't drop anything `topSeg` would keep. The reach already has to be a safe limit, because a cell's edge can fall anywhere.

**Why nothing simpler works:** step 1 alone leaves the full sum on every segment within 90 px, which could still be near 1 ms (guess, from 0.5 to 0.6 ms at zoom 17 on the small cells). Step 2 alone still sorts and places whole big cells.

**Track rules:** 0 rows added, 0 removed, 0 reworded.

## 2. What changes
- **`pick.ts#segsNear`**: the callback given to `near` skips a segment whose box in `seg` misses the pointer by more than `reach`. Its comment no longer says "perhaps with others". The remembered last answer holds the shorter list.
- **`pick.ts#topSeg`**:
  - The width work (`tw`, `lineK`, `isSel`, `baseW`, `loneW`, `growth`) moves inside the case where an end has a band or a rail offset. Keep T-7427's condition on `growth` as it lands, and keep the `// view:` marks on their lines.
  - The allowance for a line's rails in `maxShift` also applies when a stroke set has no `lane`. Built lines always have one. Today the big cells could hide a missing allowance.
- **`crossoverPick.test.ts`**: one new block (section 9).

`cellIndex.ts`, `linePlace.ts`, `renderer.ts` and the shaders don't change.

## 3. Readers
| Thing | Owner | Readers |
|---|---|---|
| `segsNear` | `pick.ts` | pick.ts:200 |
| `NEAR`, `lastNear` | `segsNear` | pick.ts:77, 80, 108-139, 201 |
| `topSeg` | `pick.ts` | pick.ts:298, 356, 412, 494, 566, 571, 573, 578; trackHover.ts:239, 240, 339; blueprintBox.ts:221; busLayer.ts:1157, 1167; crossoverPick.test.ts:131; checks/station-geometry.mjs:210-213 |
| `CellLevels` / `near` (unchanged) | `cellIndex.ts` | pick.ts:75, 97, 98, 115, 119; snapIndex.ts:12, 23, 27, 45, 64, 173, 250; cellIndex.test.ts |
| `placeReach` (unchanged) | `linePlace.ts` | renderer.ts:265, 274; pick.ts:176; rendererStrokes.ts:510; crossoverPick.test.ts:126; linePlace.test.ts:91-95 |

The filter goes in `segsNear`, not in `near`, because the build tools' snap also uses `near` and has its own tests.

## Deletes
- `trainworld/app/src/map/pick.ts`: the width work done for every candidate, and out-of-reach candidates being passed on.
- No system is replaced, so nothing old is kept beside this. The old band branch of `topSeg` goes in T-7302, as notes/T-7425.md lists. Saves hold none of this.

## 5. What the player will see
Nothing looks different, and every hover and click picks what it picks today. With `?places=1`, moving the mouse over a dense place such as Woodside costs less per move. No text, no changelog item.

## Not asked for
Nothing in the build, and no question for Anita.

## 6. Edit time
No work is added to an edit or preview: no table, no scan, no skipped cache. `carryGrids` is untouched.

## 7. Derived state
None. The filter reads the current stroke array on each search.

## 8. Production files
- `trainworld/app/src/map/pick.ts#segsNear#topSeg`
- `trainworld/app/src/map/crossoverPick.test.ts#*`
- `trainworld/notes/T-7450.md` (new)

## 9. Tests and done
**Fixture:** the "Two lines on one track at their stored places" block in `crossoverPick.test.ts` (`placeRows`, `StrokeBuilder`, `joinStrokes`, `overlay`). Today it never reaches the grid, because levels are built on a timer. Wait for them the way `cellIndex.test.ts` does.

**The new block must show:**
- With one line stored far from its track, and many segments in the same big cell but out of reach, `accept` is called only for segments within reach. **This should fail on master.** If it doesn't in 2 runs, stop and report the shape needed.
- The far-moved line is still picked where it is drawn.
- With the grid built, every point gives the same segment, distance and "under" as the full scan before it was built, on single and double track, both ways along.
- A line with a stored rail offset is still picked on its drawn rail.

Existing expectations don't change.

**Commands**
- `npm run test:ts --prefix trainworld/app src/map/crossoverPick.test.ts`
- `npm run check --prefix trainworld/app`
- Done: `node trainworld/checks/gates.mjs --change fix`

I did not run these through `worker_allowlist.py`; its text allows the `test:ts` form.

**One game run** (app logic row, no benchmark), `T-007-real-nyc.save`, paused, Woodside (-73.9012, 40.745). Start from `artifacts/trainworld/scratch/t7425/pick.js` and `reach.js`. Run the same script before the edit (master's code) and after it, in one session, once the grids are built:
- **Answers:** `linesAt` (up to 8 lines) and `hoverPick` at the same few hundred points, at zooms 13, 14, 15 and 17, switch on and off, Line and Traffic. **Stop if any answer differs from before the edit.**
- **Count:** segments that reach `accept` per pick, before and after. **Stop if it doesn't fall at zoom 15.**
- **Time:** ms per pick at zooms 15 and 17, before, after, and with the places' reach taken out, all from the same run. If zoom 15 misses the task's goal, report where the time goes and add no second mechanism.
- **Trains:** also time `hoverPick` with trains shown and hidden. The train search widens with the same reach (`bandReach`) and T-7425 never timed it. Report it; don't fix it here.

**Left alone:** T-7425 also saw 135 ms on each of the first picks after a load, while no grid was built. That is older than the new drawing. `CellLevels` now queues every level and falls back to a neighbouring one, so note whether it still happens.

## Working beside other tasks
- **T-7427** first: rebase its `growth` line into the moved block.
- **T-7461** is Rust only. **T-7433** later edits `topSeg` for Traffic's widths and should keep the width work inside the shifted case where it can.

## 10. Estimate
**About 40 minutes, Opus, one landing.** Around 20 production lines plus the test block. Similar finished tasks: T-7439 took 29 min of agent time (+143/-160), and T-7425 took 53 min from launch to landing (+139/-82), with far more game checking.

VERDICT: simplest
