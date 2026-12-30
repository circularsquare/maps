I read everything through search and did not run any command, including `worker_allowlist.py`. `pick.ts` and `trackHover.ts` line numbers are from `.tw-trees/t8337`.

**1. Simpler model**

simpler exists: read each line's stretch from its own stored rows, with no index.
- **The data is already on the page.** `edgeRiders` (`trackHover.ts:428-443`) already has the lines on the piece (`on`). Each line's `lineStats[id].runRows` holds rows of `[piece, slot, w0, w1, dir, stretch, pair]` (`map/runRows.ts:1-9`). The Profit view reads the stretch from the same rows (`stretchMoney.ts:157-161, 390-397`).
- **The model.** For each line in `on`, take the first `own` row whose piece is this edge. If there is none, take the first `back` row and map it with `run0Stretch` (`game/lineRuns.ts:92`).
- **What goes away.** `stretchLookup`, the WeakMap, the 1.2-1.5 MB, the whole-network pass and the retention problem all go. A hover then costs only the rows of the lines under the pointer, which is the task's goal.
- **The no-world case.** `trackHover.ts:264` only asks whether any line stroke exists before the world arrives. It needs its own small answer: a scan that stops at the first match, or a check near the pointer.
- **Settle this first.** The strokes also take a stretch from alternate-platform and turnback rows (`railPolylines.ts:267-275`), and faded rows give -1 (`networkLines.ts:850`). The plan must say what a piece used only by those rows shows. If the riders row would be lost there, name it, or show why `runRows` can't serve and keep the index.

rule: the tag gives the riders of every line on the piece under the pointer; exceptions: none new.

Step 3 is a separate change with its own fault (see 5) and no proven gain (see 2). It should leave this plan or be counted first.

**2. Edit time**

edit time risk: small, and no worse than today's rescan, but the plan's cost figures don't hold.
- **A full pass stays after every network post.** `planStrokes` returns a new object even for "same" (`strokePost.ts:218`), so the index is dropped although nothing changed. With the tag showing, `soon()` (`trackHover.ts:537-560`) then walks about 331,000 segments again. The `runRows` model has no such pass.
- **"1-2 ms lazy build" conflicts with "18-21 ms per piece".** Both describe a pass over the same 331,000 segments. The timings in `looks2.json` were taken with V8 block coverage on (`hov.mjs:14`), so they are inflated. No source is given for 1-2 ms.
- **Step 3's "saves 5-15 ms" is not supported.**
  - The counts are about 12,600 `segD2` and 27,000 projections per move.
  - The tighter box doesn't touch the `segsNear` work: 7.8M mark-loop steps and 2.7M grid callbacks over the sweep. It also doesn't touch the width and place sums done for each candidate before the reject (`pick.ts:224-244`).
  - By the brief's rule this needs a count against master as step 1, with a fallback if the gain is small. The plan has neither.

**3. Derived state**

derived state: a `Map` of edge to line and stretch per `n.lines`, itself worked out from strokes that were worked out from the sim's rows. It is refreshed by object identity, which is safe: a patch rewrites shared buffers but makes a new `lines` object. It is still unneeded, because `runRows` stores the answer and `stretchMoney.ts` already reads it.

**4. Visible**

visible: as asked for the riders part. Step 3 as written changes which track is hovered and clicked, which nobody asked for (see 5).

**5. Limits**

limits: no fixed speed or memory stop rule, and no track rule rows touched. Step 3 loosens a guard without naming what it held up.
- **The fault.** The new `reach` adds the rail offset only for lines: `(line ? Math.max(a, b) : 0)`. Bare double track also ranks by its nearer drawn rail, `laneOffPx` from the centre (`pick.ts:188, 260-266`). Today the full slop covers that offset, because callers use `max(SLOP_PX, laneReachPx)`. Once `reach` shrinks to `sqrt(bestD) + 1`, the box rejects a double whose rail is exactly under the pointer.
- **Example in the existing fixture** (`crossoverPick.test.ts:27-46, 85`: 5 px per metre, order `[host, cross]`), pointer at (-10.5, -2):
  1. The crossover is looked at first, 2.5 px away, so `reach` becomes 3.5 px.
  2. The double's centre line is 10 px away, so it is rejected, although its rail is 0 px from the pointer.
  3. Today picks the double. The plan picks the crossover.
- **Who is hit.** Select, hover, Delete (`toolDelete.ts:57`), the blueprint box (`blueprintBox.ts:556, 665`) and the point tool (`toolPoint.ts:16`). It breaks `docs/ui-map.md:1233-1234`, "measured to its drawn tracks once double track is drawn apart".
- **The fix if step 3 stays.** Add `Math.max(a, b)` for track too whenever `reach` is tightened, and use `0.5 * hitW` without the `wide && widePx` condition so it matches `bw` at `:272`.

**6. Gaps**

gaps:
- **Existing tests miss the step 3 fault.** The nearest `crossoverPick` spots are 2 m and 3 m past the crossover's end, where the double still passes. "100 spots match a full scan" names no network. It must include parted double track beside a crossover, in both drawing orders, with (-10.5, -2) as a named spot.
- **No game run is planned.** The budget row "App logic" asks for a typecheck and one game run showing the fix. The plan has only the typecheck and unit tests, and no count on the big save after the change.
- **No master results** are given for `crossoverPick.test.ts` or for `pointerWork.test.ts` in the t8337 tree.
- **`checks/station-geometry.mjs:17, 206-213` also calls `topSeg`.** The plan doesn't mention it. Its cases look unaffected, but it should be listed as a reader.
- **The Done lines don't reach the task's goal.** Line view far out still gathers and loops over every candidate, and the mark loop runs over the whole set (`pick.ts:150-155`).
- **Checked and fine:**
  - `stretchLookup` has only the callers the plan lists.
  - The cited line numbers match the t8337 tree.
  - The "Picking" heading exists.
  - The commands match the allowlist's pattern by reading.
  - No setting, priced edit or scene fixture is involved.

**Goals**

The task's head tag names no `GOALS.md` goal. Its own goal line, "A hover's work depends on what is under the pointer, whatever the network's size", is still untrue after this plan: the index walks the whole network after each post, and Line view far out keeps its whole-set loop. That second part is held by nobody.

goals: none further away. No `GOALS.md` line covers which track a select or delete click takes, so step 3's fault breaks the Picking rule in `docs/ui-map.md`, not a listed goal.

**To pass**
1. Replace the index with a read of `runRows`, or show from the code why that can't give the same riders.
2. Drop step 3, or correct its reach, add the named test spot and count its gain on the big save first.
3. Add the one game run and the master results.

VERDICT: FAIL - redo simpler: read each line's stretch on the hovered piece from its stored `runRows`, with no index over the strokes, and take the `topSeg` change out

CHECK: FAIL
