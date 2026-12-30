### Simplicity check
This is the simplest model that fits the codebase: `pointGrid.ts` is 30 lines over the existing `CellLevels` (plus `pointerLocal` moved from `pick.ts` to break the circular import with `gradeMarks.ts`), `stretchLookup` caches one `(lines, edge)` scan without building a new index, and `hoverRest.ts` diffs `WorldView` via `worldDiff` instead of serializing the whole network. No repair steps or extra stages.

---

### (1) What is kept between moves, and is it dropped in every case?

Three things are kept between moves:

1. **Point grids (`WeakMap<Float32Array, CellLevels>`)** in [pointGrid.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pointGrid.ts#L272-L289), keyed by `n.marks` ([gradeMarks.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/gradeMarks.ts#L395), [gradeMarks.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/gradeMarks.ts#L468)) and `n.junctions` ([pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L592), [pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L642)).
   - **Edit, undo, planned move, new game:** `n.marks` and `n.junctions` are never mutated in place; `localNetwork` ([network.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/network.ts#L412-L416)) allocates new `Float32Array`s whenever marks/junctions change and `mergeNet` ([networkEval.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/networkEval.ts#L84)) reuses the reference only when unchanged. Old arrays are GC'd with their `WeakMap` entries.
   - **Changed setting or coloring, trips arriving:** The grid stores only `(x, y)` coordinates. `markAt` ([gradeMarks.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/gradeMarks.ts#L456-L473)) and `pickHere`/`badgeAt` ([pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L595), [pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L645)) still read `display`, `tool`, `hidden`, `pickSkip`, and `nodeOff` live on every call.
   - **Globe or flat, zoom:** `pointsAt` ([pointGrid.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pointGrid.ts#L304-L307)) recomputes `pointerLocal(ov, px, py)` on every call and queries `CellLevels.for(reach)` for the current zoom's radius (`markReach(Math.max(...radii))` or `Math.sqrt(best)`). Off-globe or uninvertible cameras (`pointerLocal` returns `null`) and reaches above `CELL_SIDES[3] / 2` fall back to the full loop.

2. **Single-piece stretch lookup (`lastPiece`)** in [pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L149-L166), instantiated once in [trackHover.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/trackHover.ts#L445).
   - **Edit, undo, planned move, new game:** `planStrokes` ([strokePost.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/strokePost.ts#L216-L257)) always returns a new `Strokes` object (`n.lines`) even for `"same"` and `"patch"`, so `lastPiece?.lines !== lines` drops the entry on every network update.
   - **Changed setting or coloring, trips arriving, globe/flat, zoom:** Line-to-stretch indices on an edge depend only on `n.lines`; `edgeRiders` ([trackHover.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/trackHover.ts#L428-L443)) still reads `demandView`, `purposeFilter`, and `shownDayPhrase` fresh each call.
   - **Minor retention note (no stale pick/label):** `lastPiece.lines` holds a strong reference to the previous `NetworkBuffers["lines"]` until the next `stretchesOnEdge` call. If a player hovers track in Height/Speed/Direction/Profit, then starts a new game (or triggers a `"whole"` stroke reallocation) and stays in Line view, the old `n.lines` buffers stay pinned in memory until track is hovered in one of those views again.

3. **Resting-list world (`restWorld`)** in [hoverRest.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/hoverRest.ts#L70-L80), [hoverRest.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/hoverRest.ts#L141), [hoverRest.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/hoverRest.ts#L167-L193).
   - **Edit, undo (track/station/line):** `networkChanged` checks `worldDiff(restWorld, w)` for `edges` and `stations`, plus `save.lines` (`id`, `num`, `name`, `stops`), and hides the list on any change.
   - **Trips arriving:** `d.edges` and `d.stations` are empty and `save.lines` is unchanged, so the list stays up and `restWorld` advances to `w` (keeping `worldDiff` at 1 step instead of falling back to a full walk after 32 ticks).
   - **Changed setting/coloring, zoom, globe/flat:** `selection`, `tool`, `display`, `ask`, `wheel`, `mousedown`, `movestart` all call `hide()` ([hoverRest.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/hoverRest.ts#L155-L165)).
   - **Pre-existing gap — planned move undo/redo:** [hoverRest.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/hoverRest.ts#L179-L193) does not compare `a.movePlan !== b.movePlan` (the old `networkKey` didn't either). *Player path:* drag a built station to create a planned move, rest the pointer on the planned station until the resting list appears, then press Ctrl+Z to undo the planned move — `w.edges`, `w.save.stations`, and `w.save.lines` are unchanged, so the list stays up over the now-gone planned station.
   - **Pre-existing gap — `world.value` becoming `null`:** [hoverRest.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/hoverRest.ts#L169) returns early on `!w` without calling `hide()` (same as the old `if (restAt && w && ...)`). In practice menu clicks or modals (`ask`, `movestart`) hide it first.

No new stale pick, highlight, or label cases are introduced by T-8337.

---

### (2) Are picks, ties and hovers the same as before for every tool?

Yes:
- **Index order & deduplication:** Each point in `pointLevels` ([pointGrid.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pointGrid.ts#L279-L284)) has a zero-area box, so `CellIndex` places it in one cell (or `big` once). `pointsNear` ([pointGrid.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pointGrid.ts#L293-L302)) sorts candidate indices ascending, matching source order.
- **`markAt`** ([gradeMarks.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/gradeMarks.ts#L468-L477)): `markRadius` always returns `0` or one of `radii[0..2]`, so `markReach(Math.max(...radii))` bounds every pickable mark. Ascending iteration with strict `dist < bestD` keeps first-mark tie-breaking.
- **`GradeMarks.setPreview`** ([gradeMarks.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/gradeMarks.ts#L395-L399)): queries `<= SAME_PLACE`, then runs the same strict `< SAME_PLACE` and `!M_NO_PICK.has(...)` check.
- **`pickHere` junctions** ([pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L592-L601)): iterates `near` from `length - 1` down to `0`, keeping last-drawn-wins order.
- **`badgeAt` junctions** ([pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L642-L646)): queries `reach = 0`, iterates ascending, and runs the exact coordinate, level, and `!nodeOff` check.
- **Unbuilt grid fallback:** While `CellLevels` builds in slices (`for(reach)` returns `null`), every caller falls back to the full loop, so clicks and hovers never differ before vs. after the grid is ready.
- **Build tools (`lineTool`, `toolDelete`, `toolMarks`, `trackSnap`, `xoDrop`):** `pointerLocal` is re-exported from [pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L22) with identical implementation.

---

### (3) Does the test fail without the change, and does it count walks over the whole network?

In [pointerWork.test.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pointerWork.test.ts#L33-L72):
- **Marks and junctions (`work(20) === work(2020)`):** Counts `toScreenInto` calls (`projected`) for `markAt` + `pick` at `(0, 0)` after synchronously building the grid, and also checks 200 spots before vs. after grid build plus `"0,3"` tie-breaking. Without the change, `markAt` projects all `far + 3` marks and `pickHere` projects all `far` distant junctions from the end before hitting index 2, so `work(2020)` exceeds `work(20)` by ~4,000 projections and fails.
- **Line segments (`stretchesOnEdge`):** Wraps `lines.edge` in a `Proxy` counting reads (`reads`). Asserts early stop (`reads === 2`), resume for more lines, `reads === 0` on repeat query over the same piece (even with a missing stroke), and reset on piece or `lines` change. Fails without caching (`reads` would be 4 instead of 0).
- **Not covered by the test:** `hoverRest.ts` (`networkChanged`), `GradeMarks.setPreview`, and `badgeAt` have no direct test in `pointerWork.test.ts` (though `pointerWork.test.ts` matches all three items listed under "Count that it worked" in `T-8337-plan.md`).

---

### (4) Anything more simple

- **Move `stretchLookup` into `trackHover.ts` and key by `WeakMap`:** `stretchLookup` in [pick.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/pick.ts#L149-L166) has no caller in `pick.ts` (only `trackHover.ts` and the test). Moving it to `trackHover.ts` keeps it with its sole production caller, and keying the single-entry cache in a `WeakMap<NetworkBuffers["lines"], ...>` avoids pinning old `n.lines` buffers across new games / `"whole"` reallocations.
- **`hoverRest.ts`:** Adding `a.movePlan !== b.movePlan` in [hoverRest.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/hoverRest.ts#L180) and hiding when `!w` at [hoverRest.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8337/trainworld/app/src/map/hoverRest.ts#L169) would close the two minor pre-existing rest-list edge cases in two lines.

VERDICT: PASS
