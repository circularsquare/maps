VERDICT: simplest
The live DOM stays the single copy of each mark behind one small `keepKids` / `keepHtml` helper in [screenPlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/screenPlace.ts), leaving all row/SVG producers intact instead of adding per-site pools or converting DOM producers to Preact. Keeping `el()`'s children when class is unchanged ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L358-L368)) makes `setCurveLabel`'s existing cache ([trackTagRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackTagRows.ts#L402-L407)) actually hit; moving the in-row spinner into `showTag` removes the per-frame tear-down/prepend cycle with `waitSpin` ([toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L159-L170)).

2. edit time ok
Nothing runs per edit, trial, or preview. Per rebuilding station-tool frame, caching `lastPlacedName` removes a whole-save loop over `clickWorld()?.save.stations` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L340)); `keepKids` only walks a handful of tag rows or ghost SVG shapes, and `shiftStationMarks` ([toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L127-L148)) remains intact.

3. derived state: none
`tk.lastKept` is a single-writer memoization cache keyed on `tk.lastPlaced` and `clickWorld()` identities, matching `tk.nearKept` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L771), [stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L306-L309)); `clickWorld()` returns a fresh `WorldView` on every world or pending-row change ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L40-L70)), so it cannot go stale.

4. visible: as asked
No new UI or player text. The only visible change is a small bug fix: while a click waits, the tag spinner keeps turning during a pan instead of restarting its animation every frame ([toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L380), [toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L165)).

4b. limits: ok
The bench stop rule compares tree p95 against master p95 in the same core hold ([T-6938-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6938-plan.md#L153-L156)) with no fixed speed or memory threshold, and no penalty, rule, or test limit is removed.

5. gaps: two small implementation details to specify before building:
- `showTag`'s "no `.spin` in the content" check ([T-6938-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6938-plan.md#L50)) must test both top-level elements (`el.matches(".spin")`) and descendants (`el.querySelector(".spin")`), because `waitSpin` ([toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L168)) and snapped-route tags ([toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L341)) pass a top-level `i.spin`, whereas [toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L356) puts `i.spin.row-dot` inside a row `div`.
- `keepKids`'s element-match check ([T-6938-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6938-plan.md#L27)) should compare `namespaceURI` alongside `nodeType` and `nodeName` so HTML and SVG elements are never conflated.
- Everything else matches our search: all readers of `showTag`, `tagLines`, `el`/`tk.marks`, `setCurveLabel`, `waitSpin`, `lastPlaced`, ghost groups, and draw-tool SVGs/tags are accounted for (including `busDraw`'s `this.svg` mounted inside `tools.box` at [busDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busDraw.ts#L200), matching the plan's `MutationObserver` check); no setting starts off, no edit pricing/charging step is added, and the done command / `fps_bench.mjs` flags and phase names match [fps_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/fps_bench.mjs#L53).

6. goal P1 still untrue: P1 ("The wait after an edit grows with what the edit touches, not with the size of the save") is about edit waits and big-save scaling; held by T-6934, T-6946, T-6953, T-6959, T-6963 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L266-L295)).
goals: none further away
No refusal, rollback, or undo is added, and no Track, Lines, Performance, or Demand goal is made less true.

CHECK: PASS WITH FIXES
