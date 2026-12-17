VERDICT: simplest
The plan reuses existing click-in-flight state (`Tools.waitingClicks` and `Tools.clicksOut` via a new `clickOnWay()` helper, removing two duplicate checks in [trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L253) and [toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L59)) and defers `Tools.move`'s `checkGhost` call to a 0 ms timer so pending input runs first ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L551-L556)). It also eliminates the synchronous `checkGhost` fired by `carryOut` right before `clickNow` ([toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L146-L148)).

2. edit time ok
No scan, cache skip, or whole-save work is added. It does strictly less worker work during rapid station clicks by skipping `previewStation` calls whose answers would be discarded under the old world scope ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L943-L980)).

3. derived state: none
`clickOnWay()` is a pure read of `waitingClicks` and `clicksOut` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L89-L92)); no new state is stored.

4. visible: as asked
Rapid station clicks with a moving pointer no longer wait behind their own hover check; while a click is on its way the ghost shows the layout guess and gets the worker's verdict once the click finishes (including after a refused click, via `this.guess = null; this.place()` in [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L625-L632)). No new player text.

4b. limits: ok
The stop rule compares tree vs. master back to back in one session on `asianita-day568.save` (checking that `previewStation` disappears from `behind` on tree while present on master, with `b6760`'s 87/112 ms used only for reporting beside). No penalty, rule, or test limit is removed.

5. gaps: none
Independent `git grep` confirms every reader in the plan's table matches master: `checkGhost` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L554), [toolMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolMarks.ts#L253)), `tk.guess` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L947-L1001), [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L790-L811)), `clicksOut` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L92-L629), [toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L59-L123), [trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L253)), `waitingClicks` ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L89), [toolWait.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolWait.ts#L53-L167), [trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L253)), and `checkStation` ([stationTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationTool.ts#L128-L960), [stationFree.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationFree.ts#L133), [ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L491-L519)). Done command, fixtures (real NYC save for worker, Asia save for bench builder), and failure fallback (`placeMarks` only) are specified; no new off-by-default setting and no edit pricing/charging paths touched.

6. goal P1 still untrue: edit waits and station hover checks (`preview_station_pick` 40-73 ms, `state` 233-275 ms in [b6760.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6760/b6760.md#L18-L29)) still grow with save size on her Asia save; held by T-6764 and T-6760 (and remaining T-4442 landings).
goals: none further away

CHECK: PASS
