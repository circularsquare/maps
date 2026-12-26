1. **`LINE_PATH_AHEAD` is `false` on master** ([lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L22)): the plan promises clicking shows the route at once (#4) and tells `lineGuess` to handle `lineVia`, `dropVia` and `addExactStopAfter` "as `toggleStop` does", without naming `lineAhead.ts` or [clockWord.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWord.ts#L46).
   - `lineGuess` returns `null` when `!LINE_PATH_AHEAD` ([lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L149), [lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L155)).
   - Following `toggleStop` leaves clicks waiting for the sim so #4 never appears; bypassing the check makes those three ops disagree with `toggleStop` and `pathWord`.

2. **`handleQuery`'s `pointer` check omits `editPath`** ([clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L133)): the plan lists only `clockQueries.ts#QUERY_HANDLERS`, not line 133, which still checks `q.what === "clickPath" || q.what === "viaPath"`.
   - Once `clickPath` and `viaPath` are replaced by `editPath`, hover reads no longer skip on `editWaitsBehind()` ([clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L134-L136)).
   - A fast click waits behind queued hover reads in the clock worker instead of pre-empting them.

3. **Escape on an armed row never clears the hover preview** ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L679)): `tools.ts` is not listed, and `hoverPath(null)` runs only when leaving the line tool or switching lines ([tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L328-L331), [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L339)), while the `stopRowAdd` effect only calls `this.place()` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L327-L332)).
   - Pressing Escape while an armed stop or waypoint row is hovered over a station or track leaves the drawn route on screen (or lets an in-flight read draw it afterwards) until the pointer moves, failing the Escape check.

MISSED: 3
