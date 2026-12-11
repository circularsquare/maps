VERDICT: simplest
Folding the two existing hand-rolled busy/waiting slots ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L240-L241), [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L729-L747)) and `hoverStop` ([lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L20-L32)) into one `OneRead` helper (`pointerRead`) in `workers/oneRead.ts` is the simplest model: one owner for the slot, post-time stamping, and no worker protocol change (`click_path` is one synchronous WASM call in [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L19)). Putting this inside `ClockClient.query` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1413-L1437)) would be worse because callers need post-time stamping (`editsSentCount()`, `platReachAsked`) and `drop()` when the pointer leaves a marker.

2. edit time ok
No new scan, cache skip, or per-edit work. Sweeping across stops drops from one `clickPath` per station to at most one in flight plus one waiting on the page, so a click waits behind at most one leftover pointer read.

3. derived state: none
Removes `platReachBusy`/`platReachNext` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L240-L241)) and `inFlight` ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L729)) in favor of one `pointerRead` slot; `read` ([lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L16)) and `platReachAsked` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L238)) stay as before and are stamped at post time.

4. visible: as asked
Matches T-6171's goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L648-L650); no new controls or player text.

4b. limits: ok
The stop rule ([T-6171-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6171-plan.md#L89)) checks an exact count (`<= 1` unanswered pointer read in `tw.client.sent`), not a fixed speed or memory threshold, and no penalty, rule, or test limit is removed.

5. gaps: three small fixes; all readers in the plan's table match `git grep` across `trainworld/app/src` and `trainworld/docs`, no edit-pricing path is added, and no tests break:
- **`LineInspector.tsx` `rowDown` check ([T-6171-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6171-plan.md#L41)):** keep `g === from + 1` alongside `done`, `g === from`, and `gaps[g] !== undefined` (see [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L733)); omitting `g === from + 1` would send a useless `orderGap` query for the no-op gap directly below the dragged row. Also allow `OneRead.ask`'s `start` callback to return `Promise<unknown> | void` (leaving the slot free when a post-time guard bails out) and guard the `POLL_LOST_MS` fallback with a generation counter so a late-settling timed-out read cannot clear a newer read's busy state.
- **`stopMarkers.ts` `askPlatReach` post-time stamp ([T-6171-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6171-plan.md#L36)):** re-run `this.syncPlatReach()`, `if (!this.line)` and `this.platReachAsked.has(id)` inside the `start` callback at posting time (not only before `pointerRead.ask`), so a waiting `platformReach` that fires after an edit or line change does not post with a stale `stamp` or `line` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L505-L532)).
- **Game probe `act.hover` wait ([T-6171-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6171-plan.md#L86)):** `act.hover` defaults to `{ steps: 6, settleMs: 150 }` ([actions.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/actions.mjs#L331)), so pass `{ steps: 1, settleMs: 0 }` (or `page.mouse.move` directly) for the zero-wait sweep across six stations.

CHECK: PASS WITH FIXES
