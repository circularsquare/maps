### Simplicity check
The model is simple and direct: one `TripsWait` state ([`tripsWait.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/tripsWait.ts#L7-L36)) fed by [`demandProgress.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandProgress.ts#L131-L157) using the same `covers()` predicate that decides `stale` in [`demandClientPublish.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandClientPublish.ts#L389), with [`StatusTag.tsx`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/ui/StatusTag.tsx#L146-L151) simplified to render `tripsWait.value`.

---

### Review 2 faults

1. **Reached city (post-load `barrier` solve) gets the edit guess and stalls at 50% — Settled.**
   - [`demandProgress.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandProgress.ts#L136-L152) removed the overloaded `loading` flag and now gates `edit` on `!run.barrier`. For any post-load barrier solve, `edit` is `null`, so `running` uses `left.leftMs` (from `wholeLeft` on lines 120–125) and `measured` uses `left.measured` (`s.published >= 0`). Covered by [`demandKept.test.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandKept.test.ts#L717-L735).

2. **Same-network follow-on (`stale`) stands at 99% full for minutes — Settled** (within the orchestrator's exception).
   - While the bar is below 99%, [`demandProgress.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandProgress.ts#L146-L153) detects a pack/LOD change via `!this.h.solver.covers(run, sn)` before the final lands, setting `queued = true`, adding `followOn: prior()`, and keeping `measured = false` so the bar holds room for the follow-on instead of climbing to 99%.
   - If the follow-on appears in the last seconds when `prev.best === BAR_TOP` (0.99), [`tripsWait.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/tripsWait.ts#L32) sets `wait.added ??= "late"` (when `wait.queued` turns true or `prev.sentAt !== t.sentAt`), and [`loadBarCore.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/loadBarCore.ts#L22-L27) steps `w.best` back once to `Math.min(w.best, fraction)` so the bar advances through the follow-on rather than freezing at 99%. Covered by [`tripsWait.test.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/tripsWait.test.ts#L59-L63) and [`demandKept.test.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandKept.test.ts#L757-L777).

3. **Early edit restarting the first load stalls the bar at 50% and suppresses a second restart — Settled.**
   - [`demandProgress.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandProgress.ts#L146) dropped `loading && this.h.pub.uncovered.length > 0`. When an early edit restarts the load, `flush()` clears `this.h.waiting` (`pending = null`) and dispatches the new solve; `covers(run, sn)` is `true`, so `queued` is `false`, `followOn` is `0`, `measured` becomes `true` once round 0 lands, and a second early edit can still call `addTrips(this.trips)` because `wait.queued` is `false`. Covered by [`demandKept.test.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandKept.test.ts#L738-L760).

---

### New faults
None found.

VERDICT: PASS
