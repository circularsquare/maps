### Simplicity check
The core structure (`tripsWait.ts` feeding `StatusTag.tsx` via `DemandProgress.zoneProgress`) is small and avoids the old duplicate timers/effects in `StatusTag.tsx`. The faults below come from two specific heuristics in [`demandProgress.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandProgress.ts#L135-L155) (`loading` overloaded for both barrier-vs-edit dispatch and follow-on prediction) and from carrying `best = 0.99` across an unedited follow-on in [`tripsWait.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/tripsWait.ts#L27-L32), rather than from an overly complex architecture.

---

### Faults

#### 1. Reached city (any post-load `barrier` solve) gets the edit guess and stalls at 50%
In [`demandProgress.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandProgress.ts#L135-L154):
```ts
const loading = run ? run.showEstimates || (!!run.barrier && !this.h.gameSolved) : !this.h.gameSolved;
const prior = () => this.h.memCtrl.editWait(this.h.computeN) ?? editPrior.gapMs + editPrior.tailMs;
const edit = run && !loading && run.published < ROUNDS
  ? unitsLeft(run, this.h.computeN, now) ?? { ms: leftOf(prior(), now - run.sentAt), bounded: false }
  : null;
...
const running = run ? edit?.ms ?? left?.leftMs ?? 0 : !loading ? prior() : sn && net ? unsent() : null;
...
measured: edit?.bounded ?? !!left?.measured,
```
**Player steps:**
1. Load a game to its first final (`this.h.gameSolved === true`).
2. Build a station reaching a new city (or pan to a city that triggers a `newZones` solve).
3. [`demandClientSolve.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandClientSolve.ts#L275-L278) dispatches a `barrier: true` solve with `showEstimates = false`, `newZones = true`.
4. Barrier solves never send `work` messages ([`demandWorkerSolve.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandWorkerSolve.ts#L683): `if (!r.stale && !job.barrier)`), so `unitsLeft(run, ...)` is always `null`.
5. Because `run.showEstimates` is `false` and `this.h.gameSolved` is `true`, `loading` is `false`. `edit` is therefore populated with the fallback `{ ms: leftOf(prior(), now - run.sentAt), bounded: false }`.
6. `running` takes `edit.ms` instead of `left.leftMs` (the real `wholeLeft` already computed on lines 114–126), and `measured` takes `edit.bounded` (`false`) instead of `left.measured`.

**Result:** The hover shows the edit prior (14 s or last edit's time, then `gone / 5`) instead of the barrier solve's measured `wholeLeft`, and the bar stays unmeasured and stalls at 50% (`GUESS_TOP`) for the entire calculation. `edit` should gate on `!run.barrier`, not `!loading`.

---

#### 2. Same-network follow-on (`stale`) stands at 99% full for minutes
In [`demandClientPublish.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandClientPublish.ts#L388-L395):
```ts
const need = this.h.waiting ? null : this.h.packs.solveNeed(s.svc);
const stale = !!need && !this.h.solver.covers(s, need);
if (stale) this.h.waiting = { svc: s.svc, arrivedAt: performance.now() };
else demandUpdating.value = false;
```
And in [`tripsWait.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/tripsWait.ts#L27-L32) / [`loadBarCore.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/loadBarCore.ts#L49-L61):
```ts
export function stepTrips(prev: TripsWait | null, t: Tick): { wait: TripsWait; progress: Progress } {
  const wait: TripsWait = { ...(prev ?? { since: t.sentAt, best: 0 }), queued: t.followOn > 0 };
  const left = t.left === null ? null : t.data + t.left + t.followOn;
  const progress = tickWait(wait, { now: t.now, left, measured: t.measured && !wait.queued && !t.data });
  return { wait, progress };
}
```
```ts
bar.best = Math.max(bar.best, Math.min(BAR_TOP, shown));
```
**Player steps:**
1. Open a large save (or run an edit solve) and pan to another city while it runs so a pack opens or changes LOD (`coarse`/`fine`), without making any edit.
2. As the running solve approaches its final round, it is measured and `left` approaches 0, so `this.trips.best` reaches `BAR_TOP = 0.99`.
3. Its final lands, `stale` is `true`, `demandUpdating` stays `true`, and `flush()` dispatches a same-network follow-on solve that takes minutes.
4. Because no edit was made, `addTrips` is never called (`wait.added` is `false`), and `this.trips` stays alive with `best === 0.99`.

**Result:** `bar.best` is already at `BAR_TOP` (0.99), so it can neither fall nor advance. The bar stands frozen at 99% full for the entire follow-on calculation (minutes) while the hover says `"About N min left"` (the exact regression previously avoided by T-4359).

---

#### 3. Early edit restarting the first load stalls the bar at 50% for the entire load and suppresses a second restart
In [`demandProgress.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandProgress.ts#L147-L154):
```ts
const queued = (loading && this.h.pub.uncovered.length > 0)
  || (!!run && !!pending && pending.svc !== run.svc && !this.h.solver.quickHold(run));
...
measured: edit?.bounded ?? !!left?.measured, followOn: queued ? prior() : 0,
```
And in [`tripsWait.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/tripsWait.ts#L12-L14):
```ts
export function addTrips(wait: TripsWait | null) {
  if (wait && !wait.queued) wait.added = true;
}
```
**Player steps:**
1. Open a large save (`gameSolved === false`), close the loading card (`x`), and make an edit within the first 40% of the load.
2. `restarts(s1)` is true, so `flush()` immediately restarts the load as `s2` on the edited network and clears `this.h.waiting`. There is no queued calculation behind `s2`; when `s2` finishes (assuming no pack went stale), `coverEdits(s2)` empties `uncovered` and calculation ends.
3. Because `loading && this.h.pub.uncovered.length > 0` stays `true` for the entire duration of `s2`, `queued` stays `true`, `followOn` adds a phantom `prior()`, and `stepTrips` forces `measured = false` (`t.measured && !wait.queued && !t.data`).
4. If the player makes a second early edit that restarts `s2` again (`s3`), `addTrips(this.trips)` is a no-op because `wait.queued` is already `true`.

**Result:** On every load where the player edits early, the bar hits 50% (`GUESS_TOP`) and sits frozen at 50% for the entire second half of the load (minutes), then disappears from 50% at the final; a second edit that restarts the load cannot move the bar back.

---

### Checked and OK (plus minor note)
- **Loading card (T-4359):** `jobProgress()` and `jobNeedsSolve()` are unchanged; edits do not hold up the loading card.
- **Undo / Pause / Per-frame work:** `undo`/`redo` bump `editStamp` via `noteEdit` ([`world.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/game/world.ts#L213), `TRAITS.undo.demand === "wide"`). Pause-held edits defer `bars.network` until unpause and show `"Trips recalculate when you unpause"`. `zoneProgress` runs on a 100 ms timer and updates `tripsWait` at 4 Hz (not per frame).
- **Minor (in-place game switch):** `this.h.memCtrl.editTimed` is not cleared on `gameLoad` ([`demandClient.ts`](file:///C:/Users/anita/projects/maps/.tw-trees/t8327/trainworld/app/src/workers/demandClient.ts#L661-L665)), though player loads reload the page.

VERDICT: FIX 3
