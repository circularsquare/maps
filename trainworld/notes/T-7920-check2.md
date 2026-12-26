VERDICT: simplest

1. Emptying `rawDays` in step 3 of [T-7920.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7920.md#L21-L22) removes both the second mark (`client.game`) and the safety net, making this simpler than the first version while still deleting [gameDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/gameDemand.ts), `figuresKept`, and `viewFiguresIn` in one landing.
rule: A newly opened save never shows numbers from an earlier game, keeping its map and panels empty until its own figures are confirmed or arrive; exceptions: none.

2. edit time ok
Step 3 adds one `batch` check and array reset on game change in [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L642); no edit-path work or loops.

3. derived state: none
`daysGame` is a single source stamp; `demandByDay` is a `computed` over `rawDays`, `daysGame`, and `numberedAt`.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L113-L115); no unasked UI or text.

5. limits: ok
Drop rule in [T-7920.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7920.md#L66) compares against master ("more than 1 s later than master"); no penalties, rules, or track tests touched.

6. gaps: 1 fix needed before launching (all 6 fixes from [T-7920-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7920-check.md) are addressed; normal same-save reopen — idle, mid-solve, failed demand, late round between `"loaded"` and `submitNetwork`, `rebuilt` — and B-over-A-then-B all hold, **except one `netAhead` / `early.shown` race with `lastKey`**):
- **`netAhead` overwriting `rawDays` while `lastKey` still holds Save A can both show the last game's figures and empty Save A for good**: Suppose Save A is open (`lastKey = K_A`, `daysGame = 1`, `rawDays` = A's figures). Save B opens (`numberedAt = 2`), B's `submitNetwork` returns early before [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L659) (waiting on `missingStationFootprints` at [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L608-L616) or `bordersPending` at [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L605)), and B's `netAhead` finishes `applyCache` ([demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L246), [demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L404-L424)), writing **B's cached figures** into `rawDays` (`early = { svc: svc_B, key: K_B, shown: true }`) while `lastKey` is still `K_A`. If Save A is then reopened (`numberedAt = 3`) before B's `submitNetwork` completes:
  - **Last game's figures show on Save A**: if `netAhead` runs for Save A, [demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L406) sets `this.early = null` without calling `dropEarly`. A's `submitNetwork` then sees `early === null` and `key === lastKey` (`K_A`), so step 3 keeps `rawDays` (B's figures), sets `daysGame = 3`, and [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L644) returns without solving.
  - **Save A's figures emptied for good**: if `this.early` is still B's `{ svc: svc_B, key: K_B, shown: true }`, [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L638) calls `dropEarly` (emptying `rawDays`), step 3 sets `daysGame = 3`, and [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L644) still returns without starting a solve because `key === lastKey` (`K_A`).
- **Fix**: in `applyCache` ([demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L210)), when showing an ahead result for a different network (`ahead && keyOf(svc) !== this.h.lastKey`), clear `this.h.lastKey = ""` (since `rawDays` no longer holds `lastKey`'s figures); and in `netAhead` ([demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L406)), call `if (this.early?.shown) this.dropEarly(this.early.svc)` before setting `this.early = null`. Reopening Save A normally is unaffected (`keyOf(svc) === this.h.lastKey`), while switching back to A after B's `netAhead` drops B's figures and starts A's solve instead of short-circuiting at L644.

## Goals

No `{goal:...}` tag on T-7920 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L113).
goals: none further away

CHECK: PASS WITH FIXES
